"""Shared user-port marker, abuse guard and write policy.

The app serves two HTTP ports: the local admin port (writable, superuser) and
the shared user port. The user server wraps the Flask app in
:class:`ReadOnlyMiddleware`, which tags every request in the WSGI environ
(``is_read_only_request()`` stays true for everything that must keep treating
the port as untrusted/public: path redaction, cached-only reads, admin-only
route gates) and applies a small abuse guard (per-client rate limit +
concurrency caps on heavy and streaming endpoints).

The ``before_request`` guard rejects every non-safe method with a JSON 403
except:
  * a small allowlist of POST routes that only read data;
  * account endpoints (``/api/auth/*``);
  * owner-scoped library endpoints that enforce their own authentication and
    ownership checks: library visibility toggling and the resumable upload API.

Everything else that mutates server state or files stays admin-port only.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from contextvars import ContextVar
from typing import Any, Callable, Iterable

from flask import Flask, has_request_context, jsonify, request

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

#: POST endpoints that never mutate library files or server-side state.
READ_ONLY_POST_ALLOWLIST = frozenset(
    {
        "/api/tracks/describe",
        "/api/tracks/centroid",
        "/api/tracks/similar",
        "/api/tracks/similar/warm",
        "/api/embeddings/projection",
        "/api/embeddings/umap",
    }
)

#: Safe-method endpoints that still write temp files / download server artifacts.
READ_ONLY_GET_BLOCKLIST = frozenset({"/api/supervised/export"})

#: User-port write routes that perform their own auth/ownership checks.
_OWNER_WRITE_PATTERNS = (
    # register / login / logout
    re.compile(r"^/api/auth/(register|login|logout)$"),
    # visibility toggle / rename for one library (owner/admin enforced by route)
    re.compile(r"^/api/libraries/[^/]+/visibility$"),
    re.compile(r"^/api/libraries/[^/]+/rename$"),
    # resumable upload API (owner enforced by the routes)
    re.compile(r"^/api/library/upload(/.*)?$"),
    re.compile(r"^/api/library/uploads$"),
)


def is_owner_scoped_write(path: str) -> bool:
    """True when *path* is an owner-scoped write allowed on the user port."""
    if path in READ_ONLY_POST_ALLOWLIST:
        return True
    if path.startswith("/api/auth/"):
        return path in {
            "/api/auth/register",
            "/api/auth/login",
            "/api/auth/logout",
        }
    return any(rx.match(path) for rx in _OWNER_WRITE_PATTERNS)

READ_ONLY_ERROR = "Read-only mode is on — changes are disabled."

#: WSGI environ key set by :class:`ReadOnlyMiddleware`.
READ_ONLY_ENVIRON_KEY = "trackspace.read_only"

#: Per-client sliding-window rate limit for the user port.
RATE_LIMIT_MAX = 300
#: Upload chunks are one request per 8 MiB, so a fast upload legitimately
#: outruns the general request budget. The upload API gets its own, much larger
#: per-client bucket (separate from ordinary traffic so it cannot starve it).
UPLOAD_RATE_LIMIT_MAX = 3000
RATE_LIMIT_WINDOW = 60.0
#: Upper bound on tracked client keys so spoofed headers cannot grow memory.
MAX_TRACKED_CLIENTS = 4096

#: Concurrent request caps for the user port.
HEAVY_CONCURRENCY_LIMIT = 8
#: Every open tab holds a jobs stream plus transient library/embeddings streams.
#: Idle streams poll for a closed client socket, so disconnect detection lag is
#: sub-second; still size the cap for several concurrent viewers (and a burst of
#: rapid reloads reconnecting at once).
SSE_CONCURRENCY_LIMIT = 64

#: Endpoints whose work is expensive enough to need a concurrency slot.
#: Cached status/polling reads (``/api/embeddings/status``,
#: ``/api/analysis/problems``, ``/api/clusters``) are deliberately absent: a
#: single page load fires them alongside the real work, and capping them
#: returned 429 on ordinary loads.
HEAVY_PATHS = frozenset(
    {
        "/api/tracks",
        "/api/embeddings/projection",
        "/api/embeddings/umap",
        "/api/tracks/describe",
        "/api/search",
        "/api/tracks/steer",
        "/api/tracks/similar",
        "/api/tracks/similar/warm",
        "/api/tracks/structure",
        "/api/supervised/predictions",
        "/api/supervised/imprint/status",
    }
)

#: Long-lived SSE streams get a larger cap than ordinary heavy requests.
SSE_PATHS = frozenset(
    {
        "/api/jobs/stream",
        "/api/embeddings/stream",
        "/api/library/stream",
    }
)

#: Read-only flag propagated to worker threads off a request; ``None`` means a
#: detached thread with no request context (treated as read-only conservatively).
_REQUEST_READ_ONLY: ContextVar[bool | None] = ContextVar(
    "trackspace_request_read_only", default=None
)


def is_read_only_request() -> bool:
    """True when the current request arrived on the read-only user port."""
    return bool(request.environ.get(READ_ONLY_ENVIRON_KEY))


def read_only_context() -> bool | None:
    """Propagated read-only flag for off-thread work (``None`` when detached)."""
    return _REQUEST_READ_ONLY.get()


def request_read_only_state() -> bool:
    """Read-only state for the current request/worker; safe outside a request.

    A detached thread has no request context or propagated flag, so it defaults
    to read-only (cached-only reads) rather than allowing a user-port side job
    to trigger fpcalc/metadata writes.
    """
    if has_request_context():
        return is_read_only_request()
    flag = _REQUEST_READ_ONLY.get()
    return True if flag is None else flag


class _SlotReleasingIterable:
    """Release a concurrency slot when the response body is finished or closed."""

    def __init__(self, iterable: Iterable[bytes], release: Callable[[], None]):
        self._iterable = iterable
        self._iterator = iter(iterable)
        self._release = release
        self._released = False

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self._iterator)
        except BaseException:
            self._release_once()
            raise

    def close(self) -> None:
        close = getattr(self._iterable, "close", None)
        try:
            if callable(close):
                close()
        finally:
            self._release_once()

    def _release_once(self) -> None:
        if not self._released:
            self._released = True
            self._release()

    def __del__(self) -> None:
        # Werkzeug's threaded handler skips close() when the client drops the
        # socket mid-stream, leaving the slot held forever once the handler
        # unwinds. Releasing on GC is the safety net for abandoned responses.
        self._release_once()


def _normalise_path(environ: dict[str, Any]) -> str:
    path = str(environ.get("PATH_INFO") or "/")
    return path.rstrip("/") or "/"


def _client_key(environ: dict[str, Any]) -> str:
    cf = str(environ.get("HTTP_CF_CONNECTING_IP") or "").strip()
    if cf:
        return cf.split(",", 1)[0].strip()
    return str(environ.get("REMOTE_ADDR") or "").strip() or "unknown"


def _path_class(path: str) -> str | None:
    if path in SSE_PATHS:
        return "sse"
    if path in HEAVY_PATHS:
        return "heavy"
    return None


def _json_response(
    start_response: Callable[..., Any],
    status: str,
    error: str,
    *,
    extra_headers: list[tuple[str, str]] | None = None,
) -> list[bytes]:
    body = json.dumps({"ok": False, "error": error}).encode("utf-8")
    headers = [
        ("Content-Type", "application/json"),
        ("Content-Length", str(len(body))),
    ]
    if extra_headers:
        headers.extend(extra_headers)
    start_response(status, headers)
    return [body]


class ReadOnlyMiddleware:
    """Mark requests read-only and guard the shared user port against abuse."""

    def __init__(self, wsgi_app: Callable[..., Any]) -> None:
        self.wsgi_app = wsgi_app
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}
        self._active = {"heavy": 0, "sse": 0}

    def _allow_request(self, client: str, limit: int) -> bool:
        now = time.monotonic()
        cutoff = now - RATE_LIMIT_WINDOW
        with self._lock:
            hits = self._hits.get(client)
            if hits is None:
                hits = deque()
                self._hits[client] = hits
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= limit:
                return False
            hits.append(now)
            if len(self._hits) > MAX_TRACKED_CLIENTS:
                dead = [k for k, q in self._hits.items() if not q or q[-1] <= cutoff]
                for key in dead:
                    if key != client:
                        self._hits.pop(key, None)
                if len(self._hits) > MAX_TRACKED_CLIENTS:
                    overflow = len(self._hits) - MAX_TRACKED_CLIENTS
                    for key in list(self._hits):
                        if overflow <= 0:
                            break
                        if key != client:
                            self._hits.pop(key, None)
                            overflow -= 1
            return True

    def _acquire_slot(self, kind: str) -> Callable[[], None] | None:
        limit = (
            SSE_CONCURRENCY_LIMIT if kind == "sse" else HEAVY_CONCURRENCY_LIMIT
        )
        with self._lock:
            if self._active[kind] >= limit:
                return None
            self._active[kind] += 1

        def _release() -> None:
            with self._lock:
                self._active[kind] = max(0, self._active[kind] - 1)

        return _release

    def __call__(
        self,
        environ: dict[str, Any],
        start_response: Callable[..., Any],
    ) -> Iterable[bytes]:
        environ[READ_ONLY_ENVIRON_KEY] = "1"

        path = _normalise_path(environ)
        is_upload = path.startswith("/api/library/upload")
        client = _client_key(environ)
        if not self._allow_request(
            f"upload\0{client}" if is_upload else client,
            UPLOAD_RATE_LIMIT_MAX if is_upload else RATE_LIMIT_MAX,
        ):
            return _json_response(
                start_response,
                "429 Too Many Requests",
                "Too many requests",
                extra_headers=[("Retry-After", str(max(1, int(RATE_LIMIT_WINDOW))))],
            )

        kind = _path_class(path)
        release: Callable[[], None] | None = None
        if kind is not None:
            release = self._acquire_slot(kind)
            if release is None:
                return _json_response(
                    start_response,
                    "429 Too Many Requests",
                    "Too many requests",
                    extra_headers=[("Retry-After", "1")],
                )

        try:
            result = self.wsgi_app(environ, start_response)
        except BaseException:
            if release is not None:
                release()
            raise

        if release is None:
            return result
        return _SlotReleasingIterable(result, release)


def register_read_only_guard(app: Flask) -> None:
    """Reject mutating/blocked requests on the read-only user port."""

    @app.before_request
    def _block_writes_on_user_port():
        read_only = is_read_only_request()
        _REQUEST_READ_ONLY.set(read_only)
        if not read_only:
            return None
        if request.path in READ_ONLY_GET_BLOCKLIST:
            return jsonify({"ok": False, "error": READ_ONLY_ERROR}), 403
        if request.method in SAFE_METHODS:
            return None
        if is_owner_scoped_write(request.path):
            return None
        return jsonify({"ok": False, "error": READ_ONLY_ERROR}), 403
