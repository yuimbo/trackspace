"""Read-only mode for the shared user port: WSGI marker plus mutation guard.

The app serves two HTTP ports: the local admin port (writable) and the user port
(forced read-only). The user server wraps the Flask app in
:class:`ReadOnlyMiddleware`, which tags every request in the WSGI environ; the
``before_request`` guard then rejects every non-safe method with a JSON 403
except a small allowlist of POST routes that only read data (selection
describe/centroid, subset projection, similarity warm-up, head compare).

There is deliberately no toggle: the user port is always read-only and the
admin port is always writable.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

from flask import Flask, jsonify, request

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

#: POST endpoints that never mutate library files or server-side state.
READ_ONLY_POST_ALLOWLIST = frozenset(
    {
        "/api/tracks/describe",
        "/api/tracks/centroid",
        "/api/tracks/similar/warm",
        "/api/embeddings/projection",
        "/api/embeddings/umap",
        "/api/supervised/compare",
    }
)

READ_ONLY_ERROR = "Read-only mode is on — changes are disabled."

#: WSGI environ key set by :class:`ReadOnlyMiddleware`.
READ_ONLY_ENVIRON_KEY = "trackspace.read_only"


def is_read_only_request() -> bool:
    """True when the current request arrived on the read-only user port."""
    return bool(request.environ.get(READ_ONLY_ENVIRON_KEY))


class ReadOnlyMiddleware:
    """Mark every request handled by this WSGI server as read-only."""

    def __init__(self, wsgi_app: Callable[..., Any]) -> None:
        self.wsgi_app = wsgi_app

    def __call__(
        self,
        environ: dict[str, Any],
        start_response: Callable[..., Any],
    ) -> Iterable[bytes]:
        environ[READ_ONLY_ENVIRON_KEY] = "1"
        return self.wsgi_app(environ, start_response)


def register_read_only_guard(app: Flask) -> None:
    """Reject mutating requests on the read-only user port."""

    @app.before_request
    def _block_writes_on_user_port():
        if not is_read_only_request():
            return None
        if request.method in SAFE_METHODS:
            return None
        if request.path in READ_ONLY_POST_ALLOWLIST:
            return None
        return jsonify({"ok": False, "error": READ_ONLY_ERROR}), 403
