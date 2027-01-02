"""Resumable library uploads: staging, chunking, quota and commit.

Uploads live entirely under ``<user_home>/staging/<upload_id>/`` until a file
is complete; the final chunk streams a SHA-256 of the part file, atomically
moves it into ``<user_home>/library/<relpath>`` and fires ``on_committed`` so
the app can enqueue analysis/ingest. State is durable in ``data/uploads.db``
so a browser reload can list and resume open sessions.
"""

from __future__ import annotations

import errno
import hashlib
import logging
import math
import os
import re
import secrets
import shutil
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from backend.services import audio_formats
from backend.services.library_registry import LibraryRegistry
from backend.services.library_context import LEGACY_LIBRARY_ID
from backend.services.users import UserStore
from backend.sqlite_conn import ClosingConnection

log = logging.getLogger(__name__)

UPLOADS_DB_FILENAME = "uploads.db"

ENV_QUOTA_GB = "TRACKSPACE_USER_QUOTA_GB"
DEFAULT_QUOTA_GB = 200.0

ENV_MAX_UPLOAD_FILE_MB = "TRACKSPACE_MAX_UPLOAD_FILE_MB"
DEFAULT_MAX_UPLOAD_FILE_MB = 4096
MAX_UPLOAD_FILE_BYTES = DEFAULT_MAX_UPLOAD_FILE_MB * 1024 * 1024

#: Per-user abuse limits (authenticated owners; legacy/admin owner_id=None is exempt).
ENV_MAX_UPLOAD_SESSIONS = "TRACKSPACE_MAX_UPLOAD_SESSIONS"
DEFAULT_MAX_UPLOAD_SESSIONS = 8
ENV_MAX_OPEN_UPLOAD_FILES = "TRACKSPACE_MAX_OPEN_UPLOAD_FILES"
DEFAULT_MAX_OPEN_UPLOAD_FILES = 200
ENV_UPLOAD_BANDWIDTH_MB_PER_MIN = "TRACKSPACE_UPLOAD_BANDWIDTH_MB_PER_MIN"
DEFAULT_UPLOAD_BANDWIDTH_MB_PER_MIN = 2048.0
UPLOAD_BANDWIDTH_WINDOW_SECONDS = 60.0
MAX_TRACKED_UPLOAD_OWNERS = 4096

#: Largest chunk a single PUT may carry.
MAX_CHUNK_BYTES = 16 * 1024 * 1024

#: How long the cached library used-bytes figure stays fresh.
QUOTA_CACHE_TTL_SECONDS = 30.0

MAX_COMPONENT_LEN = 200
MAX_DEPTH = 16
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")

_READ_BLOCK = 1024 * 1024


class UploadValidationError(ValueError):
    """Client-safe upload validation failure (mapped to a JSON 400)."""

    code = "invalid_upload"
    status = 400


class UploadQuotaError(UploadValidationError):
    """Upload would exceed the library quota."""

    code = "quota_exceeded"
    status = 507


class UploadStorageError(UploadValidationError):
    """Upload does not fit in the remaining disk space."""

    code = "insufficient_storage"
    status = 507


class UploadStateError(UploadValidationError):
    """Operation is not valid for the session/file's current state."""

    code = "invalid_state"
    status = 409


class UploadOffsetError(UploadValidationError):
    """Chunk offset did not match the server's received byte count."""

    code = "offset_mismatch"
    status = 409

    def __init__(self, received: int) -> None:
        self.received = int(received)
        super().__init__(f"Offset mismatch: server has {self.received} bytes")


class UploadHashMismatchError(UploadValidationError):
    """Chunk body did not match the caller-supplied SHA-256 digest."""

    code = "chunk_hash_mismatch"
    status = 400

    def __init__(self, received: int) -> None:
        self.received = int(received)
        super().__init__("Chunk SHA-256 did not match the request header")


class UploadTooLargeError(UploadValidationError):
    """Chunk exceeded the remaining file size or the chunk cap."""

    code = "payload_too_large"
    status = 413


class UploadLimitError(UploadValidationError):
    """Per-user upload abuse limit hit (concurrent sessions/files or bandwidth)."""

    code = "upload_limit_exceeded"
    status = 429

    def __init__(
        self, message: str, *, code: str | None = None, retry_after: int | None = None
    ) -> None:
        if code:
            self.code = code
        self.retry_after = retry_after
        super().__init__(message)


class UploadNotFoundError(LookupError):
    """Unknown upload session or file in the manifest."""

    code = "upload_not_found"
    status = 404

    def __init__(self, message: str = "Upload session not found") -> None:
        super().__init__(message)


def validate_relpath(raw: Any) -> str:
    """Validate and normalise an upload relpath (POSIX, no traversal)."""
    if not isinstance(raw, str) or not raw:
        raise UploadValidationError("File path must be a non-empty string")
    if "\x00" in raw:
        raise UploadValidationError("File path contains a NUL byte")
    if "\\" in raw:
        raise UploadValidationError("File path must use forward slashes")
    if raw.startswith("/"):
        raise UploadValidationError("File path must be relative")
    if _DRIVE_RE.match(raw):
        raise UploadValidationError("File path must be relative")
    parts = raw.split("/")
    if len(parts) > MAX_DEPTH:
        raise UploadValidationError("File path is too deeply nested")
    for part in parts:
        if part in ("", ".", ".."):
            raise UploadValidationError("File path contains an invalid component")
        if len(part) > MAX_COMPONENT_LEN:
            raise UploadValidationError("File path component is too long")
    return "/".join(parts)


def _env_float(name: str, default: float) -> float:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _env_int(name: str, default: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


class UploadManager:
    """SQLite-backed resumable upload manager."""

    def __init__(
        self,
        data_dir: str,
        registry: LibraryRegistry,
        users: UserStore,
        *,
        quota_gb: float | None = None,
        max_concurrent_sessions: int | None = None,
        max_open_files: int | None = None,
        bandwidth_bytes_per_minute: int | None = None,
        bandwidth_window_seconds: float = UPLOAD_BANDWIDTH_WINDOW_SECONDS,
    ) -> None:
        self.data_dir = os.path.abspath(data_dir)
        self.registry = registry
        self.users = users
        self.db_path = os.path.join(self.data_dir, UPLOADS_DB_FILENAME)
        if quota_gb is None:
            quota_gb = _env_float(ENV_QUOTA_GB, DEFAULT_QUOTA_GB)
        self.quota_bytes = int(float(quota_gb) * 1024**3)
        max_mb = _env_float(ENV_MAX_UPLOAD_FILE_MB, float(DEFAULT_MAX_UPLOAD_FILE_MB))
        self.max_file_bytes = int(max_mb * 1024 * 1024)
        self.max_chunk_bytes = MAX_CHUNK_BYTES
        self.quota_cache_ttl = QUOTA_CACHE_TTL_SECONDS
        if max_concurrent_sessions is None:
            max_concurrent_sessions = _env_int(
                ENV_MAX_UPLOAD_SESSIONS, DEFAULT_MAX_UPLOAD_SESSIONS
            )
        if max_open_files is None:
            max_open_files = _env_int(
                ENV_MAX_OPEN_UPLOAD_FILES, DEFAULT_MAX_OPEN_UPLOAD_FILES
            )
        if bandwidth_bytes_per_minute is None:
            bw_mb = _env_float(
                ENV_UPLOAD_BANDWIDTH_MB_PER_MIN,
                DEFAULT_UPLOAD_BANDWIDTH_MB_PER_MIN,
            )
            bandwidth_bytes_per_minute = int(bw_mb * 1024 * 1024)
        self.max_concurrent_sessions = int(max_concurrent_sessions)
        self.max_open_files = int(max_open_files)
        self.bandwidth_bytes_per_minute = int(bandwidth_bytes_per_minute)
        self.bandwidth_window_seconds = float(bandwidth_window_seconds)
        #: Called as ``on_committed(library_id, relpath, abs_path)``.
        self.on_committed: Callable[[str, str, str], None] | None = None
        self._lock = threading.RLock()
        self._used_bytes_cache: dict[str, tuple[float, int]] = {}
        self._bandwidth_hits: dict[int, deque[tuple[float, int]]] = {}
        self._init_db()

    # ── sqlite plumbing ──────────────────────────────────────────────────

    def _conn(self) -> ClosingConnection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000")
        return ClosingConnection(conn)

    def _init_db(self) -> None:
        os.makedirs(self.data_dir, exist_ok=True)
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS upload_sessions (
                    id            TEXT PRIMARY KEY,
                    library_id    TEXT NOT NULL,
                    owner_id      INTEGER,
                    created_at    REAL NOT NULL,
                    last_activity REAL NOT NULL,
                    status        TEXT NOT NULL
                                  CHECK (status IN ('open','closed','aborted'))
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS upload_files (
                    session_id TEXT NOT NULL,
                    relpath    TEXT NOT NULL,
                    size       INTEGER NOT NULL,
                    received   INTEGER NOT NULL DEFAULT 0,
                    sha256     TEXT,
                    status     TEXT NOT NULL
                               CHECK (status IN ('uploading','committed','failed')),
                    error      TEXT,
                    PRIMARY KEY (session_id, relpath)
                )
                """
            )

    # ── library layout helpers ───────────────────────────────────────────

    def _home_dir(self, library_id: str) -> str:
        home = self.registry.home_for_library(library_id)
        if home:
            return home
        return os.path.join(self.data_dir, "legacy")

    def _library_dir(self, library_id: str) -> str:
        if self.registry.is_legacy(library_id):
            # Legacy admin library: existing configured roots win; with none,
            # register a real admin library root so uploaded tracks are listed
            # and analysed like any other library's.
            return self.registry.ensure_legacy_root()
        home = self.registry.home_for_library(library_id)
        if home:
            return os.path.join(home, "library")
        roots = [
            self.registry.roots[rid]
            for rid in self.registry.root_ids_for(library_id)
            if rid in self.registry.roots
        ]
        if roots:
            return roots[0]
        return os.path.join(self.data_dir, "legacy", "library")

    def staging_dir(self, upload_id: str, library_id: str) -> str:
        return os.path.join(self._home_dir(library_id), "staging", upload_id)

    def _compute_library_used_bytes(self, library_id: str) -> int:
        total = 0
        seen: set[str] = set()
        dirs: list[str] = []
        for rid in self.registry.root_ids_for(library_id):
            root = self.registry.roots.get(rid)
            if root:
                dirs.append(os.path.abspath(root))
        if not self.registry.is_legacy(library_id):
            dirs.append(os.path.abspath(self._library_dir(library_id)))
        for directory in dirs:
            if directory in seen or not os.path.isdir(directory):
                continue
            seen.add(directory)
            for dirpath, _dirnames, filenames in os.walk(directory):
                for name in filenames:
                    try:
                        total += os.path.getsize(os.path.join(dirpath, name))
                    except OSError:
                        pass
        return total

    def library_used_bytes(self, library_id: str) -> int:
        """Total bytes of files under the library's roots (TTL-cached)."""
        now = time.monotonic()
        with self._lock:
            cached = self._used_bytes_cache.get(library_id)
        if cached is not None and now - cached[0] < self.quota_cache_ttl:
            return cached[1]
        used = self._compute_library_used_bytes(library_id)
        with self._lock:
            self._used_bytes_cache[library_id] = (now, used)
        return used

    def invalidate_quota_cache(self, library_id: str | None = None) -> None:
        """Drop cached used-bytes figures (one library or all)."""
        with self._lock:
            if library_id is None:
                self._used_bytes_cache.clear()
            else:
                self._used_bytes_cache.pop(library_id, None)

    def quota_snapshot(self, library_id: str) -> dict[str, Any]:
        used = self.library_used_bytes(library_id)
        return {
            "library_id": library_id,
            "used_bytes": used,
            "quota_bytes": self.quota_bytes,
            "remaining_bytes": max(0, self.quota_bytes - used),
            "max_file_bytes": self.max_file_bytes,
        }

    # ── per-user abuse limits ────────────────────────────────────────────

    def _enforce_start_limits(
        self, owner_id: int | None, accepted_files: int
    ) -> None:
        """Reject a new manifest that would exceed this owner's open limits.

        Legacy/admin uploads have ``owner_id is None`` and stay unlimited so
        the local admin flow is never throttled.
        """
        if owner_id is None:
            return
        owner_id = int(owner_id)
        with self._conn() as conn:
            open_sessions = conn.execute(
                "SELECT COUNT(*) AS n FROM upload_sessions "
                "WHERE owner_id = ? AND status = 'open'",
                (owner_id,),
            ).fetchone()["n"]
            open_files = conn.execute(
                "SELECT COUNT(*) AS n FROM upload_files f "
                "JOIN upload_sessions s ON f.session_id = s.id "
                "WHERE s.owner_id = ? AND s.status = 'open' "
                "AND f.status = 'uploading'",
                (owner_id,),
            ).fetchone()["n"]
        if open_sessions >= self.max_concurrent_sessions:
            raise UploadLimitError(
                "Too many open upload sessions; finish or abort one first",
                code="upload_session_limit",
            )
        if open_files + accepted_files > self.max_open_files:
            raise UploadLimitError(
                "Too many pending upload files; finish or abort an open session first",
                code="upload_file_limit",
            )

    def _consume_bandwidth(self, owner_id: int | None, nbytes: int) -> None:
        """Charge *nbytes* to the owner's sliding-window upload budget."""
        if owner_id is None or nbytes <= 0:
            return
        owner_id = int(owner_id)
        now = time.monotonic()
        cutoff = now - self.bandwidth_window_seconds
        hits = self._bandwidth_hits.get(owner_id)
        if hits is None:
            hits = deque()
            self._bandwidth_hits[owner_id] = hits
        while hits and hits[0][0] <= cutoff:
            hits.popleft()
        used = sum(size for _ts, size in hits)
        if used + nbytes > self.bandwidth_bytes_per_minute:
            if hits:
                wait = hits[0][0] + self.bandwidth_window_seconds - now
            else:
                wait = self.bandwidth_window_seconds
            raise UploadLimitError(
                "Upload bandwidth limit exceeded; retry shortly",
                code="upload_bandwidth_limit",
                retry_after=max(1, int(math.ceil(wait))),
            )
        hits.append((now, nbytes))
        if len(self._bandwidth_hits) > MAX_TRACKED_UPLOAD_OWNERS:
            dead = [
                key
                for key, q in self._bandwidth_hits.items()
                if key != owner_id and (not q or q[-1][0] <= cutoff)
            ]
            for key in dead:
                self._bandwidth_hits.pop(key, None)
            while len(self._bandwidth_hits) > MAX_TRACKED_UPLOAD_OWNERS:
                for key in list(self._bandwidth_hits):
                    if key != owner_id:
                        self._bandwidth_hits.pop(key, None)
                        break

    # ── session helpers ──────────────────────────────────────────────────

    def get_session(self, upload_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM upload_sessions WHERE id = ?", (str(upload_id),)
            ).fetchone()
        return dict(row) if row else None

    def _require_session(self, upload_id: str) -> dict[str, Any]:
        session = self.get_session(upload_id)
        if session is None:
            raise UploadNotFoundError("Upload session not found")
        return session

    def _touch(self, conn: sqlite3.Connection, upload_id: str) -> None:
        conn.execute(
            "UPDATE upload_sessions SET last_activity = ? WHERE id = ?",
            (time.time(), upload_id),
        )

    # ── start ────────────────────────────────────────────────────────────

    def start_session(
        self, library_id: str, owner_id: int | None, files: list[dict]
    ) -> dict[str, Any]:
        lib_dir = self._library_dir(library_id)
        if self.users.get_library(library_id) is None:
            raise UploadValidationError("Unknown library")

        accepted: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        accepted_paths: set[str] = set()
        accepted_bytes = 0

        for item in files:
            if not isinstance(item, dict):
                rejected.append({"relpath": "", "reason": "Invalid file entry"})
                continue
            raw_rel = item.get("relpath")
            try:
                relpath = validate_relpath(raw_rel)
            except UploadValidationError as exc:
                rejected.append(
                    {
                        "relpath": raw_rel if isinstance(raw_rel, str) else "",
                        "reason": str(exc),
                    }
                )
                continue

            size = item.get("size")
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                rejected.append({"relpath": relpath, "reason": "Invalid file size"})
                continue
            if not audio_formats.is_audio(relpath):
                ext = audio_formats.extension(relpath) or "(none)"
                rejected.append(
                    {
                        "relpath": relpath,
                        "reason": f"Unsupported file type: {ext}",
                    }
                )
                continue
            if not audio_formats.is_uploadable(relpath):
                ext = audio_formats.extension(relpath).lstrip(".")
                rejected.append(
                    {
                        "relpath": relpath,
                        "reason": (
                            f"{ext.upper()} is not supported for upload "
                            "(browsers cannot preview it); convert to MP3 first"
                        ),
                    }
                )
                continue
            if size > self.max_file_bytes:
                rejected.append(
                    {
                        "relpath": relpath,
                        "reason": "File exceeds the maximum upload size",
                    }
                )
                continue
            if relpath in accepted_paths:
                rejected.append(
                    {"relpath": relpath, "reason": "Duplicate path in request"}
                )
                continue

            dest = os.path.join(lib_dir, *relpath.split("/"))
            try:
                if os.path.isfile(dest) and os.path.getsize(dest) == size:
                    skipped.append(
                        {
                            "relpath": relpath,
                            "size": size,
                            "reason": "Identical file already exists",
                        }
                    )
                    continue
            except OSError:
                pass

            accepted_paths.add(relpath)
            accepted.append({"relpath": relpath, "size": size})
            accepted_bytes += size

        if accepted:
            used = self.library_used_bytes(library_id)
            if used + accepted_bytes > self.quota_bytes:
                raise UploadQuotaError(
                    "Upload exceeds the library storage quota"
                )
            staging_parent = os.path.join(self._home_dir(library_id), "staging")
            os.makedirs(staging_parent, exist_ok=True)
            probe_dir = staging_parent
            while not os.path.isdir(probe_dir):
                parent = os.path.dirname(probe_dir)
                if parent == probe_dir:
                    break
                probe_dir = parent
            try:
                free = shutil.disk_usage(probe_dir).free
            except OSError:
                free = None
            if free is not None and free < accepted_bytes:
                raise UploadStorageError("Not enough free disk space")

        upload_id = secrets.token_hex(8)
        now = time.time()
        staging = self.staging_dir(upload_id, library_id)

        with self._lock:
            self._enforce_start_limits(owner_id, len(accepted))
            os.makedirs(staging, exist_ok=True)
            os.makedirs(lib_dir, exist_ok=True)
            with self._conn() as conn:
                conn.execute(
                    "INSERT INTO upload_sessions "
                    "(id, library_id, owner_id, created_at, last_activity, status) "
                    "VALUES (?, ?, ?, ?, ?, 'open')",
                    (upload_id, library_id, owner_id, now, now),
                )
                for entry in accepted:
                    conn.execute(
                        "INSERT INTO upload_files "
                        "(session_id, relpath, size, received, sha256, status, error) "
                        "VALUES (?, ?, ?, 0, NULL, 'uploading', NULL)",
                        (upload_id, entry["relpath"], entry["size"]),
                    )

        return {
            "upload_id": upload_id,
            "library_id": library_id,
            "accepted": accepted,
            "skipped": skipped,
            "rejected": rejected,
        }

    # ── chunk receive ────────────────────────────────────────────────────

    def _read_chunk(self, stream_or_bytes: Any, max_bytes: int) -> bytes:
        if isinstance(stream_or_bytes, (bytes, bytearray, memoryview)):
            data = bytes(stream_or_bytes)
            if len(data) > max_bytes:
                raise UploadTooLargeError("Chunk exceeds expected remaining bytes")
            return data
        reader = getattr(stream_or_bytes, "read", None)
        if not callable(reader):
            raise UploadValidationError("Invalid upload chunk body")
        buf = bytearray()
        limit = max_bytes + 1
        while len(buf) < limit:
            piece = reader(min(_READ_BLOCK, limit - len(buf)))
            if not piece:
                break
            buf.extend(piece)
        if len(buf) > max_bytes:
            raise UploadTooLargeError("Chunk exceeds expected remaining bytes")
        return bytes(buf)

    def _reset_failed_file_locked(
        self, session: dict[str, Any], file: dict[str, Any]
    ) -> dict[str, Any]:
        """Move a ``failed`` file back to ``uploading``. Caller holds the lock.

        The received offset is preserved when the staged part file still covers
        it; otherwise the part file is discarded and the offset rewinds to 0 so
        retrying cannot leave a zero-filled hole.
        """
        upload_id = session["id"]
        relpath = file["relpath"]
        received = int(file["received"])
        staging = self.staging_dir(upload_id, session["library_id"])
        part_path = os.path.join(staging, *relpath.split("/")) + ".part"
        try:
            part_size = os.path.getsize(part_path)
        except OSError:
            part_size = None
        if part_size is None or part_size < received:
            try:
                os.remove(part_path)
            except OSError:
                pass
            received = 0
        with self._conn() as conn:
            conn.execute(
                "UPDATE upload_files SET received = ?, status = 'uploading', "
                "error = NULL WHERE session_id = ? AND relpath = ?",
                (received, upload_id, relpath),
            )
            self._touch(conn, upload_id)
        reset = dict(file)
        reset["received"] = received
        reset["status"] = "uploading"
        reset["error"] = None
        return reset

    def _chunk_target(
        self, upload_id: str, relpath: str, offset: int
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
        """Validate session/file/offset state and return ``(session, file, done)``.

        Caller holds ``self._lock``. *done* is set when the file was already
        committed and the chunk request is an idempotent replay. A previously
        ``failed`` file is reset to ``uploading`` so a client retry can resume.
        """
        session = self._require_session(upload_id)
        if session["status"] != "open":
            raise UploadStateError(
                f"Upload session is {session['status']}"
            )
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM upload_files WHERE session_id = ? AND relpath = ?",
                (upload_id, relpath),
            ).fetchone()
        if row is None:
            raise UploadNotFoundError("File not in upload manifest")
        file = dict(row)
        if file["status"] == "committed":
            return session, file, {
                "received": file["size"],
                "complete": True,
                "status": "committed",
            }
        if file["status"] == "failed":
            file = self._reset_failed_file_locked(session, file)
        received = int(file["received"])
        if offset != received:
            raise UploadOffsetError(received)
        return session, file, None

    def receive_chunk(
        self,
        upload_id: str,
        relpath: str,
        offset: int,
        stream_or_bytes: Any,
        *,
        chunk_sha256: str | None = None,
    ) -> dict[str, Any]:
        relpath = validate_relpath(relpath)
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise UploadValidationError("Invalid upload offset")
        expected_digest: str | None = None
        if chunk_sha256 is not None:
            if not isinstance(chunk_sha256, str) or not _SHA256_HEX_RE.match(
                chunk_sha256.strip()
            ):
                raise UploadValidationError(
                    "Chunk SHA-256 must be 64 hex characters"
                )
            expected_digest = chunk_sha256.strip().lower()

        # Read the request body with no lock held. Concurrent uploads must drain
        # their bodies in parallel: holding the global lock across this read
        # serialised all clients and deadlocked tunnelled (HTTP/2 flow-controlled)
        # uploads when queued bodies filled the shared connection window.
        with self._lock:
            _session, file, done = self._chunk_target(upload_id, relpath, offset)
            if done is not None:
                return done
            received = int(file["received"])
            size = int(file["size"])
            max_allowed = min(size - received, self.max_chunk_bytes)
        data = self._read_chunk(stream_or_bytes, max_allowed)
        if len(data) > self.max_chunk_bytes:
            raise UploadTooLargeError("Chunk exceeds the maximum chunk size")
        if expected_digest is not None:
            actual_digest = hashlib.sha256(data).hexdigest()
            if actual_digest != expected_digest:
                with self._lock:
                    _session, current, done = self._chunk_target(
                        upload_id, relpath, offset
                    )
                    if done is not None:
                        return done
                    received = int(current["received"])
                raise UploadHashMismatchError(received)

        with self._lock:
            session, file, done = self._chunk_target(upload_id, relpath, offset)
            if done is not None:
                return done
            received = int(file["received"])
            size = int(file["size"])
            if len(data) > size - received:
                raise UploadTooLargeError(
                    "Chunk exceeds expected remaining bytes"
                )
            self._consume_bandwidth(session.get("owner_id"), len(data))

            staging = self.staging_dir(upload_id, session["library_id"])
            part_path = os.path.join(staging, *relpath.split("/")) + ".part"
            os.makedirs(os.path.dirname(part_path), exist_ok=True)
            try:
                mode = "r+b" if os.path.exists(part_path) else "wb"
                with open(part_path, mode) as fh:
                    fh.seek(received)
                    fh.write(data)
                    fh.truncate()
            except OSError:
                with self._conn() as conn:
                    conn.execute(
                        "UPDATE upload_files SET status = 'failed', error = ? "
                        "WHERE session_id = ? AND relpath = ?",
                        ("Could not write upload data", upload_id, relpath),
                    )
                    self._touch(conn, upload_id)
                raise UploadValidationError(
                    "Could not write upload data"
                ) from None

            new_received = received + len(data)
            if new_received < size:
                with self._conn() as conn:
                    conn.execute(
                        "UPDATE upload_files SET received = ? "
                        "WHERE session_id = ? AND relpath = ?",
                        (new_received, upload_id, relpath),
                    )
                    self._touch(conn, upload_id)
                return {
                    "received": new_received,
                    "complete": False,
                    "status": "uploading",
                }

            digest = self._sha256_file(part_path)
            lib_dir = self._library_dir(session["library_id"])
            dest = os.path.join(lib_dir, *relpath.split("/"))
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            try:
                try:
                    os.replace(part_path, dest)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    tmp_dest = dest + ".upload-tmp"
                    shutil.copyfile(part_path, tmp_dest)
                    os.replace(tmp_dest, dest)
                    try:
                        os.remove(part_path)
                    except OSError:
                        pass
            except OSError:
                with self._conn() as conn:
                    conn.execute(
                        "UPDATE upload_files SET status = 'failed', error = ? "
                        "WHERE session_id = ? AND relpath = ?",
                        ("Could not move file into library", upload_id, relpath),
                    )
                    self._touch(conn, upload_id)
                raise UploadValidationError(
                    "Could not move file into library"
                ) from None

            with self._conn() as conn:
                conn.execute(
                    "UPDATE upload_files SET received = ?, sha256 = ?, "
                    "status = 'committed', error = NULL "
                    "WHERE session_id = ? AND relpath = ?",
                    (size, digest, upload_id, relpath),
                )
                self._touch(conn, upload_id)
            self.invalidate_quota_cache(session["library_id"])

            callback = self.on_committed
            if callback is not None:
                try:
                    callback(session["library_id"], relpath, dest)
                except Exception:
                    log.exception("uploads: on_committed callback failed")

            return {
                "received": size,
                "complete": True,
                "status": "committed",
                "sha256": digest,
            }

    @staticmethod
    def _sha256_file(path: str) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            while True:
                block = fh.read(_READ_BLOCK)
                if not block:
                    break
                h.update(block)
        return h.hexdigest()

    # ── status / lifecycle ───────────────────────────────────────────────

    def _file_dict(self, row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        d = dict(row)
        return {
            "relpath": d["relpath"],
            "size": int(d["size"]),
            "received": int(d["received"]),
            "status": d["status"],
            "sha256": d.get("sha256"),
            "error": d.get("error"),
        }

    def file_status(self, upload_id: str, relpath: str) -> dict[str, Any]:
        relpath = validate_relpath(relpath)
        self._require_session(upload_id)
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM upload_files WHERE session_id = ? AND relpath = ?",
                (upload_id, relpath),
            ).fetchone()
        if row is None:
            raise UploadNotFoundError("File not in upload manifest")
        out = self._file_dict(row)
        out["complete"] = out["status"] == "committed"
        return out

    def session_status(self, upload_id: str) -> dict[str, Any]:
        session = self._require_session(upload_id)
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM upload_files WHERE session_id = ? ORDER BY relpath",
                (upload_id,),
            ).fetchall()
        return {
            "upload_id": session["id"],
            "library_id": session["library_id"],
            "owner_id": session["owner_id"],
            "created_at": session["created_at"],
            "last_activity": session["last_activity"],
            "status": session["status"],
            "files": [self._file_dict(r) for r in rows],
        }

    def list_open_sessions(
        self, library_id: str, *, owner_id: int | None = None
    ) -> list[dict[str, Any]]:
        query = (
            "SELECT id FROM upload_sessions "
            "WHERE library_id = ? AND status = 'open'"
        )
        params: list[Any] = [str(library_id)]
        if owner_id is not None:
            query += " AND owner_id = ?"
            params.append(int(owner_id))
        query += " ORDER BY last_activity DESC"
        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self.session_status(r["id"]) for r in rows]

    def reset_file(self, upload_id: str, relpath: str) -> dict[str, Any]:
        """Reset a failed file so a client can retry it from its received offset."""
        relpath = validate_relpath(relpath)
        with self._lock:
            session = self._require_session(upload_id)
            if session["status"] != "open":
                raise UploadStateError(
                    f"Upload session is {session['status']}"
                )
            with self._conn() as conn:
                row = conn.execute(
                    "SELECT * FROM upload_files WHERE session_id = ? AND relpath = ?",
                    (upload_id, relpath),
                ).fetchone()
            if row is None:
                raise UploadNotFoundError("File not in upload manifest")
            file = dict(row)
            if file["status"] == "committed":
                raise UploadStateError("File already committed")
            if file["status"] == "failed":
                self._reset_failed_file_locked(session, file)
        out = self.file_status(upload_id, relpath)
        out["complete"] = False
        return out

    def finish_session(
        self, upload_id: str, *, drop_pending: bool = False
    ) -> dict[str, Any]:
        with self._lock:
            session = self._require_session(upload_id)
            with self._conn() as conn:
                pending = conn.execute(
                    "SELECT COUNT(*) AS n FROM upload_files "
                    "WHERE session_id = ? AND status = 'uploading'",
                    (upload_id,),
                ).fetchone()["n"]
            if pending and not drop_pending:
                raise UploadStateError("Upload has incomplete files")
            with self._conn() as conn:
                if pending and drop_pending:
                    conn.execute(
                        "UPDATE upload_files SET status = 'failed', error = ? "
                        "WHERE session_id = ? AND status = 'uploading'",
                        ("Dropped pending upload", upload_id),
                    )
                conn.execute(
                    "UPDATE upload_sessions SET status = 'closed', last_activity = ? "
                    "WHERE id = ?",
                    (time.time(), upload_id),
                )
            self._remove_staging(upload_id, session["library_id"])
        return self.session_status(upload_id)

    def abort_session(self, upload_id: str) -> dict[str, Any]:
        with self._lock:
            session = self._require_session(upload_id)
            with self._conn() as conn:
                conn.execute(
                    "UPDATE upload_sessions SET status = 'aborted', last_activity = ? "
                    "WHERE id = ?",
                    (time.time(), upload_id),
                )
            self._remove_staging(upload_id, session["library_id"])
        return self.session_status(upload_id)

    def purge_owner(self, owner_id: int, library_ids: tuple[str, ...] | list[str] = ()) -> int:
        """Delete upload session/file rows owned by *owner_id* or *library_ids*.

        Called when an admin deletes a user; staged files live under the user's
        home directory, which the caller archives/removes separately.
        """
        uid = int(owner_id)
        libs = [str(lib) for lib in library_ids if lib]
        with self._lock:
            with self._conn() as conn:
                if libs:
                    marks = ",".join("?" for _ in libs)
                    where = f"session_id IN (SELECT id FROM upload_sessions WHERE owner_id = ? OR library_id IN ({marks}))"
                    params: list[Any] = [uid, *libs]
                    conn.execute(f"DELETE FROM upload_files WHERE {where}", params)
                    cur = conn.execute(
                        f"DELETE FROM upload_sessions WHERE owner_id = ? OR library_id IN ({marks})",
                        params,
                    )
                else:
                    conn.execute(
                        "DELETE FROM upload_files WHERE session_id IN "
                        "(SELECT id FROM upload_sessions WHERE owner_id = ?)",
                        (uid,),
                    )
                    cur = conn.execute(
                        "DELETE FROM upload_sessions WHERE owner_id = ?", (uid,)
                    )
            removed = cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
            self._bandwidth_hits.pop(uid, None)
            for lib in libs:
                self._used_bytes_cache.pop(lib, None)
            return removed

    def _remove_staging(self, upload_id: str, library_id: str) -> None:
        staging = self.staging_dir(upload_id, library_id)
        try:
            shutil.rmtree(staging, ignore_errors=True)
        except OSError:
            pass

    def gc_stale_sessions(self, max_age_days: float = 7) -> int:
        cutoff = time.time() - float(max_age_days) * 86400.0
        with self._lock:
            with self._conn() as conn:
                rows = conn.execute(
                    "SELECT id, library_id FROM upload_sessions "
                    "WHERE status = 'open' AND last_activity < ?",
                    (cutoff,),
                ).fetchall()
            count = 0
            for row in rows:
                upload_id = row["id"]
                self._remove_staging(upload_id, row["library_id"])
                with self._conn() as conn:
                    conn.execute(
                        "DELETE FROM upload_files WHERE session_id = ?", (upload_id,)
                    )
                    conn.execute(
                        "DELETE FROM upload_sessions WHERE id = ?", (upload_id,)
                    )
                count += 1
            return count
