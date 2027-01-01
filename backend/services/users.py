"""User accounts and per-user libraries: SQLite store, password hashing.

Accounts are deliberately simple: username + password, no email. Passwords are
hashed with ``hashlib.scrypt`` over an HMAC-SHA256 pre-hash that mixes in a
process-wide pepper (``TRACKSPACE_PASSWORD_PEPPER`` or a generated secret in
``data/auth_secret.json``). Each hash carries its own random salt and cost
parameters so the format can be upgraded without invalidating old rows:

    scrypt$<n>$<r>$<p>$<salt_b64>$<hash_b64>

The same secret file also holds the Flask session signing key, so sessions
survive restarts without any manual configuration. Env vars override both.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from typing import Any

from backend.services.library_context import LEGACY_LIBRARY_ID
from backend.sqlite_conn import ClosingConnection

USERS_DB_FILENAME = "users.db"
AUTH_SECRET_FILENAME = "auth_secret.json"

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
PASSWORD_MIN_LENGTH = 6
PASSWORD_MAX_LENGTH = 256

#: scrypt cost parameters. n=2**14, r=8, p=1 needs ~16 MB per hash, which is the
#: usual interactive-login target; the parameters are stored per hash so they
#: can be changed without a migration.
SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32
SALT_BYTES = 16

VISIBILITIES = ("public", "private")
DEFAULT_VISIBILITY = "public"
LIBRARY_NAME_MAX_LENGTH = 60

_ENV_SECRET_KEY = "TRACKSPACE_SECRET_KEY"
_ENV_PEPPER = "TRACKSPACE_PASSWORD_PEPPER"

_secret_cache: dict[str, dict[str, str]] = {}
_secret_lock = threading.Lock()


class UserValidationError(ValueError):
    """Client-safe validation failure (route maps it to a JSON 400)."""


class UsernameTakenError(UserValidationError):
    """Registration collided with an existing username."""


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64d(text: str) -> bytes:
    padded = text + "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def _load_or_create_secrets(data_dir: str) -> dict[str, str]:
    """Return ``{"secret_key", "pepper"}``, persisted under *data_dir* when env unset."""
    env_secret = (os.environ.get(_ENV_SECRET_KEY) or "").strip()
    env_pepper = (os.environ.get(_ENV_PEPPER) or "").strip()
    if env_secret and env_pepper:
        return {"secret_key": env_secret, "pepper": env_pepper}

    path = os.path.join(data_dir, AUTH_SECRET_FILENAME)
    resolved = os.path.realpath(path)
    with _secret_lock:
        cached = _secret_cache.get(resolved)
        if cached is not None:
            merged = dict(cached)
            if env_secret:
                merged["secret_key"] = env_secret
            if env_pepper:
                merged["pepper"] = env_pepper
            return merged
        stored: dict[str, str] = {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                stored = {
                    "secret_key": str(raw.get("secret_key") or ""),
                    "pepper": str(raw.get("pepper") or ""),
                }
        except FileNotFoundError:
            stored = {}
        except Exception:
            stored = {}
        changed = False
        if not stored.get("secret_key"):
            stored["secret_key"] = secrets.token_urlsafe(32)
            changed = True
        if not stored.get("pepper"):
            stored["pepper"] = secrets.token_urlsafe(32)
            changed = True
        if changed:
            os.makedirs(data_dir, exist_ok=True)
            tmp = path + ".tmp"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(stored, f)
            finally:
                try:
                    os.chmod(tmp, 0o600)
                except OSError:
                    pass
            os.replace(tmp, path)
        _secret_cache[resolved] = dict(stored)
        merged = dict(stored)
        if env_secret:
            merged["secret_key"] = env_secret
        if env_pepper:
            merged["pepper"] = env_pepper
        return merged


def hash_password(password: str, pepper: str) -> str:
    """Hash *password* with a fresh salt and the shared pepper."""
    if not isinstance(password, str) or not pepper:
        raise UserValidationError("password hashing requires a pepper")
    salt = secrets.token_bytes(SALT_BYTES)
    digest = _scrypt(password, salt, pepper, SCRYPT_N, SCRYPT_R, SCRYPT_P)
    return (
        f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}"
        f"${_b64e(salt)}${_b64e(digest)}"
    )


def _scrypt(password: str, salt: bytes, pepper: str, n: int, r: int, p: int) -> bytes:
    # The pepper keys an HMAC over the password first, so a leaked users.db
    # without the pepper file cannot be attacked offline directly.
    prehashed = hmac.new(
        pepper.encode("utf-8"), password.encode("utf-8"), hashlib.sha256
    ).digest()
    return hashlib.scrypt(
        prehashed, salt=salt, n=int(n), r=int(r), p=int(p), dklen=SCRYPT_DKLEN
    )


def verify_password(password: str, stored: str, pepper: str) -> bool:
    """Constant-time verification of *password* against a stored hash string."""
    if not isinstance(stored, str) or not pepper:
        return False
    try:
        scheme, n_s, r_s, p_s, salt_s, hash_s = stored.split("$")
        if scheme != "scrypt":
            return False
        n, r, p = int(n_s), int(r_s), int(p_s)
        salt = _b64d(salt_s)
        expected = _b64d(hash_s)
    except Exception:
        return False
    try:
        candidate = _scrypt(password, salt, pepper, n, r, p)
    except (ValueError, MemoryError):
        return False
    return hmac.compare_digest(candidate, expected)


def validate_username(username: Any) -> str:
    if not isinstance(username, str):
        raise UserValidationError("username must be a string")
    name = username.strip()
    if not USERNAME_RE.fullmatch(name):
        raise UserValidationError(
            "username must be 3-32 characters: letters, digits, '.', '_' or '-'"
        )
    if name.lower() == "admin":
        raise UserValidationError("username 'admin' is reserved")
    return name


def validate_password(password: Any) -> str:
    if not isinstance(password, str):
        raise UserValidationError("password must be a string")
    if len(password) < PASSWORD_MIN_LENGTH:
        raise UserValidationError(
            f"password must be at least {PASSWORD_MIN_LENGTH} characters"
        )
    if len(password) > PASSWORD_MAX_LENGTH:
        raise UserValidationError(
            f"password must be at most {PASSWORD_MAX_LENGTH} characters"
        )
    return password


def validate_library_name(name: Any) -> str:
    if not isinstance(name, str):
        raise UserValidationError("name must be a string")
    cleaned = name.strip()
    if not cleaned:
        raise UserValidationError("name cannot be empty")
    if len(cleaned) > LIBRARY_NAME_MAX_LENGTH:
        raise UserValidationError(
            f"name must be at most {LIBRARY_NAME_MAX_LENGTH} characters"
        )
    if any(ord(ch) < 32 for ch in cleaned):
        raise UserValidationError("name cannot contain control characters")
    return cleaned


def public_auth_rules() -> dict[str, Any]:
    """Client-facing validation copy, derived from the server constants."""
    return {
        "username_min": 3,
        "username_max": 32,
        "username_charset": "letters, digits, '.', '_' or '-'",
        "password_min": PASSWORD_MIN_LENGTH,
        "password_max": PASSWORD_MAX_LENGTH,
        "reserved_username": "admin",
    }


def library_slug(username: str) -> str:
    """Filesystem-safe directory name for a username (already charset-limited)."""
    slug = username.strip().lower()
    if slug in ("", ".", "..") or "/" in slug or "\\" in slug:
        raise UserValidationError("invalid username for storage")
    return slug


class UserStore:
    """SQLite store for accounts and library records (``data/users.db``)."""

    def __init__(
        self,
        data_dir: str,
        *,
        secret_key: str | None = None,
        pepper: str | None = None,
    ) -> None:
        self.data_dir = data_dir
        secrets_map = _load_or_create_secrets(data_dir)
        self.secret_key = secret_key or secrets_map["secret_key"]
        self.pepper = pepper or secrets_map["pepper"]
        self.db_path = os.path.join(data_dir, USERS_DB_FILENAME)
        self._init_db()

    def _conn(self) -> ClosingConnection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000")
        return ClosingConnection(conn)

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    created_at    REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS libraries (
                    id         TEXT PRIMARY KEY,
                    owner_id   INTEGER REFERENCES users(id) ON DELETE CASCADE,
                    name       TEXT NOT NULL,
                    visibility TEXT NOT NULL DEFAULT 'public'
                               CHECK (visibility IN ('public','private')),
                    created_at REAL NOT NULL
                )
                """
            )
            # The legacy admin library is the admin's existing roots.json roots;
            # its record exists only to carry visibility like any other library.
            conn.execute(
                """
                INSERT OR IGNORE INTO libraries (id, owner_id, name, visibility, created_at)
                VALUES (?, NULL, 'Library', 'public', ?)
                """,
                (LEGACY_LIBRARY_ID, time.time()),
            )

    # ── users ────────────────────────────────────────────────────────────

    def create_user(self, username: Any, password: Any) -> dict[str, Any]:
        name = validate_username(username)
        pw = validate_password(password)
        password_hash = hash_password(pw, self.pepper)
        now = time.time()
        library_id = secrets.token_hex(6)
        with self._conn() as conn:
            try:
                cur = conn.execute(
                    "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                    (name, password_hash, now),
                )
            except sqlite3.IntegrityError:
                raise UsernameTakenError("Username is already taken") from None
            user_id = int(cur.lastrowid)
            conn.execute(
                "INSERT INTO libraries (id, owner_id, name, visibility, created_at) "
                "VALUES (?, ?, 'Library', ?, ?)",
                (library_id, user_id, DEFAULT_VISIBILITY, now),
            )
        return {
            "id": user_id,
            "username": name,
            "created_at": now,
            "library_id": library_id,
        }

    def authenticate(self, username: Any, password: Any) -> dict[str, Any] | None:
        """Return the user row for valid credentials, else ``None``.

        A dummy scrypt run on unknown usernames keeps timing flat.
        """
        if not isinstance(username, str) or not isinstance(password, str):
            return None
        name = username.strip()
        user = self.get_user_by_username(name)
        if user is None:
            try:
                _scrypt(password, b"0" * SALT_BYTES, self.pepper, SCRYPT_N, SCRYPT_R, SCRYPT_P)
            except Exception:
                pass
            return None
        if not verify_password(password, user["password_hash"], self.pepper):
            return None
        return {k: v for k, v in user.items() if k != "password_hash"}

    def get_user(self, user_id: Any) -> dict[str, Any] | None:
        try:
            uid = int(user_id)
        except (TypeError, ValueError):
            return None
        with self._conn() as conn:
            row = conn.execute(
                "SELECT id, username, created_at FROM users WHERE id = ?", (uid,)
            ).fetchone()
        return dict(row) if row else None

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT id, username, password_hash, created_at FROM users "
                "WHERE username = ? COLLATE NOCASE",
                (username,),
            ).fetchone()
        return dict(row) if row else None

    def list_users(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, username, created_at FROM users ORDER BY username COLLATE NOCASE"
            ).fetchall()
        return [dict(r) for r in rows]

    def set_password(self, user_id: int, password: Any) -> bool:
        pw = validate_password(password)
        h = hash_password(pw, self.pepper)
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?", (h, int(user_id))
            )
            return cur.rowcount > 0

    # ── libraries ────────────────────────────────────────────────────────

    def get_library(self, library_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT l.id, l.owner_id, l.name, l.visibility, l.created_at, "
                "       u.username AS owner_username "
                "FROM libraries l LEFT JOIN users u ON u.id = l.owner_id "
                "WHERE l.id = ?",
                (str(library_id),),
            ).fetchone()
        return dict(row) if row else None

    def list_libraries(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT l.id, l.owner_id, l.name, l.visibility, l.created_at, "
                "       u.username AS owner_username "
                "FROM libraries l LEFT JOIN users u ON u.id = l.owner_id "
                "ORDER BY (l.id = ?) DESC, u.username COLLATE NOCASE",
                (LEGACY_LIBRARY_ID,),
            ).fetchall()
        return [dict(r) for r in rows]

    def library_for_owner(self, user_id: int) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT l.id, l.owner_id, l.name, l.visibility, l.created_at, "
                "       u.username AS owner_username "
                "FROM libraries l JOIN users u ON u.id = l.owner_id "
                "WHERE l.owner_id = ? ORDER BY l.created_at LIMIT 1",
                (int(user_id),),
            ).fetchone()
        return dict(row) if row else None

    def set_library_visibility(self, library_id: str, visibility: str) -> bool:
        if visibility not in VISIBILITIES:
            raise UserValidationError("visibility must be 'public' or 'private'")
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE libraries SET visibility = ? WHERE id = ?",
                (visibility, str(library_id)),
            )
            return cur.rowcount > 0

    def set_library_name(self, library_id: str, name: Any) -> bool:
        cleaned = validate_library_name(name)
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE libraries SET name = ? WHERE id = ?",
                (cleaned, str(library_id)),
            )
            return cur.rowcount > 0

    def delete_user(self, user_id: int) -> bool:
        # Foreign keys are not enabled per-connection, so drop owned libraries
        # explicitly in the same transaction (never the legacy NULL-owner row).
        uid = int(user_id)
        with self._conn() as conn:
            conn.execute(
                "DELETE FROM libraries WHERE owner_id = ? AND id != ?",
                (uid, LEGACY_LIBRARY_ID),
            )
            cur = conn.execute("DELETE FROM users WHERE id = ?", (uid,))
            return cur.rowcount > 0
