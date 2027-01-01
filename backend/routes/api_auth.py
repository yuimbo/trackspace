"""Account HTTP surface: session, register, login, logout.

Sessions are Flask signed cookies (``SESSION_USER_KEY`` holds the user id). The
blueprint is reachable on both ports; the user port's write guard explicitly
allows these routes for anonymous visitors.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from flask import Blueprint, jsonify, request

from backend.services.access import (
    current_user,
    is_admin_request,
    login_user,
    logout_user,
    principal,
)
from backend.services.library_registry import LibraryRegistry
from backend.services.request_validation import ApiValidationError, parse_json_body
from backend.services.users import (
    UserStore,
    UserValidationError,
    UsernameTakenError,
)

#: Simple per-username failed-login throttle (in memory; resets on restart).
_LOGIN_WINDOW = 60.0
_LOGIN_MAX_FAILURES = 8
_login_lock = threading.Lock()
_login_failures: dict[str, tuple[int, float]] = {}


def _throttled(key: str) -> bool:
    now = time.monotonic()
    with _login_lock:
        entry = _login_failures.get(key)
        if entry is None:
            return False
        count, last = entry
        if now - last > _LOGIN_WINDOW:
            _login_failures.pop(key, None)
            return False
        return count >= _LOGIN_MAX_FAILURES


def _record_failure(key: str) -> None:
    now = time.monotonic()
    with _login_lock:
        count, last = _login_failures.get(key, (0, now))
        if now - last > _LOGIN_WINDOW:
            count = 0
        _login_failures[key] = (count + 1, now)
        if len(_login_failures) > 4096:
            cutoff = now - _LOGIN_WINDOW
            for k in [k for k, (_c, t) in _login_failures.items() if t < cutoff]:
                _login_failures.pop(k, None)


def _clear_failures(key: str) -> None:
    with _login_lock:
        _login_failures.pop(key, None)


def _session_payload(users: UserStore, user: dict[str, Any] | None) -> dict[str, Any]:
    library_id = None
    if user is not None:
        lib = users.library_for_owner(int(user["id"]))
        library_id = lib["id"] if lib else None
    return {
        "ok": True,
        "authenticated": user is not None,
        "user": (
            {"id": user["id"], "username": user["username"]} if user else None
        ),
        "library_id": library_id,
        "is_admin": is_admin_request(),
    }


def _auth_error(
    message: str,
    *,
    status: int = 400,
    field: str | None = None,
    code: str | None = None,
):
    body: dict[str, Any] = {"ok": False, "error": message}
    if field:
        body["field"] = field
    if code:
        body["code"] = code
    return jsonify(body), status


def _validation_field(message: str) -> str | None:
    lowered = message.lower()
    if lowered.startswith("username"):
        return "username"
    if lowered.startswith("password"):
        return "password"
    return None


def create_api_auth_blueprint(
    *,
    users: UserStore,
    registry: LibraryRegistry,
    sync_user_roots: Any = None,
) -> Blueprint:
    bp = Blueprint("api_auth", __name__)

    def _sync_roots() -> None:
        if callable(sync_user_roots):
            sync_user_roots()
        else:
            registry.register_user_libraries()

    @bp.route("/api/auth/session")
    def api_auth_session():
        user = current_user(users)
        return jsonify(_session_payload(users, user))

    @bp.route("/api/auth/register", methods=["POST"])
    def api_auth_register():
        data = parse_json_body()
        username = data.get("username")
        password = data.get("password")
        try:
            created = users.create_user(username, password)
        except UsernameTakenError as exc:
            return _auth_error(
                str(exc), status=409, field="username", code="username_taken"
            )
        except UserValidationError as exc:
            message = str(exc)
            return _auth_error(message, field=_validation_field(message))
        # Create the library directory + register and watch its root immediately.
        registry.ensure_user_dirs(created["username"])
        _sync_roots()
        user = {"id": created["id"], "username": created["username"]}
        login_user(user)
        payload = _session_payload(users, user)
        payload["library_id"] = created["library_id"]
        return jsonify(payload)

    @bp.route("/api/auth/login", methods=["POST"])
    def api_auth_login():
        data = parse_json_body()
        username = data.get("username")
        password = data.get("password")
        if not isinstance(username, str) or not isinstance(password, str):
            raise ApiValidationError("username and password are required")
        key = username.strip().lower()
        if _throttled(key):
            response, status = _auth_error(
                "Too many failed attempts — try again shortly",
                status=429,
                code="rate_limited",
            )
            response.headers["Retry-After"] = str(int(_LOGIN_WINDOW))
            return response, status
        user = users.authenticate(username, password)
        if user is None:
            _record_failure(key)
            # Same message for unknown user and bad password (no enumeration).
            return _auth_error(
                "Invalid username or password",
                status=401,
                code="invalid_credentials",
            )
        _clear_failures(key)
        login_user(user)
        return jsonify(_session_payload(users, user))

    @bp.route("/api/auth/logout", methods=["POST"])
    def api_auth_logout():
        logout_user()
        return jsonify({"ok": True, "authenticated": False, **_session_payload(users, None)})

    return bp
