"""Admin-only user management HTTP surface.

Only reachable as a superuser (the local admin port; ``is_admin_request``). On
the shared user port the read-only guard rejects mutations and the GET route
returns a 403 JSON error. Account passwords and user rows live in ``users.db``;
deleting a user also removes their upload rows and archives
``<users_dir>/<username>/`` under ``<users_dir>/_deleted/``.
"""

from __future__ import annotations

import os
import shutil
import time
from typing import Any

from flask import Blueprint, jsonify

from backend.services.access import current_user, is_admin_request
from backend.services.library_context import LEGACY_LIBRARY_ID
from backend.services.library_registry import LibraryRegistry
from backend.services.request_validation import ApiValidationError, parse_json_body, require_str
from backend.services.users import (
    UserStore,
    UserValidationError,
    library_slug,
    validate_password,
)


def _error(message: str, status: int, *, code: str | None = None, field: str | None = None):
    body: dict[str, Any] = {"ok": False, "error": message}
    if code:
        body["code"] = code
    if field:
        body["field"] = field
    return jsonify(body), status


def _archive_user_home(users_dir: str, username: str) -> tuple[str, str] | None:
    """Move ``<users_dir>/<slug>`` under ``_deleted/``; return (src, dest)."""
    slug = library_slug(username)
    users_root = os.path.abspath(users_dir)
    home = os.path.abspath(os.path.join(users_root, slug))
    if os.path.dirname(home) != users_root:
        raise UserValidationError("invalid username for storage")
    if not os.path.isdir(home) and not os.path.islink(home):
        return None
    trash_root = os.path.join(users_root, "_deleted")
    os.makedirs(trash_root, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    base = os.path.join(trash_root, f"{slug}-{stamp}")
    dest = base
    for n in range(1, 1000):
        if not os.path.exists(dest):
            break
        dest = f"{base}-{n}"
    else:
        raise OSError("Could not choose an archive path")
    shutil.move(home, dest)
    return home, dest


def _restore_archive(archived: tuple[str, str] | None) -> None:
    if archived is None:
        return
    home, dest = archived
    try:
        if os.path.exists(dest) and not os.path.exists(home):
            shutil.move(dest, home)
    except OSError:
        pass


def create_api_admin_blueprint(
    *,
    users: UserStore,
    registry: LibraryRegistry,
    uploads: Any = None,
    sync_user_roots: Any = None,
) -> Blueprint:
    bp = Blueprint("api_admin", __name__)

    def _denied():
        if not is_admin_request():
            return _error(
                "Admin access required", 403, code="admin_required"
            )
        return None

    def _sync_roots() -> None:
        if callable(sync_user_roots):
            sync_user_roots()
        else:
            registry.register_user_libraries()

    @bp.route("/api/admin/users")
    def api_admin_users():
        denied = _denied()
        if denied is not None:
            return denied
        quota_bytes = int(getattr(uploads, "quota_bytes", 0) or 0)
        out: list[dict[str, Any]] = []
        for user in users.list_users():
            uid = int(user["id"])
            lib = users.library_for_owner(uid)
            library = None
            used = 0
            quota = quota_bytes
            if lib is not None:
                library = {
                    "id": lib["id"],
                    "name": lib["name"],
                    "visibility": lib["visibility"],
                    "created_at": lib.get("created_at"),
                }
                if uploads is not None:
                    snapshot = uploads.quota_snapshot(lib["id"])
                    used = int(snapshot.get("used_bytes", 0))
                    quota = int(snapshot.get("quota_bytes", quota))
            out.append(
                {
                    "id": uid,
                    "username": user["username"],
                    "created_at": user.get("created_at"),
                    "library": library,
                    "disk_usage": {
                        "used_bytes": used,
                        "quota_bytes": quota,
                        "remaining_bytes": max(0, quota - used),
                    },
                }
            )
        return jsonify({"ok": True, "users": out})

    @bp.route("/api/admin/users/<int:user_id>/password", methods=["POST"])
    def api_admin_user_password(user_id: int):
        denied = _denied()
        if denied is not None:
            return denied
        target = users.get_user(user_id)
        if target is None:
            return _error("User not found", 404, code="user_not_found")
        data = parse_json_body()
        try:
            password = require_str(data, "password")
            validate_password(password)
        except ApiValidationError as exc:
            return _error(str(exc), 400, field="password", code="invalid_password")
        except UserValidationError as exc:
            return _error(str(exc), 400, field="password", code="invalid_password")
        if not users.set_password(int(user_id), password):
            return _error("User not found", 404, code="user_not_found")
        return jsonify({"ok": True, "user_id": user_id})

    @bp.route("/api/admin/users/<int:user_id>", methods=["DELETE"])
    def api_admin_delete_user(user_id: int):
        denied = _denied()
        if denied is not None:
            return denied
        target = users.get_user(user_id)
        if target is None:
            return _error("User not found", 404, code="user_not_found")
        username = str(target["username"])
        if username.lower() == "admin":
            return _error(
                "The admin/legacy account cannot be deleted",
                409,
                code="protected_user",
            )
        me = current_user(users)
        if me is not None and int(me["id"]) == int(user_id):
            return _error(
                "Cannot delete the currently logged-in user",
                409,
                code="cannot_delete_current_user",
            )
        lib = users.library_for_owner(int(user_id))
        library_id = lib["id"] if lib else None
        if library_id == LEGACY_LIBRARY_ID:
            return _error(
                "The legacy admin library cannot be deleted",
                409,
                code="protected_library",
            )
        archived = _archive_user_home(registry.users_dir, username)
        try:
            if uploads is not None:
                uploads.purge_owner(
                    int(user_id), [library_id] if library_id else ()
                )
            if not users.delete_user(int(user_id)):
                _restore_archive(archived)
                return _error("User not found", 404, code="user_not_found")
        except Exception:
            _restore_archive(archived)
            raise
        _sync_roots()
        archived_rel = None
        if archived is not None:
            archived_rel = os.path.relpath(archived[1], registry.users_dir)
        return jsonify(
            {
                "ok": True,
                "user_id": int(user_id),
                "username": username,
                "library_id": library_id,
                "archived": archived is not None,
                "archived_to": archived_rel,
            }
        )

    return bp
