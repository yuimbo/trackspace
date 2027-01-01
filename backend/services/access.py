"""Request principal + library visibility/ownership checks.

The admin port (loopback, writable) is an implicit superuser that sees every
library, including other users' private ones. The shared user port is public:

* anonymous visitors see **public** libraries (and only them);
* logged-in users additionally see and manage **their own** library (whatever
  its visibility);
* writes on the user port are limited to the owner's own library (enforced by
  the port guard in ``services/read_only.py`` plus per-route ownership checks).

This module owns the decision functions so routes and the port guard cannot
drift apart. It never raises on its own: callers shape JSON errors.
"""

from __future__ import annotations

from typing import Any

from flask import has_request_context, session

from backend.services.library_context import LEGACY_LIBRARY_ID
from backend.services.library_registry import LibraryRegistry
from backend.services.read_only import is_read_only_request
from backend.services.roots_registry import ROLE_EXTERNAL, root_role
from backend.services.users import UserStore

SESSION_USER_KEY = "user_id"


def is_admin_request() -> bool:
    """True on the admin port (or outside any request, i.e. internal work)."""
    if not has_request_context():
        return True
    return not is_read_only_request()


def current_user(users: UserStore) -> dict[str, Any] | None:
    """The logged-in user for the current request, or ``None``."""
    if not has_request_context():
        return None
    try:
        uid = session.get(SESSION_USER_KEY)
    except Exception:
        return None
    if uid is None:
        return None
    return users.get_user(uid)


def login_user(user: dict[str, Any]) -> None:
    # Clear any pre-existing session data before binding the user (no session
    # fixation from an anonymous cookie).
    session.clear()
    session[SESSION_USER_KEY] = int(user["id"])


def logout_user() -> None:
    try:
        session.clear()
    except Exception:
        pass


def principal(users: UserStore) -> dict[str, Any]:
    """Resolved caller: admin flag plus optional user row."""
    admin = is_admin_request()
    user = current_user(users)
    return {
        "is_admin": admin,
        "user_id": int(user["id"]) if user else None,
        "username": user["username"] if user else None,
    }


def can_view_library(
    registry: LibraryRegistry,
    users: UserStore,
    library_id: str,
    *,
    who: dict[str, Any] | None = None,
) -> bool:
    if not library_id:
        return False
    lib = users.get_library(library_id)
    if lib is None:
        return False
    who = who or principal(users)
    if who["is_admin"]:
        return True
    if lib["visibility"] == "public":
        return True
    return who["user_id"] is not None and lib.get("owner_id") == who["user_id"]


def can_view_external_roots(
    registry: LibraryRegistry,
    users: UserStore,
    library_id: str,
    *,
    who: dict[str, Any] | None = None,
) -> bool:
    """Whether the current principal may see *library_id*'s external roots.

    External roots are the owner's scratch/reference area (downloads, imprint
    targets); other viewers of a shared library only see its own library roots.
    The admin port and internal work see everything.
    """
    if not library_id:
        return False
    lib = users.get_library(library_id)
    if lib is None:
        return False
    who = who or principal(users)
    if who["is_admin"]:
        return True
    return who["user_id"] is not None and lib.get("owner_id") == who["user_id"]


def can_view_root(
    registry: LibraryRegistry,
    users: UserStore,
    root_id: str,
    *,
    who: dict[str, Any] | None = None,
) -> bool:
    if root_id not in registry.roots:
        return False
    library_id = registry.library_for_root(root_id)
    if not can_view_library(registry, users, library_id, who=who):
        return False
    if root_role(root_id, registry.root_roles) == ROLE_EXTERNAL:
        return can_view_external_roots(
            registry, users, library_id, who=who
        )
    return True


def can_manage_library(
    registry: LibraryRegistry,
    users: UserStore,
    library_id: str,
    *,
    who: dict[str, Any] | None = None,
) -> bool:
    """Ownership power: toggle visibility, upload, admin-only operations."""
    lib = users.get_library(library_id)
    if lib is None:
        return False
    who = who or principal(users)
    if who["is_admin"]:
        return True
    return who["user_id"] is not None and lib.get("owner_id") == who["user_id"]


def can_write_library(
    registry: LibraryRegistry,
    users: UserStore,
    library_id: str,
    *,
    who: dict[str, Any] | None = None,
) -> bool:
    """Write access on the user port: logged-in owner of *library_id*."""
    return can_manage_library(registry, users, library_id, who=who)


def visible_libraries(
    registry: LibraryRegistry, users: UserStore
) -> list[dict[str, Any]]:
    """Client-safe list of libraries visible to the current principal."""
    who = principal(users)
    out: list[dict[str, Any]] = []
    for info in registry.libraries():
        if not can_view_library(registry, users, info.id, who=who):
            continue
        out.append(
            {
                "id": info.id,
                "owner": info.owner,
                "name": info.name,
                "visibility": info.visibility,
                "is_legacy": info.is_legacy,
                "is_own": bool(
                    who["user_id"] is not None and info.owner_id == who["user_id"]
                ),
                "can_manage": can_manage_library(
                    registry, users, info.id, who=who
                ),
            }
        )
    return out


def default_library_id(
    registry: LibraryRegistry, users: UserStore, *, who: dict[str, Any] | None = None
) -> str:
    """Library used when the request does not name one.

    Admin port keeps the legacy library (pre-existing behaviour). User port:
    a logged-in user lands on their own library; anonymous visitors land on the
    legacy library when public, otherwise the first public library, otherwise
    the legacy id (empty view).
    """
    who = who or principal(users)
    if who["is_admin"]:
        return LEGACY_LIBRARY_ID
    if who["user_id"] is not None:
        own = users.library_for_owner(int(who["user_id"]))
        if own is not None and can_view_library(
            registry, users, own["id"], who=who
        ):
            return str(own["id"])
    if can_view_library(
        registry, users, LEGACY_LIBRARY_ID, who=who
    ):
        return LEGACY_LIBRARY_ID
    for info in registry.libraries():
        if can_view_library(registry, users, info.id, who=who):
            return info.id
    return LEGACY_LIBRARY_ID


#: Header carrying the selected library from the frontend (query param also
#: accepted; the header keeps URLs clean for POSTs).
LIBRARY_HEADER = "X-Trackspace-Library"


def requested_library_id() -> str | None:
    """Explicit library id from the current request, if any."""
    if not has_request_context():
        return None
    from flask import request

    raw = (request.args.get("library") or "").strip()
    if not raw:
        raw = (request.headers.get(LIBRARY_HEADER) or "").strip()
    return raw or None
