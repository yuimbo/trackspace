"""Library registry: which roots belong to which user library, where it lives.

Two kinds of libraries share one root map:

* the **legacy admin library** (id ``"legacy"``) — the roots in
  ``data/roots.json``, exactly as before this feature;
* **user libraries** — one root per account, physically at
  ``<users_dir>/<username-slug>/library`` and recorded in ``data/users.db``.

Root ids stay the short hash of the absolute path (``roots_registry``), so
existing legacy virtual paths, layout caches and metadata rows are unchanged.
``root_library`` only records the *user* roots; any root not in it belongs to
the legacy library, which keeps tests and older ``state.roots`` snapshots that
add roots directly working without extra registration.
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping
from dataclasses import dataclass
from typing import Any

from backend.services.library_context import LEGACY_LIBRARY_ID
from backend.services.roots_registry import (
    ROLE_EXTERNAL,
    root_role,
    stable_root_id,
)
from backend.services.users import UserStore, library_slug


@dataclass(frozen=True)
class LibraryInfo:
    id: str
    owner: str | None
    owner_id: int | None
    name: str
    visibility: str
    is_legacy: bool
    root_ids: tuple[str, ...]


def project_users_dir(data_dir: str) -> str:
    """Default per-user storage dir: ``<trackspace project>/users``."""
    env = (os.environ.get("TRACKSPACE_USERS_DIR") or "").strip()
    if env:
        return os.path.abspath(env)
    # data_dir is normally <project>/data; the project dir is its parent.
    project_dir = os.path.dirname(os.path.abspath(data_dir))
    return os.path.join(project_dir, "users")


class LibraryRegistry:
    """Maps libraries ↔ roots and owns the per-user directory layout."""

    def __init__(
        self,
        roots: MutableMapping[str, str],
        root_roles: MutableMapping[str, str],
        users: UserStore,
        users_dir: str,
    ) -> None:
        self.roots = roots
        self.root_roles = root_roles
        self.users = users
        self.users_dir = os.path.abspath(users_dir)
        #: root_id → library_id for user-library roots (legacy roots are absent).
        self.root_library: dict[str, str] = {}
        #: library_id → username slug (stable even if username cased differently)
        self._library_owner: dict[str, str] = {}
        #: Optional persistence hook (set by app wiring to rewrite roots.json).
        self.save_roots_callback: Any = None

    # ── directory layout ────────────────────────────────────────────────

    def user_home(self, username: str) -> str:
        return os.path.join(self.users_dir, library_slug(username))

    def user_library_dir(self, username: str) -> str:
        return os.path.join(self.user_home(username), "library")

    def user_staging_dir(self, username: str) -> str:
        return os.path.join(self.user_home(username), "staging")

    def ensure_user_dirs(self, username: str) -> str:
        lib_dir = self.user_library_dir(username)
        os.makedirs(lib_dir, exist_ok=True)
        os.makedirs(self.user_staging_dir(username), exist_ok=True)
        return lib_dir

    def ensure_legacy_root(self) -> str:
        """Return the legacy admin library's upload destination root.

        The admin's previous collection keeps its configured ``roots.json``
        roots; if none are configured, create and register a dedicated
        ``<users_dir>/admin/library`` root so the admin library behaves like any
        other library (uploads land in a real, listed root) instead of writing
        into an unregistered scratch dir.
        """
        roots = self.root_ids_for(LEGACY_LIBRARY_ID)
        if roots:
            for rid in roots:
                root = self.roots.get(rid)
                if root:
                    return root
        admin_dir = os.path.abspath(
            os.path.join(self.users_dir, "admin", "library")
        )
        os.makedirs(admin_dir, exist_ok=True)
        for rid, root in self.roots.items():
            if os.path.abspath(root) == admin_dir:
                # Registering a path previously owned by a removed user library
                # must not leave a stale user-library mapping behind.
                if rid in self.root_library:
                    self.root_library.pop(rid, None)
                return root
        rid = stable_root_id(admin_dir, self.roots)
        self.roots[rid] = admin_dir
        self.root_library.pop(rid, None)
        cb = self.save_roots_callback
        if callable(cb):
            try:
                cb()
            except Exception:
                pass
        return admin_dir

    # ── registration ────────────────────────────────────────────────────

    def register_user_libraries(self) -> list[str]:
        """Register every user library root that is not yet in ``roots``.

        Returns the newly added root ids. Idempotent; user roots are *not*
        persisted to ``roots.json`` (``users.db`` + the directory layout are the
        single source of truth).
        """
        added: list[str] = []
        seen_lib_ids: set[str] = set()
        known_paths = {os.path.abspath(p): rid for rid, p in self.roots.items()}
        for lib in self.users.list_libraries():
            if lib["id"] == LEGACY_LIBRARY_ID:
                continue
            owner = lib.get("owner_username")
            if not owner:
                continue
            seen_lib_ids.add(lib["id"])
            try:
                lib_dir = self.ensure_user_dirs(owner)
            except Exception:
                continue
            lib_dir = os.path.abspath(lib_dir)
            self._library_owner[lib["id"]] = library_slug(owner)
            existing_rid = known_paths.get(lib_dir)
            if existing_rid is not None:
                # Path already registered (e.g. second call): bind it.
                if self.root_library.get(existing_rid) not in (None, lib["id"]):
                    continue
                self.root_library[existing_rid] = lib["id"]
                continue
            rid = stable_root_id(lib_dir, self.roots)
            self.roots[rid] = lib_dir
            known_paths[lib_dir] = rid
            self.root_library[rid] = lib["id"]
            added.append(rid)
        # Drop stale mappings for libraries/users that no longer exist.
        for rid, lib_id in list(self.root_library.items()):
            if lib_id not in seen_lib_ids:
                self.root_library.pop(rid, None)
                self.roots.pop(rid, None)
        return added

    def rebuild_after_roots_load(self) -> list[str]:
        """Re-bind user roots after ``roots_load`` replaced the legacy roots."""
        # roots_load clears state.roots and reloads legacy roots only; any
        # user root mappings from before are stale until re-registered.
        self.root_library.clear()
        return self.register_user_libraries()

    # ── lookup helpers ──────────────────────────────────────────────────

    def is_legacy(self, library_id: str | None) -> bool:
        return not library_id or library_id == LEGACY_LIBRARY_ID

    def library_for_root(self, root_id: str) -> str:
        return self.root_library.get(root_id, LEGACY_LIBRARY_ID)

    def root_ids_for(
        self, library_id: str | None, *, include_external: bool = True
    ) -> list[str]:
        lib_id = library_id or LEGACY_LIBRARY_ID
        out: list[str] = []
        for rid in self.roots:
            if self.library_for_root(rid) != lib_id:
                continue
            if not include_external and root_role(rid, self.root_roles) == ROLE_EXTERNAL:
                continue
            out.append(rid)
        return out

    def legacy_root_ids(self) -> list[str]:
        return self.root_ids_for(LEGACY_LIBRARY_ID, include_external=True)

    def library_root_id(self, library_id: str) -> str | None:
        for rid, lib_id in self.root_library.items():
            if lib_id == library_id and rid in self.roots:
                return rid
        return None

    def library_for_owner(self, username: str) -> dict[str, Any] | None:
        user = self.users.get_user_by_username(username)
        if user is None:
            return None
        return self.users.library_for_owner(int(user["id"]))

    def home_for_library(self, library_id: str) -> str | None:
        """Per-library data dir (head, staging parent); ``None`` for legacy."""
        if self.is_legacy(library_id):
            return None
        lib = self.users.get_library(library_id)
        owner = lib.get("owner_username") if lib else None
        if not owner:
            return None
        return self.user_home(owner)

    def library_info(self, library_id: str) -> LibraryInfo | None:
        lib = self.users.get_library(library_id)
        if lib is None:
            return None
        return LibraryInfo(
            id=lib["id"],
            owner=lib.get("owner_username"),
            owner_id=lib.get("owner_id"),
            name=lib["name"],
            visibility=lib["visibility"],
            is_legacy=lib["id"] == LEGACY_LIBRARY_ID,
            root_ids=tuple(self.root_ids_for(lib["id"], include_external=True)),
        )

    def libraries(self) -> list[LibraryInfo]:
        out: list[LibraryInfo] = []
        for lib in self.users.list_libraries():
            if lib["id"] == LEGACY_LIBRARY_ID:
                out.append(
                    LibraryInfo(
                        id=LEGACY_LIBRARY_ID,
                        owner=lib.get("owner_username") or "admin",
                        owner_id=None,
                        name=lib["name"],
                        visibility=lib["visibility"],
                        is_legacy=True,
                        root_ids=tuple(self.root_ids_for(LEGACY_LIBRARY_ID)),
                    )
                )
            else:
                out.append(
                    LibraryInfo(
                        id=lib["id"],
                        owner=lib.get("owner_username"),
                        owner_id=lib.get("owner_id"),
                        name=lib["name"],
                        visibility=lib["visibility"],
                        is_legacy=False,
                        root_ids=tuple(self.root_ids_for(lib["id"])),
                    )
                )
        return out

    def visibility(self, library_id: str) -> str:
        lib = self.users.get_library(library_id)
        return str(lib["visibility"]) if lib else "private"

    def set_visibility(self, library_id: str, visibility: str) -> bool:
        return self.users.set_library_visibility(library_id, visibility)

    def set_name(self, library_id: str, name: Any) -> bool:
        return self.users.set_library_name(library_id, name)
