"""Library browsing + visibility HTTP surface.

``GET /api/libraries`` lists what the current principal may see (public
libraries for everyone, plus the caller's own library, plus everything on the
admin port). Visibility toggling is admin/owner only.
"""

from __future__ import annotations

from flask import Blueprint, jsonify

from backend.services.access import (
    can_manage_library,
    default_library_id,
    principal,
    visible_libraries,
)
from backend.services.library_registry import LibraryRegistry
from backend.services.request_validation import (
    ApiValidationError,
    one_of,
    parse_json_body,
    require_str,
)
from backend.services.users import (
    VISIBILITIES,
    UserStore,
    UserValidationError,
    public_auth_rules,
    validate_library_name,
)


def create_api_libraries_blueprint(
    *, users: UserStore, registry: LibraryRegistry
) -> Blueprint:
    bp = Blueprint("api_libraries", __name__)

    @bp.route("/api/libraries")
    def api_libraries():
        who = principal(users)
        return jsonify(
            {
                "ok": True,
                "libraries": visible_libraries(registry, users),
                "default_library_id": default_library_id(registry, users, who=who),
                "principal": {
                    "is_admin": who["is_admin"],
                    "user_id": who["user_id"],
                    "username": who["username"],
                },
                "auth_rules": public_auth_rules(),
            }
        )

    @bp.route("/api/libraries/<library_id>/visibility", methods=["POST"])
    def api_library_visibility(library_id: str):
        data = parse_json_body()
        visibility = one_of(
            require_str(data, "visibility").strip(), VISIBILITIES, field="visibility"
        )
        if registry.users.get_library(library_id) is None:
            return jsonify({"ok": False, "error": "Library not found"}), 404
        if not can_manage_library(registry, users, library_id):
            return jsonify({"ok": False, "error": "Not allowed"}), 403
        registry.set_visibility(library_id, visibility)
        return jsonify({"ok": True, "library_id": library_id, "visibility": visibility})

    @bp.route("/api/libraries/<library_id>/rename", methods=["POST"])
    def api_library_rename(library_id: str):
        data = parse_json_body()
        if registry.users.get_library(library_id) is None:
            return jsonify({"ok": False, "error": "Library not found"}), 404
        if not can_manage_library(registry, users, library_id):
            return jsonify({"ok": False, "error": "Not allowed"}), 403
        try:
            name = validate_library_name(data.get("name"))
        except UserValidationError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        library = registry.users.get_library(library_id)
        owner_id = library.get("owner_id") if library else None
        for other in registry.users.list_libraries():
            if other["id"] == library_id or other.get("owner_id") != owner_id:
                continue
            if str(other["name"]).strip().lower() == name.lower():
                return (
                    jsonify(
                        {
                            "ok": False,
                            "error": "You already have a library with that name",
                            "field": "name",
                            "code": "name_taken",
                        }
                    ),
                    409,
                )
        registry.set_name(library_id, name)
        return jsonify({"ok": True, "library_id": library_id, "name": name})

    return bp
