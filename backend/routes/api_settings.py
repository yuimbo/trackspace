"""HTTP surface for process-wide settings: reports the port's read-only mode."""

from __future__ import annotations

from flask import Blueprint, jsonify

from backend.services.read_only import is_read_only_request


def create_api_settings_blueprint() -> Blueprint:
    bp = Blueprint("api_settings", __name__)

    @bp.route("/api/settings/read-only")
    def api_read_only():
        """Read-only is fixed per port: true on the user port, false on admin."""
        return jsonify({"ok": True, "read_only": is_read_only_request()})

    return bp
