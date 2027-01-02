"""Resumable upload HTTP surface for library files.

The admin port may upload to any library; on the shared user port only the
logged-in owner of a library may upload (anonymous callers get 401).
Sessions are scoped to their library and owner; chunk uploads are raw bodies
(no multipart) with the byte offset carried in ``X-Upload-Offset``.
"""

from __future__ import annotations

import re
from typing import Any

from flask import Blueprint, jsonify, request

from backend.services.access import (
    can_write_library,
    default_library_id,
    principal,
    requested_library_id,
)
from backend.services.library_context import LEGACY_LIBRARY_ID
from backend.services.library_registry import LibraryRegistry
from backend.services.request_validation import (
    ApiValidationError,
    parse_json_body,
    require_mapping_list,
)
from backend.services.uploads import (
    UploadHashMismatchError,
    UploadLimitError,
    UploadManager,
    UploadNotFoundError,
    UploadOffsetError,
    UploadValidationError,
)
from backend.services.users import UserStore


def _error(message: str, status: int, *, code: str, **extra: Any):
    body: dict[str, Any] = {"ok": False, "error": message, "code": code}
    body.update(extra)
    return jsonify(body), status


def create_api_uploads_blueprint(
    *,
    uploads: UploadManager,
    users: UserStore,
    registry: LibraryRegistry,
) -> Blueprint:
    bp = Blueprint("api_uploads", __name__)

    def _authorize_library(who: dict[str, Any], library_id: str):
        """Return an error response when *who* may not write *library_id*."""
        if users.get_library(library_id) is None:
            return _error("Library not found", 404, code="library_not_found")
        if who["is_admin"]:
            return None
        if who["user_id"] is None:
            return _error("Login required", 401, code="login_required")
        if not can_write_library(registry, users, library_id, who=who):
            return _error("Not allowed", 403, code="forbidden")
        return None

    def _resolve_target_library(who: dict[str, Any], requested: str | None):
        if who["is_admin"]:
            library_id = requested or LEGACY_LIBRARY_ID
        else:
            if who["user_id"] is None:
                return None, _error("Login required", 401, code="login_required")
            library_id = requested or default_library_id(
                registry, users, who=who
            )
        err = _authorize_library(who, library_id)
        if err is not None:
            return None, err
        return library_id, None

    def _authorize_session(upload_id: str, *, body_library: str | None = None):
        """Return ``(session, error_response)`` for the current request."""
        session = uploads.get_session(upload_id)
        if session is None:
            return None, _error(
                "Upload session not found", 404, code="upload_not_found"
            )
        requested = body_library or requested_library_id()
        if requested and requested != session["library_id"]:
            return None, _error(
                "Upload session not found", 404, code="upload_not_found"
            )
        who = principal(users)
        err = _authorize_library(who, session["library_id"])
        if err is not None:
            return None, err
        if not who["is_admin"]:
            owner_id = session.get("owner_id")
            if owner_id is not None and owner_id != who["user_id"]:
                return None, _error("Not allowed", 403, code="forbidden")
        return session, None

    def _service_error(exc: Exception):
        if isinstance(exc, UploadNotFoundError):
            return _error(str(exc) or "Not found", exc.status, code=exc.code)
        if isinstance(exc, (UploadOffsetError, UploadHashMismatchError)):
            return _error(
                str(exc), exc.status, code=exc.code, received=exc.received
            )
        if isinstance(exc, UploadLimitError):
            response, status = _error(str(exc), exc.status, code=exc.code)
            if exc.retry_after is not None:
                response.headers["Retry-After"] = str(exc.retry_after)
            return response, status
        if isinstance(exc, UploadValidationError):
            return _error(str(exc), exc.status, code=exc.code)
        raise exc

    @bp.route("/api/library/upload/start", methods=["POST"])
    def api_upload_start():
        data = parse_json_body()
        raw_library = data.get("library")
        if raw_library is not None and not isinstance(raw_library, str):
            raise ApiValidationError(
                "field 'library' must be a string", code="invalid_request"
            )
        requested = (raw_library or "").strip() or requested_library_id()
        files = require_mapping_list(data, "files")
        who = principal(users)
        library_id, err = _resolve_target_library(who, requested)
        if err is not None:
            return err
        try:
            result = uploads.start_session(library_id, who["user_id"], files)
        except UploadValidationError as exc:
            return _service_error(exc)
        return jsonify({"ok": True, "library_id": library_id, **result})

    @bp.route("/api/library/upload/<upload_id>/file", methods=["PUT"])
    def api_upload_chunk(upload_id: str):
        session, err = _authorize_session(upload_id)
        if err is not None:
            return err
        relpath = (request.args.get("relpath") or "").strip()
        if not relpath:
            raise ApiValidationError(
                "missing required query parameter 'relpath'",
                code="invalid_request",
            )
        raw_offset = request.headers.get("X-Upload-Offset")
        if raw_offset is None or not raw_offset.strip():
            raise ApiValidationError(
                "missing X-Upload-Offset header", code="invalid_request"
            )
        try:
            offset = int(raw_offset.strip())
        except ValueError:
            raise ApiValidationError(
                "X-Upload-Offset must be an integer", code="invalid_request"
            ) from None
        if offset < 0:
            raise ApiValidationError(
                "X-Upload-Offset must be >= 0", code="invalid_request"
            )
        chunk_sha256 = request.headers.get("X-Upload-Chunk-Sha256")
        if chunk_sha256 is not None:
            chunk_sha256 = chunk_sha256.strip()
            if not re.fullmatch(r"[0-9a-fA-F]{64}", chunk_sha256):
                raise ApiValidationError(
                    "X-Upload-Chunk-Sha256 must be 64 hex characters",
                    code="invalid_request",
                )
        try:
            result = uploads.receive_chunk(
                upload_id,
                relpath,
                offset,
                request.stream,
                chunk_sha256=chunk_sha256 or None,
            )
        except Exception as exc:
            return _service_error(exc)
        return jsonify({"ok": True, "library_id": session["library_id"], **result})

    @bp.route("/api/library/upload/<upload_id>/file/reset", methods=["POST"])
    def api_upload_file_reset(upload_id: str):
        session, err = _authorize_session(upload_id)
        if err is not None:
            return err
        relpath = (request.args.get("relpath") or "").strip()
        if not relpath:
            raise ApiValidationError(
                "missing required query parameter 'relpath'",
                code="invalid_request",
            )
        try:
            status = uploads.reset_file(upload_id, relpath)
        except Exception as exc:
            return _service_error(exc)
        return jsonify({"ok": True, "library_id": session["library_id"], **status})

    @bp.route("/api/library/upload/<upload_id>/file", methods=["GET"])
    def api_upload_file_status(upload_id: str):
        session, err = _authorize_session(upload_id)
        if err is not None:
            return err
        relpath = (request.args.get("relpath") or "").strip()
        if not relpath:
            raise ApiValidationError(
                "missing required query parameter 'relpath'",
                code="invalid_request",
            )
        try:
            status = uploads.file_status(upload_id, relpath)
        except Exception as exc:
            return _service_error(exc)
        return jsonify({"ok": True, "library_id": session["library_id"], **status})

    @bp.route("/api/library/upload/<upload_id>", methods=["GET"])
    def api_upload_session_status(upload_id: str):
        session, err = _authorize_session(upload_id)
        if err is not None:
            return err
        try:
            status = uploads.session_status(upload_id)
        except Exception as exc:
            return _service_error(exc)
        return jsonify({"ok": True, **status})

    @bp.route("/api/library/uploads", methods=["GET"])
    def api_upload_open_sessions():
        who = principal(users)
        library_id, err = _resolve_target_library(who, requested_library_id())
        if err is not None:
            return err
        owner_filter: int | None
        if who["is_admin"]:
            raw_owner = (request.args.get("owner_id") or "").strip()
            if raw_owner:
                try:
                    owner_filter = int(raw_owner)
                except ValueError:
                    raise ApiValidationError(
                        "query parameter 'owner_id' must be an integer",
                        code="invalid_request",
                    ) from None
                if owner_filter < 0:
                    raise ApiValidationError(
                        "query parameter 'owner_id' must be >= 0",
                        code="invalid_request",
                    )
            else:
                owner_filter = None
        else:
            owner_filter = who["user_id"]
        sessions = uploads.list_open_sessions(library_id, owner_id=owner_filter)
        return jsonify(
            {"ok": True, "library_id": library_id, "sessions": sessions}
        )

    @bp.route("/api/library/<library_id>/quota", methods=["GET"])
    def api_library_quota(library_id: str):
        who = principal(users)
        err = _authorize_library(who, library_id)
        if err is not None:
            return err
        return jsonify({"ok": True, **uploads.quota_snapshot(library_id)})

    @bp.route("/api/library/upload/<upload_id>/finish", methods=["POST"])
    def api_upload_finish(upload_id: str):
        session, err = _authorize_session(upload_id)
        if err is not None:
            return err
        drop_pending = False
        if "drop_pending" in request.args:
            raw = (request.args.get("drop_pending") or "").strip().lower()
            if raw in ("1", "true", "yes", "on"):
                drop_pending = True
            elif raw not in ("", "0", "false", "no", "off"):
                raise ApiValidationError(
                    "query parameter 'drop_pending' must be a boolean",
                    code="invalid_request",
                )
        try:
            status = uploads.finish_session(
                upload_id, drop_pending=drop_pending
            )
        except Exception as exc:
            return _service_error(exc)
        return jsonify({"ok": True, **status})

    @bp.route("/api/library/upload/<upload_id>/abort", methods=["POST"])
    def api_upload_abort(upload_id: str):
        session, err = _authorize_session(upload_id)
        if err is not None:
            return err
        try:
            status = uploads.abort_session(upload_id)
        except Exception as exc:
            return _service_error(exc)
        return jsonify({"ok": True, **status})

    return bp
