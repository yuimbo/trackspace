"""Flask application factory — construct `app` and register domain blueprints."""

from __future__ import annotations

import gzip
import logging
import os
import threading
from collections.abc import Callable, MutableMapping
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Any

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

from backend.decode_stderr import librosa_get_duration
from backend.embeddings.clap_describe import CaptionEmbeddingCache
from backend.routes.api_admin import create_api_admin_blueprint
from backend.routes.api_auth import create_api_auth_blueprint
from backend.routes.api_describe import create_api_describe_blueprint
from backend.routes.api_embeddings import create_api_embeddings_blueprint
from backend.routes.api_folders import create_api_folders_blueprint
from backend.routes.api_imprint import create_api_imprint_blueprint
from backend.routes.api_jobs import create_api_jobs_blueprint
from backend.routes.api_library import create_api_library_blueprint
from backend.routes.api_layout_evaluation import create_api_layout_evaluation_blueprint
from backend.routes.api_libraries import create_api_libraries_blueprint
from backend.routes.api_supervised import create_api_supervised_blueprint
from backend.routes.api_search import create_api_search_blueprint
from backend.routes.api_settings import create_api_settings_blueprint
from backend.routes.api_similar import create_api_similar_blueprint
from backend.routes.api_structure import create_api_structure_blueprint
from backend.routes.static_audio import create_static_audio_blueprint
from backend.services.access import (
    can_view_library,
    default_library_id,
    principal,
    requested_library_id,
)
from backend.services.library_context import set_current_library_id
from backend.services.read_only import register_read_only_guard
from backend.services.request_validation import ApiValidationError
from backend.services.similarity import neighbor_paths

log = logging.getLogger(__name__)


#: Upper bound on request bodies (JSON and multipart uploads) so oversized
#: payloads cannot exhaust memory/disk. Generous enough for head bundles and
#: large selection/describe JSON bodies.
MAX_CONTENT_LENGTH = 32 * 1024 * 1024

_COMPRESSIBLE_MIMES = {
    "application/json",
    "application/javascript",
    "text/javascript",
    "text/html",
    "text/css",
    "text/plain",
    "image/svg+xml",
}
_COMPRESS_MIN_BYTES = 512


def _register_compression(app: Flask) -> None:
    """Gzip text/JSON responses in one place (SSE and Range audio excluded).

    A compact, dependency-free equivalent of flask-compress: library bootstrap,
    projection payloads and static bundles shrink 5-8x without buffering SSE.
    """

    @app.after_request
    def _compress(response):
        if response.status_code < 200 or response.status_code in (204, 304):
            return response
        if request.method == "HEAD" or response.is_streamed:
            return response
        if response.mimetype not in _COMPRESSIBLE_MIMES:
            return response
        if "Content-Encoding" in response.headers:
            return response
        if "gzip" not in (request.headers.get("Accept-Encoding") or "").lower():
            return response
        if response.direct_passthrough:
            # Static files from send_from_directory are direct-passthrough;
            # read them so hashed assets also compress.
            response.direct_passthrough = False
        data = response.get_data()
        if len(data) < _COMPRESS_MIN_BYTES:
            return response
        compressed = gzip.compress(data, compresslevel=6)
        response.set_data(compressed)
        response.headers["Content-Encoding"] = "gzip"
        response.headers["Content-Length"] = str(len(compressed))
        vary = response.headers.get("Vary")
        response.headers["Vary"] = (
            f"{vary}, Accept-Encoding" if vary else "Accept-Encoding"
        )
        return response


def _register_error_handlers(app: Flask) -> None:
    """Return every failure as a structured JSON body.

    Without these, ``abort(400)`` and the path helpers' ``BadRequest`` /
    ``NotFound`` / ``Forbidden`` render Werkzeug's HTML pages, and an uncaught
    ``KeyError`` or filesystem ``OSError`` becomes an opaque 500. The frontend's
    ``api()`` helper reads the ``error`` field to show a useful toast.
    """

    @app.errorhandler(ApiValidationError)
    def _handle_validation_error(exc: ApiValidationError):
        body: dict[str, Any] = {"ok": False, "error": str(exc)}
        if exc.code:
            body["code"] = exc.code
        return jsonify(body), 400

    @app.errorhandler(HTTPException)
    def _handle_http_error(exc: HTTPException):
        return jsonify({"ok": False, "error": exc.description}), exc.code or 500

    @app.errorhandler(OSError)
    def _handle_os_error(exc: OSError):
        log.exception("Filesystem error in %s", request.path)
        return jsonify({"ok": False, "error": str(exc)}), 500

    @app.errorhandler(Exception)
    def _handle_unexpected_error(exc: Exception):
        log.exception("Unhandled error in %s", request.path)
        return jsonify({"ok": False, "error": "Internal server error"}), 500


@dataclass
class TrackspaceBlueprintDeps:
    """Dependencies for registering all HTTP blueprints (passed from `app` wiring)."""

    # Embeddings
    embeddings_mod: Any
    audio_features_mod: Any
    embedding_version: int
    features_version: int
    feature_cache: Any
    source_versions_cls: type
    batch_fetch_maps: Callable[..., Any]
    coverage_payload: Callable[..., Any]
    layout_revision_for_projection: Callable[..., Any]
    status_cache: Any
    library_mtime_signature: Callable[[str, bool], str]
    track_infos_cached: Callable[[str, bool, str], list[dict[str, Any]]]
    projection_query_fingerprint: Callable[[Any], str]
    parse_projection_params_fn: Callable[..., Any]
    build_track_infos_fn: Callable[..., list[dict[str, Any]]]
    library_root_ids: Callable[[], list[str]]
    broadcast_embed_event: Callable[[dict[str, Any]], None]
    emit_decode_warning_once: Callable[[str, str, set[str]], None]
    broadcaster: Any
    sse_response: Callable[[Any], Any]
    # Library
    list_mp3s: Callable[[str, bool], list[str]]
    cached_read_all: Callable[[str], dict[str, Any]]
    executor: Executor
    #: Dedicated pool for projection fits, isolated from library-scan workers.
    projection_executor: Executor
    read_paths_parallel: Callable[..., Any]
    track_dict_from_read_service: Callable[..., Any]
    build_track_list_service: Callable[..., Any]
    emit_scan_progress_events: Callable[..., None]
    # Folders
    roots: MutableMapping[str, str]
    temp_roots: set[str]
    root_roles: MutableMapping[str, str]
    folder_tree: Callable[..., dict[str, Any]]
    add_root: Callable[[str], tuple[bool, str]]
    remove_root: Callable[[str], bool]
    set_root_role: Callable[[str, str], None]
    schedule_root_watch: Callable[[str], None]
    unschedule_root_watch: Callable[[str], None]
    save_roots_state: Callable[[], None]
    track_cache: Any
    dir_color_fn: Callable[[str], str]
    dir_anchors_fn: Callable[[], dict[str, str]]
    # Path helpers (shared)
    resolve_virtual_path: Callable[[str], str]
    virtual_from_abs: Callable[[str], str]
    # Static / audio
    dist_dir: str
    # Offline layout-evaluation artifacts (read-only GET surface)
    layout_evaluation_dir: str
    # Analysis queue / clustering
    job_queue: Any
    workers: Any
    clusters: Any
    similarity_index: Any
    enqueue_library_work: Callable[..., dict[str, int]]
    enqueue_clustering: Callable[..., int]
    enqueue_supervised: Callable[..., int]
    enqueue_analysis: Callable[..., dict[str, int]]
    analysis_deps: Any
    maest_mod: Any
    mert_mod: Any
    genre_full_enabled: bool
    mert_enabled: bool
    rhythm_version: int
    structure_version: int
    #: Queue a re-cluster after a path-set change (move/rename/root change).
    on_library_changed: Callable[[], None] | None = None
    #: Warm the other projection views in the background when a view is loaded.
    on_view_projected: Callable[[dict[str, Any]], None] | None = None
    #: Root ids visible to the current viewer (jobs SSE/failure scoping).
    visible_root_ids: Callable[[], list[str]] | None = None
    # Accounts / libraries
    users: Any = None
    library_registry: Any = None
    uploads: Any = None
    tempo_corrections: Any = None
    #: Register user-library roots and watch newly added ones.
    sync_user_roots: Callable[[], list[str]] | None = None
    #: Optional scope filter: root ids belonging to the selected library.
    scoped_root_ids: Callable[[], set[str]] | None = None


def create_app(*, template_folder: str, deps: TrackspaceBlueprintDeps) -> Flask:
    app = Flask(__name__, static_folder=None, template_folder=template_folder)
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
    if deps.users is not None:
        app.secret_key = deps.users.secret_key
        app.config.update(
            SESSION_COOKIE_HTTPONLY=True,
            SESSION_COOKIE_SAMESITE="Lax",
            SESSION_COOKIE_SECURE=(
                os.environ.get("TRACKSPACE_COOKIE_SECURE", "").strip().lower()
                in ("1", "true", "yes")
            ),
        )
    _register_error_handlers(app)
    _register_compression(app)
    register_read_only_guard(app)
    if deps.users is not None and deps.library_registry is not None:
        users = deps.users
        registry = deps.library_registry

        @app.before_request
        def _bind_request_library():
            who = principal(users)
            explicit = requested_library_id()
            if explicit is not None:
                if not can_view_library(registry, users, explicit, who=who):
                    return (
                        jsonify({"ok": False, "error": "Library not found"}),
                        404,
                    )
                chosen = explicit
            else:
                chosen = default_library_id(registry, users, who=who)
            set_current_library_id(chosen)
            return None

    app.register_blueprint(create_api_settings_blueprint())
    if deps.users is not None and deps.library_registry is not None:
        app.register_blueprint(
            create_api_auth_blueprint(
                users=deps.users,
                registry=deps.library_registry,
                sync_user_roots=deps.sync_user_roots,
            )
        )
        app.register_blueprint(
            create_api_libraries_blueprint(
                users=deps.users, registry=deps.library_registry
            )
        )
        if deps.uploads is not None:
            from backend.routes.api_uploads import create_api_uploads_blueprint

            app.register_blueprint(
                create_api_uploads_blueprint(
                    uploads=deps.uploads,
                    users=deps.users,
                    registry=deps.library_registry,
                )
            )
        app.register_blueprint(
            create_api_admin_blueprint(
                users=deps.users,
                registry=deps.library_registry,
                uploads=deps.uploads,
                sync_user_roots=deps.sync_user_roots,
            )
        )
    caption_cache = CaptionEmbeddingCache()
    app.register_blueprint(
        create_api_embeddings_blueprint(
            embeddings_mod=deps.embeddings_mod,
            embedding_version=deps.embedding_version,
            features_version=deps.features_version,
            feature_cache=deps.feature_cache,
            source_versions_cls=deps.source_versions_cls,
            batch_fetch_maps=deps.batch_fetch_maps,
            coverage_payload=deps.coverage_payload,
            layout_revision_for_projection=deps.layout_revision_for_projection,
            status_cache=deps.status_cache,
            library_mtime_signature=deps.library_mtime_signature,
            track_infos_cached=deps.track_infos_cached,
            projection_query_fingerprint=deps.projection_query_fingerprint,
            parse_projection_params_fn=deps.parse_projection_params_fn,
            build_track_infos_fn=deps.build_track_infos_fn,
            library_root_ids=deps.library_root_ids,
            resolve_virtual_path=deps.resolve_virtual_path,
            virtual_from_abs_path=deps.virtual_from_abs,
            broadcast_embed_event=deps.broadcast_embed_event,
            emit_decode_warning_once=deps.emit_decode_warning_once,
            broadcaster=deps.broadcaster,
            sse_response=deps.sse_response,
            enqueue_analysis=deps.enqueue_analysis,
            job_queue=deps.job_queue,
            maest_mod=deps.maest_mod,
            mert_mod=deps.mert_mod,
            genre_full_enabled=deps.genre_full_enabled,
            mert_enabled=deps.mert_enabled,
            rhythm_version=deps.rhythm_version,
            structure_version=deps.structure_version,
            on_view_projected=deps.on_view_projected,
            executor=deps.projection_executor,
            caption_cache=caption_cache,
            visible_root_ids=deps.visible_root_ids,
        )
    )
    app.register_blueprint(
        create_api_search_blueprint(
            clap_mod=deps.embeddings_mod,
            feature_cache=deps.feature_cache,
            embedding_version=deps.embedding_version,
            build_track_infos_fn=deps.build_track_infos_fn,
            track_infos_cached=deps.track_infos_cached,
            library_mtime_signature=deps.library_mtime_signature,
            caption_cache=caption_cache,
        )
    )
    app.register_blueprint(
        create_api_describe_blueprint(
            clap_mod=deps.embeddings_mod,
            feature_cache=deps.feature_cache,
            embedding_version=deps.embedding_version,
            resolve_virtual_path=deps.resolve_virtual_path,
            cached_read_all=deps.cached_read_all,
            clusters=deps.clusters,
            caption_cache=caption_cache,
            neighbor_paths_fn=lambda path: neighbor_paths(
                path,
                analysis_deps=deps.analysis_deps,
                index=deps.similarity_index,
                clusters=deps.clusters,
                build_track_infos_fn=deps.build_track_infos_fn,
                library_mtime_signature=deps.library_mtime_signature,
                track_infos_cached=deps.track_infos_cached,
            ),
        )
    )
    similar_bp = create_api_similar_blueprint(
        analysis_deps=deps.analysis_deps,
        index=deps.similarity_index,
        clusters=deps.clusters,
        build_track_infos_fn=deps.build_track_infos_fn,
        library_mtime_signature=deps.library_mtime_signature,
        track_infos_cached=deps.track_infos_cached,
    )
    app.register_blueprint(similar_bp)
    app.extensions["trackspace_warm_similarity"] = (
        similar_bp.warm_similarity_index
    )
    app.register_blueprint(
        create_api_structure_blueprint(
            feature_cache=deps.feature_cache,
            structure_version=deps.structure_version,
            maest_version=deps.maest_mod.MAEST_VERSION,
            resolve_virtual_path=deps.resolve_virtual_path,
            cached_read_all=deps.cached_read_all,
            probe_duration=lambda path: librosa_get_duration(path=path),
        )
    )
    app.register_blueprint(
        create_api_library_blueprint(
            list_mp3s=deps.list_mp3s,
            cached_read_all=deps.cached_read_all,
            executor=deps.executor,
            feature_cache=deps.feature_cache,
            features_version=deps.features_version,
            track_cache=deps.track_cache,
            audio_features_mod=deps.audio_features_mod,
            read_paths_parallel=deps.read_paths_parallel,
            track_dict_from_read_service=deps.track_dict_from_read_service,
            build_track_list_service=deps.build_track_list_service,
            emit_scan_progress_events=deps.emit_scan_progress_events,
            sse_response=deps.sse_response,
            virtual_from_abs=deps.virtual_from_abs,
            tempo_corrections=deps.tempo_corrections,
            resolve_virtual_path=deps.resolve_virtual_path,
            users=deps.users,
            registry=deps.library_registry,
        )
    )
    app.register_blueprint(
        create_api_folders_blueprint(
            roots=deps.roots,
            root_roles=deps.root_roles,
            folder_tree=deps.folder_tree,
            resolve_virtual_path=deps.resolve_virtual_path,
            virtual_from_abs=deps.virtual_from_abs,
            add_root=deps.add_root,
            remove_root=deps.remove_root,
            set_root_role=deps.set_root_role,
            schedule_root_watch=deps.schedule_root_watch,
            unschedule_root_watch=deps.unschedule_root_watch,
            save_roots_state=deps.save_roots_state,
            track_cache=deps.track_cache,
            dir_color_fn=deps.dir_color_fn,
            dir_anchors_fn=deps.dir_anchors_fn,
            on_library_changed=deps.on_library_changed,
            scoped_root_ids=deps.scoped_root_ids,
        )
    )
    app.register_blueprint(
        create_api_jobs_blueprint(
            job_queue=deps.job_queue,
            workers=deps.workers,
            clusters=deps.clusters,
            build_track_infos_fn=deps.build_track_infos_fn,
            track_infos_cached=deps.track_infos_cached,
            library_mtime_signature=deps.library_mtime_signature,
            enqueue_library_work=deps.enqueue_library_work,
            enqueue_clustering=deps.enqueue_clustering,
            enqueue_supervised=deps.enqueue_supervised,
            analysis_deps=deps.analysis_deps,
            broadcaster=deps.broadcaster,
            sse_response=deps.sse_response,
            maest_mod=deps.maest_mod,
            genre_full_enabled=deps.genre_full_enabled,
            embeddings_mod=deps.embeddings_mod,
            library_root_ids=deps.library_root_ids,
            visible_root_ids=deps.visible_root_ids,
        )
    )
    app.register_blueprint(
        create_api_supervised_blueprint(
            analysis_deps=deps.analysis_deps,
            build_track_infos_fn=deps.build_track_infos_fn,
            library_root_ids=deps.library_root_ids,
            track_infos_cached=deps.track_infos_cached,
            library_mtime_signature=deps.library_mtime_signature,
        )
    )
    app.register_blueprint(
        create_api_imprint_blueprint(
            analysis_deps=deps.analysis_deps,
            roots=deps.roots,
            root_roles=deps.root_roles,
            temp_roots=deps.temp_roots,
            add_root=deps.add_root,
            remove_root=deps.remove_root,
            set_root_role=deps.set_root_role,
            schedule_root_watch=deps.schedule_root_watch,
            unschedule_root_watch=deps.unschedule_root_watch,
            save_roots_state=deps.save_roots_state,
            build_track_infos_fn=deps.build_track_infos_fn,
            enqueue_library_work_fn=deps.enqueue_library_work,
            virtual_from_abs=deps.virtual_from_abs,
            job_queue=deps.job_queue,
            workers=deps.workers,
            library_mtime_signature=deps.library_mtime_signature,
            track_infos_cached=deps.track_infos_cached,
        )
    )
    app.register_blueprint(
        create_static_audio_blueprint(
            dist_dir=deps.dist_dir,
            resolve_virtual_path=deps.resolve_virtual_path,
        )
    )
    app.register_blueprint(
        create_api_layout_evaluation_blueprint(deps.layout_evaluation_dir)
    )
    return app
