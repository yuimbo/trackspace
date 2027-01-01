from __future__ import annotations

import contextvars
import math
import os
import json as _json
import queue
import threading
from collections.abc import Callable
from concurrent.futures import Executor
from typing import Any

from flask import Blueprint, abort, jsonify, request

from backend.services.access import can_write_library
from backend.services.audio_formats import is_audio
from backend.services.library_context import current_library_id
from backend.services.library_scan import prefetch_track_cache
from backend.services.read_only import is_read_only_request
from backend.services.request_validation import ApiValidationError, opt_float, parse_json_body, require_str
from backend.services.tempo_corrections import TempoCorrectionStore
from backend.sse import SSEClientDisconnected, next_sse_event
from backend.tuning import BPM_HI, BPM_LO


def create_api_library_blueprint(
    *,
    list_mp3s: Callable[[str, bool], list[str]],
    cached_read_all: Callable[[str], dict[str, Any]],
    executor: Executor,
    feature_cache: Any,
    track_cache: Any,
    features_version: int,
    audio_features_mod: Any,
    read_paths_parallel: Callable[..., dict[str, dict[str, Any]]],
    track_dict_from_read_service: Callable[..., dict[str, Any]],
    build_track_list_service: Callable[..., list[dict[str, Any]]],
    emit_scan_progress_events: Callable[..., None],
    sse_response: Callable[[Any], Any],
    virtual_from_abs: Callable[[str], str],
    tempo_corrections: TempoCorrectionStore | None = None,
    resolve_virtual_path: Callable[[str], str] | None = None,
    users: Any = None,
    registry: Any = None,
) -> Blueprint:
    bp = Blueprint("api_library", __name__)

    def _track_dict_from_read(
        path: str,
        info: dict[str, Any],
        *,
        feat_by_fp: dict[str, Any] | None = None,
        manual: dict[str, float] | None = None,
        can_edit_bpm: bool = False,
    ) -> dict[str, Any]:
        track = track_dict_from_read_service(
            path,
            info,
            virtual_from_abs=virtual_from_abs,
            display_bpm_key=audio_features_mod.audio_features_display_bpm_key,
            get_audio_features=lambda fp: feature_cache.get("features", fp, features_version),
            feat_by_fp=feat_by_fp,
        )

        fp = track.get("fingerprint")
        if fp and manual is not None:
            if fp in manual:
                track["manual_bpm"] = manual[fp]
            if can_edit_bpm:
                track["can_edit_bpm"] = True
        return track

    def _tempo_context():
        if tempo_corrections is None:
            return {}
        library = current_library_id()
        return dict(manual=tempo_corrections.snapshot(library), can_edit_bpm=_can_correct(library))

    def _can_correct(library: str) -> bool:
        if not is_read_only_request():
            return True
        return bool(users and registry and can_write_library(registry, users, library))

    def _build_track_list(paths: list[str], results: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        tempo = _tempo_context()
        return build_track_list_service(
            paths,
            results,
            track_dict_builder=lambda path, info, **kwargs: _track_dict_from_read(path, info, **tempo, **kwargs),
            get_all_audio_features=lambda fps: feature_cache.get_all("features", fps, features_version),
        )

    @bp.post("/api/tracks/bpm")
    def api_track_bpm():
        if tempo_corrections is None or resolve_virtual_path is None:
            abort(404)
        library = current_library_id()
        if not _can_correct(library):
            abort(403)
        data = parse_json_body()
        path = require_str(data, "path", max_len=4096)
        expected = require_str(data, "fingerprint", max_len=256)
        if "bpm" not in data:
            raise ApiValidationError("field 'bpm' is required; use null to restore automatic BPM")
        bpm = opt_float(data, "bpm", lo=BPM_LO, hi=BPM_HI)
        if bpm is not None and not math.isfinite(bpm):
            raise ApiValidationError("field 'bpm' must be finite")
        root_id = path.strip().lstrip("/").split("/", 1)[0]
        if registry is not None and registry.library_for_root(root_id) != library:
            abort(404)
        full_path = resolve_virtual_path(path)
        if not is_audio(full_path) or not os.path.isfile(full_path):
            abort(404)
        fp = cached_read_all(full_path).get("fingerprint")
        if fp != expected:
            abort(409, description="Track has changed. Reload the library and try again.")
        tempo_corrections.set(library, fp, bpm)
        return jsonify({"ok": True, "manual_bpm": bpm})

    @bp.route("/api/tracks")
    def api_tracks():
        rel = request.args.get("folder", "")
        recursive = request.args.get("recursive", "0") == "1"
        paths = list_mp3s(rel, recursive)
        prefetch_track_cache(track_cache, paths)
        results = read_paths_parallel(paths, read_fn=cached_read_all, executor=executor)
        return jsonify(_build_track_list(paths, results))

    @bp.route("/api/library/stream")
    def api_library_stream():
        rel = request.args.get("folder", "")
        recursive = request.args.get("recursive", "0") == "1"
        paths = list_mp3s(rel, recursive)
        total = len(paths)
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=total + 100)
        tempo = _tempo_context()

        def _scan() -> None:
            emit_scan_progress_events(
                paths,
                read_fn=cached_read_all,
                executor=executor,
                track_from_read=lambda path, info, **kwargs: _track_dict_from_read(path, info, **tempo, **kwargs),
                emit=q.put_nowait,
                track_cache=track_cache,
                feature_cache=feature_cache,
                features_version=features_version,
            )

        # Inherit the request's read-only flag so the user port scans from
        # cache only while the admin port still computes missing metadata.
        ctx = contextvars.copy_context()
        threading.Thread(target=ctx.run, args=(_scan,), daemon=True).start()
        environ = request.environ

        def generate():
            while True:
                try:
                    event = next_sse_event(q, environ)
                except SSEClientDisconnected:
                    break
                if event is None:
                    yield ": keepalive\n\n"
                    continue
                etype = event.get("type", "progress")
                yield f"event: {etype}\ndata: {_json.dumps(event)}\n\n"
                if etype == "done":
                    break

        return sse_response(generate())

    return bp
