"""Per-track similarity: nearest neighbours and the "anti-track".

Read-only over ``FeatureCache`` through the same weighted composite matrix that
clustering and the layout use, so a track's nearest/furthest neighbours mean what
the map means. The matrix is built lazily by :class:`SimilarityIndex` (cached by
clustering revision + weights + library mtime + FeatureCache write epoch), shared by
inspection and automatic selection preview.

Only ``path`` and ``score`` are returned — the frontend already holds every track's
artist/title/folder, so the response stays O(k).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
from flask import Blueprint, jsonify, request

from backend.services.request_validation import (
    ApiValidationError,
    one_of,
    opt_bool,
    opt_int,
    parse_json_body,
    require_str_list,
    require_str,
)
from backend.services.similarity import (
    SimilarityIndex,
    centroid_distances,
    centroid_vector,
    resolve_similarity_index,
)

log = logging.getLogger(__name__)

DEFAULT_K = 5
MAX_K = 25
MAX_PATH_LEN = 1024
#: Selection bound for multi-selection centroid queries (GET query string or POST body).
MAX_SELECTION_PATHS = 2000


def _clean_selected_paths(raw: list[str]) -> list[str]:
    selected = [p.strip() for p in raw if p.strip()]
    if not selected:
        raise ApiValidationError("field 'paths' must not be empty")
    if len(selected) > MAX_SELECTION_PATHS:
        raise ApiValidationError(
            f"field 'paths' has too many items (max {MAX_SELECTION_PATHS})"
        )
    for path in selected:
        if len(path) > MAX_PATH_LEN:
            raise ApiValidationError(
                f"field 'paths' item is too long (max {MAX_PATH_LEN})"
            )
    return list(dict.fromkeys(selected))


def _parse_selected_paths(raw: list[str]) -> list[str]:
    """Validate repeated or comma-separated ``paths`` query args."""
    if len(raw) == 1 and "," in raw[0]:
        raw = raw[0].split(",")
    return _clean_selected_paths(raw)


def create_api_similar_blueprint(
    *,
    analysis_deps: Any,
    index: SimilarityIndex,
    clusters: Any,
    build_track_infos_fn: Callable[[str, bool], list[dict[str, Any]]],
    library_mtime_signature: Callable[[str, bool], str],
    track_infos_cached: Callable[[str, bool, str], list[dict[str, Any]]] | None = None,
) -> Blueprint:
    bp = Blueprint("api_similar", __name__)

    def _index():
        return resolve_similarity_index(
            analysis_deps=analysis_deps,
            index=index,
            clusters=clusters,
            build_track_infos_fn=build_track_infos_fn,
            library_mtime_signature=library_mtime_signature,
            track_infos_cached=track_infos_cached,
        )

    @bp.post("/api/tracks/centroid")
    def api_centroid():
        selected = require_str_list(
            parse_json_body(), "paths", max_items=MAX_SELECTION_PATHS
        )
        for path in selected:
            if len(path) > MAX_PATH_LEN:
                raise ApiValidationError(
                    f"field 'paths' item is too long (max {MAX_PATH_LEN})"
                )
        hit = _index() if selected else None
        if hit is None:
            return jsonify(ok=True, path=None)
        paths, matrix, row = hit
        indices = [row[p] for p in dict.fromkeys(selected) if p in row]
        if not indices:
            return jsonify(ok=True, path=None)

        center = centroid_vector(matrix, indices)
        distances = centroid_distances(matrix, indices, center)
        order = [paths[indices[int(i)]] for i in np.argsort(distances, kind="stable")]
        return jsonify(ok=True, path=order[0], order=order)

    def warm_similarity_index() -> int | None:
        """Build/cache the whole-library index; ``None`` when there are no vectors."""
        hit = _index()
        if hit is None:
            return None
        paths, _matrix, _row = hit
        return len(paths)

    @bp.route("/api/tracks/similar/warm", methods=["GET", "POST"])
    def api_similar_warm():
        """Build/cache the whole-library similarity index without a query track.

        Called once after the library loads and again from the analysis drain
        handler so the first inspection does not pay the matrix gather.
        """
        n_tracks = warm_similarity_index()
        if n_tracks is None:
            return jsonify({"ok": False, "error": "No usable embedding vectors"}), 503
        return jsonify({"ok": True, "n_tracks": n_tracks})

    #: Server-side entry point for background callers (analysis drain handler).
    bp.warm_similarity_index = warm_similarity_index  # type: ignore[attr-defined]

    @bp.route("/api/tracks/similar", methods=["GET", "POST"])
    def api_similar():
        # POST takes the same query fields in a JSON body so large selections rank
        # from their centroid without tripping URL-length limits; GET stays for the
        # common single-path and small-selection calls.
        if request.method == "POST":
            data = parse_json_body()
            if data.get("paths") is not None:
                selected: list[str] | None = _clean_selected_paths(
                    require_str_list(data, "paths", max_items=MAX_SELECTION_PATHS)
                )
                path: str | None = None
            else:
                selected = None
                path = require_str(data, "path", max_len=MAX_PATH_LEN)
            k = opt_int(data, "k", DEFAULT_K, lo=1, hi=MAX_K)
            assert k is not None  # a default was supplied
            offset = opt_int(data, "offset", 0, lo=0)
            assert offset is not None  # a default was supplied
            mode = one_of(data.get("mode", "near"), ("near", "far"), field="mode")
            all_scores = opt_bool(data, "all", False)
        else:
            raw_paths = request.args.getlist("paths")
            selected = None
            if raw_paths:
                selected = _parse_selected_paths(raw_paths)
                path = None
            else:
                path = require_str(request.args, "path", max_len=MAX_PATH_LEN)
            k = opt_int(request.args, "k", DEFAULT_K, lo=1, hi=MAX_K)
            assert k is not None  # a default was supplied
            offset = opt_int(request.args, "offset", 0, lo=0)
            assert offset is not None  # a default was supplied
            mode = one_of(
                request.args.get("mode", "near"), ("near", "far"), field="mode"
            )
            # ``all=1`` returns the full near ranking (paths only, no scores) so the
            # inspect card's proximity slider can filter locally as it is dragged
            # instead of paying one request per step.
            all_scores = request.args.get("all", "").strip().lower() in (
                "1",
                "true",
                "yes",
            )

        hit = _index()
        if hit is None:
            return jsonify({"ok": False, "error": "No usable embedding vectors"}), 503

        paths, matrix, row = hit
        if selected is not None:
            indices = [row[p] for p in selected if p in row]
            if not indices:
                return (
                    jsonify(
                        {
                            "ok": False,
                            "error": "None of the selected tracks have cached embeddings",
                        }
                    ),
                    404,
                )
            rank_fn = lambda n, off=0: index.rank_centroid(  # noqa: E731
                paths, matrix, indices, n, mode, offset=off
            )
            total = len(paths) - len(indices)
        else:
            assert path is not None
            idx = row.get(path)
            if idx is None:
                return (
                    jsonify(
                        {"ok": False, "error": "This track has no cached embedding"}
                    ),
                    404,
                )
            rank_fn = lambda n, off=0: index.rank(  # noqa: E731
                paths, matrix, idx, n, mode, offset=off
            )
            total = len(paths) - 1

        payload: dict[str, Any] = {
            "ok": True,
            "path": path,
            "mode": mode,
            "n_tracks": len(paths),
            "total": total,
        }
        if selected is not None:
            payload["paths"] = selected
        if all_scores:
            ranked = rank_fn(len(paths))
            payload["ranking"] = [r["path"] for r in ranked]
            return jsonify(payload)
        payload["results"] = rank_fn(k, offset)
        return jsonify(payload)

    return bp
