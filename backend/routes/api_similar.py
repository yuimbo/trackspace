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

from backend.services.analysis_pipeline import gather_source_blocks
from backend.services.request_validation import (
    ApiValidationError,
    one_of,
    opt_int,
    parse_json_body,
    require_str_list,
    require_str,
)
from backend.services.similarity import (
    SimilarityIndex,
    centroid_distances,
    centroid_vector,
)
from backend.services.track_infos import resolve_track_infos

log = logging.getLogger(__name__)

DEFAULT_K = 5
MAX_K = 25
MAX_PATH_LEN = 1024
#: Query-string bound for multi-selection centroid queries.
MAX_SELECTION_PATHS = 2000


def _parse_selected_paths(raw: list[str]) -> list[str]:
    """Validate repeated or comma-separated ``paths`` query args."""
    if len(raw) == 1 and "," in raw[0]:
        raw = raw[0].split(",")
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

    def _write_epoch() -> int:
        fn = getattr(getattr(analysis_deps, "feature_cache", None), "write_epoch", None)
        if callable(fn):
            try:
                return int(fn())
            except Exception:
                return 0
        return 0

    def _index():
        result = clusters.get()
        # The weights actually used by the current clusters are the weights the map
        # shows; fall back to the requested setting, then to the frozen defaults.
        weights = (
            result.weights
            if result is not None
            else clusters.weights()
        )
        lib_sig = library_mtime_signature("", True)
        key = (
            result.revision if result is not None else None,
            tuple(sorted((weights or {}).items())),
            lib_sig,
            _write_epoch(),
        )

        hit = index.lookup(key)
        if hit is None:
            infos = resolve_track_infos(
                "",
                True,
                build_track_infos_fn=build_track_infos_fn,
                track_infos_cached=track_infos_cached,
                signature=lib_sig,
            )
            paths, blocks, _logits, prep = gather_source_blocks(
                analysis_deps,
                infos,
                clap_version=analysis_deps.clap_version,
                with_source_prep=True,
            )
            if not paths:
                return None
            hit = index.build(
                key,
                paths,
                blocks,
                weights,
                source_transforms=prep.transforms,
                source_present=prep.present,
            )
        return hit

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

    @bp.route("/api/tracks/similar/warm", methods=["GET", "POST"])
    def api_similar_warm():
        """Build/cache the whole-library similarity index without a query track.

        Called once after the library loads so the first inspection does not pay
        the matrix gather on the request thread.
        """
        hit = _index()
        if hit is None:
            return jsonify({"ok": False, "error": "No usable embedding vectors"}), 503
        paths, _matrix, _row = hit
        return jsonify({"ok": True, "n_tracks": len(paths)})

    @bp.route("/api/tracks/similar")
    def api_similar():
        raw_paths = request.args.getlist("paths")
        selected: list[str] | None = None
        if raw_paths:
            selected = _parse_selected_paths(raw_paths)
            path: str | None = None
        else:
            path = require_str(request.args, "path", max_len=MAX_PATH_LEN)
        k = opt_int(request.args, "k", DEFAULT_K, lo=1, hi=MAX_K)
        assert k is not None  # a default was supplied
        mode = one_of(request.args.get("mode", "near"), ("near", "far"), field="mode")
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
            rank_fn = lambda n: index.rank_centroid(  # noqa: E731
                paths, matrix, indices, n, mode
            )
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
            rank_fn = lambda n: index.rank(paths, matrix, idx, n, mode)  # noqa: E731

        payload: dict[str, Any] = {
            "ok": True,
            "path": path,
            "mode": mode,
            "n_tracks": len(paths),
        }
        if selected is not None:
            payload["paths"] = selected
        if all_scores:
            ranked = rank_fn(len(paths))
            payload["ranking"] = [r["path"] for r in ranked]
            return jsonify(payload)
        payload["results"] = rank_fn(k)
        return jsonify(payload)

    return bp
