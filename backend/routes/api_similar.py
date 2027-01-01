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
    one_of,
    opt_int,
    parse_json_body,
    require_str_list,
    require_str,
)
from backend.services.similarity import SimilarityIndex
from backend.services.track_infos import resolve_track_infos

log = logging.getLogger(__name__)

DEFAULT_K = 5
MAX_K = 25
MAX_PATH_LEN = 1024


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
        selected = require_str_list(parse_json_body(), "paths")
        hit = _index() if selected else None
        if hit is None:
            return jsonify(ok=True, path=None)
        paths, matrix, row = hit
        indices = [row[p] for p in dict.fromkeys(selected) if p in row]
        if not indices:
            return jsonify(ok=True, path=None)

        # Bound temporary storage even when the selection spans the library.
        def batches():
            for start in range(0, len(indices), 512):
                yield matrix[indices[start:start + 512]]

        center = np.zeros(matrix.shape[1], dtype=np.float64)
        for batch in batches():
            center += batch.sum(axis=0, dtype=np.float64)
        center /= len(indices)
        distances = np.concatenate([
            np.linalg.norm(batch - center, axis=1) for batch in batches()
        ])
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
        idx = row.get(path)
        if idx is None:
            return (
                jsonify(
                    {"ok": False, "error": "This track has no cached embedding"}
                ),
                404,
            )

        if all_scores:
            ranked = index.rank(paths, matrix, idx, len(paths), mode)
            return jsonify(
                {
                    "ok": True,
                    "path": path,
                    "mode": mode,
                    "n_tracks": len(paths),
                    "ranking": [r["path"] for r in ranked],
                }
            )

        results = index.rank(paths, matrix, idx, k, mode)
        return jsonify(
            {
                "ok": True,
                "path": path,
                "mode": mode,
                "n_tracks": len(paths),
                "results": results,
            }
        )

    return bp
