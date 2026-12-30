"""Semantic text search over the cached CLAP audio embeddings.

A free-text query is encoded with CLAP's text tower and ranked by cosine similarity
against the cached per-segment CLAP audio vectors — the same 512-D space the layout's
semantic weighting already projects tag/folder text into. Each track scores on its
best-matching segment, and the hit carries that segment's centre as a ``section``
fraction so the preview can audition the relevant part of the track. Tracks analysed
before per-segment vectors existed fall back to the pooled mean (no section).

``field=1`` additionally returns a ~128-point **landmark** sample of the library
(``field: [{path, score}]``): the representative tracks the layout's own landmark
selection already picks (`landmark_projection._select_landmarks` over the CLAP
matrix). The client has every track's 2-D map position, so it can splat these
landmarks into the "where does my query match" field without any encoder re-runs.

This is **read-only over `FeatureCache`**: nothing re-runs an encoder over the
library. The text forward pass runs on the request thread, guarded by
`clap.inference_lock` inside `generate_text_embeddings` — the exact path semantic
weighting already uses during a projection request, so it adds no new concurrency
risk.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from flask import Blueprint, jsonify, request

from backend.embeddings.linalg_utils import l2_normalize
from backend.services.request_validation import opt_int, require_str
from backend.services.search_index import (
    SearchIndex,
    landmark_token,
    track_set_token,
)

log = logging.getLogger(__name__)

DEFAULT_LIMIT = 50
MAX_LIMIT = 200
MAX_QUERY_LEN = 200

#: Landmark sample size for the search field. 128 matches the layout's own
#: landmark count (`landmark_projection.DEFAULT_LANDMARKS`).
FIELD_LANDMARKS = 128


def _score_entries(
    query_vec: np.ndarray,
    tracks: Sequence[tuple[str, np.ndarray, np.ndarray | None]],
) -> list[tuple[float, int, str, float | None]]:
    """Score every track as ``(score, idx, path, section)`` in input order.

    The one scoring pass both public wrappers share. Each entry is
    ``(path, vectors, positions)``: *vectors* is either a single mean vector of
    shape ``(dim,)`` or a matrix of per-segment vectors of shape ``(n, dim)``, and
    *positions* is the per-segment centre as a fraction of the track duration
    (``None`` for a mean vector). A track scores on its best-matching segment and
    carries that segment's ``section`` fraction so the preview can audition the
    relevant part of the track.

    Both sides are L2-normalised first: cached CLAP audio rows are the mean of three
    segment vectors and are not unit-length. *idx* is the input index, so a stable
    sort keeps equal scores in their input (path-sorted) order.
    """
    if not tracks:
        return []
    q = l2_normalize(np.asarray(query_vec, dtype=np.float32).reshape(1, -1))[0]
    scored: list[tuple[float, int, str, float | None]] = []
    for idx, (path, vectors, positions) in enumerate(tracks):
        m = np.asarray(vectors, dtype=np.float32)
        if m.ndim == 1:
            m = m.reshape(1, -1)
        sims = l2_normalize(m) @ q
        pos: np.ndarray | None = None
        if positions is not None:
            p = np.asarray(positions, dtype=np.float32).reshape(-1)
            if p.size == sims.size:
                pos = p
                # Absent segments are stored as NaN; never let them win.
                sims = np.where(np.isfinite(p), sims, -np.inf)
        best = int(np.argmax(sims))
        section = (
            float(pos[best])
            if pos is not None and np.isfinite(pos[best])
            else None
        )
        scored.append((float(sims[best]), idx, path, section))
    return scored


def rank_by_similarity(
    query_vec: np.ndarray,
    tracks: Sequence[tuple[str, np.ndarray, np.ndarray | None]],
    limit: int,
) -> list[dict[str, Any]]:
    """Rank *tracks* by cosine similarity to *query_vec*, descending.

    The sort is stable, so equal scores keep their input (path-sorted) order.
    """
    scored = _score_entries(query_vec, tracks)
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [
        {"path": path, "score": score, "section": section}
        for score, _idx, path, section in scored[:limit]
    ]


#: Bounded LRU of landmark path lists, keyed by the CLAP cache content. Landmark
#: k-means is ~0.3 s at 10k tracks, so it must not run on every keystroke; the
#: selection depends only on the CLAP matrix, so it is stable across queries.
_FIELD_CACHE_MAX = 8
_field_cache: OrderedDict[str, list[str]] = OrderedDict()
_field_cache_lock = threading.Lock()


def _landmark_paths(
    infos: Sequence[dict[str, Any]],
    version: int,
    load_emb_map: Callable[[], dict[str, np.ndarray]],
) -> list[str]:
    """Representative landmark paths for the search field, or every path.

    Reuses the layout's own landmark selection (`_select_landmarks`) over the
    L2-normalised pooled CLAP matrix, so the field's sample points are the same
    k-means representatives the weight chart uses. Cached by the CLAP content
    token, because the selection is a property of the matrix, not of the query.
    *load_emb_map* is only called on a token miss, so a warm field query does
    not re-read the pooled CLAP rows.
    """
    token = landmark_token(infos, version)
    if token is None:
        return []
    with _field_cache_lock:
        hit = _field_cache.get(token)
        if hit is not None:
            _field_cache.move_to_end(token)
            return hit

    emb_map = load_emb_map()
    ordered = [t for t in infos if t.get("fingerprint") in emb_map]
    if not ordered:
        return []
    if len(ordered) <= FIELD_LANDMARKS:
        paths = [t["path"] for t in ordered]
    else:
        mat = np.stack(
            [
                np.asarray(emb_map[t["fingerprint"]], dtype=np.float32).reshape(-1)
                for t in ordered
            ]
        )
        mat = l2_normalize(mat)
        # Lazy import: the layout's landmark selection owns the k-means heuristic.
        from backend.embeddings.landmark_projection import _select_landmarks

        idx = _select_landmarks(mat, FIELD_LANDMARKS, 42)
        paths = [ordered[int(i)]["path"] for i in idx]

    with _field_cache_lock:
        _field_cache[token] = paths
        _field_cache.move_to_end(token)
        while len(_field_cache) > _FIELD_CACHE_MAX:
            _field_cache.popitem(last=False)
    return paths


def create_api_search_blueprint(
    *,
    clap_mod: Any,
    feature_cache: Any,
    embedding_version: int,
    build_track_infos_fn: Callable[[str, bool], list[dict[str, Any]]],
    track_infos_cached: Callable[[str, bool, str], list[dict[str, Any]]] | None = None,
    library_mtime_signature: Callable[[str, bool], str] | None = None,
    search_index: SearchIndex | None = None,
) -> Blueprint:
    bp = Blueprint("api_search", __name__)
    index = search_index if search_index is not None else SearchIndex()

    def _infos_and_token() -> tuple[list[dict[str, Any]], str]:
        if track_infos_cached is not None and library_mtime_signature is not None:
            try:
                lib_sig = library_mtime_signature("", True)
                infos = track_infos_cached("", True, lib_sig)
            except Exception:
                infos = None
            if infos is not None:
                return infos, lib_sig
        infos = build_track_infos_fn("", True)
        return infos, track_set_token(infos)

    def _write_epoch() -> int:
        fn = getattr(feature_cache, "write_epoch", None)
        if callable(fn):
            try:
                return int(fn())
            except Exception:
                return 0
        return 0

    def _build_entries(
        infos: Sequence[dict[str, Any]], dim: int
    ) -> list[tuple[str, np.ndarray, np.ndarray | None]]:
        fps = [t["fingerprint"] for t in infos if t.get("fingerprint")]
        emb_map = feature_cache.get_all("clap", fps, version=embedding_version)
        seg_map = feature_cache.get_all(
            "clap_segments", fps, version=embedding_version
        )
        pos_map = feature_cache.get_all(
            "clap_segment_pos", fps, version=embedding_version
        )
        tracks: list[tuple[str, np.ndarray, np.ndarray | None]] = []
        for t in infos:
            fp = t.get("fingerprint")
            if not fp:
                continue
            seg = seg_map.get(fp)
            if seg is not None and seg.size:
                vecs = np.asarray(seg, dtype=np.float32).reshape(-1, dim)
                pos = pos_map.get(fp)
                positions = (
                    np.asarray(pos, dtype=np.float32).reshape(-1)
                    if pos is not None and pos.size == vecs.shape[0]
                    else None
                )
                tracks.append((t["path"], vecs, positions))
            elif fp in emb_map:
                tracks.append(
                    (t["path"], np.asarray(emb_map[fp], dtype=np.float32), None)
                )
        return tracks

    @bp.route("/api/search")
    def api_search():
        query = require_str(request.args, "q", max_len=MAX_QUERY_LEN).strip()
        limit = opt_int(request.args, "limit", DEFAULT_LIMIT, lo=1, hi=MAX_LIMIT)
        assert limit is not None  # a default was supplied
        # Query args are strings: match the `include_external` convention.
        want_field = request.args.get("field", "") == "1"

        # Never load the model from a request: ``--no-clap`` must stay a no-op.
        if not clap_mod.is_model_ready():
            error = clap_mod.load_error() or "AllMusicCaps model is still loading — try again shortly"
            return jsonify({"ok": False, "error": error}), 503

        text_vecs = clap_mod.generate_text_embeddings([query])
        if text_vecs is None or len(text_vecs) == 0:
            return jsonify({"ok": False, "error": "AllMusicCaps text encoder unavailable"}), 503

        infos, key_track = _infos_and_token()
        dim = int(np.asarray(text_vecs[0]).reshape(-1).size)
        key = (embedding_version, _write_epoch(), key_track)
        data = index.lookup(key)
        if data is None:
            tracks = _build_entries(infos, dim)
            data = index.build(key, tracks)

        scores, sections = data.score_tracks(text_vecs[0])
        order = np.argsort(-scores, kind="stable")
        results = []
        for i in order[:limit]:
            idx = int(i)
            sec = sections[idx]
            results.append(
                {
                    "path": data.paths[idx],
                    "score": float(scores[idx]),
                    "section": float(sec) if np.isfinite(sec) else None,
                }
            )
        body: dict[str, Any] = {
            "ok": True,
            "query": query,
            "results": results,
            "searched": data.n_tracks,
            "total_tracks": len(infos),
        }
        if want_field:
            by_path = {
                data.paths[i]: float(scores[i]) for i in range(data.n_tracks)
            }

            def _load_emb_map() -> dict[str, np.ndarray]:
                fps = [t["fingerprint"] for t in infos if t.get("fingerprint")]
                return feature_cache.get_all(
                    "clap", fps, version=embedding_version
                )

            body["field"] = [
                {"path": path, "score": by_path[path]}
                for path in _landmark_paths(
                    infos, embedding_version, _load_emb_map
                )
                if path in by_path
            ]
        return jsonify(body)

    return bp
