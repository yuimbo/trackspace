"""Semantic text search and directional steering over cached AllMusicCaps vectors.

A free-text query is encoded with AllMusicCaps' text tower and ranked by cosine
similarity against the cached per-segment audio vectors — the same 512-D space the
layout's semantic weighting already projects tag/folder text into. Each track scores
on its best-matching segment, and the hit carries that segment's centre as a
``section`` fraction so the preview can audition the relevant part of the track.
Tracks analysed before per-segment vectors existed fall back to the pooled mean (no
section).

`/api/tracks/steer` reuses the same index: it nudges a seed track's audio embedding
along a text direction (`unit(seed + alpha * direction)`) and also returns a few
track-specific contrastive-axis suggestions.

This is **read-only over `FeatureCache`**: nothing re-runs an encoder over the
library. Text forward passes run on the request thread, guarded by
`clap.inference_lock` inside `generate_text_embeddings` — the exact path semantic
weighting already uses during a projection request, so it adds no new concurrency
risk.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from flask import Blueprint, jsonify, request

from backend.embeddings.clap_describe import (
    TEMPORAL_POLES,
    AxisDirections,
    CaptionEmbeddingCache,
    segment_zscores,
    track_stability,
)
from backend.embeddings.linalg_utils import l2_normalize
from backend.embeddings.semantic_steering import (
    DEFAULT_STEER_ALPHA,
    MAX_STEER_ALPHA,
    MAX_STEER_SUGGESTIONS,
    suggest_steers,
    steer_vector,
    match_axis,
    text_direction,
)
from backend.services.request_validation import (
    ApiValidationError,
    opt_float,
    opt_int,
    opt_str,
    require_str,
)
from backend.services.search_index import SearchIndex, track_set_token

log = logging.getLogger(__name__)

DEFAULT_LIMIT = 50
MAX_LIMIT = 200
DEFAULT_OFFSET = 0
MAX_QUERY_LEN = 200
MAX_FOLDER_LEN = 1024
DEFAULT_STEER_K = 5
MAX_STEER_K = 25
MAX_STEER_PATH_LEN = 1024
# Keep whole-library rankings for recent distinct queries so switching A → B → A
# reuses the scored order as well as the cached query vector.
RANKED_CACHE_MAX = 8


def _normalize_folder_prefix(raw: str) -> str:
    """Normalise a virtual folder prefix and reject malformed paths.

    Mirrors the frontend ``HoverTarget`` folder-prefix semantics: ``""`` is the
    whole library, and ``a/b`` matches tracks whose relative path starts with
    ``a/b/``. Leading/trailing slashes are ignored; empty path components, ``.``
    and ``..`` are rejected so a client cannot smuggle an ambiguous prefix.
    """
    folder = raw.strip().strip("/")
    if folder in ("", "."):
        return ""
    parts = folder.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ApiValidationError("field 'folder' must be a valid folder path")
    if "\\" in folder:
        raise ApiValidationError("field 'folder' must be a valid folder path")
    return folder


def _path_in_folder(path: str, folder: str) -> bool:
    """True when *path* sits directly in *folder* or one of its subfolders."""
    return folder == "" or path.startswith(folder + "/")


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


def create_api_search_blueprint(
    *,
    clap_mod: Any,
    feature_cache: Any,
    embedding_version: int,
    build_track_infos_fn: Callable[[str, bool], list[dict[str, Any]]],
    track_infos_cached: Callable[[str, bool, str], list[dict[str, Any]]] | None = None,
    library_mtime_signature: Callable[[str, bool], str] | None = None,
    search_index: SearchIndex | None = None,
    axis_directions: AxisDirections | None = None,
    caption_cache: CaptionEmbeddingCache | None = None,
) -> Blueprint:
    bp = Blueprint("api_search", __name__)
    index = search_index if search_index is not None else SearchIndex()
    if caption_cache is None:
        caption_cache = (
            axis_directions.caption_cache
            if axis_directions is not None
            else CaptionEmbeddingCache()
        )
    steer_axes = axis_directions or AxisDirections(caption_cache=caption_cache)
    # Bounded LRU of recent ranked queries, so paging through one search does not
    # re-encode or re-score the library, and switching back to a recent query is
    # cheap as well.
    ranked_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()

    def _text_checkpoint_identity() -> str:
        """Current text-tower identity; ranks computed by another tower never hit."""
        getter = getattr(caption_cache, "checkpoint_identity", None)
        if callable(getter):
            return str(getter())
        from backend.embeddings import allmusiccaps

        return allmusiccaps.text_checkpoint_identity()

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

    def _search_index_key(key_track: str) -> tuple[int, int, str]:
        """Invalidation key shared by search and steer index reads."""
        return (embedding_version, _write_epoch(), key_track)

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

    def _seed_vector(fingerprint: str) -> np.ndarray | None:
        """Pooled AllMusicCaps row for one track, falling back to segment mean."""
        rows = feature_cache.get_all("clap", [fingerprint], version=embedding_version)
        row = rows.get(fingerprint)
        if row is not None and getattr(row, "size", 0):
            return np.asarray(row, dtype=np.float32).reshape(-1)
        segments = feature_cache.get_all(
            "clap_segments", [fingerprint], version=embedding_version
        )
        seg = segments.get(fingerprint)
        if seg is None or not getattr(seg, "size", 0):
            return None
        mat = np.asarray(seg, dtype=np.float32)
        return mat.reshape(-1) if mat.ndim == 1 else mat.mean(axis=0)

    @bp.route("/api/search")
    def api_search():
        query = require_str(request.args, "q", max_len=MAX_QUERY_LEN).strip()
        limit = opt_int(request.args, "limit", DEFAULT_LIMIT, lo=1, hi=MAX_LIMIT)
        offset = opt_int(request.args, "offset", DEFAULT_OFFSET, lo=0)
        folder = _normalize_folder_prefix(
            opt_str(request.args, "folder", "", max_len=MAX_FOLDER_LEN)
        )
        assert limit is not None  # a default was supplied
        assert offset is not None
        # Never load the model from a request: ``--no-clap`` must stay a no-op.
        if not clap_mod.is_model_ready():
            error = clap_mod.load_error() or "AllMusicCaps model is still loading — try again shortly"
            return jsonify({"ok": False, "error": error}), 503

        infos, key_track = _infos_and_token()
        key = _search_index_key(key_track)
        cache_key = (key, _text_checkpoint_identity(), query)
        hit = ranked_cache.get(cache_key)
        if hit is not None:
            ranked_cache.move_to_end(cache_key)
            data = hit["data"]
            scores = hit["scores"]
            sections = hit["sections"]
            order = hit["order"]
        else:
            query_vec = caption_cache.vector(
                query, clap_mod.generate_text_embeddings
            )
            if query_vec is None:
                return jsonify({"ok": False, "error": "AllMusicCaps text encoder unavailable"}), 503

            dim = int(np.asarray(query_vec).reshape(-1).size)
            data = index.lookup(key)
            if data is None:
                tracks = _build_entries(infos, dim)
                data = index.build(key, tracks)

            scores, sections = data.score_tracks(query_vec)
            order = np.argsort(-scores, kind="stable")
            ranked_cache[cache_key] = {
                "data": data,
                "scores": scores,
                "sections": sections,
                "order": order,
            }
            while len(ranked_cache) > RANKED_CACHE_MAX:
                ranked_cache.popitem(last=False)
        # Folder scope narrows the ranked candidate list before pagination (and
        # therefore before limit/offset), so a scoped page never spends its limit
        # on out-of-folder tracks. The whole-library scores stay cached so query
        # switches between folders reuse one text encode and one scoring pass.
        if folder:
            scoped_order = np.asarray(
                [i for i in order if _path_in_folder(data.paths[int(i)], folder)],
                dtype=np.intp,
            )
        else:
            scoped_order = order
        searched = int(scoped_order.size)
        results = []
        for i in scoped_order[offset : offset + limit]:
            idx = int(i)
            sec = sections[idx]
            results.append(
                {
                    "path": data.paths[idx],
                    "score": float(scores[idx]),
                    "section": float(sec) if np.isfinite(sec) else None,
                }
            )
        return jsonify({
            "ok": True,
            "query": query,
            "folder": folder,
            "results": results,
            "offset": offset,
            "limit": limit,
            "total": searched,
            "searched": searched,
            "total_tracks": len(infos),
        })

    @bp.route("/api/tracks/steer")
    def api_tracks_steer():
        path = require_str(
            request.args, "path", max_len=MAX_STEER_PATH_LEN
        ).strip()
        toward = opt_str(
            request.args, "toward", "", max_len=MAX_QUERY_LEN
        ).strip()
        away = opt_str(
            request.args, "away", "", max_len=MAX_QUERY_LEN
        ).strip() or None
        if away and not toward:
            raise ApiValidationError(
                "field 'toward' must not be empty when 'away' is set"
            )
        alpha = opt_float(
            request.args,
            "alpha",
            DEFAULT_STEER_ALPHA,
            lo=0.0,
            hi=MAX_STEER_ALPHA,
        )
        assert alpha is not None  # a default was supplied
        k = opt_int(request.args, "k", DEFAULT_STEER_K, lo=1, hi=MAX_STEER_K)
        assert k is not None  # a default was supplied

        # Never load the model from a request: ``--no-clap`` must stay a no-op.
        if not clap_mod.is_model_ready():
            error = (
                clap_mod.load_error()
                or "AllMusicCaps model is still loading — try again shortly"
            )
            return jsonify({"ok": False, "error": error}), 503

        infos, key_track = _infos_and_token()
        seed_info = next((t for t in infos if t.get("path") == path), None)
        if seed_info is None:
            return jsonify({"ok": False, "error": "Unknown track"}), 404
        fp = seed_info.get("fingerprint")
        if not isinstance(fp, str) or not fp:
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "This track has no cached AllMusicCaps embedding",
                    }
                ),
                404,
            )
        seed_vec = _seed_vector(fp)
        if seed_vec is None:
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "This track has no cached AllMusicCaps embedding",
                    }
                ),
                404,
            )

        dirs = steer_axes.directions(clap_mod.generate_text_embeddings)
        if dirs is None:
            return (
                jsonify(
                    {"ok": False, "error": "AllMusicCaps text encoder unavailable"}
                ),
                503,
            )
        stability = None
        if any(axis.pos in TEMPORAL_POLES for axis in steer_axes.axes):
            stacks = feature_cache.get_all("clap_segments", [fp], version=embedding_version)
            stability = track_stability([fp], stacks, seed_vec.size)[0]
        suggestions = suggest_steers(
            seed_vec, dirs, steer_axes.axes, MAX_STEER_SUGGESTIONS, stability
        )

        results: list[dict[str, Any]] = []
        n_tracks = 0
        if toward:
            match = match_axis(steer_axes.axes, toward, away)
            temporal = None
            if match is not None:
                axis_index, sign = match
                direction = sign * dirs[axis_index]
                pole = steer_axes.axes[axis_index].pos
                if pole in TEMPORAL_POLES:
                    temporal = TEMPORAL_POLES.index(pole)
            else:
                direction = text_direction(
                    clap_mod.generate_text_embeddings,
                    toward,
                    away,
                    caption_cache=caption_cache,
                )
            if direction is None:
                return (
                    jsonify(
                        {
                            "ok": False,
                            "error": "AllMusicCaps text encoder unavailable",
                        }
                    ),
                    503,
                )
            query_vec = steer_vector(seed_vec, direction, alpha)
            if query_vec is None:
                return (
                    jsonify(
                        {
                            "ok": False,
                            "error": "AllMusicCaps embeddings are incompatible",
                        }
                    ),
                    503,
                )
            dim = int(seed_vec.size)
            key = _search_index_key(key_track)
            data = index.lookup(key)
            if data is None:
                tracks = _build_entries(infos, dim)
                data = index.build(key, tracks)
            n_tracks = data.n_tracks
            scores, sections = data.score_tracks(query_vec)
            if temporal is not None and alpha and n_tracks:
                # A text vector describes one excerpt. Rank change across the
                # track by nudging seed similarity on complete stacks only.
                counts = np.diff(np.append(data.starts, len(data.matrix)))
                tracks = np.flatnonzero(counts == 3)
                rows = data.starts[tracks, None] + np.arange(3)
                values = np.empty(len(rows), dtype=np.float32)
                for start in range(0, len(rows), 512):
                    batch = slice(start, start + 512)
                    values[batch] = segment_zscores(data.matrix[rows[batch]])[:, temporal]
                valid = np.isfinite(values) & data.valid[rows].all(axis=1)
                selected = tracks[valid]
                base, positions = data.score_tracks(seed_vec)
                adjustment = sign * alpha * 0.08 * values[valid].clip(-2, 2)
                scores[selected] = base[selected] + adjustment
                sections[selected] = positions[selected]
            order = np.argsort(-scores, kind="stable")
            for i in order:
                idx = int(i)
                if data.paths[idx] == path:
                    continue
                sec = sections[idx]
                results.append(
                    {
                        "path": data.paths[idx],
                        "score": float(scores[idx]),
                        "section": float(sec) if np.isfinite(sec) else None,
                    }
                )
                if len(results) >= k:
                    break

        return jsonify(
            {
                "ok": True,
                "path": path,
                "toward": toward,
                "away": away,
                "alpha": alpha,
                "suggestions": suggestions,
                "results": results,
                "n_tracks": n_tracks,
            }
        )

    return bp
