"""Zero-shot text descriptions for one track from its cached CLAP audio embedding.

Read-only over ``FeatureCache``: only the requested path is resolved (via the track
cache), and the audio vector is the pooled ``clap`` row the layout/search use. Tracks
cached before the pooled row existed fall back to the mean of their ``clap_segments``
rows. A track with neither is a 404, not a re-encode. Single-track phrases and
non-structural axes score the cached per-segment vectors and keep the best segment
(with its ``section`` fraction); the pooled vector is the fallback when segments are
missing, and multi-track selection centroids stay pooled. Single-track phrase ranking
also contrasts against the pooled vectors of the track's nearest map neighbours (same
``SimilarityIndex`` as ``/api/tracks/similar``) and picks diverse facets/directions.

The candidate bank is the built-in ``PROMPT_BANK`` plus the library's cluster style
labels (``Library`` facet) and optional user-supplied ``phrases`` (``Custom`` facet,
accepted as repeated GET query args or an optional POST field).
``clap_describe.PromptBankCache`` caches assembled matrices per distinct prompt tuple
and text embeddings per caption (both bounded LRUs), so phrase edits encode only new
captions; the request thread only scores the cached matrix. That scoring needs no
accelerator, and the caption encoding runs under ``clap.inference_lock`` inside
``generate_text_embeddings`` — the same serialisation the search route uses, so this
adds no new concurrency risk.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
from flask import Blueprint, jsonify, request

from backend.embeddings.clap_describe import (
    TEMPORAL_POLES,
    track_stability,
    AxisDirections,
    CaptionEmbeddingCache,
    PromptBank,
    PromptBankCache,
    centroid_vector,
    cluster_name_candidates,
    coordinates,
    merge_prompts,
    rank_descriptions,
)
from backend.services.request_validation import (
    ApiValidationError,
    opt_int,
    opt_str_list,
    parse_json_body,
    require_str,
    require_str_list,
)

log = logging.getLogger(__name__)

DEFAULT_LIMIT = 8
MAX_LIMIT = 20
DEFAULT_COORDINATES = 6
MAX_COORDINATES = 12
MAX_PATH_LEN = 1024
MAX_SELECTION_PATHS = 20000
MAX_CUSTOM_PHRASES = 32
MAX_PHRASE_LEN = 80
#: Cosine floor for a phrase to be worth showing. Below this the match is noise,
#: so the list is short rather than padded; the top phrase is always kept, so a
#: track with only weak matches still shows its best one.
MIN_SIMILARITY = 0.35


def _audio_vectors(
    feature_cache: Any, fps: list[str], version: int
) -> dict[str, np.ndarray]:
    """Pooled CLAP vectors for *fps*, falling back to each track's segment mean."""
    wanted = list(dict.fromkeys(fp for fp in fps if fp))
    if not wanted:
        return {}
    pooled = feature_cache.get_all("clap", wanted, version=version)
    out: dict[str, np.ndarray] = {}
    missing: list[str] = []
    for fp in wanted:
        row = pooled.get(fp)
        if row is not None and getattr(row, "size", 0):
            out[fp] = np.asarray(row, dtype=np.float32).reshape(-1)
        else:
            missing.append(fp)
    if missing:
        segments = feature_cache.get_all("clap_segments", missing, version=version)
        for fp in missing:
            seg = segments.get(fp)
            if seg is not None and getattr(seg, "size", 0):
                mat = np.asarray(seg, dtype=np.float32)
                out[fp] = mat.reshape(-1) if mat.ndim == 1 else mat.mean(axis=0)
    return out


def _validated_phrases(values: list[Any]) -> list[str]:
    """Trim, bound and dedupe user-supplied description phrases."""
    if len(values) > MAX_CUSTOM_PHRASES:
        raise ApiValidationError(
            f"field 'phrases' has too many items (max {MAX_CUSTOM_PHRASES})"
        )
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            raise ApiValidationError("field 'phrases' must be a list of strings")
        text = value.strip()
        if len(text) > MAX_PHRASE_LEN:
            raise ApiValidationError(
                f"field 'phrases' item is too long (max {MAX_PHRASE_LEN})"
            )
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def create_api_describe_blueprint(
    *,
    clap_mod: Any,
    feature_cache: Any,
    embedding_version: int,
    resolve_virtual_path: Callable[[str], str],
    cached_read_all: Callable[[str], dict[str, Any]],
    bank: PromptBank | None = None,
    axis_directions: AxisDirections | None = None,
    clusters: Any = None,
    prompt_cache: PromptBankCache | None = None,
    caption_cache: CaptionEmbeddingCache | None = None,
    neighbor_paths_fn: Callable[[str], list[str]] | None = None,
) -> Blueprint:
    bp = Blueprint("api_describe", __name__)
    prompt_bank = bank or PromptBank()
    if caption_cache is None:
        caption_cache = (
            prompt_cache.caption_cache
            if prompt_cache is not None
            else CaptionEmbeddingCache()
        )
    bank_cache = prompt_cache or PromptBankCache(
        prompt_bank, caption_cache=caption_cache
    )
    axes = axis_directions or AxisDirections(caption_cache=caption_cache)

    def _neighbor_vectors(
        path: str, own_fp: str, dim: int
    ) -> np.ndarray | None:
        """Pooled CLAP vectors for the track's nearest map neighbours, or ``None``."""
        if neighbor_paths_fn is None or not path:
            return None
        try:
            paths = neighbor_paths_fn(path)
        except Exception:
            log.debug("Describe neighbour lookup failed for %s", path, exc_info=True)
            return None
        fps: list[str] = []
        for neighbor in paths:
            if not isinstance(neighbor, str) or not neighbor:
                continue
            try:
                abs_path = resolve_virtual_path(neighbor)
                info = cached_read_all(abs_path) if abs_path else {}
            except Exception:
                info = {}
            fp = info.get("fingerprint")
            if isinstance(fp, str) and fp and fp != own_fp:
                fps.append(fp)
        if not fps:
            return None
        vectors = _audio_vectors(feature_cache, fps, embedding_version)
        rows = [
            vec
            for vec in vectors.values()
            if vec.size == dim
            and np.all(np.isfinite(vec))
            and float(np.linalg.norm(vec)) > 0
        ]
        if not rows:
            return None
        return np.stack(rows)

    @bp.route("/api/tracks/describe", methods=["GET", "POST"])
    def api_describe():
        selection = request.method == "POST"
        paths: list[str] = []
        custom_phrases: list[str] = []
        if selection:
            data = parse_json_body()
            raw_paths = require_str_list(
                data, "paths", max_items=MAX_SELECTION_PATHS
            )
            for p in raw_paths:
                if len(p) > MAX_PATH_LEN:
                    raise ApiValidationError(
                        f"field 'paths' item is too long (max {MAX_PATH_LEN})"
                    )
            paths = list(dict.fromkeys(p.strip() for p in raw_paths if p.strip()))
            if not paths:
                raise ApiValidationError("field 'paths' must not be empty")
            custom_phrases = _validated_phrases(
                opt_str_list(data, "phrases", max_items=MAX_CUSTOM_PHRASES)
            )
            limit = opt_int(data, "limit", DEFAULT_LIMIT, lo=1, hi=MAX_LIMIT)
            path = ""
        else:
            path = require_str(request.args, "path", max_len=MAX_PATH_LEN).strip()
            custom_phrases = _validated_phrases(request.args.getlist("phrases"))
            limit = opt_int(request.args, "limit", DEFAULT_LIMIT, lo=1, hi=MAX_LIMIT)
            paths = [path]
        assert limit is not None  # a default was supplied

        # Never load the model from a request: ``--no-clap`` must stay a no-op.
        if not clap_mod.is_model_ready():
            error = (
                clap_mod.load_error()
                or "AllMusicCaps model is still loading — try again shortly"
            )
            return jsonify({"ok": False, "error": error}), 503

        cluster_result = clusters.get() if clusters is not None else None
        prompts = merge_prompts(
            prompt_bank.prompts,
            library_names=cluster_name_candidates(cluster_result),
            custom_phrases=custom_phrases,
        )

        fps: list[str] = []
        for p in paths:
            try:
                abs_path = resolve_virtual_path(p)
                info = cached_read_all(abs_path) if abs_path else {}
            except Exception:
                info = {}
            fp = info.get("fingerprint")
            if isinstance(fp, str) and fp:
                fps.append(fp)
        vectors = _audio_vectors(feature_cache, fps, embedding_version)

        if selection:
            ordered = [vectors[fp] for fp in dict.fromkeys(fps) if fp in vectors]
            if not ordered:
                return jsonify(
                    {
                        "ok": True,
                        "results": [],
                        "coordinates": [],
                        "described": 0,
                        "total_tracks": len(paths),
                        "n_descriptions": len(prompts),
                    }
                )
            audio = centroid_vector(ordered)
        else:
            fp = fps[0] if fps else None
            if fp is None:
                return jsonify({"ok": False, "error": "Unknown track"}), 404
            audio = vectors.get(fp)
            if audio is None:
                return (
                    jsonify(
                        {
                            "ok": False,
                            "error": "This track has no cached AllMusicCaps embedding",
                        }
                    ),
                    404,
                )

        # One track's phrases and non-structural axes localize onto its best
        # segment; a multi-track selection is a centroid summary and stays pooled.
        seg_vecs = None
        seg_pos = None
        if not selection:
            seg_map = feature_cache.get_all(
                "clap_segments", [fp], version=embedding_version
            )
            seg = seg_map.get(fp)
            if seg is not None and getattr(seg, "size", 0):
                seg_vecs = np.asarray(seg, dtype=np.float32)
                try:
                    pos_map = feature_cache.get_all(
                        "clap_segment_pos", [fp], version=embedding_version
                    )
                except KeyError:
                    pos_map = {}
                seg_pos = pos_map.get(fp)

        matrix = bank_cache.matrix(prompts, clap_mod.generate_text_embeddings)
        if matrix is None:
            return jsonify({"ok": False, "error": "AllMusicCaps text encoder unavailable"}), 503

        neighbor_vecs = (
            None
            if selection
            else _neighbor_vectors(path, fp or "", int(np.asarray(audio).size))
        )
        results = rank_descriptions(
            audio,
            matrix,
            prompts,
            limit,
            segments=seg_vecs,
            positions=seg_pos,
            neighbors=neighbor_vecs,
            min_similarity=MIN_SIMILARITY,
        )
        dirs = axes.directions(clap_mod.generate_text_embeddings)
        stability = None
        if dirs is not None and any(axis.pos in TEMPORAL_POLES for axis in axes.axes):
            if selection:
                usable = list(dict.fromkeys(fp for fp in fps if fp in vectors))
                segments = feature_cache.get_all(
                    "clap_segments", usable, version=embedding_version
                )
                values = track_stability(usable, segments, dirs.shape[1])
            else:
                stacks = {fp: seg_vecs} if seg_vecs is not None else {}
                values = track_stability([fp], stacks, dirs.shape[1])
            complete = values[np.isfinite(values).all(axis=1)]
            if len(complete):
                stability = complete.mean(axis=0)
        coords = (
            coordinates(
                audio,
                dirs,
                axes.axes,
                DEFAULT_COORDINATES,
                stability,
                segments=seg_vecs,
                positions=seg_pos,
            )
            if dirs is not None
            else []
        )
        body: dict[str, Any] = {
            "ok": True,
            "results": results,
            "coordinates": coords,
            "n_descriptions": len(prompts),
        }
        if selection:
            body["described"] = len(ordered)
            body["total_tracks"] = len(paths)
        else:
            body["path"] = path
        return jsonify(body)

    return bp
