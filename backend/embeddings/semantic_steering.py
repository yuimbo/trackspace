"""Directional semantic steering in the AllMusicCaps embedding space.

A seed track's audio embedding is nudged along a text direction with
``q' = unit(seed + alpha * direction)`` and ranked through the same best-segment
cosine index as semantic search. Suggestions pick a few high-signal contrastive
axes the track currently leans away from, so the inspector can offer concrete
directions such as "More bright" or "More organic" without the user guessing
prompt wording.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .clap_describe import AXES, Axis, CaptionEmbeddingCache, coordinates
from .linalg_utils import l2_normalize

DEFAULT_STEER_ALPHA = 0.5
MAX_STEER_ALPHA = 1.0
MAX_STEER_SUGGESTIONS = 4


def match_axis(
    axes: Sequence[Axis],
    toward: str,
    away: str | None,
) -> tuple[int, int] | None:
    """Resolve a suggestion or exact pole name against the calibrated contrasts."""
    target = toward.strip().casefold().removesuffix(" music")
    source = away.strip().casefold().removesuffix(" music") if away else None
    for i, axis in enumerate(axes):
        if target == axis.pos and source in (None, axis.neg):
            return i, 1
        if target == axis.neg and source in (None, axis.pos):
            return i, -1
    return None


def text_direction(
    embed_fn: Callable[[list[str]], np.ndarray | None],
    toward: str,
    away: str | None = None,
    *,
    caption_cache: CaptionEmbeddingCache | None = None,
) -> np.ndarray | None:
    """Unit direction for a free-text steer.

    With an ``away`` prompt the direction is the contrast between the two text
    embeddings; with only ``toward`` the text embedding itself is the direction.
    When *caption_cache* is supplied, prompts resolve through it so repeated or
    axis-overlapping wording reuses cached unit vectors.
    """
    if not away and toward.casefold() in ("fast", "slow"):
        toward = f"{toward.casefold()} tempo"
    texts = [toward] + ([away] if away else [])
    if caption_cache is not None:
        mat = caption_cache.matrix(texts, embed_fn)
        if mat is None:
            return None
    else:
        vecs = embed_fn(texts)
        if vecs is None:
            return None
        mat = np.asarray(vecs, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[0] != len(texts) or mat.shape[1] == 0:
            return None
    if not np.all(np.isfinite(mat)):
        return None
    units = l2_normalize(mat)
    if away:
        diff = units[0] - units[1]
        if not np.any(np.isfinite(diff)):
            return None
        return l2_normalize(diff.reshape(1, -1))[0]
    return units[0]


def steer_vector(
    seed_vec: np.ndarray, direction: np.ndarray, alpha: float
) -> np.ndarray | None:
    """Return ``unit(seed + alpha * direction)``, or ``None`` on shape mismatch."""
    seed = np.asarray(seed_vec, dtype=np.float32).reshape(-1)
    d = np.asarray(direction, dtype=np.float32).reshape(-1)
    if seed.size == 0 or d.size != seed.size:
        return None
    if not (np.all(np.isfinite(seed)) and np.all(np.isfinite(d))):
        return None
    seed_u = l2_normalize(seed.reshape(1, -1))[0]
    d_u = l2_normalize(d.reshape(1, -1))[0]
    return l2_normalize((seed_u + float(alpha) * d_u).reshape(1, -1))[0]


def suggest_steers(
    audio_vec: np.ndarray,
    directions: np.ndarray,
    axes: Sequence[Axis] = AXES,
    limit: int = MAX_STEER_SUGGESTIONS,
    stability: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Suggest moving away from the track's strongest leans, one per category.

    Uses the calibrated contrastive axes (same directions as the coordinate
    readout). The target is the pole opposite the track's current lean, keeping
    suggestions diverse by taking at most one axis per category.
    """
    coords = coordinates(audio_vec, directions, axes, limit=len(axes), stability=stability)
    if not coords:
        return []
    by_label = {ax.label: ax for ax in axes}
    out: list[dict[str, Any]] = []
    seen_categories: set[str] = set()
    for c in coords:
        ax = by_label.get(c["axis"])
        if ax is None or ax.category in seen_categories:
            continue
        seen_categories.add(ax.category)
        pole = c["pole"]
        target = ax.neg if pole == ax.pos else ax.pos
        out.append(
            {
                "id": ax.label,
                "label": f"More {target}",
                "toward": f"{target} music",
                "away": f"{pole} music",
                "axis": ax.label,
                "category": ax.category,
            }
        )
        if len(out) >= limit:
            break
    return out
