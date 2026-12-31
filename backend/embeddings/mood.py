"""Fixed AllMusicCaps mood coordinates from the same semantic contrasts as descriptions."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.special import ndtr

from .clap_describe import AXES, TEMPORAL_POLES, Axis, track_stability

# Axis.neg captions (euphoric, energetic) point right and up. Keep the calibrated
# reference fixed across library changes and scope edits, as in clap_describe.
MOOD_AXES = tuple(
    next(axis for axis in AXES if axis.pos == pole)
    for pole in ("melancholic", "loungy")
)


def mood_coordinates(
    audio: np.ndarray,
    directions: np.ndarray,
    axes: Sequence[Axis] = MOOD_AXES,
    stability: np.ndarray | None = None,
) -> np.ndarray:
    """Return one pair of reference percentiles per pooled embedding."""
    norms = np.linalg.norm(audio, axis=1, keepdims=True)
    scores = (audio / np.maximum(norms, 1e-9)) @ directions.T
    means = np.array([a.mean for a in axes])
    scales = np.array([a.std for a in axes])
    z = (scores - means) / scales
    if stability is not None:
        for i, axis in enumerate(axes):
            if axis.pos in TEMPORAL_POLES:
                values = stability[:, TEMPORAL_POLES.index(axis.pos)]
                z[:, i] = np.where(np.isfinite(values), values, z[:, i])
    return ndtr(-z)


def mood_positions(infos, vectors, directions, axes: Sequence[Axis] = MOOD_AXES, segments=None):
    """Preserve duplicate paths; skip missing, zero, malformed and non-finite rows."""
    rows = []
    paths = []
    fps = []
    for track in infos:
        vec = vectors.get(track.get("fingerprint"))
        if vec is not None and vec.shape == (directions.shape[1],):
            fps.append(track["fingerprint"])
            paths.append(track["path"])
            rows.append(vec)
    if not rows:
        return []
    audio = np.stack(rows)
    valid = np.isfinite(audio).all(axis=1) & np.any(audio != 0, axis=1)
    stability = None
    if segments:
        stability = track_stability(fps, segments, directions.shape[1])[valid]
    xy = mood_coordinates(audio[valid], directions, axes, stability)
    return [
        {"path": paths[i], "x": float(x), "y": float(y)}
        for i, (x, y) in zip(np.flatnonzero(valid), xy, strict=True)
    ]
