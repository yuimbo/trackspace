"""Offline fusion of pooled and per-excerpt MERT evidence with a DSP key.

Fit the combination on inner artist groups only. A shared binary classifier
scores each of the 24 possible keys, learning which sources to trust without
learning that a particular tonic is common in the collection.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import normalize

from backend.embeddings.mert_layers import MERT_LAYER_BLOCKS

from backend.key_predictions import FUSED_FILENAME as FILENAME, FUSION_VERSION as VERSION

DIM = 1024
MAX_EXCERPTS = 3


def decode_l4(blob: bytes | None) -> np.ndarray:
    """Extract L4 from the float16 (excerpt, block, channel) stack."""
    stride = 2 * len(MERT_LAYER_BLOCKS) * DIM
    if not blob or len(blob) % stride or len(blob) > MAX_EXCERPTS * stride:
        return np.empty((0, DIM), np.float32)
    rows = np.frombuffer(blob, np.float16).reshape(-1, len(MERT_LAYER_BLOCKS), DIM)
    l4 = rows[:, MERT_LAYER_BLOCKS.index(4)].astype(np.float32)
    return l4[np.isfinite(l4).all(axis=1) & l4.any(axis=1)]


def evidence(model, x, excerpts, dsp):
    """Produce one candidate row per track and key, independent of tags."""
    pooled = model.predict_proba(normalize(x))
    valid = excerpts.any(axis=2)
    per = np.zeros((*valid.shape, 24))
    if valid.any():
        per[valid] = model.predict_proba(normalize(excerpts[valid]))
    count = valid.sum(axis=1, keepdims=True)
    mean = per.sum(axis=1) / count.clip(min=1)
    peak = per.max(axis=1)
    low = np.where(valid[:, :, None], per, 1).min(axis=1)
    for arr in (mean, peak, low):
        arr[count[:, 0] == 0] = pooled[count[:, 0] == 0]

    candidate = np.arange(24)[None, :]
    measured = dsp[:, None]
    same_mode = candidate // 12 == measured // 12
    fifth = same_mode & np.isin((candidate - measured) % 12, [1, 11])
    relative = ((candidate - 3 * (candidate >= 12)
                 - measured + 3 * (measured >= 12)) % 12 == 0)
    return np.stack([
        pooled, np.log(pooled + 1e-8), mean, np.log(mean + 1e-8), peak, low,
        measured == candidate, fifth, (measured >= 0) & relative & ~same_mode,
        (measured >= 0) & ((candidate - measured) % 12 == 0) & ~same_mode,
    ], axis=-1)


def predict(x, y, dsp, groups, excerpts, train, test, fit):
    """Train a pooled classifier and an artist-held-out evidence combiner."""
    identified = train[groups[train] != ""]
    if np.unique(groups[identified]).size < 2:
        raise ValueError("Fusion requires multiple named artists for calibration")
    inner, calibration = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=17)
                              .split(identified, groups=groups[identified]))
    inner, calibration = identified[inner], identified[calibration]
    model = fit(x[inner], y[inner])
    rows = evidence(model, x[calibration], excerpts[calibration], dsp[calibration])
    correct = y[calibration, None] == np.arange(24)
    combiner = LogisticRegression(alpha=.1, max_iter=500)
    combiner.fit(rows.reshape(-1, rows.shape[-1]), correct.ravel())

    model = fit(x[train], y[train])
    rows = evidence(model, x[test], excerpts[test], dsp[test])
    confidence = combiner.predict_proba(rows.reshape(-1, rows.shape[-1]))[:, 1].reshape(-1, 24)
    return normalize(confidence, norm="l1")
