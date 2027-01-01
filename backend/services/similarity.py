"""Cosine similarity over the cached composite vectors.

The map, the clusters, and this index all describe the same weighted space: the
matrix is built with the same :func:`clustering.build_weighted_matrix` recipe
(frozen reference-calibrated per-source transform → ``sqrt(weight)``, plain
per-row L2 fallback), so "nearest" and "anti" mean what the user sees.
Read-only over ``FeatureCache`` — nothing re-runs an encoder — and the built
matrix is cached by ``(clustering revision, weights, library mtime, FeatureCache
write epoch)`` so a burst of inspect clicks pays the gather once while background
analysis writes still invalidate a stale matrix.

This is deliberately **not** an embedding source and never feeds projection or
clustering; it is an inspection aid.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np

from backend.embeddings.clustering import build_weighted_matrix
from backend.embeddings.linalg_utils import l2_normalize

log = logging.getLogger(__name__)

#: Refuse to hold a matrix larger than this (float32 elements ≈ 4 bytes each).
MAX_CACHED_ELEMENTS = 120_000_000  # ~480 MB
#: Row batch size for centroid accumulation / distance reads.
_CENTROID_BATCH = 512


def centroid_vector(matrix: np.ndarray, indices: list[int]) -> np.ndarray:
    """Mean vector of ``matrix[indices]``, accumulated in bounded batches.

    Shared by the selection centroid endpoint and multi-selection similarity so
    both rank against exactly the same mean vector.
    """
    center = np.zeros(matrix.shape[1], dtype=np.float64)
    for start in range(0, len(indices), _CENTROID_BATCH):
        center += matrix[indices[start:start + _CENTROID_BATCH]].sum(
            axis=0, dtype=np.float64
        )
    center /= len(indices)
    return center


def centroid_distances(
    matrix: np.ndarray, indices: list[int], center: np.ndarray
) -> np.ndarray:
    """Euclidean distances of ``matrix[indices]`` from *center*, batched."""
    return np.concatenate([
        np.linalg.norm(
            matrix[indices[start:start + _CENTROID_BATCH]] - center, axis=1
        )
        for start in range(0, len(indices), _CENTROID_BATCH)
    ])


class SimilarityIndex:
    """Lazily-built, keyed cosine index over the weighted composite vectors.

    The key is ``(clustering revision, source weights, library mtime signature,
    FeatureCache write epoch)``: a re-cluster, a weight change, a library change,
    or any background embedding write each invalidate the cached matrix. The key
    fully describes the matrix, so there is no time-based rebuild.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._key: tuple[Any, ...] | None = None
        self._paths: list[str] = []
        self._matrix: np.ndarray | None = None
        self._row: dict[str, int] = {}

    def lookup(
        self, key: tuple[Any, ...]
    ) -> tuple[list[str], np.ndarray, dict[str, int]] | None:
        """Return the cached index for *key*, or ``None`` when it must be rebuilt."""
        with self._lock:
            if self._matrix is not None and self._key == key:
                return self._paths, self._matrix, self._row
        return None

    def build(
        self,
        key: tuple[Any, ...],
        paths: list[str],
        blocks: dict[str, np.ndarray],
        weights: dict[str, float] | None,
        *,
        source_transforms: dict[str, Any] | None = None,
        source_present: dict[str, np.ndarray] | None = None,
    ) -> tuple[list[str], np.ndarray, dict[str, int]] | None:
        """Weight, normalise, and cache the matrix; ``None`` when unusable."""
        matrix, _used, _effective = build_weighted_matrix(
            blocks,
            weights,
            source_transforms=source_transforms,
            source_present=source_present,
        )
        if matrix.size == 0:
            log.info("Similarity index: no usable feature sources")
            return None
        if matrix.shape[0] != len(paths):
            log.warning(
                "Similarity index: %d rows for %d paths", matrix.shape[0], len(paths)
            )
            return None
        if matrix.size > MAX_CACHED_ELEMENTS:
            log.info("Similarity index: too large to cache (%d elements)", matrix.size)
            return None
        norm = l2_normalize(matrix, axis=1)
        row = {p: i for i, p in enumerate(paths)}
        with self._lock:
            self._key = key
            self._paths = list(paths)
            self._matrix = norm
            self._row = row
        return self._paths, self._matrix, self._row

    def rank(
        self,
        paths: list[str],
        matrix: np.ndarray,
        row: int,
        k: int,
        mode: str,
    ) -> list[dict[str, Any]]:
        """Rank other tracks by cosine similarity to row *row*.

        ``near`` returns the highest similarities, ``far`` the lowest (the
        "anti-track"); the queried row is always excluded, and ties keep
        path-sorted order because both sorts are stable.
        """
        scores = matrix @ matrix[row]
        order = (
            np.argsort(scores, kind="stable")
            if mode == "far"
            else np.argsort(-scores, kind="stable")
        )
        picks = [int(i) for i in order if int(i) != row][:k]
        return [{"path": paths[i], "score": float(scores[i])} for i in picks]

    def rank_centroid(
        self,
        paths: list[str],
        matrix: np.ndarray,
        indices: list[int],
        k: int,
        mode: str,
    ) -> list[dict[str, Any]]:
        """Rank tracks by cosine similarity to the centroid of *indices*.

        Uses the same mean vector and distance ordering as
        ``POST /api/tracks/centroid`` (unit rows: nearest Euclidean distance to
        the mean equals highest cosine with the mean direction). The selected
        rows themselves are excluded, mirroring ``rank`` excluding the query row.
        """
        center = centroid_vector(matrix, indices)
        norm = float(np.linalg.norm(center))
        direction = center / norm if norm > 0.0 else center
        scores = matrix @ direction
        order = (
            np.argsort(scores, kind="stable")
            if mode == "far"
            else np.argsort(-scores, kind="stable")
        )
        excluded = {int(i) for i in indices}
        picks = [int(i) for i in order if int(i) not in excluded][:k]
        return [{"path": paths[i], "score": float(scores[i])} for i in picks]
