"""Cached, vectorised cosine index over the cached CLAP segment vectors.

``/api/search`` ranks every cached track against a CLAP text query. Reading the
``clap_segments`` / ``clap_segment_pos`` / ``clap`` rows from SQLite and looping
per track in Python decoded tens of MB per query (~100–400 ms at 15k tracks).
This index stacks the L2-normalised segment rows once into a contiguous float32
matrix, keyed on :data:`SearchIndex.key` (CLAP embedding version, the
``FeatureCache`` write epoch, and the library signature / track set). Scoring is
one ``matrix @ q`` plus a per-track maximum, with the winning segment's centre
position kept for the ``section`` field.

Semantics match :func:`backend.routes.api_search._score_entries` exactly: each
track scores on its best-matching segment (pooled-mean fallback for tracks
without segments), absent segments (NaN position) never win, and ties keep the
input (path-sorted) order. The index is read-only over ``FeatureCache`` and holds
a single bounded entry (``MAX_CACHED_ELEMENTS``); thread-safe for request threads.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np

from backend.embeddings.linalg_utils import l2_normalize

log = logging.getLogger(__name__)

#: Refuse to cache a matrix larger than this (float32 elements ≈ 4 bytes each).
MAX_CACHED_ELEMENTS = 120_000_000  # ~480 MB


def track_set_token(infos: Sequence[dict[str, Any]]) -> str:
    """Stable token for the ordered ``(path, fingerprint)`` track set."""
    h = hashlib.sha256()
    for t in infos:
        h.update(str(t.get("path", "")).encode("utf-8", errors="replace"))
        h.update(b"\0")
        h.update(str(t.get("fingerprint") or "").encode("utf-8", errors="replace"))
        h.update(b"\0")
    return h.hexdigest()


class SearchIndexData:
    """Immutable scored stack for one key: segments grouped by track."""

    __slots__ = (
        "paths",
        "matrix",
        "starts",
        "owner",
        "positions",
        "valid",
        "n_tracks",
    )

    def __init__(
        self,
        *,
        paths: list[str],
        matrix: np.ndarray,
        starts: np.ndarray,
        owner: np.ndarray,
        positions: np.ndarray,
        valid: np.ndarray,
    ) -> None:
        self.paths = paths
        self.matrix = matrix  # (n_rows, dim) float32, row-L2-normalised
        self.starts = starts  # (n_tracks,) int32
        self.owner = owner  # (n_rows,) int32
        self.positions = positions  # (n_rows,) float32, NaN when absent
        self.valid = valid  # (n_rows,) bool; False = absent (NaN) segment
        self.n_tracks = len(paths)

    def score_tracks(self, query_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return per-track ``(scores, sections)`` in path order.

        *sections* is NaN where the track has no winning segment position
        (pooled fallback or absent segment). Ties keep the first segment, as
        ``np.argmax`` did in the per-track path.
        """
        if self.n_tracks == 0:
            empty = np.empty(0, dtype=np.float32)
            return empty, empty
        q = l2_normalize(
            np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        )[0]
        scores = self.matrix @ q
        if not self.valid.all():
            scores = np.where(self.valid, scores, -np.inf)
        best = np.maximum.reduceat(scores, self.starts)
        rows = np.arange(scores.shape[0], dtype=np.int64)
        candidates = np.where(scores == best[self.owner], rows, scores.shape[0])
        best_row = np.minimum.reduceat(candidates, self.starts)
        # Non-finite scores (NaN vectors) match no maximum; fall back to the
        # track's first segment so the lookup stays in bounds.
        best_row = np.where(best_row < scores.shape[0], best_row, self.starts)
        positions = self.positions[best_row]
        sections = np.where(np.isfinite(positions), positions, np.nan)
        return best.astype(np.float32, copy=False), sections.astype(
            np.float32, copy=False
        )

    def rank(self, query_vec: np.ndarray, limit: int) -> list[dict[str, Any]]:
        """Top-*limit* hits sorted by descending score, ties in path order."""
        if self.n_tracks == 0:
            return []
        scores, sections = self.score_tracks(query_vec)
        order = np.argsort(-scores, kind="stable")
        out: list[dict[str, Any]] = []
        for i in order[:limit]:
            idx = int(i)
            sec = sections[idx]
            out.append(
                {
                    "path": self.paths[idx],
                    "score": float(scores[idx]),
                    "section": float(sec) if np.isfinite(sec) else None,
                }
            )
        return out


class SearchIndex:
    """Last-built search index, keyed and bounded like ``SimilarityIndex``."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._key: tuple[Any, ...] | None = None
        self._data: SearchIndexData | None = None

    def lookup(self, key: tuple[Any, ...]) -> SearchIndexData | None:
        with self._lock:
            if self._data is not None and self._key == key:
                return self._data
        return None

    def build(
        self,
        key: tuple[Any, ...],
        entries: Sequence[tuple[str, np.ndarray, np.ndarray | None]],
    ) -> SearchIndexData:
        """Stack, normalise and cache *entries* (already filtered to hits)."""
        paths: list[str] = []
        rows: list[np.ndarray] = []
        starts: list[int] = []
        counts: list[int] = []
        positions_parts: list[np.ndarray] = []
        valid_parts: list[np.ndarray] = []
        row = 0
        for path, vectors, pos_in in entries:
            m = np.asarray(vectors, dtype=np.float32)
            if m.ndim == 1:
                m = m.reshape(1, -1)
            n = m.shape[0]
            if n == 0:
                continue
            paths.append(path)
            starts.append(row)
            counts.append(n)
            row += n
            rows.append(l2_normalize(m))
            pos = np.full(n, np.nan, dtype=np.float32)
            valid = np.ones(n, dtype=bool)
            if pos_in is not None:
                p = np.asarray(pos_in, dtype=np.float32).reshape(-1)
                if p.size == n:
                    finite = np.isfinite(p)
                    pos = np.where(finite, p, np.nan).astype(np.float32)
                    valid = finite
            positions_parts.append(pos)
            valid_parts.append(valid)

        if rows:
            matrix = np.concatenate(rows, axis=0)
            positions = np.concatenate(positions_parts)
            valid = np.concatenate(valid_parts)
        else:
            matrix = np.empty((0, 0), dtype=np.float32)
            positions = np.empty(0, dtype=np.float32)
            valid = np.empty(0, dtype=bool)
        starts_arr = np.asarray(starts, dtype=np.int32)
        owner = np.repeat(
            np.arange(len(paths), dtype=np.int32), np.asarray(counts, dtype=np.int32)
        )
        data = SearchIndexData(
            paths=paths,
            matrix=matrix,
            starts=starts_arr,
            owner=owner,
            positions=positions,
            valid=valid,
        )
        if matrix.size <= MAX_CACHED_ELEMENTS:
            with self._lock:
                self._key = key
                self._data = data
        else:
            log.info(
                "Search index: %d elements exceeds cache cap %d; scoring uncached",
                matrix.size,
                MAX_CACHED_ELEMENTS,
            )
        return data


def landmark_token(
    infos: Sequence[dict[str, Any]], version: int
) -> str | None:
    """Cache token for the field landmark sample (all fingerprinted infos)."""
    fps = [t.get("fingerprint") for t in infos if t.get("fingerprint")]
    if not fps:
        return None
    return hashlib.sha256(
        ("\n".join(sorted(fps)) + f"|{version}").encode()
    ).hexdigest()
