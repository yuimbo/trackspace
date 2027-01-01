"""Fidelity harness for a 2-D layout and its weight-conditioned extension.

The measures the projection's quality claims are scored against:

- :func:`neighbourhood_recall` — fraction of each point's high-dimensional *k*
  nearest neighbours still among its *k* layout neighbours (the primary local
  metric; t-SNE only promises local neighbourhoods).
- :func:`boundary_recall` — the same recovery split across a fixed partition
  (within / cross group).
- :func:`trustworthiness` — the standard Venna & Kaski / sklearn metric: layout
  neighbours that are *not* high-dimensional neighbours are penalised by their
  high-dimensional rank (catches false neighbours the recall metric ignores).
- :func:`near_duplicate_collapse` — tracks how near-duplicate pairs in the
  high-dimensional space fare in 2-D (do duplicates stay together, and how many
  points collapse onto another point?).
- :func:`weight_holdout_generalization` — scores a weight-conditioned map on
  *held-out weight combinations*, with a stationary-map control (a map that
  ignores weights is perfectly smooth and would pass derivative checks).
- :func:`derivative_correctness` — first-order residual of ``J·Δw`` against the
  *same frozen mapping* at decreasing step sizes; a correct derivative leaves a
  quadratic residual (second-order), unlike a refit finite difference.

Pure and dependency-light: the only heavy import (sklearn's ``NearestNeighbors``)
is lazy, so importing this module costs nothing. *sample* bounds the O(n log n)
or O(n²) neighbour search at library scale.

Reference numbers measured on the real library (combined lens, n=14,163, PCA-50,
recall@10): full scikit-learn fit 0.342, full openTSNE fit 0.360, openTSNE
*placed* points 0.313, subsample-50%-and-interpolate 0.259. See
``audio_pipeline.md`` → *Incremental t-SNE (openTSNE)*.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np


def _knn_indices(mat: np.ndarray, k: int, query_idx: np.ndarray) -> np.ndarray:
    """k nearest neighbours of each row of ``mat[query_idx]`` within ``mat``."""
    from sklearn.neighbors import NearestNeighbors  # lazy — heavy import

    nn = NearestNeighbors(n_neighbors=k + 1).fit(mat)
    return nn.kneighbors(mat[query_idx], return_distance=False)[:, 1:]


def _query_indices(n: int, sample: int | None, seed: int) -> np.ndarray:
    if sample is not None and 0 < int(sample) < n:
        return np.random.default_rng(seed).choice(n, int(sample), replace=False)
    return np.arange(n)


def neighbourhood_recall(
    high_dim: np.ndarray,
    low_dim: np.ndarray,
    *,
    k: int = 10,
    sample: int | None = None,
    seed: int = 42,
) -> float:
    """Fraction of each point's *k* high-dim neighbours kept in 2-D.

    *sample* bounds the O(n log n) neighbour search at library scale: it scores
    a random *sample* of points against the whole set. A missing, empty, or
    mismatched input returns ``0.0`` rather than raising — a layout without
    fidelity is a score of zero, never a crashed harness.
    """
    hi = np.asarray(high_dim, dtype=np.float32)
    lo = np.asarray(low_dim, dtype=np.float32)
    if hi.ndim != 2 or lo.ndim != 2 or hi.shape[0] != lo.shape[0]:
        return 0.0
    n = int(hi.shape[0])
    if n < 2:
        return 0.0
    k = max(1, min(int(k), n - 1))
    query_idx = _query_indices(n, sample, seed)
    a = _knn_indices(hi, k, query_idx)
    b = _knn_indices(lo, k, query_idx)
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)]))


def trustworthiness(
    high_dim: np.ndarray,
    low_dim: np.ndarray,
    *,
    k: int = 10,
    sample: int | None = None,
    seed: int = 42,
) -> float:
    """Venna & Kaski trustworthiness of *low_dim* against *high_dim*.

    For each scored query point, every layout neighbour that is not a
    high-dimensional neighbour is penalised by its rank in the high-dimensional
    ordering::

        T(k) = 1 - 2 / (Q·k·(2n - 3k - 1))
                 * sum_i sum_{j in N_low(i)} max(0, r(i, j) - k)

    where ``n`` is the full point count and ``Q`` the number of scored queries.
    With ``sample=None`` this is exactly ``sklearn.manifold.trustworthiness``
    (full queried set, ``n == Q``); ``sample`` scores a random subset of queries
    against the whole set, matching :func:`neighbourhood_recall`'s convention.
    ``k`` is clamped to keep the score in [0, 1]; malformed or empty input
    returns ``0.0``.
    """
    hi = np.asarray(high_dim, dtype=np.float64)
    lo = np.asarray(low_dim, dtype=np.float32)
    if hi.ndim != 2 or lo.ndim != 2 or hi.shape[0] != lo.shape[0]:
        return 0.0
    n = int(hi.shape[0])
    if n < 2:
        return 0.0
    if n == 2:
        # The standard denominator vanishes at n=2; k=1 is either kept or not.
        a = _knn_indices(hi.astype(np.float32), 1, np.arange(2))
        b = _knn_indices(lo, 1, np.arange(2))
        return float(np.mean([x[0] == y[0] for x, y in zip(a, b)]))
    # sklearn requires k < n / 2 to stay inside [0, 1].
    k = max(1, min(int(k), max(1, (n - 1) // 2)))
    query_idx = _query_indices(n, sample, seed)
    low_nn = _knn_indices(lo, k, query_idx)
    q = len(query_idx)
    # Ranks in the full high-dimensional ordering (1 = nearest, self excluded).
    hi_sq = (hi * hi).sum(axis=1)
    penalty = 0.0
    chunk = max(1, min(q, 64))
    for start in range(0, q, chunk):
        rows = query_idx[start:start + chunk]
        # Squared distances from these queries to every point.
        d2 = hi_sq[rows, None] + hi_sq[None, :] - 2.0 * (hi[rows] @ hi.T)
        for offset, row in enumerate(range(start, start + len(rows))):
            dist = d2[offset]
            dist[rows[offset]] = np.inf
            order = np.argsort(dist)
            rank = np.empty(n, dtype=np.int64)
            rank[order] = np.arange(1, n + 1)
            ranks = rank[low_nn[row]]
            penalty += float(np.maximum(0, ranks - k).sum())
    denom = q * k * (2.0 * n - 3.0 * k - 1.0)
    if denom <= 0:
        return 0.0
    score = 1.0 - penalty * (2.0 / denom)
    return float(min(1.0, max(0.0, score)))


def near_duplicate_collapse(
    high_dim: np.ndarray,
    low_dim: np.ndarray,
    *,
    threshold: float = 0.999,
    collapse_eps: float = 1e-4,
    sample: int | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Measure how high-dimensional near-duplicates behave in the 2-D layout.

    Two points are **near-duplicates** when the cosine similarity of their
    high-dimensional rows is at least *threshold* (default 0.999). A near-duplicate
    pair is **collapsed** when their 2-D distance is at most *collapse_eps*
    (default 1e-4, in the layout's coordinate units — the served map spans
    [0, 1] per axis). Returns:

    ``near_duplicate_pair_share``
        Fraction of scored point pairs that are high-dimensional near-duplicates.
    ``near_duplicate_track_share``
        Fraction of scored query tracks that have at least one near-duplicate.
    ``collapse_fraction``
        Of the near-duplicate pairs, the fraction that collapse in 2-D.
    ``collapsed_track_share``
        Fraction of scored tracks that share a 2-D position (within
        *collapse_eps*) with any other track — layout collapse independent of
        whether the pair was a high-dimensional near-duplicate.

    ``sample`` scores random query rows against the whole set (same convention as
    :func:`neighbourhood_recall`); malformed/empty input returns zeros.
    """
    zeros = {
        "near_duplicate_pair_share": 0.0,
        "near_duplicate_track_share": 0.0,
        "collapse_fraction": 0.0,
        "collapsed_track_share": 0.0,
    }
    hi = np.asarray(high_dim, dtype=np.float64)
    lo = np.asarray(low_dim, dtype=np.float64)
    if hi.ndim != 2 or lo.ndim != 2 or hi.shape[0] != lo.shape[0]:
        return zeros
    n = int(hi.shape[0])
    if n < 2:
        return zeros
    lo_query = np.asarray(lo, dtype=np.float32)
    query_idx = _query_indices(n, sample, seed)
    q = len(query_idx)
    norm = np.linalg.norm(hi, axis=1, keepdims=True)
    unit = hi / np.maximum(norm, 1e-12)

    near_pairs = 0
    near_tracks = 0
    collapsed_near = 0
    near_total_denom = q * (n - 1)
    chunk = max(1, min(q, 256))
    for start in range(0, q, chunk):
        rows = query_idx[start:start + chunk]
        sims = unit[rows] @ unit.T
        sims[np.arange(len(rows)), rows] = -np.inf
        mask = sims >= float(threshold)
        near_tracks += int(mask.any(axis=1).sum())
        ii, jj = np.nonzero(mask)
        near_pairs += int(ii.size)
        if ii.size:
            d = np.linalg.norm(lo[rows[ii]] - lo[jj], axis=1)
            collapsed_near += int((d <= float(collapse_eps)).sum())

    # Overall 2-D point collapse: nearest other point distance for each query.
    from sklearn.neighbors import NearestNeighbors  # lazy — heavy import

    nn = NearestNeighbors(n_neighbors=2).fit(lo_query)
    dist, _ = nn.kneighbors(lo_query[query_idx], return_distance=True)
    collapsed_tracks = int((dist[:, 1] <= float(collapse_eps)).sum())

    return {
        "near_duplicate_pair_share": (
            near_pairs / near_total_denom if near_total_denom else 0.0
        ),
        "near_duplicate_track_share": near_tracks / q if q else 0.0,
        "collapse_fraction": (
            collapsed_near / near_pairs if near_pairs else 0.0
        ),
        "collapsed_track_share": collapsed_tracks / q if q else 0.0,
    }


def _weighted_embedding(
    blocks: Mapping[str, np.ndarray], weights: Mapping[str, float]
) -> np.ndarray:
    """Concatenate source blocks scaled by ``sqrt(weight)``.

    This matches the production composite's additive squared distance:
    ``||x_i(w) - x_j(w)||² = sum_s w_s ||u_is - u_js||²``. Missing weights
    default to 1.0; negative weights are clamped to 0.
    """
    parts: list[np.ndarray] = []
    for s, block in blocks.items():
        arr = np.asarray(block, dtype=np.float32)
        scale = float(np.sqrt(max(float(weights.get(s, 1.0)), 0.0)))
        parts.append(arr * scale)
    if not parts:
        return np.empty((0, 0), dtype=np.float32)
    return np.concatenate(parts, axis=1)


def weight_holdout_generalization(
    blocks: Mapping[str, np.ndarray],
    surface: Callable[[dict[str, float]], np.ndarray],
    weights0: Mapping[str, float],
    holdout_weights: Sequence[Mapping[str, float]],
    *,
    k: int = 10,
    sample: int | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Score a weight-conditioned mapping on *held-out weight combinations*.

    *blocks* are unweighted per-source feature blocks (one row per track) and
    *surface(weights)* returns the map's coordinates at a weight vector — for
    example ``model.evaluate`` of the landmark extension. *weights0* is the
    weight vector the surface was fitted at; *holdout_weights* are other weight
    combinations that were not used to fit it. Each held-out combination builds
    the reference high-dimensional embedding from *blocks* (the same additive
    ``sqrt(w)`` metric) and scores :func:`neighbourhood_recall`.

    The stationary control maps every held-out combination to ``surface(weights0)``
    (a map that ignores weight changes). A stationary map is perfectly smooth and
    would pass derivative checks, but here its recall falls while a responsive
    surface keeps (or gains) neighbourhood fidelity:

    ``mean_recall`` / ``min_recall``
        The surface's recall across held-out combinations.
    ``stationary_recall``
        The same held-out references scored with the frozen ``weights0`` map.
    ``stationary_gain``
        ``mean_recall - stationary_recall`` (positive ⇒ the weight dependence
        actually helps).

    Malformed blocks or an empty holdout list returns zeros rather than raising,
    matching the other scoring helpers.
    """
    zeros = {
        "mean_recall": 0.0,
        "min_recall": 0.0,
        "stationary_recall": 0.0,
        "stationary_gain": 0.0,
    }
    if not blocks or not holdout_weights:
        return zeros
    shapes = [np.asarray(b).shape for b in blocks.values()]
    if any(len(sh) != 2 for sh in shapes):
        return zeros
    n = shapes[0][0]
    if n < 2 or any(sh[0] != n for sh in shapes):
        return zeros

    w0 = {s: float(v) for s, v in weights0.items()}
    stationary_coords = np.asarray(surface(w0), dtype=np.float32)
    recalls: list[float] = []
    stationary: list[float] = []
    for weights in holdout_weights:
        w = {s: float(v) for s, v in weights.items()}
        hi = _weighted_embedding(blocks, w)
        coords = np.asarray(surface(w), dtype=np.float32)
        recalls.append(
            neighbourhood_recall(hi, coords, k=k, sample=sample, seed=seed)
        )
        stationary.append(
            neighbourhood_recall(
                hi, stationary_coords, k=k, sample=sample, seed=seed
            )
        )
    mean_recall = float(np.mean(recalls))
    mean_stationary = float(np.mean(stationary))
    return {
        "mean_recall": mean_recall,
        "min_recall": float(np.min(recalls)),
        "stationary_recall": mean_stationary,
        "stationary_gain": mean_recall - mean_stationary,
    }


def derivative_correctness(
    evaluate: Callable[[dict[str, float]], np.ndarray],
    jacobian: (
        Callable[[dict[str, float]], Mapping[str, np.ndarray]]
        | Mapping[str, np.ndarray]
    ),
    weights: Mapping[str, float],
    *,
    direction: Mapping[str, float] | None = None,
    steps: Sequence[float] = (1e-1, 1e-2, 1e-3),
    seed: int = 42,
) -> dict[str, Any]:
    """Check ``J·Δw`` against the *same frozen mapping* at decreasing steps.

    *evaluate(weights)* returns the frozen mapping's coordinates and
    *jacobian(weights)* (or a precomputed mapping) returns per-source derivative
    fields ``source -> (N, dims)``. For each step ``h`` the first-order
    prediction around *weights* is ``evaluate(w) + sum_s J_s * h * direction_s``
    and the residual is ``max |evaluate(w + h·direction) - prediction|``.

    A correct derivative of a smooth nonlinear mapping has an O(h²) residual, so
    halving/tenfold-reducing the step shrinks the residual ~100× (observed order
    ≈ 2). Comparing against a refit of a different local optimum does not — the
    point is to differentiate the *same frozen* mapping.

    *direction* defaults to a seeded standard-normal vector over the jacobian's
    source keys. The caller should ensure ``weights + h·direction`` remains in
    the mapping's valid domain (e.g. non-negative weights). Returns
    ``{"steps": [...], "residuals": [...], "observed_order": float | None}``;
    *observed_order* is the log-log slope magnitude (``None`` when all residuals
    are zero or fewer than two positive steps exist).
    """
    w0 = {s: float(v) for s, v in weights.items()}
    jac = jacobian(w0) if callable(jacobian) else jacobian
    sources = list(jac.keys())
    if direction is None:
        rng = np.random.default_rng(seed)
        d = rng.normal(size=len(sources))
        dir_map = {s: float(d[i]) for i, s in enumerate(sources)}
    else:
        dir_map = {s: float(direction.get(s, 0.0)) for s in sources}
    base = np.asarray(evaluate(w0), dtype=np.float64)
    step_list = [float(h) for h in steps]
    residuals: list[float] = []
    for h in step_list:
        stepped = dict(w0)
        for s in sources:
            stepped[s] = w0.get(s, 0.0) + h * dir_map[s]
        # Preserve any weights not present in the jacobian; apply the direction
        # there only when the caller supplied an explicit full direction.
        if direction is not None:
            for s, v in w0.items():
                if s not in jac:
                    stepped[s] = v + h * float(direction.get(s, 0.0))
        pred = base.copy()
        for s in sources:
            pred += np.asarray(jac[s], dtype=np.float64) * (h * dir_map[s])
        actual = np.asarray(evaluate(stepped), dtype=np.float64)
        residuals.append(float(np.max(np.abs(actual - pred))))
    observed_order: float | None = None
    positive = [
        (h, r) for h, r in zip(step_list, residuals) if h > 0 and r > 0
    ]
    # Floating-point roundoff on an exact linear map should read as zero
    # residual, not as a log-log slope fitted to 1e-16 noise.
    if max(residuals, default=0.0) > 1e-12 and len(positive) >= 2:
        hs = np.log([p[0] for p in positive])
        rs = np.log([p[1] for p in positive])
        observed_order = float(np.polyfit(hs, rs, 1)[0])
    return {
        "steps": step_list,
        "residuals": residuals,
        "observed_order": observed_order,
    }


def boundary_recall(
    high_dim: np.ndarray,
    low_dim: np.ndarray,
    groups: np.ndarray,
    *,
    k: int = 10,
    sample: int | None = 256,
    seed: int = 42,
) -> dict[str, float]:
    """Neighbour recovery split across a fixed reference partition.

    Uses the same kNN definition as :func:`neighbourhood_recall` but separates
    native neighbours that share the query's group from those across a boundary.
    Each average excludes queries with an empty denominator; ``*_coverage`` is
    the fraction of sampled queries that contributed to that average.
    """
    hi = np.asarray(high_dim, dtype=np.float32)
    lo = np.asarray(low_dim, dtype=np.float32)
    grp = np.asarray(groups)
    if (
        hi.ndim != 2
        or lo.ndim != 2
        or hi.shape[0] != lo.shape[0]
        or grp.shape[0] != hi.shape[0]
    ):
        raise ValueError("high_dim, low_dim and groups must have the same row count")
    n = int(hi.shape[0])
    if n < 2:
        return {
            "overall_recall": 0.0,
            "within_recall": 0.0,
            "cross_recall": 0.0,
            "within_coverage": 0.0,
            "cross_coverage": 0.0,
            "cross_neighbor_share": 0.0,
        }
    k = max(1, min(int(k), n - 1))
    query_idx = _query_indices(n, sample, seed)
    a = _knn_indices(hi, k, query_idx)
    b = _knn_indices(lo, k, query_idx)
    overall: list[float] = []
    within: list[float] = []
    cross: list[float] = []
    within_native_total = 0
    cross_native_total = 0
    for row, q in enumerate(query_idx):
        native = a[row]
        mapped = set(int(x) for x in b[row])
        same = grp[native] == grp[q]
        different = ~same
        overall.append(len(set(int(x) for x in native) & mapped) / k)
        if same.any():
            within.append(
                sum(1 for x in native[same] if int(x) in mapped) / int(same.sum())
            )
            within_native_total += int(same.sum())
        if different.any():
            cross.append(
                sum(1 for x in native[different] if int(x) in mapped)
                / int(different.sum())
            )
            cross_native_total += int(different.sum())
    nq = len(query_idx)
    total_native = nq * k
    return {
        "overall_recall": float(np.mean(overall)) if overall else 0.0,
        "within_recall": float(np.mean(within)) if within else 0.0,
        "cross_recall": float(np.mean(cross)) if cross else 0.0,
        "within_coverage": len(within) / nq,
        "cross_coverage": len(cross) / nq,
        "cross_neighbor_share": (
            cross_native_total / total_native if total_native else 0.0
        ),
    }
