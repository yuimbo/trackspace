"""Hierarchical k-means layout prototype for high-dimensional content embeddings.

This is an *offline/experimental* projection method, not the production default.
It builds a deterministic recursive k-means tree in the reduced feature space,
lays out the coarsest cluster centroids, expands every child level around its
parent with bounded seeded jitter (optionally pulled toward cross-parent
affinities), and finishes with a short full-data t-SNE pass over PCA coordinates
to smooth seams.

The module is independent of recipes, caches and the production projection
backend. Heavy libraries (scikit-learn, openTSNE) are imported lazily.
"""

from __future__ import annotations

import inspect
import logging
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

#: Starting hierarchy geometry. These are prototype defaults, not a frozen
#: production contract; benchmark runs should report the actual values.
DEFAULT_TOP_K = 32
DEFAULT_BRANCHING = 4
DEFAULT_LEAF_SIZE = 24
DEFAULT_KNN = 15
DEFAULT_ALPHA = 0.8
DEFAULT_BETA = 0.15
DEFAULT_COARSE_ITERS = (100, 100)
DEFAULT_LEVEL_ITERS = (30, 0)
DEFAULT_FINAL_ITERS = (100, 100)

#: Below this, a recursion of small clusters is not useful; direct t-SNE is
#: cheaper and behaves better than a hierarchy of one-point leaves.
MIN_HIERARCHY_POINTS = 12


@dataclass
class HierarchyTree:
    """Deterministic recursive k-means hierarchy over *reduced* rows.

    Node ids are contiguous creation order. ``parent[i]`` is the parent node id
    (``-1`` for level-0 clusters); ``level_nodes[l]`` holds the node ids at depth
    ``l``; ``leaf_of_point[i]`` is the terminal node containing row ``i`` and
    ``top_of_point[i]`` its level-0 cluster id. ``members[i]`` is the row-index
    array owned by node ``i``.
    """

    centroids: np.ndarray
    masses: np.ndarray
    parent: np.ndarray
    levels: np.ndarray
    level_nodes: list[np.ndarray]
    leaf_of_point: np.ndarray
    top_of_point: np.ndarray
    leaf_nodes: np.ndarray
    members: list[np.ndarray]

    @property
    def n_nodes(self) -> int:
        return int(self.centroids.shape[0])


@dataclass
class HierarchyLayoutResult:
    """Coordinates, stage timings and the tree used for one prototype fit."""

    coords: np.ndarray
    timings: dict[str, float]
    tree: HierarchyTree | None
    embedding: object | None = None


def _hash01(ids: np.ndarray, salt: float, seed: int) -> np.ndarray:
    idx = np.asarray(ids, dtype=np.float64)
    h = np.sin((idx + 1.0) * (salt + float(seed) * 1e-4)) * 43758.5453
    return h - np.floor(h)


def seeded_unit_disk(ids: np.ndarray, *, seed: int) -> np.ndarray:
    """Deterministic 2-D unit-disk samples for stable ids.

    Uses a vectorised trigonometric hash rather than one RNG per row so adding
    unrelated rows does not change existing ids' jitter. Output shape is
    ``(len(ids), 2)`` with radii in ``[0, 1]`` and angles uniform.
    """
    h1 = _hash01(ids, 12.9898, seed)
    h2 = _hash01(ids, 78.233, seed)
    radius = np.sqrt(h1)
    angle = 2.0 * math.pi * h2
    return np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)


def seeded_unit_ball(ids: np.ndarray, dims: int, *, seed: int) -> np.ndarray:
    """Deterministic isotropic unit-ball jitter for 2-D or 3-D layouts."""
    if int(dims) == 2:
        return seeded_unit_disk(ids, seed=seed)
    if int(dims) != 3:
        raise ValueError("hierarchical layout currently supports 2-D or 3-D")
    # Uniform directions on the sphere + radius ** (1/3) gives a uniform ball.
    z = 2.0 * _hash01(ids, 12.9898, seed) - 1.0
    phi = 2.0 * math.pi * _hash01(ids, 78.233, seed)
    radial = np.cbrt(_hash01(ids, 45.164, seed))
    rxy = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return radial[:, None] * np.stack(
        [rxy * np.cos(phi), rxy * np.sin(phi), z], axis=1
    )


def build_kmeans_tree(
    reduced: np.ndarray,
    *,
    top_k: int = DEFAULT_TOP_K,
    branching: int = DEFAULT_BRANCHING,
    leaf_size: int = DEFAULT_LEAF_SIZE,
    seed: int = 42,
    max_depth: int = 8,
    n_jobs: int | None = None,
) -> HierarchyTree:
    """Build a recursive k-means tree over *reduced* rows.

    The root splits into at most ``top_k`` level-0 clusters; each cluster larger
    than ``leaf_size`` splits further into ``branching`` children until every
    leaf fits ``leaf_size`` (or ``max_depth`` is reached). Every point belongs to
    exactly one leaf and exactly one level-0 cluster.
    """
    x = np.asarray(reduced, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("reduced must be a non-empty 2-D array")
    n = int(x.shape[0])
    top_k = max(1, min(int(top_k), n))

    from sklearn.cluster import KMeans  # lazy — heavy import

    # KMeans dropped n_jobs in newer scikit-learn; pass it only when supported
    # and otherwise keep the deterministic single-process Lloyd config.
    supports_n_jobs = "n_jobs" in inspect.signature(KMeans).parameters

    def fit_kmeans(data: np.ndarray, k: int, random_state: int) -> np.ndarray:
        kwargs: dict[str, Any] = {
            "n_clusters": k,
            "n_init": 4,
            "random_state": int(random_state),
            "algorithm": "lloyd",
        }
        if n_jobs is not None and supports_n_jobs:
            kwargs["n_jobs"] = int(n_jobs)
        return KMeans(**kwargs).fit_predict(data)

    centroids: list[np.ndarray] = []
    masses: list[float] = []
    parent: list[int] = []
    levels: list[int] = []
    members: list[np.ndarray] = []
    children: list[int] = []

    def add_node(
        member_idx: np.ndarray, parent_id: int, level: int
    ) -> int:
        node_id = len(centroids)
        centroids.append(x[member_idx].mean(axis=0).astype(np.float32))
        masses.append(float(len(member_idx)))
        parent.append(int(parent_id))
        levels.append(int(level))
        members.append(member_idx.astype(np.int64, copy=False))
        children.append(0)
        if parent_id >= 0:
            children[parent_id] += 1
        return node_id

    def split(member_idx: np.ndarray, parent_id: int, level: int, k: int) -> None:
        if len(member_idx) < 2 or level > max_depth or k < 2:
            return
        # At level 0, a small dataset still gets its top split; later levels
        # stop once clusters fit the leaf budget.
        if level > 0 and len(member_idx) <= leaf_size:
            return
        k = min(int(k), len(member_idx))
        if k < 2:
            return
        labels = fit_kmeans(x[member_idx], k, int(seed) + level * 97)
        for c in range(k):
            child = member_idx[labels == c]
            if len(child) == 0:
                continue
            child_id = add_node(child, parent_id, level)
            split(child, child_id, level + 1, branching)

    # Effective top-level count: when n is small, do not create more top
    # clusters than roughly one per leaf-size worth of points.
    eff_top_k = min(top_k, max(2, int(math.ceil(n / max(1, int(leaf_size))))))
    # Add the level-0 nodes inside split by first creating them directly.
    if n <= leaf_size or n < 2:
        # Single-node tree; layout_hierarchical falls back for this case.
        add_node(np.arange(n, dtype=np.int64), -1, 0)
    else:
        labels = fit_kmeans(x, eff_top_k, int(seed))
        for c in range(eff_top_k):
            member = np.flatnonzero(labels == c)
            if len(member) == 0:
                continue
            node_id = add_node(member, -1, 0)
            split(member, node_id, 1, branching)

    level_arr = np.asarray(levels, dtype=np.int32)
    level_nodes = [
        np.flatnonzero(level_arr == lv).astype(np.int64)
        for lv in range(int(level_arr.max()) + 1)
    ] if len(level_arr) else []
    parent_arr = np.asarray(parent, dtype=np.int64)
    child_counts = np.asarray(children, dtype=np.int64)
    leaf_nodes = np.flatnonzero(child_counts == 0).astype(np.int64)

    leaf_of_point = np.full(n, -1, dtype=np.int64)
    for node_id in leaf_nodes:
        leaf_of_point[members[int(node_id)]] = node_id
    if (leaf_of_point < 0).any():
        raise ValueError("hierarchy tree left some rows without a leaf")
    top_of_point = np.full(n, -1, dtype=np.int64)
    for node_id in level_nodes[0]:
        top_of_point[members[int(node_id)]] = node_id
    if (top_of_point < 0).any():
        raise ValueError("hierarchy tree left some rows without a top cluster")

    return HierarchyTree(
        centroids=np.stack(centroids, axis=0).astype(np.float32),
        masses=np.asarray(masses, dtype=np.float64),
        parent=parent_arr,
        levels=level_arr,
        level_nodes=level_nodes,
        leaf_of_point=leaf_of_point,
        top_of_point=top_of_point,
        leaf_nodes=leaf_nodes,
        members=members,
    )


def _bounded_spread(parent_coords: np.ndarray, parent_masses: np.ndarray) -> np.ndarray:
    """Initial sibling radius per parent, bounded by nearby parent spacing."""
    coords = np.asarray(parent_coords, dtype=np.float64)
    masses = np.asarray(parent_masses, dtype=np.float64)
    p = int(coords.shape[0])
    if p == 0:
        return np.empty(0, dtype=np.float64)
    if p == 1:
        spacing = np.ones(1, dtype=np.float64)
        med_spacing = 1.0
    else:
        dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
        dmat[dmat < 1e-9] = np.inf
        kp = min(6, p - 1)
        near = np.sort(dmat, axis=1)[:, :kp]
        finite = near[np.isfinite(near)]
        med_spacing = float(np.median(finite)) if finite.size else 1.0
        if med_spacing <= 1e-9:
            med_spacing = 1.0
        row_spacing = np.empty(p, dtype=np.float64)
        for i in range(p):
            vals = near[i][np.isfinite(near[i])]
            row_spacing[i] = float(np.median(vals)) if vals.size else med_spacing
        spacing = row_spacing
    med_mass = float(np.median(masses)) if masses.size and np.median(masses) > 0 else 1.0
    mass_scale = np.clip(np.sqrt(np.maximum(masses, 1.0) / med_mass), 0.5, 2.0)
    radii = 0.3 * spacing * mass_scale
    return np.clip(radii, 0.05 * med_spacing, 1.0 * med_spacing)


def _knn_neighbors(
    features: np.ndarray, k: int, n_jobs: int
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest non-self neighbours of every row: ``(distances, indices)``."""
    m = int(features.shape[0])
    if m <= 1:
        return np.empty((m, 0), dtype=np.float64), np.empty((m, 0), dtype=np.int64)
    k = min(int(k), m - 1)
    if k < 1:
        return np.empty((m, 0), dtype=np.float64), np.empty((m, 0), dtype=np.int64)
    from sklearn.neighbors import NearestNeighbors  # lazy

    nn = NearestNeighbors(
        n_neighbors=min(k + 1, m), n_jobs=n_jobs, metric="euclidean"
    ).fit(features)
    dist, ind = nn.kneighbors(features)
    # Stable sort moves self (True) to the end; keep the first k non-self rows.
    order = np.argsort(ind == np.arange(m)[:, None], axis=1, kind="stable")
    ind = np.take_along_axis(ind, order, axis=1)[:, :k]
    dist = np.take_along_axis(dist, order, axis=1)[:, :k]
    return np.asarray(dist, dtype=np.float64), np.asarray(ind, dtype=np.int64)


def expand_level(
    features: np.ndarray,
    parent_coords: np.ndarray,
    parent_masses: np.ndarray,
    parent_of_item: np.ndarray,
    item_ids: np.ndarray,
    item_masses: np.ndarray | None = None,
    *,
    seed: int = 42,
    n_jobs: int = -1,
    guidance: bool = True,
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
    knn_k: int = DEFAULT_KNN,
) -> np.ndarray:
    """Initialize child rows around their parent coordinates.

    With ``guidance=True`` each child gets an affinity pull from its kNN
    neighbours in other parent groups, clipped to twice the parent radius;
    ``guidance=False`` uses only the seeded jitter. Sibling offsets are
    mass-centered around each parent and shrink uniformly if their largest
    radius exceeds that parent's bounded spread. Singleton children stay on
    their parent coordinate.
    """
    feats = np.asarray(features, dtype=np.float32)
    pcoords = np.asarray(parent_coords, dtype=np.float64)
    pmasses = np.asarray(parent_masses, dtype=np.float64)
    parent_of_item = np.asarray(parent_of_item, dtype=np.int64)
    item_ids = np.asarray(item_ids)
    m = int(feats.shape[0])
    dims = int(pcoords.shape[1])
    if dims not in (2, 3):
        raise ValueError("expand_level supports 2-D or 3-D layouts")
    if m == 0:
        return np.empty((0, dims), dtype=np.float32)
    if item_masses is None:
        item_masses = np.ones(m, dtype=np.float64)
    imasses = np.asarray(item_masses, dtype=np.float64)
    radii = _bounded_spread(pcoords, pmasses)

    if guidance and m > 1:
        dist, neighbors = _knn_neighbors(feats, knn_k, n_jobs)
        if neighbors.shape[1] > 0:
            weights = 1.0 / np.maximum(dist, 1e-6)
            pa = parent_of_item[:, None]
            pb = parent_of_item[neighbors]
            diff = pcoords[pb] - pcoords[pa]
            norms = np.linalg.norm(diff, axis=2, keepdims=True)
            limit = 2.0 * radii[parent_of_item][:, None, None]
            diff = diff * np.minimum(1.0, limit / np.maximum(norms, 1e-9))
            total = weights.sum(axis=1, keepdims=True)
            mask = (pb != pa)[:, :, None]
            pull = (weights[:, :, None] * diff * mask).sum(axis=1)
            pull = pull / np.maximum(total, 1e-9)
        else:
            pull = np.zeros((m, dims), dtype=np.float64)
    else:
        pull = np.zeros((m, dims), dtype=np.float64)

    unit = seeded_unit_ball(item_ids, dims, seed=seed)
    offset = (
        float(alpha) * pull
        + (float(beta) * radii[parent_of_item])[:, None] * unit
    )
    out = np.zeros((m, dims), dtype=np.float64)
    for p in np.unique(parent_of_item):
        idx = np.flatnonzero(parent_of_item == p)
        if idx.size <= 1:
            out[idx] = pcoords[p]
            continue
        offs = offset[idx]
        mm = np.maximum(imasses[idx], 0.0)
        if mm.sum() > 0:
            mean = (offs * mm[:, None]).sum(axis=0) / mm.sum()
        else:
            mean = offs.mean(axis=0)
        offs = offs - mean
        max_norm = float(np.linalg.norm(offs, axis=1).max())
        if max_norm > radii[p] and max_norm > 0:
            offs = offs * (radii[p] / max_norm)
        out[idx] = pcoords[p] + offs
    return out.astype(np.float32)


def _pca_coords(features: np.ndarray, dims: int) -> np.ndarray:
    from sklearn.decomposition import PCA  # lazy

    n, f = features.shape
    k = max(1, min(int(dims), n - 1, f - 1)) if n > 1 else 1
    if n <= 1:
        return np.zeros((n, dims), dtype=np.float32)
    coords = np.asarray(PCA(n_components=k).fit_transform(features), dtype=np.float32)
    if coords.shape[1] < dims:
        coords = np.pad(coords, ((0, 0), (0, dims - coords.shape[1])))
    return coords


def _fit_natively(
    features: np.ndarray,
    init: np.ndarray | None,
    *,
    n_iter: int,
    early_iter: int,
    dims: int,
    seed: int,
    n_jobs: int,
    perplexity: float,
    late_exaggeration: float | None = None,
    negative_gradient_method: str | None = None,
) -> tuple[object | None, np.ndarray]:
    """Run one openTSNE fit and return ``(embedding_or_none, coords)``.

    ``negative_gradient_method`` overrides the production auto rule (FFT from
    ``OPENTSNE_FFT_MIN_ROWS`` in 2-D, Barnes-Hut otherwise) for benchmark
    controls; ``None`` keeps the production default.
    """
    if int(n_iter) <= 0 and int(early_iter) <= 0:
        coords = (
            np.asarray(init, dtype=np.float32)
            if init is not None
            else _pca_coords(features, dims)
        )
        return None, coords
    n = int(len(features))
    if n <= 3:
        # openTSNE's affinity cannot be built meaningfully at this size.
        coords = (
            np.asarray(init, dtype=np.float32)
            if init is not None
            else _pca_coords(features, dims)
        )
        return None, coords
    from openTSNE import TSNE  # lazy — heavy import

    from .multilevel_tsne import scale_initialization
    from .projection_config import OPENTSNE_FFT_MIN_ROWS

    if dims == 3 and negative_gradient_method not in (None, "bh"):
        raise ValueError("3-D t-SNE is Barnes-Hut only")
    if negative_gradient_method is not None:
        method = negative_gradient_method
    else:
        method = "fft" if dims == 2 and n >= OPENTSNE_FFT_MIN_ROWS else "bh"

    safe_perp = min(
        float(perplexity),
        max(1.0, (float(n) - 1.0) / 3.0 - 1e-6),
    )
    kwargs: dict[str, Any] = {
        "n_components": int(dims),
        "perplexity": float(safe_perp),
        "random_state": int(seed),
        "n_jobs": int(n_jobs),
        "verbose": False,
        "n_iter": int(n_iter),
        "early_exaggeration_iter": int(early_iter),
        "negative_gradient_method": method,
    }
    if late_exaggeration is not None:
        kwargs["exaggeration"] = float(late_exaggeration)
        kwargs["early_exaggeration"] = 12
    if init is None:
        fit_init: str | np.ndarray = "random" if n <= dims else "pca"
    else:
        fit_init = scale_initialization(init)
    emb = TSNE(**kwargs).fit(features, initialization=fit_init)
    return emb, np.asarray(emb, dtype=np.float32)


def _fit_embedding(
    features: np.ndarray,
    init: np.ndarray | None,
    *,
    n_iter: int,
    early_iter: int,
    dims: int,
    seed: int,
    n_jobs: int,
    perplexity: float,
    late_exaggeration: float | None = None,
    negative_gradient_method: str | None = None,
) -> np.ndarray:
    """One openTSNE fit from an optional custom initialization (coords only)."""
    _emb, coords = _fit_natively(
        features,
        init,
        n_iter=n_iter,
        early_iter=early_iter,
        dims=dims,
        seed=seed,
        n_jobs=n_jobs,
        perplexity=perplexity,
        late_exaggeration=late_exaggeration,
        negative_gradient_method=negative_gradient_method,
    )
    return coords


def layout_hierarchical(
    reduced: np.ndarray,
    *,
    dims: int = 2,
    guidance: bool = True,
    top_k: int = DEFAULT_TOP_K,
    branching: int = DEFAULT_BRANCHING,
    leaf_size: int = DEFAULT_LEAF_SIZE,
    coarse_iters: tuple[int, int] = DEFAULT_COARSE_ITERS,
    level_iters: tuple[int, int] = DEFAULT_LEVEL_ITERS,
    final_iters: tuple[int, int] = DEFAULT_FINAL_ITERS,
    final_exaggeration: float | None = 1.25,
    final_perplexity: float | None = None,
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
    knn_k: int = DEFAULT_KNN,
    seed: int = 42,
    n_jobs: int = -1,
    negative_gradient_method: str | None = None,
) -> HierarchyLayoutResult:
    """Lay out *reduced* rows using a recursive k-means hierarchy.

    The coarsest cluster centroids are laid out first, then every finer cluster
    level is initialized around its parent and refined with a short t-SNE pass.
    Individual rows are expanded around their leaf clusters and smoothed with the
    ``final_iters = (normal, early)`` full-data fit. ``final_perplexity`` overrides
    the production final-perplexity rule when set. ``negative_gradient_method``
    forces one openTSNE gradient engine on every pass (benchmark controls); ``None``
    keeps the size-dependent production rule.
    """
    if dims not in (2, 3):
        raise ValueError("hierarchical layout supports 2-D or 3-D")
    if dims == 3 and negative_gradient_method not in (None, "bh"):
        raise ValueError("3-D t-SNE is Barnes-Hut only")
    x = np.asarray(reduced, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("reduced must be a 2-D array")
    n = int(x.shape[0])
    dims = int(dims)
    t_start = time.perf_counter()
    from .projection_config import (
        MAIN_TSNE_PERPLEXITY_CAP,
        MAIN_TSNE_PERPLEXITY_FLOOR,
    )

    default_perp = min(
        MAIN_TSNE_PERPLEXITY_CAP,
        max(MAIN_TSNE_PERPLEXITY_FLOOR, (n - 1) / 3.0),
    )
    final_perp = (
        default_perp if final_perplexity is None else float(final_perplexity)
    )

    if n < MIN_HIERARCHY_POINTS or n <= int(leaf_size):
        t0 = time.perf_counter()
        emb, coords = _fit_natively(
            x,
            None,
            n_iter=int(final_iters[0]),
            early_iter=int(final_iters[1]),
            dims=dims,
            seed=seed,
            n_jobs=n_jobs,
            perplexity=final_perp,
            late_exaggeration=final_exaggeration,
            negative_gradient_method=negative_gradient_method,
        )
        dt = time.perf_counter() - t0
        return HierarchyLayoutResult(
            coords=np.asarray(coords, dtype=np.float32),
            timings={"tsne_final": dt, "total": time.perf_counter() - t_start},
            tree=None,
            embedding=emb,
        )

    t0 = time.perf_counter()
    tree = build_kmeans_tree(
        x,
        top_k=top_k,
        branching=branching,
        leaf_size=leaf_size,
        seed=seed,
        n_jobs=n_jobs,
    )
    timings: dict[str, float] = {"hierarchy_build": time.perf_counter() - t0}

    coords_by_node = np.zeros((tree.n_nodes, dims), dtype=np.float32)
    level0 = tree.level_nodes[0]
    c0 = tree.centroids[level0]
    t0 = time.perf_counter()
    coords0 = _fit_embedding(
        c0,
        None,
        n_iter=int(coarse_iters[0]),
        early_iter=int(coarse_iters[1]),
        dims=dims,
        seed=seed,
        n_jobs=n_jobs,
        perplexity=min(30.0, max(1.0, (len(c0) - 1) / 3.0)),
        late_exaggeration=None,
        negative_gradient_method=negative_gradient_method,
    )
    timings["coarse"] = time.perf_counter() - t0
    coords_by_node[level0] = coords0

    t_expand = 0.0
    for lv in range(1, len(tree.level_nodes)):
        child_ids = tree.level_nodes[lv]
        prev_ids = tree.level_nodes[lv - 1]
        parent_ids = tree.parent[child_ids]
        # Parent nodes live in the previous level and prev_ids is sorted.
        parent_pos = np.searchsorted(prev_ids, parent_ids)
        if not np.array_equal(prev_ids[parent_pos], parent_ids):
            raise ValueError("hierarchy parent is not in the previous level")
        pcoords = coords_by_node[prev_ids]
        pmasses = tree.masses[prev_ids]
        t0 = time.perf_counter()
        expanded = expand_level(
            tree.centroids[child_ids],
            pcoords,
            pmasses,
            parent_pos,
            child_ids,
            tree.masses[child_ids],
            seed=seed + lv * 1000,
            n_jobs=n_jobs,
            guidance=guidance,
            alpha=alpha,
            beta=beta,
            knn_k=knn_k,
        )
        t_expand += time.perf_counter() - t0
        t0 = time.perf_counter()
        child_coords = _fit_embedding(
            tree.centroids[child_ids],
            expanded,
            n_iter=int(level_iters[0]),
            early_iter=int(level_iters[1]),
            dims=dims,
            seed=seed,
            n_jobs=n_jobs,
            perplexity=min(30.0, max(1.0, (len(child_ids) - 1) / 3.0)),
            late_exaggeration=None,
            negative_gradient_method=negative_gradient_method,
        )
        timings[f"level{lv}"] = time.perf_counter() - t0
        coords_by_node[child_ids] = child_coords

    leaf_nodes = tree.leaf_nodes
    leaf_pos = np.searchsorted(leaf_nodes, tree.leaf_of_point)
    # leaf_of_point values are the leaf node ids; leaf_nodes is sorted.
    if not np.array_equal(leaf_nodes[leaf_pos], tree.leaf_of_point):
        raise ValueError("leaf mapping is inconsistent with leaf_nodes")
    t0 = time.perf_counter()
    point_init = expand_level(
        x,
        coords_by_node[leaf_nodes],
        tree.masses[leaf_nodes],
        leaf_pos,
        np.arange(n, dtype=np.int64),
        np.ones(n, dtype=np.float64),
        seed=seed + 9999,
        n_jobs=n_jobs,
        guidance=guidance,
        alpha=alpha,
        beta=beta,
        knn_k=knn_k,
    )
    tf_expand = time.perf_counter() - t0
    t_expand += tf_expand
    timings["expand"] = t_expand
    timings["expand_final"] = tf_expand

    t0 = time.perf_counter()
    final_emb, coords = _fit_natively(
        x,
        point_init,
        n_iter=int(final_iters[0]),
        early_iter=int(final_iters[1]),
        dims=dims,
        seed=seed,
        n_jobs=n_jobs,
        perplexity=final_perp,
        late_exaggeration=final_exaggeration,
        negative_gradient_method=negative_gradient_method,
    )
    timings["tsne_final"] = time.perf_counter() - t0
    timings["total"] = time.perf_counter() - t_start
    if not np.isfinite(coords).all():
        raise ValueError("hierarchical layout produced non-finite coordinates")
    return HierarchyLayoutResult(
        coords=np.asarray(coords, dtype=np.float32),
        timings=timings,
        tree=tree,
        embedding=final_emb,
    )


def interpolate_landmark_coords(
    features: np.ndarray,
    landmark_idx: np.ndarray,
    landmark_coords: np.ndarray,
    *,
    k: int = 4,
    n_jobs: int = -1,
) -> np.ndarray:
    """Weighted kNN interpolation of landmark coordinates to all *features*."""
    from sklearn.neighbors import NearestNeighbors  # lazy

    feats = np.asarray(features, dtype=np.float32)
    lidx = np.asarray(landmark_idx, dtype=np.int64)
    lcoords = np.asarray(landmark_coords, dtype=np.float32)
    if len(lidx) == 0:
        raise ValueError("landmark_idx must not be empty")
    kk = min(int(k), len(lidx))
    nn = NearestNeighbors(n_neighbors=kk, n_jobs=n_jobs).fit(feats[lidx])
    dist, ind = nn.kneighbors(feats)
    weights = 1.0 / np.maximum(dist, 1e-6) ** 2
    weights = weights / weights.sum(axis=1, keepdims=True)
    out = (weights[:, :, None] * lcoords[ind]).sum(axis=1).astype(np.float32)
    out[lidx] = lcoords
    return out


# Convenience export for evaluation recipes and benchmarks.
HierarchicalLayout = HierarchyLayoutResult
