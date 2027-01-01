"""Microgenre clustering: weighted block distance → cosine kNN graph → Leiden.

Implements sections 5, 6 and 8 of the microgenre attack plan. Three decisions
here are deliberate and easy to get wrong, so they are spelled out:

**Cluster in feature space, never in UMAP/t-SNE space.** 2-D projections
distort global geometry; they are for *looking at*, not for grouping by. The
pipeline is ``features → weighted blocks → PCA(64–256) → cosine kNN → Leiden``
and the 2-D layout is computed separately.

**Weighted blocks, not blind concatenation.** Each source (MAEST style logits,
MAEST embedding, rhythm, CLAP, classical features) goes through the same
reference-calibrated transform as the map (`source_normalization`) and is then
scaled by ``sqrt(weight)``; without a frozen transform it falls back to plain
per-row L2 normalisation. Because squared Euclidean distance decomposes as a
sum over blocks, scaling a block by ``sqrt(w)`` makes it contribute exactly
``w ×`` its distance — so the familiar weighted-distance formula from plan §8
falls out of ordinary PCA/kNN on the stacked matrix, with no custom metric
required. Missing optional source rows stay zero, like in the composite gather.

**Multi-resolution, not one true granularity.** Leiden runs at several
resolutions to produce a hierarchy (broad genre → microgenre) instead of
pretending a single correct cut exists. Clusters are named from the MAEST
Discogs style logits of their members.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from backend.tuning import FROZEN_FEATURES_BLEND

from .layout import (
    features_recipe_token,
    normalize_feature_recipe,
    prepare_feature_row,
)
from .linalg_utils import l2_normalize
from .projection_config import (
    FROZEN_FEATURE_MASK,
    GENRE_FULL_RECIPE_WEIGHTS,
    PROJECTION_RECIPE_IDS,
)

log = logging.getLogger(__name__)

#: ``(phase, done, total)`` — progress hook for a library-wide singleton run.
ProgressFn = Callable[[str, int, int], None]

#: Bump when the clustering recipe changes (invalidates cached cluster runs).
#: v3: block preprocessing consumes the shared frozen source transforms instead
#: of dataset-dependent column standardisation.
#: v4: the audio-feature blend/mask recipe is threaded into the clustering space
#: and hashed into the revision when the ``features`` block is used.
CLUSTERING_VERSION = 4

#: Plan §8 starting weights. MAEST's genre/style space leads; rhythm is a
#: meaningful but minority voice; CLAP is complementary texture (and the only
#: text encoder — see ``projection_config``).
DEFAULT_WEIGHTS: dict[str, float] = {
    "maest_logits": 0.45,
    "maest": 0.25,
    "rhythm": 0.15,
    "clap": 0.10,
    "supervised": 0.15,
    "features": 0.00,
}

#: Canonical clustering recipe ids the ``POST /api/clusters/rebuild`` route accepts.
#: ``default`` is the frozen app behaviour (``DEFAULT_WEIGHTS``); ``genre_full`` is
#: the opt-in pure-genre lens, mirroring the projection recipe registry so the map
#: and the clusters describe the same space. Aliased to the canonical
#: ``projection_config`` registry (not copied) so the two never drift.
CLUSTER_RECIPE_IDS: tuple[str, ...] = PROJECTION_RECIPE_IDS

#: Weights the ``genre_full`` clustering recipe applies: the pure-genre canonical
#: vector from ``projection_config`` (MAEST pair + layer-7 + MERT-L19/L23, every other
#: source explicitly zero). Aliased (not copied) to that single source of truth; no
#: caller mutates it.
CLUSTER_GENRE_FULL_WEIGHTS: dict[str, float] = GENRE_FULL_RECIPE_WEIGHTS

#: Resolutions swept to build the hierarchy (coarse → fine).
#:
#: Calibrated against the real library (~9.5k cached CLAP vectors, k=20), which
#: yields roughly 2 / 3 / 6 / 12 / 25 / 60 clusters across this range — broad
#: genre families through to microgenres. Below ~0.1 the whole graph collapses
#: into a single cluster, so the sweep starts above that.
DEFAULT_RESOLUTIONS: tuple[float, ...] = (0.15, 0.4, 0.8, 1.5, 3.0, 6.0)

DEFAULT_PCA_DIM = 128
DEFAULT_KNN_K = 20
MIN_TRACKS_FOR_CLUSTERING = 8


@dataclass(frozen=True)
class ClusterAssignment:
    """One track's cluster id at each resolution."""

    path: str
    #: resolution → cluster id
    by_resolution: dict[float, int]


@dataclass
class ClusterLevel:
    """Clustering outcome at one Leiden resolution."""

    resolution: float
    labels: np.ndarray
    n_clusters: int
    sizes: dict[int, int]
    names: dict[int, str] = field(default_factory=dict)
    #: cluster id → ranked (style, score) evidence behind the name
    style_evidence: dict[int, list[tuple[str, float]]] = field(default_factory=dict)
    #: cluster id → member track path closest to the cluster centroid
    centroid_paths: dict[int, str] = field(default_factory=dict)
    modularity: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "resolution": self.resolution,
            "n_clusters": self.n_clusters,
            "sizes": {str(k): v for k, v in self.sizes.items()},
            "names": {str(k): v for k, v in self.names.items()},
            "centroid_paths": {
                str(k): v for k, v in self.centroid_paths.items()
            },
            "modularity": self.modularity,
        }


@dataclass
class ClusterResult:
    """Full multi-resolution clustering of one track set."""

    paths: list[str]
    levels: list[ClusterLevel]
    revision: str
    weights: dict[str, float]
    sources_used: list[str]
    n_tracks: int
    pca_dim: int
    knn_k: int
    features_blend: float = FROZEN_FEATURES_BLEND
    feature_mask: list[float] = field(
        default_factory=lambda: [float(v) for v in FROZEN_FEATURE_MASK]
    )
    #: External-root tracks placed onto the library clusters (never part of the
    #: fit: sizes, names, tree and centroids stay library-only).
    external_paths: list[str] = field(default_factory=list)
    #: resolution → nearest library cluster id per external track (aligned with
    #: :attr:`external_paths`).
    external_labels: dict[float, list[int]] = field(default_factory=dict)
    _tree: list[dict[str, Any]] | None = field(
        default=None, init=False, repr=False
    )

    def tree(self) -> list[dict[str, Any]]:
        """Hierarchy spanning the resolutions, built once from level labels.

        Leiden runs independently per resolution, so the levels are not
        strict set partitions of each other. Each finer cluster is attached to
        the coarser cluster it overlaps most; ``overlap`` records how many of
        its tracks actually shared that parent.
        """
        if self._tree is None:
            self._tree = build_cluster_tree(self.levels)
        return self._tree

    def level(self, resolution: float) -> ClusterLevel | None:
        best: ClusterLevel | None = None
        for lv in self.levels:
            if best is None or abs(lv.resolution - resolution) < abs(
                best.resolution - resolution
            ):
                best = lv
        return best

    def assignments(self) -> list[ClusterAssignment]:
        out: list[ClusterAssignment] = []
        for i, p in enumerate(self.paths):
            out.append(
                ClusterAssignment(
                    path=p,
                    by_resolution={
                        lv.resolution: int(lv.labels[i]) for lv in self.levels
                    },
                )
            )
        return out

    def as_dict(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "n_tracks": self.n_tracks,
            "sources_used": self.sources_used,
            "weights": self.weights,
            "pca_dim": self.pca_dim,
            "knn_k": self.knn_k,
            "features_blend": float(self.features_blend),
            "feature_mask": [float(v) for v in self.feature_mask],
            "clustering_version": CLUSTERING_VERSION,
            "levels": [lv.as_dict() for lv in self.levels],
            "resolutions": [lv.resolution for lv in self.levels],
        }


def _best_parents(
    coarse_labels: np.ndarray, fine_labels: np.ndarray
) -> dict[int, tuple[int, int]]:
    """fine cluster id → (shared track count, best coarse parent id)."""
    if len(coarse_labels) != len(fine_labels):
        return {}
    pair_counts: dict[tuple[int, int], int] = {}
    for fine, coarse in zip(fine_labels.tolist(), coarse_labels.tolist()):
        key = (int(fine), int(coarse))
        pair_counts[key] = pair_counts.get(key, 0) + 1
    best: dict[int, tuple[int, int]] = {}
    for (fine, coarse), count in pair_counts.items():
        current = best.get(fine)
        if (
            current is None
            or count > current[0]
            or (count == current[0] and coarse < current[1])
        ):
            best[fine] = (count, coarse)
    return best


def _name_label_parts(name: str) -> list[str]:
    """Split a ``"A / B"`` cluster name into its atomic style labels."""
    return [part.strip() for part in str(name).split(" / ") if part.strip()]


def _attach_relative_display_names(
    nodes: list[dict[str, Any]], ancestor_labels: frozenset[str]
) -> None:
    """Add ``display_name`` = the part of ``name`` not already in its ancestry.

    Names stay intrinsic and honest; the tree only shortens the *displayed*
    label by dropping whole labels already shown by an ancestor. Never strips
    words inside a style (e.g. "Hard Trance" cannot become "Hard") — that was
    how deeper clusters drifted into unrelated genres. If every label is
    already in the ancestor path, or two siblings would display identically,
    fall back to the full ``name`` (unique within its level).
    """
    displays: list[str] = []
    for node in nodes:
        parts = _name_label_parts(node.get("name", ""))
        relative = [p for p in parts if p.lower() not in ancestor_labels]
        displays.append(" / ".join(relative) if relative else node.get("name", ""))
    counts: dict[str, int] = {}
    for display in displays:
        key = display.lower()
        counts[key] = counts.get(key, 0) + 1
    for node, display in zip(nodes, displays):
        if counts[display.lower()] > 1:
            display = node.get("name", display)
        node["display_name"] = display
        child_ancestors = ancestor_labels | frozenset(
            p.lower() for p in _name_label_parts(node.get("name", ""))
        )
        _attach_relative_display_names(node.get("children", []), child_ancestors)


def build_cluster_tree(levels: Sequence[ClusterLevel]) -> list[dict[str, Any]]:
    """Nest adjacent resolutions by maximum overlap (coarse roots → fine leaves).

    The resolutions are independent Leiden cuts, not a guaranteed hierarchy,
    so this is a best-overlap parent assignment: each finer cluster points to
    the coarser cluster sharing the most tracks with it. ``overlap`` is that
    shared-track count (smaller than ``size`` when membership is not nested).

    Each node carries its intrinsic ``name`` plus a tree-local ``display_name``
    with labels already present on an ancestor omitted (see
    :func:`_attach_relative_display_names`).
    """
    ordered = sorted(levels, key=lambda lv: (lv.resolution, lv.n_clusters))
    if not ordered:
        return []

    roots: list[dict[str, Any]] = []
    prev_nodes: dict[int, dict[str, Any]] = {}
    prev_labels: np.ndarray | None = None

    for depth, lv in enumerate(ordered):
        nodes: dict[int, dict[str, Any]] = {}
        for cid in sorted(lv.sizes):
            cid_int = int(cid)
            nodes[cid_int] = {
                "resolution": float(lv.resolution),
                "cluster": cid_int,
                "name": lv.names.get(cid_int, f"Cluster {cid_int}"),
                "size": int(lv.sizes[cid]),
                "overlap": int(lv.sizes[cid]),
                "children": [],
            }

        if depth == 0:
            roots = list(nodes.values())
        elif prev_labels is None or len(prev_labels) != len(lv.labels):
            roots.extend(nodes.values())
        else:
            best_parent = _best_parents(prev_labels, lv.labels)
            for fine, node in nodes.items():
                parent = best_parent.get(fine)
                if parent is None:
                    roots.append(node)
                    continue
                count, coarse = parent
                parent_node = prev_nodes.get(coarse)
                if parent_node is None:
                    roots.append(node)
                    continue
                node["overlap"] = int(count)
                parent_node["children"].append(node)

        prev_nodes = nodes
        prev_labels = lv.labels

    def _sort(nodes: list[dict[str, Any]]) -> None:
        nodes.sort(key=lambda n: (-n["size"], n["cluster"]))
        for node in nodes:
            _sort(node["children"])

    _sort(roots)
    _attach_relative_display_names(roots, frozenset())
    return roots


# ──────────────────────────────────────────────────────────────
# Feature assembly (plan §8)
# ──────────────────────────────────────────────────────────────


def _encode_features_block(
    arr: np.ndarray,
    present: np.ndarray | None,
    *,
    feature_mask: np.ndarray | None = None,
    features_blend: float = FROZEN_FEATURES_BLEND,
) -> np.ndarray:
    """Perceptual features block matching the composite map's row preparation.

    Uses the same ``features_blend`` / ``feature_mask`` recipe as
    ``layout._get_prepared_source_row`` so a nonzero ``features`` weight
    describes one space for every slider state. Missing track rows stay zero.
    """
    mask, blend = normalize_feature_recipe(feature_mask, features_blend)
    present_mask = (
        None if present is None else np.asarray(present, dtype=bool).reshape(-1)
    )
    rows: list[np.ndarray] = []
    for i, raw in enumerate(arr):
        if present_mask is not None and not present_mask[i]:
            rows.append(np.zeros(arr.shape[1], dtype=np.float32))
            continue
        rows.append(prepare_feature_row(raw, mask, blend))
    return np.stack(rows, axis=0)


def build_weighted_matrix(
    source_blocks: dict[str, np.ndarray],
    weights: dict[str, float] | None = None,
    *,
    source_transforms: Mapping[str, Any] | None = None,
    source_present: Mapping[str, np.ndarray] | None = None,
    feature_mask: np.ndarray | None = None,
    features_blend: float = FROZEN_FEATURES_BLEND,
) -> tuple[np.ndarray, list[str], dict[str, float]]:
    """Stack per-source blocks into one weighted matrix.

    *source_transforms* are the frozen per-source transforms from
    ``source_normalization`` (resolved against the same cache metadata as the
    projection composite). Each present row is centered, L2-normalised and
    dispersion-scaled by its transform; a missing row (``source_present``
    false) stays a zero vector. Sources without a transform (small references,
    metadata-less test caches) use plain per-row L2 normalisation, matching the
    projection's fallback. The ``features`` block is perceptually re-encoded
    with *feature_mask* / *features_blend* like the composite. Every block is
    then multiplied by ``sqrt(weight)``.

    Squared Euclidean distance is additive over blocks, so this reproduces
    ``d² = Σ wᵢ · dᵢ²`` — plan §8's weighted distance — while letting ordinary
    PCA and kNN operate on a plain matrix. Sources with zero/absent weight, or
    with no rows, are skipped.
    """
    w = dict(DEFAULT_WEIGHTS if weights is None else weights)
    transforms = source_transforms or {}
    present_maps = source_present or {}
    used: list[str] = []
    blocks: list[np.ndarray] = []
    effective: dict[str, float] = {}

    for name, block in source_blocks.items():
        weight = float(w.get(name, 0.0))
        if weight <= 0.0 or block is None:
            continue
        arr = np.asarray(block, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            continue
        present = present_maps.get(name)
        if name == "features":
            prepared = _encode_features_block(
                arr,
                present,
                feature_mask=feature_mask,
                features_blend=features_blend,
            )
        else:
            transform = transforms.get(name)
            if transform is not None:
                prepared = transform.apply_block(arr, present=present)
            else:
                prepared = l2_normalize(arr).astype(np.float32)
                if present is not None:
                    mask = np.asarray(present, dtype=bool).reshape(-1)
                    if mask.size == prepared.shape[0]:
                        prepared = np.where(mask[:, None], prepared, 0.0).astype(
                            np.float32
                        )
        blocks.append(prepared * float(np.sqrt(weight)))
        used.append(name)
        effective[name] = weight

    if not blocks:
        return np.empty((0, 0), dtype=np.float32), [], {}

    return np.concatenate(blocks, axis=1).astype(np.float32), used, effective


#: Fixed seed for randomized PCA so clustering stays deterministic run to run.
SVD_RANDOM_STATE = 42


def reduce_dimensions(
    mat: np.ndarray,
    n_components: int = DEFAULT_PCA_DIM,
    *,
    random_state: int = SVD_RANDOM_STATE,
    return_fit: bool = False,
):
    """PCA via randomized SVD to at most *n_components* dims (plan §5).

    ``randomized_svd`` avoids the full ``n_features × n_features`` SVD cost at
    library scale while keeping the leading components and a deterministic seed.
    With *return_fit* also return the ``(mean, components)`` projector so new
    rows (external tracks) can be placed in the same reduced space.
    """
    n_samples, n_features = mat.shape
    k = int(min(n_components, n_features, max(1, n_samples - 1)))
    if k >= n_features:
        out = mat.astype(np.float32)
        if return_fit:
            mean = np.zeros(n_features, dtype=np.float32)
            components = np.eye(n_features, dtype=np.float32)
            return out, mean, components
        return out
    mean = mat.mean(axis=0, keepdims=True)
    centred = mat - mean
    try:
        from sklearn.utils.extmath import randomized_svd  # lazy — heavy import

        _, _, vt = randomized_svd(
            centred, n_components=k, random_state=int(random_state)
        )
    except (np.linalg.LinAlgError, ValueError):
        log.warning("PCA SVD did not converge; clustering on raw weighted matrix")
        out = mat.astype(np.float32)
        if return_fit:
            return out, np.zeros(n_features, dtype=np.float32), np.eye(
                n_features, dtype=np.float32
            )
        return out
    components = vt[:k].astype(np.float32)
    out = (centred @ components.T).astype(np.float32)
    if return_fit:
        return out, mean.reshape(-1).astype(np.float32), components
    return out


def assign_nearest_clusters(
    embedding: np.ndarray,
    labels: np.ndarray,
    queries: np.ndarray,
) -> list[int]:
    """Nearest cluster id (Euclidean to the member centroid) for each query row.

    *embedding* is the library rows in the same reduced space as *queries*.
    """
    coords = np.asarray(embedding, dtype=np.float32)
    q = np.asarray(queries, dtype=np.float32)
    if q.ndim != 2 or q.shape[0] == 0 or q.shape[1] != coords.shape[1]:
        return []
    cids = sorted({int(c) for c in labels.tolist()})
    if not cids:
        return []
    centroids = np.stack(
        [coords[labels == cid].mean(axis=0) for cid in cids], axis=0
    )
    dist2 = ((q[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return [int(cids[int(i)]) for i in np.argmin(dist2, axis=1)]


# ──────────────────────────────────────────────────────────────
# kNN graph
# ──────────────────────────────────────────────────────────────


def build_knn_graph(
    mat: np.ndarray,
    k: int = DEFAULT_KNN_K,
    *,
    connect_components: bool = True,
) -> tuple[list[tuple[int, int]], list[float]]:
    """Symmetric cosine kNN graph as (edges, weights).

    Cosine similarity is a dot product once rows are L2-normalised, so the whole
    similarity matrix is one GEMM. At ~7.4k tracks that is a 7400² float32
    matrix (~220 MB) — acceptable, and far simpler than an ANN index. Negative
    similarities are clamped to 0 because Leiden expects non-negative weights.

    When *connect_components* is set the graph is additionally bridged into a
    single connected component. This matters more than it looks: Leiden can
    never merge vertices that have no path between them, so a fragmented kNN
    graph pins the cluster count to the component count and makes the
    resolution parameter inert — the multi-resolution hierarchy silently
    collapses to one granularity. Bridges use each component pair's most
    similar cross-edge, so they follow real structure rather than inventing it.
    """
    n = int(mat.shape[0])
    if n < 2:
        return [], []

    k = int(max(1, min(k, n - 1)))
    x = l2_normalize(mat)
    sim = (x @ x.T).astype(np.float32)
    np.fill_diagonal(sim, -np.inf)

    # argpartition gives the k largest per row in O(n) per row.
    idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]

    edge_w: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in idx[i]:
            j = int(j)
            if j == i:
                continue
            s = float(sim[i, j])
            if not np.isfinite(s):
                continue
            key = (i, j) if i < j else (j, i)
            # Mutual neighbours keep the stronger of the two observations.
            prev = edge_w.get(key)
            if prev is None or s > prev:
                edge_w[key] = s

    if not edge_w:
        return [], []

    if connect_components:
        _bridge_components(edge_w, sim, n)

    items = sorted(edge_w.items())
    edges = [e for e, _ in items]
    weights = [max(0.0, w) for _, w in items]
    return edges, weights


def _bridge_components(
    edge_w: dict[tuple[int, int], float], sim: np.ndarray, n: int
) -> None:
    """Link disconnected components via their strongest cross-pair edge.

    Mutates *edge_w* in place. Repeatedly finds the two components joined by
    the highest similarity and adds that single edge, until one component
    remains — a maximum-similarity spanning step over the component graph.
    """
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        parent[rb] = ra
        return True

    for i, j in edge_w:
        union(i, j)

    comps: dict[int, list[int]] = {}
    for v in range(n):
        comps.setdefault(find(v), []).append(v)
    if len(comps) < 2:
        return

    groups = list(comps.values())
    # Guard against the pathological case of thousands of singleton components:
    # the pairwise search below is O(C²) in component count.
    if len(groups) > 512:
        log.debug("kNN graph has %d components; skipping bridge step", len(groups))
        return

    while len(groups) > 1:
        best: tuple[float, int, int, int, int] | None = None
        for a in range(len(groups)):
            rows = np.asarray(groups[a], dtype=np.int64)
            for b in range(a + 1, len(groups)):
                cols = np.asarray(groups[b], dtype=np.int64)
                sub = sim[np.ix_(rows, cols)]
                flat = int(np.argmax(sub))
                s = float(sub.flat[flat])
                if not np.isfinite(s):
                    continue
                if best is None or s > best[0]:
                    ri, ci = divmod(flat, sub.shape[1])
                    best = (s, a, b, int(rows[ri]), int(cols[ci]))
        if best is None:
            return
        s, a, b, i, j = best
        key = (i, j) if i < j else (j, i)
        edge_w.setdefault(key, max(0.0, s))
        groups[a] = groups[a] + groups[b]
        groups.pop(b)


# ──────────────────────────────────────────────────────────────
# Leiden
# ──────────────────────────────────────────────────────────────


def leiden_available() -> bool:
    try:
        import igraph  # noqa: F401
        import leidenalg  # noqa: F401
    except ImportError:
        return False
    return True


def _cluster_one_resolution(
    graph: Any, weights: list[float], resolution: float, seed: int = 42
) -> tuple[np.ndarray, float | None]:
    import leidenalg

    partition = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        weights=weights,
        resolution_parameter=float(resolution),
        seed=seed,
    )
    labels = np.asarray(partition.membership, dtype=np.int32)
    try:
        modularity = float(partition.modularity)
    except Exception:
        modularity = None
    return labels, modularity


def _fallback_cluster(mat: np.ndarray, resolution: float) -> tuple[np.ndarray, None]:
    """Agglomerative fallback when leidenalg/igraph are unavailable.

    Resolution is mapped to a cluster count so the multi-resolution UI keeps
    working (coarser resolution → fewer clusters), at lower quality.
    """
    from sklearn.cluster import AgglomerativeClustering

    n = int(mat.shape[0])
    n_clusters = int(np.clip(round(resolution * 12), 2, max(2, n // 4)))
    model = AgglomerativeClustering(n_clusters=n_clusters, metric="cosine", linkage="average")
    return model.fit_predict(l2_normalize(mat)).astype(np.int32), None


# ──────────────────────────────────────────────────────────────
# Cluster naming from MAEST style logits (plan §6/§16)
# ──────────────────────────────────────────────────────────────


def centroid_tracks(
    labels: np.ndarray,
    embedding: np.ndarray,
    paths: Sequence[str],
) -> dict[int, str]:
    """Path of the member closest (Euclidean) to each cluster's centroid."""
    coords = np.asarray(embedding, dtype=np.float32)
    out: dict[int, str] = {}
    for cid in sorted({int(c) for c in labels}):
        idx = np.flatnonzero(labels == cid)
        if idx.size == 0:
            continue
        members = coords[idx]
        centroid = members.mean(axis=0)
        dist2 = ((members - centroid) ** 2).sum(axis=1)
        out[cid] = paths[int(idx[int(np.argmin(dist2))])]
    return out


def name_clusters(
    labels: np.ndarray,
    logits: np.ndarray | None,
    label_names: Sequence[str] | None,
    *,
    top_k: int = 3,
) -> tuple[dict[int, str], dict[int, list[tuple[str, float]]]]:
    """Name each cluster by the styles most of its members predict as top-1.

    Each member casts one vote for its argmax style; styles are ranked by vote
    share, with the cluster's mean logit breaking ties. Names therefore reflect
    the actual predicted labels rather than a library-relative contrast.
    """
    names: dict[int, str] = {}
    evidence: dict[int, list[tuple[str, float]]] = {}
    if logits is None or label_names is None or logits.size == 0:
        return names, evidence

    lg = np.asarray(logits, dtype=np.float32)
    if lg.ndim != 2 or lg.shape[0] != labels.shape[0]:
        return names, evidence

    n_labels = min(len(label_names), lg.shape[1])
    member_styles = lg[:, :n_labels].argmax(axis=1)
    sizes: dict[int, int] = {}

    for cid in sorted({int(c) for c in labels}):
        member_mask = labels == cid
        if not member_mask.any():
            continue
        n_members = int(member_mask.sum())
        sizes[cid] = n_members
        votes = np.bincount(member_styles[member_mask], minlength=n_labels)
        mean_logit = lg[member_mask, :n_labels].mean(axis=0)
        # Ranked by votes, then mean logit; styles nobody voted for stay out of
        # the evidence pool.
        order = [
            int(i)
            for i in np.lexsort((-mean_logit, -votes))
            if votes[i] > 0
        ][: max(top_k, 8)]
        ranked = [
            (str(label_names[i]), float(votes[i]) / n_members) for i in order
        ]
        evidence[cid] = ranked
        names[cid] = " / ".join(
            _name_labels(ranked, max_parts=max(1, top_k - 1))
        )
    _disambiguate_cluster_names(names, sizes, evidence)
    return names, evidence


#: A style must account for at least this share of a cluster's top-1 votes to
#: appear in the name. Tail predictions (a few percent) used to become cluster
#: names when every stronger style was already used by an ancestor or sibling.
CLUSTER_NAME_MIN_SHARE = 0.05

#: A secondary style must also be at least this fraction of the leading style's
#: vote share. Prevents a 6% style from naming a 40%-dominant cluster just to
#: avoid repeating a parent label.
CLUSTER_NAME_SECOND_RELATIVE = 0.2


def _style_leaf(style: str) -> str:
    """``"Electronic---Drum n Bass"`` → ``"Drum n Bass"``."""
    return str(style).split("---")[-1].strip()


def _name_labels(
    evidence: Sequence[tuple[str, float]],
    *,
    max_parts: int,
) -> list[str]:
    """Pick up to *max_parts* supported style leaves from ranked evidence.

    The leading style is always kept; later candidates must clear an absolute
    and relative support floor. Labels are atomic phrases (never token-stripped)
    and deduplicated case-insensitively within the name.
    """
    if not evidence or max_parts <= 0:
        return []
    top_share = float(evidence[0][1])
    floor = max(CLUSTER_NAME_MIN_SHARE, CLUSTER_NAME_SECOND_RELATIVE * top_share)
    parts: list[str] = []
    seen: set[str] = set()
    for index, (style, share) in enumerate(evidence):
        leaf = _style_leaf(style)
        key = leaf.lower()
        if not key or key in seen:
            continue
        if index > 0 and float(share) < floor:
            continue
        parts.append(leaf)
        seen.add(key)
        if len(parts) >= max_parts:
            break
    return parts


def _leaf_shares(
    evidence: Sequence[tuple[str, float]],
) -> dict[str, tuple[str, float]]:
    """Lower-cased leaf style → ``(leaf, vote share)`` for one cluster."""
    out: dict[str, tuple[str, float]] = {}
    for style, share in evidence:
        leaf = _style_leaf(style)
        key = leaf.lower()
        if key and key not in out:
            out[key] = (leaf, float(share))
    return out


def _name_confidence(name: str, evidence: Sequence[tuple[str, float]]) -> float:
    """Weakest-link support of an existing name's parts (0 when unavailable)."""
    parts = {p.lower() for p in _name_label_parts(name)}
    if not parts:
        return 0.0
    shares = [
        share
        for key, (_leaf, share) in _leaf_shares(evidence).items()
        if key in parts
    ]
    return min(shares) if shares else 0.0


def _ranked_contrastive_labels(
    cid: int,
    evidence_by_cid: dict[int, Sequence[tuple[str, float]]],
    group: Sequence[int],
) -> list[str]:
    """Style leaves that best distinguish *cid* from its same-named siblings.

    Ranked by own vote share plus a bonus for exceeding the strongest sibling
    share for that style, so a well-supported distinguishing term wins over a
    high-share style shared by the whole group.
    """
    own = _leaf_shares(evidence_by_cid.get(cid, ()))
    others = [
        _leaf_shares(evidence_by_cid.get(other, ()))
        for other in group
        if other != cid
    ]
    scored: list[tuple[float, float, str, str]] = []
    for key, (leaf, share) in own.items():
        other_max = max(
            (m[key][1] for m in others if key in m),
            default=0.0,
        )
        contrast = max(0.0, share - other_max)
        score = share + 2.0 * contrast
        scored.append((-score, -share, key, leaf))
    scored.sort()
    return [leaf for _s, _sh, _key, leaf in scored]


def _disambiguate_cluster_names(
    names: dict[int, str],
    sizes: dict[int, int],
    evidence_by_cid: dict[int, Sequence[tuple[str, float]]],
) -> None:
    """Make names unique within a level using contrastive terms, not suffixes.

    Single-label duplicates gain `` / <contrastive term>`` each. Double-label
    duplicates keep the most-confident cluster's name and flip the second label
    of the weaker ones to contrastive terms. When no alternative style exists
    the original name is left untouched (duplicates stay plain).
    """
    groups: dict[str, list[int]] = {}
    for cid, raw in names.items():
        key = str(raw).strip().lower()
        if key:
            groups.setdefault(key, []).append(cid)

    # Names that stay untouched are reserved immediately so a new contrastive
    # name cannot collide with them or with a later level's kept strongest name.
    duplicate_groups = {
        key: cids for key, cids in groups.items() if len(cids) > 1
    }
    used: set[str] = {
        str(names[cid]).strip().lower()
        for key, cids in groups.items()
        if key not in duplicate_groups
        for cid in cids
    }

    ready: list[tuple[bool, list[int]]] = []
    for _key, cids in sorted(duplicate_groups.items()):
        ordered = sorted(
            cids,
            key=lambda c: (
                -_name_confidence(names[c], evidence_by_cid.get(c, ())),
                -sizes.get(c, 0),
                c,
            ),
        )
        single = len(_name_label_parts(names[ordered[0]])) <= 1
        if not single:
            # Most-confident cluster keeps its double name.
            used.add(str(names[ordered[0]]).strip().lower())
        ready.append((single, ordered))

    for single, ordered in ready:
        targets = ordered if single else ordered[1:]
        for cid in targets:
            original = str(names[cid]).strip()
            parts = _name_label_parts(original)
            existing = {p.lower() for p in parts}
            labels = _ranked_contrastive_labels(cid, evidence_by_cid, ordered)
            chosen: str | None = None
            for label in labels:
                if label.lower() in existing:
                    continue
                if single:
                    candidate = f"{original} / {label}"
                else:
                    if len(parts) < 2:
                        continue
                    candidate = " / ".join([*parts[:-1], label])
                if candidate.lower() not in used:
                    chosen = candidate
                    break
            if chosen is None:
                continue
            used.add(chosen.lower())
            names[cid] = chosen


# ──────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────


def compute_clustering_revision(
    paths: Sequence[str],
    weights: dict[str, float],
    sources: Sequence[str],
    resolutions: Sequence[float],
    pca_dim: int,
    knn_k: int,
    cache_versions: Sequence[int] = (),
    transform_tokens: Sequence[str] = (),
    feature_recipe_token: str = "",
    external_paths: Sequence[str] = (),
) -> str:
    """Deterministic id for one clustering configuration + track set."""
    h = hashlib.sha256()
    h.update(f"cv{CLUSTERING_VERSION}".encode())
    for p in sorted(paths):
        h.update(p.encode("utf-8", errors="replace"))
        h.update(b"\0")
    if external_paths:
        h.update(b"\x01ext\x01")
        for p in sorted(external_paths):
            h.update(p.encode("utf-8", errors="replace"))
            h.update(b"\0")
    for s in sorted(sources):
        h.update(f"{s}={weights.get(s, 0.0):.6g};".encode())
    h.update(",".join(f"{r:.4g}" for r in resolutions).encode())
    h.update(f"|pca{pca_dim}|k{knn_k}|".encode())
    h.update(",".join(str(int(v)) for v in cache_versions).encode())
    for t in sorted(str(t) for t in transform_tokens):
        h.update(f"|tx:{t}".encode())
    if feature_recipe_token:
        h.update(f"|feat:{feature_recipe_token}".encode())
    return h.hexdigest()


def cluster_tracks(
    paths: list[str],
    source_blocks: dict[str, np.ndarray],
    *,
    weights: dict[str, float] | None = None,
    resolutions: Sequence[float] = DEFAULT_RESOLUTIONS,
    pca_dim: int = DEFAULT_PCA_DIM,
    knn_k: int = DEFAULT_KNN_K,
    style_logits: np.ndarray | None = None,
    style_label_names: Sequence[str] | None = None,
    cache_versions: Sequence[int] = (),
    source_transforms: Mapping[str, Any] | None = None,
    source_present: Mapping[str, np.ndarray] | None = None,
    feature_mask: np.ndarray | None = None,
    features_blend: float = FROZEN_FEATURES_BLEND,
    on_progress: ProgressFn | None = None,
    previous_result: ClusterResult | None = None,
    external_paths: Sequence[str] | None = None,
    external_blocks: Mapping[str, np.ndarray] | None = None,
    external_source_present: Mapping[str, np.ndarray] | None = None,
) -> ClusterResult | None:
    """Run the full pipeline: weight → PCA → cosine kNN → multi-resolution Leiden.

    *external_paths* / *external_blocks* are excluded-root tracks (never part of
    the fit). When given, their rows are built in the same weighted space, pushed
    through the library PCA fit and assigned to the nearest library cluster
    centroid at every resolution.

    *on_progress* is called as ``(phase, done, total)`` at each stage boundary so
    a status UI can show what a whole-library run is doing; ``total`` is 0 for
    one-shot phases and ``len(resolutions)`` while Leiden sweeps.

    Returns ``None`` when there is too little data to cluster meaningfully.
    """

    def _progress(phase: str, done: int = 0, total: int = 0) -> None:
        if on_progress is None:
            return
        try:
            on_progress(phase, int(done), int(total))
        except Exception:
            log.debug("clustering progress callback failed", exc_info=True)

    n = len(paths)
    if n < MIN_TRACKS_FOR_CLUSTERING:
        log.info("Clustering skipped: only %d track(s)", n)
        return None

    mask, blend = normalize_feature_recipe(feature_mask, features_blend)
    mat, used, effective = build_weighted_matrix(
        source_blocks,
        weights,
        source_transforms=source_transforms,
        source_present=source_present,
        feature_mask=mask,
        features_blend=blend,
    )
    if mat.size == 0:
        log.warning("Clustering skipped: no usable feature sources")
        return None
    if mat.shape[0] != n:
        log.error(
            "Clustering aborted: %d feature rows for %d paths", mat.shape[0], n
        )
        return None

    transforms = source_transforms or {}
    transform_tokens = tuple(
        f"{name}:{transforms[name].token()}"
        for name in used
        if name in transforms and transforms[name] is not None
    )
    features_token = (
        features_recipe_token(mask, blend) if "features" in used else ""
    )
    revision = compute_clustering_revision(
        paths,
        effective,
        used,
        resolutions,
        pca_dim,
        knn_k,
        cache_versions,
        transform_tokens,
        features_token,
        list(external_paths or ()),
    )
    if (
        previous_result is not None
        and previous_result.revision == revision
        and previous_result.paths == list(paths)
    ):
        log.info("Clustering revision unchanged; reusing previous result")
        return previous_result

    _progress("pca")
    reduced, pca_mean, pca_components = reduce_dimensions(
        mat, pca_dim, return_fit=True
    )
    _progress("graph")
    edges, edge_weights = build_knn_graph(reduced, knn_k)

    graph = None
    if edges and leiden_available():
        try:
            import igraph as ig

            graph = ig.Graph(n=n, edges=edges)
            graph.es["weight"] = edge_weights
        except Exception as e:
            log.warning("igraph construction failed (%s); using fallback clustering", e)
            graph = None

    levels: list[ClusterLevel] = []
    total_res = len(resolutions)
    for i, res in enumerate(resolutions):
        try:
            if graph is not None:
                labels, modularity = _cluster_one_resolution(graph, edge_weights, float(res))
            else:
                labels, modularity = _fallback_cluster(reduced, float(res))
        except Exception as e:
            log.warning("Clustering failed at resolution %.3g: %s", res, e)
            _progress("leiden", i + 1, total_res)
            continue

        uniq, counts = np.unique(labels, return_counts=True)
        names, evidence = name_clusters(
            labels,
            style_logits,
            style_label_names,
        )
        levels.append(
            ClusterLevel(
                resolution=float(res),
                labels=labels,
                n_clusters=int(uniq.size),
                sizes={int(c): int(k) for c, k in zip(uniq, counts)},
                names=names,
                style_evidence=evidence,
                centroid_paths=centroid_tracks(labels, reduced, paths),
                modularity=modularity,
            )
        )
        _progress("leiden", i + 1, total_res)

    if not levels:
        return None

    ext_paths = list(external_paths or ())
    ext_labels: dict[float, list[int]] = {}
    if ext_paths and external_blocks:
        try:
            ep = len(ext_paths)
            ext_raw: dict[str, np.ndarray] = {}
            ext_present: dict[str, np.ndarray] = {}
            for name, ref in source_blocks.items():
                dim = int(np.asarray(ref).shape[1])
                supplied = external_blocks.get(name)
                ok = supplied is not None and np.asarray(supplied).ndim == 2
                if ok:
                    arr = np.asarray(supplied, dtype=np.float32)
                    ok = arr.shape == (ep, dim)
                if ok:
                    ext_raw[name] = arr
                    mask_src = (external_source_present or {}).get(name)
                    if mask_src is not None and np.asarray(mask_src).size == ep:
                        ext_present[name] = np.asarray(mask_src, dtype=bool)
                    else:
                        ext_present[name] = np.any(arr != 0.0, axis=1)
                else:
                    ext_raw[name] = np.zeros((ep, dim), dtype=np.float32)
                    ext_present[name] = np.zeros(ep, dtype=bool)
            ext_mat, _, _ = build_weighted_matrix(
                ext_raw,
                weights,
                source_transforms=source_transforms,
                source_present=ext_present,
                feature_mask=mask,
                features_blend=blend,
            )
            if (
                ext_mat.size
                and ext_mat.shape[0] == ep
                and np.any(ext_mat != 0.0)
            ):
                ext_reduced = ((ext_mat - pca_mean) @ pca_components.T).astype(
                    np.float32
                )
                for lv in levels:
                    assigned = assign_nearest_clusters(
                        reduced, lv.labels, ext_reduced
                    )
                    if assigned:
                        ext_labels[lv.resolution] = assigned
        except Exception:
            log.exception("External-track cluster assignment failed")
            ext_labels = {}

    log.info(
        "Clustered %d tracks over %d resolution(s): %s%s",
        n,
        len(levels),
        ", ".join(f"{lv.resolution:g}→{lv.n_clusters}" for lv in levels),
        f" (+{len(ext_paths)} external assigned)" if ext_labels else "",
    )

    return ClusterResult(
        paths=list(paths),
        levels=levels,
        revision=revision,
        weights=effective,
        sources_used=used,
        n_tracks=n,
        pca_dim=int(reduced.shape[1]),
        knn_k=int(knn_k),
        features_blend=blend,
        feature_mask=[float(v) for v in mask],
        external_paths=ext_paths,
        external_labels=ext_labels,
    )
