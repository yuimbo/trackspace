"""Tests for the hierarchical k-means layout prototype and seam metric."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from backend.embeddings.hierarchical_layout import (
    build_kmeans_tree,
    expand_level,
    interpolate_landmark_coords,
    layout_hierarchical,
    seeded_unit_disk,
)
from backend.embeddings.layout_fidelity import boundary_recall


def _clustered(n: int = 200, d: int = 12, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 8, size=(5, d))
    rows = []
    for i in range(n):
        rows.append(centers[i % 5] + rng.normal(0, 0.4, size=d))
    return np.asarray(rows, dtype=np.float32)


def test_kmeans_tree_covers_every_point_once_and_is_deterministic():
    x = _clustered(220, d=10)
    tree = build_kmeans_tree(
        x, top_k=5, branching=2, leaf_size=20, seed=42
    )
    assert tree.centroids.shape[0] == tree.n_nodes
    assert tree.centroids.shape[1] == x.shape[1]
    assert tree.leaf_nodes.size > 0
    assert np.isfinite(tree.centroids).all()
    assert np.isfinite(tree.masses).all()

    # Every row belongs to exactly one leaf and one level-0 cluster.
    covered = np.concatenate([tree.members[int(i)] for i in tree.leaf_nodes])
    assert np.array_equal(np.sort(covered), np.arange(len(x)))
    assert (tree.leaf_of_point >= 0).all()
    assert (tree.top_of_point >= 0).all()
    assert np.isclose(tree.masses[tree.leaf_nodes].sum(), len(x))
    assert set(np.unique(tree.top_of_point)) == set(
        int(i) for i in tree.level_nodes[0]
    )
    # Leaves are terminal; each parent lives one level above its children.
    for nid in range(tree.n_nodes):
        assert tree.parent[nid] < nid
        if tree.parent[nid] >= 0:
            assert tree.levels[tree.parent[nid]] == tree.levels[nid] - 1

    tree2 = build_kmeans_tree(
        x, top_k=5, branching=2, leaf_size=20, seed=42
    )
    assert np.array_equal(tree.leaf_of_point, tree2.leaf_of_point)
    assert np.array_equal(tree.top_of_point, tree2.top_of_point)
    np.testing.assert_allclose(tree.centroids, tree2.centroids)


def test_tree_handles_duplicates_and_small_groups():
    # Exact duplicates and only two distinct locations must still cover cleanly.
    x = np.vstack(
        [np.zeros((15, 4), dtype=np.float32), np.ones((15, 4), dtype=np.float32)]
    )
    tree = build_kmeans_tree(x, top_k=2, branching=2, leaf_size=4, seed=7)
    covered = np.concatenate([tree.members[int(i)] for i in tree.leaf_nodes])
    assert np.array_equal(np.sort(covered), np.arange(len(x)))
    assert np.isfinite(tree.centroids).all()


def test_seeded_unit_disk_is_bounded_deterministic_and_id_stable():
    ids = np.arange(50, dtype=np.int64)
    a = seeded_unit_disk(ids, seed=42)
    b = seeded_unit_disk(ids, seed=42)
    c = seeded_unit_disk(ids, seed=43)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert np.all(np.linalg.norm(a, axis=1) <= 1.0 + 1e-9)
    # The same id keeps the same jitter when unrelated ids are added.
    d = seeded_unit_disk(np.array([3, 17, 999]), seed=42)
    assert np.array_equal(d[0], a[3])
    assert np.array_equal(d[1], a[17])


def test_expand_level_centers_siblings_and_keeps_singletons():
    parent_coords = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float64)
    parent_masses = np.array([4.0, 2.0])
    features = np.array(
        [[0.1, 0.2], [0.3, -0.4], [9.8, 0.1], [9.6, -0.1]], dtype=np.float32
    )
    parent_of = np.array([0, 0, 1, 1])
    masses = np.array([2.0, 2.0, 1.0, 1.0])
    out = expand_level(
        features,
        parent_coords,
        parent_masses,
        parent_of,
        np.arange(4),
        masses,
        seed=42,
        guidance=False,
        alpha=0.0,
        beta=0.15,
    )
    assert out.shape == (4, 2)
    assert np.isfinite(out).all()
    for p, idx in ((0, [0, 1]), (1, [2, 3])):
        off = out[idx] - parent_coords[p]
        assert np.allclose((off * masses[idx, None]).sum(axis=0), 0.0, atol=1e-5)

    # A singleton child stays exactly on its parent coordinate.
    single = expand_level(
        features[:1],
        parent_coords,
        np.array([1.0, 1.0]),
        np.array([0]),
        np.array([0]),
        seed=42,
        guidance=True,
    )
    np.testing.assert_allclose(single[0], parent_coords[0], atol=1e-6)


def test_affinity_guidance_pulls_boundary_children_toward_neighbor_parent():
    parent_coords = np.array([[0.0, 0.0], [20.0, 0.0]], dtype=np.float64)
    parent_masses = np.array([2.0, 2.0])
    # One boundary child and one interior child per parent. With k=1 the
    # boundary child's only nearest neighbour is in the other parent group, so
    # guidance should pull it toward that group relative to jitter alone.
    features = np.array(
        [[8.0, 0.0], [0.0, 5.0], [12.0, 0.0], [20.0, 5.0]], dtype=np.float32
    )
    parent_of = np.array([0, 0, 1, 1])
    jitter = expand_level(
        features,
        parent_coords,
        parent_masses,
        parent_of,
        np.arange(4),
        seed=42,
        guidance=False,
        alpha=0.0,
        beta=0.15,
        knn_k=1,
    )
    guided = expand_level(
        features,
        parent_coords,
        parent_masses,
        parent_of,
        np.arange(4),
        seed=42,
        guidance=True,
        alpha=0.8,
        beta=0.15,
        knn_k=1,
    )
    assert not np.allclose(guided, jitter)
    assert guided[0, 0] > jitter[0, 0]
    assert guided[2, 0] < jitter[2, 0]


def test_landmark_interpolation_keeps_landmarks_exact():
    rng = np.random.default_rng(1)
    features = rng.normal(size=(40, 6)).astype(np.float32)
    idx = np.array([0, 5, 11, 21, 33])
    coords = rng.normal(size=(len(idx), 2)).astype(np.float32)
    out = interpolate_landmark_coords(features, idx, coords, k=3, n_jobs=1)
    assert out.shape == (40, 2)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[idx], coords)
    out2 = interpolate_landmark_coords(features, idx, coords, k=3, n_jobs=1)
    assert np.array_equal(out, out2)


@pytest.mark.parametrize("guidance", [False, True])
def test_layout_hierarchical_shape_determinism_and_timings(guidance):
    pytest.importorskip("openTSNE")
    x = _clustered(80, d=8)
    kwargs = dict(
        guidance=guidance,
        top_k=4,
        branching=2,
        leaf_size=8,
        coarse_iters=(4, 1),
        level_iters=(3, 0),
        final_iters=(3, 1),
        final_exaggeration=None,
        seed=42,
        n_jobs=1,
    )
    r1 = layout_hierarchical(x, **kwargs)
    r2 = layout_hierarchical(x, **kwargs)
    assert r1.coords.shape == (len(x), 2)
    assert np.isfinite(r1.coords).all()
    assert r1.tree is not None
    assert "hierarchy_build" in r1.timings
    assert "expand" in r1.timings
    assert "tsne_final" in r1.timings
    assert "total" in r1.timings
    assert np.array_equal(r1.coords, r2.coords)


def test_layout_hierarchical_small_fallback_and_3d_shape():
    pytest.importorskip("openTSNE")
    x = np.random.default_rng(2).normal(size=(6, 5)).astype(np.float32)
    res = layout_hierarchical(
        x,
        top_k=4,
        leaf_size=24,
        coarse_iters=(2, 0),
        level_iters=(2, 0),
        final_iters=(4, 1),
        final_exaggeration=None,
        seed=42,
        n_jobs=1,
    )
    assert res.coords.shape == (6, 2)
    assert res.tree is None
    assert np.isfinite(res.coords).all()
    res3 = layout_hierarchical(
        x,
        dims=3,
        top_k=4,
        leaf_size=24,
        coarse_iters=(2, 0),
        level_iters=(2, 0),
        final_iters=(4, 1),
        final_exaggeration=None,
        seed=42,
        n_jobs=1,
    )
    assert res3.coords.shape == (6, 3)
    assert np.isfinite(res3.coords).all()
    assert res3.embedding is not None
    assert res3.embedding.transform(
        np.random.default_rng(3).normal(size=(2, 5)).astype(np.float32)
    ).shape == (2, 3)
    with pytest.raises(ValueError, match="2-D or 3-D"):
        layout_hierarchical(x, dims=4)


def test_boundary_recall_identity_and_partition_split():
    rng = np.random.default_rng(4)
    hi = rng.normal(size=(60, 4)).astype(np.float32)
    groups = (hi[:, 0] > np.median(hi[:, 0])).astype(np.int32)
    perfect = boundary_recall(hi, hi, groups, k=5, sample=None, seed=42)
    assert perfect["overall_recall"] == pytest.approx(1.0)
    assert perfect["within_recall"] == pytest.approx(1.0)
    assert perfect["cross_recall"] == pytest.approx(1.0)
    assert perfect["within_coverage"] > 0.0
    assert perfect["cross_coverage"] > 0.0
    assert perfect["cross_neighbor_share"] > 0.0

    # Collapse each group into a tight stripe: local geometry is distorted and
    # recovery drops while the fixed partition still reports both categories.
    lo = np.zeros((60, 2), dtype=np.float32)
    lo[groups == 1, 0] = 10.0
    split = boundary_recall(hi, lo, groups, k=5, sample=None, seed=42)
    assert split["overall_recall"] < 1.0
    assert split["cross_neighbor_share"] == pytest.approx(
        perfect["cross_neighbor_share"]
    )


def test_hierarchy_tree_recipes_are_registered_and_distinct():
    import backend.embeddings.layout_evaluation as le

    assert "hierarchy-tree" in le.GALLERY_SETS
    ids = [r.id for r in le.GALLERY_SETS["hierarchy-tree"].recipes]
    assert ids == [
        "tsne_early100",
        "hierarchy_tree_jitter",
        "hierarchy_tree_guided",
    ]
    base = le.RECIPES_BY_ID["hierarchy_tree_guided"]
    assert base.method == "hierarchical"
    assert base.hierarchy_guidance is True
    assert base.tsne_n_iter == 100
    assert base.tsne_early_exaggeration_iter == 100
    other = replace(base, hierarchy_guidance=False)
    assert le.recipe_revision("deadbeef", base) != le.recipe_revision(
        "deadbeef", other
    )
    assert le.RECIPES_BY_ID["tsne_early100"].method == "tsne"

    pytest.importorskip("openTSNE")
    rng = np.random.default_rng(9)
    mat = rng.normal(size=(60, 12)).astype(np.float32)
    coords, timings = le.fit_recipe(
        mat,
        replace(
            base,
            tsne_n_iter=3,
            tsne_early_exaggeration_iter=1,
            hierarchy_level_iters=(2, 0),
            hierarchy_coarse_iters=(2, 0),
        ),
        seed=42,
        n_jobs=1,
    )
    assert coords.shape == (60, 2)
    assert np.isfinite(coords).all()
    assert "pca" in timings and "tsne" in timings and "hierarchy_build" in timings


def test_hierarchical_html_report_renders_side_by_side_panels(tmp_path):
    from backend.benchmark_hierarchical_layout import write_html_report

    rng = np.random.default_rng(11)
    reduced = rng.normal(size=(24, 4)).astype(np.float32)
    coords = {
        "a": rng.normal(size=(24, 2)).astype(np.float32),
        "b": rng.normal(size=(24, 2)).astype(np.float32),
    }
    metrics = {
        name: {
            "neighbourhood_recall@10": 0.5,
            "neighbourhood_recall@30": 0.5,
            "neighbourhood_recall@100": 0.5,
            "broad_distance_spearman": 0.5,
            "boundary@10": {"cross_recall": 0.25},
        }
        for name in coords
    }
    timings = {name: {"total": 0.1} for name in coords}
    path = tmp_path / "report.html"
    write_html_report(
        str(path),
        size=len(reduced),
        reduced=reduced,
        paths=[f"t{i}.mp3" for i in range(len(reduced))],
        variant_coords=coords,
        variant_metrics=metrics,
        variant_timings=timings,
        queries_n=2,
        seed=42,
    )
    html = path.read_text()
    assert html.count("<svg") == 4  # 2 queries x 2 variants
    assert html.count("class='query'") == 2
    assert "cross-boundary recall@10" in html
    assert "t" in html and ".mp3" in html


def test_hierarchical_forced_engine_overrides_auto_and_rejects_3d_fft(monkeypatch):
    import openTSNE

    import backend.embeddings.hierarchical_layout as hl
    import backend.embeddings.projection_config as pc

    calls: list[dict] = []

    class _RecordingTSNE:
        def __init__(self, **kwargs):
            calls.append(dict(kwargs))

        def fit(self, x, initialization=None):
            return np.zeros(
                (len(x), calls[-1]["n_components"]), dtype=np.float32
            )

    monkeypatch.setattr(openTSNE, "TSNE", _RecordingTSNE)
    monkeypatch.setattr(pc, "OPENTSNE_FFT_MIN_ROWS", 10)
    x = np.random.default_rng(5).normal(size=(64, 6)).astype(np.float32)

    # Auto picks FFT at this size; an explicit BH control overrides it.
    hl._fit_natively(
        x, None, n_iter=2, early_iter=1, dims=2, seed=42, n_jobs=1,
        perplexity=5.0,
    )
    assert calls[-1]["negative_gradient_method"] == "fft"
    hl._fit_natively(
        x, None, n_iter=2, early_iter=1, dims=2, seed=42, n_jobs=1,
        perplexity=5.0, negative_gradient_method="bh",
    )
    assert calls[-1]["negative_gradient_method"] == "bh"

    # Every pass in the hierarchical fit receives the forced engine.
    calls.clear()
    res = layout_hierarchical(
        x,
        dims=2,
        top_k=2,
        branching=2,
        leaf_size=8,
        coarse_iters=(1, 0),
        level_iters=(1, 0),
        final_iters=(1, 0),
        final_exaggeration=None,
        negative_gradient_method="bh",
        seed=42,
        n_jobs=1,
    )
    assert res.coords.shape == (64, 2)
    assert calls and all(
        c["negative_gradient_method"] == "bh" for c in calls
    )
    with pytest.raises(ValueError, match="Barnes-Hut"):
        layout_hierarchical(
            x, dims=3, negative_gradient_method="fft", n_jobs=1
        )


def test_fit_hierarchical_forwards_forced_engine(monkeypatch):
    import backend.embeddings.hierarchical_layout as hl
    import backend.embeddings.projection_backends as pb
    from backend.embeddings.hierarchical_layout import HierarchyLayoutResult

    seen: dict = {}

    def fake_layout(reduced, **kwargs):
        seen.update(kwargs)
        return HierarchyLayoutResult(
            coords=np.zeros((len(reduced), kwargs["dims"]), dtype=np.float32),
            timings={"total": 0.0},
            tree=None,
            embedding=object(),
        )

    monkeypatch.setattr(hl, "layout_hierarchical", fake_layout)
    reactor = np.random.default_rng(6).normal(size=(20, 5)).astype(np.float32)
    _emb, coords = pb._fit_hierarchical(
        reactor, dims=2, n_jobs=1, negative_gradient_method="bh"
    )
    assert coords.shape == (20, 2)
    assert seen["negative_gradient_method"] == "bh"


def test_kmeans_tree_accepts_n_jobs_and_stays_deterministic():
    x = _clustered(120, d=8)
    base = build_kmeans_tree(x, top_k=4, branching=2, leaf_size=12, seed=42)
    paired = build_kmeans_tree(
        x, top_k=4, branching=2, leaf_size=12, seed=42, n_jobs=1
    )
    assert np.array_equal(base.leaf_of_point, paired.leaf_of_point)
    np.testing.assert_allclose(base.centroids, paired.centroids)
