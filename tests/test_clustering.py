"""Microgenre clustering pipeline: weighting, kNN graph, Leiden, naming.

The interesting properties here are statistical, so the tests build synthetic
libraries with known ground truth and assert that the pipeline recovers it.
"""

from __future__ import annotations

import numpy as np
import pytest

from backend.embeddings import clustering as cl


def _synthetic_library(
    n_genres: int = 5,
    per_genre: int = 40,
    dim: int = 64,
    spread: float = 0.6,
    seed: int = 7,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(paths, feature matrix, true genre labels) with separable genres."""
    rng = np.random.default_rng(seed)
    paths: list[str] = []
    rows: list[np.ndarray] = []
    truth: list[int] = []
    for g in range(n_genres):
        centre = rng.normal(0, 1, dim)
        for i in range(per_genre):
            paths.append(f"g{g}/track{i}.mp3")
            rows.append(centre + rng.normal(0, spread, dim))
            truth.append(g)
    return paths, np.asarray(rows, dtype=np.float32), np.asarray(truth)


def _ari(a, b) -> float:
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(a, b))


def test_weighted_matrix_applies_sqrt_weights() -> None:
    a = np.random.default_rng(0).normal(size=(10, 8)).astype(np.float32)
    b = np.random.default_rng(1).normal(size=(10, 8)).astype(np.float32)

    mat, used, effective = cl.build_weighted_matrix(
        {"maest_logits": a, "rhythm": b}, {"maest_logits": 0.75, "rhythm": 0.25}
    )
    assert used == ["maest_logits", "rhythm"]
    assert effective == {"maest_logits": 0.75, "rhythm": 0.25}
    assert mat.shape == (10, 16)

    # Each block is unit-norm before weighting, so its norm after weighting is
    # sqrt(w) — which is what makes squared distances combine as w * d^2.
    left = np.linalg.norm(mat[:, :8], axis=1)
    right = np.linalg.norm(mat[:, 8:], axis=1)
    assert np.allclose(left, np.sqrt(0.75), atol=1e-5)
    assert np.allclose(right, np.sqrt(0.25), atol=1e-5)


def test_zero_weight_sources_are_dropped() -> None:
    a = np.ones((4, 3), dtype=np.float32)
    mat, used, _ = cl.build_weighted_matrix(
        {"maest": a, "features": a}, {"maest": 1.0, "features": 0.0}
    )
    assert used == ["maest"]
    assert mat.shape[1] == 3


def test_build_weighted_matrix_handles_no_usable_sources() -> None:
    mat, used, effective = cl.build_weighted_matrix({}, {"maest": 1.0})
    assert mat.size == 0 and used == [] and effective == {}


def test_build_weighted_matrix_applies_frozen_transform_and_keeps_missing_zero() -> None:
    """Transformed rows keep the dispersion scale; missing rows stay zero."""
    import backend.embeddings.source_normalization as sn

    rng = np.random.default_rng(2)
    raw = rng.normal(size=(12, 6)).astype(np.float32)
    transform = sn.fit_source_transform(raw, source_version=1)
    assert transform is not None and transform.scale != 1.0
    present = np.array([True] * 10 + [False, False])
    block = raw.copy()
    block[~present] = 0.0
    mat, used, _ = cl.build_weighted_matrix(
        {"maest": block},
        {"maest": 0.4},
        source_transforms={"maest": transform},
        source_present={"maest": present},
    )
    assert used == ["maest"]
    expected = transform.apply_block(raw, present=present) * np.sqrt(0.4)
    assert np.allclose(mat, expected, atol=1e-5)
    # Calibrated norm = sqrt(weight) * scale, not plain unit-norm * sqrt(weight).
    assert np.allclose(np.linalg.norm(mat[:10], axis=1), transform.scale * np.sqrt(0.4))
    assert np.all(mat[10:] == 0.0)
    plain, _, _ = cl.build_weighted_matrix({"maest": block}, {"maest": 0.4})
    assert not np.allclose(mat[:10], plain[:10])


def test_revision_changes_with_transform_token() -> None:
    paths = [f"g/{i}.mp3" for i in range(12)]
    a = cl.compute_clustering_revision(
        paths, {"maest": 1.0}, ["maest"], [1.0], 64, 10, (), ["maest:rn1:aaaa"]
    )
    b = cl.compute_clustering_revision(
        paths, {"maest": 1.0}, ["maest"], [1.0], 64, 10, (), ["maest:rn1:bbbb"]
    )
    assert a != b


def test_build_weighted_matrix_accepts_genre_full_blocks() -> None:
    """The genre_full blocks (layer-7, MERT) participate exactly like the others."""
    rng = np.random.default_rng(0)
    blocks = {
        "maest_logits": rng.normal(size=(10, 8)).astype(np.float32),
        "maest_layer7": rng.normal(size=(10, 16)).astype(np.float32),
        "mert_l19": rng.normal(size=(10, 8)).astype(np.float32),
    }
    weights = {"maest_logits": 0.4, "maest_layer7": 0.25, "mert_l19": 0.15}
    mat, used, effective = cl.build_weighted_matrix(blocks, weights)
    assert used == ["maest_logits", "maest_layer7", "mert_l19"]
    assert effective == weights
    assert mat.shape == (10, 8 + 16 + 8)
    # Non-genre sources with zero weight contribute nothing.
    assert np.linalg.norm(mat[:, :8], axis=1) == pytest.approx(
        np.sqrt(0.4), abs=1e-5
    )


def test_cluster_tracks_recovers_genres_with_layer7_only() -> None:
    """A pure genre profile over the optional layer-7 block still separates genres."""
    paths, mat, truth = _synthetic_library(dim=32, seed=13)
    result = cl.cluster_tracks(
        paths,
        {"maest_logits": mat, "maest_layer7": mat * 0.5},
        weights={"maest_logits": 0.4, "maest_layer7": 0.25},
    )
    assert result is not None
    assert "maest_layer7" in result.sources_used
    best = max(_ari(truth, lv.labels) for lv in result.levels)
    assert best > 0.85, f"genre clustering failed to recover genres (ARI {best:.2f})"


def test_revision_encodes_gathered_source_versions() -> None:
    """Bumping any gathered source's version must change the cluster identity."""
    paths, mat, _ = _synthetic_library(n_genres=2, per_genre=12, dim=16)
    blocks = {"maest_logits": mat, "maest_layer7": mat}
    base = cl.cluster_tracks(
        paths,
        blocks,
        weights={"maest_logits": 0.4, "maest_layer7": 0.25},
        cache_versions=(1, 1, 1, 0, 1, 1, 1),
    )
    bumped = cl.cluster_tracks(
        paths,
        blocks,
        weights={"maest_logits": 0.4, "maest_layer7": 0.25},
        cache_versions=(1, 1, 1, 0, 1, 2, 1),  # layer-7 version 1 → 2
    )
    assert base is not None and bumped is not None
    assert base.revision != bumped.revision


def test_reduce_dimensions_caps_components() -> None:
    x = np.random.default_rng(3).normal(size=(50, 200)).astype(np.float32)
    assert cl.reduce_dimensions(x, 32).shape == (50, 32)
    # Never asks for more components than the data can support.
    assert cl.reduce_dimensions(x, 999).shape[1] <= 200


def test_knn_graph_is_connected_after_bridging() -> None:
    """Disconnected components make Leiden's resolution parameter inert."""
    rng = np.random.default_rng(5)
    # Two far-apart blobs: without bridging this graph has 2 components.
    blob_a = rng.normal(-50, 0.2, (30, 8))
    blob_b = rng.normal(50, 0.2, (30, 8))
    mat = np.vstack([blob_a, blob_b]).astype(np.float32)

    edges, weights = cl.build_knn_graph(mat, k=5, connect_components=True)
    assert len(edges) == len(weights)

    parent = list(range(len(mat)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    assert len({find(v) for v in range(len(mat))}) == 1


def test_knn_weights_are_non_negative() -> None:
    mat = np.random.default_rng(9).normal(size=(40, 16)).astype(np.float32)
    _, weights = cl.build_knn_graph(mat, k=6)
    assert all(w >= 0.0 for w in weights)


def test_cluster_tracks_recovers_known_genres() -> None:
    paths, mat, truth = _synthetic_library()
    result = cl.cluster_tracks(paths, {"maest_logits": mat}, weights={"maest_logits": 1.0})
    assert result is not None
    assert result.n_tracks == len(paths)

    best = max(_ari(truth, lv.labels) for lv in result.levels)
    assert best > 0.85, f"clustering failed to recover genres (best ARI {best:.2f})"


def test_cluster_tracks_returns_none_for_tiny_library() -> None:
    paths = [f"t{i}.mp3" for i in range(4)]
    mat = np.random.default_rng(0).normal(size=(4, 8)).astype(np.float32)
    assert cl.cluster_tracks(paths, {"maest_logits": mat}) is None


def test_cluster_tracks_rejects_row_count_mismatch() -> None:
    paths = [f"t{i}.mp3" for i in range(20)]
    mat = np.random.default_rng(0).normal(size=(19, 8)).astype(np.float32)
    assert cl.cluster_tracks(paths, {"maest_logits": mat}) is None


def test_multiple_resolutions_produce_a_hierarchy() -> None:
    paths, mat, _ = _synthetic_library(n_genres=6, per_genre=40, spread=1.1, seed=11)
    result = cl.cluster_tracks(
        paths,
        {"maest_logits": mat},
        weights={"maest_logits": 1.0},
        resolutions=(0.15, 1.0, 6.0),
    )
    assert result is not None
    counts = [lv.n_clusters for lv in result.levels]
    # Finer resolution must never produce fewer clusters than coarser.
    assert counts == sorted(counts), counts
    assert counts[-1] > counts[0]


def test_build_cluster_tree_nests_by_max_overlap() -> None:
    coarse = cl.ClusterLevel(
        resolution=0.4,
        labels=np.array([0, 0, 0, 1, 1], dtype=np.int32),
        n_clusters=2,
        sizes={0: 3, 1: 2},
        names={0: "Broad A", 1: "Broad B"},
    )
    fine = cl.ClusterLevel(
        resolution=1.5,
        labels=np.array([2, 2, 1, 1, 2], dtype=np.int32),
        n_clusters=3,
        sizes={1: 2, 2: 3},
        names={1: "Fine A", 2: "Fine B"},
    )
    tree = cl.build_cluster_tree([fine, coarse])
    assert [n["cluster"] for n in tree] == [0, 1]
    root_a, root_b = tree
    assert root_b["children"] == []
    # Both fine clusters attach to root A by majority overlap; neither is a
    # strict subset: Fine B has 3 tracks but only 2 overlap root A.
    by_cluster = {n["cluster"]: n for n in root_a["children"]}
    assert set(by_cluster) == {1, 2}
    assert by_cluster[2]["size"] == 3
    assert by_cluster[2]["overlap"] == 2
    # 1-1 tie between roots 0 and 1 resolves to the lower cluster id.
    assert by_cluster[1]["overlap"] == 1


def test_cluster_tracks_reports_phase_progress() -> None:
    """A library-wide run reports named phases so the UI can show progress."""
    paths, mat, _ = _synthetic_library(n_genres=4, per_genre=20, seed=3)
    seen: list[tuple[str, int, int]] = []

    result = cl.cluster_tracks(
        paths,
        {"maest_logits": mat},
        weights={"maest_logits": 1.0},
        resolutions=(0.15, 0.4, 1.5),
        on_progress=lambda phase, done, total: seen.append((phase, done, total)),
    )
    assert result is not None

    phases = [p for p, _, _ in seen]
    # One-shot phases bracket the per-resolution Leiden sweep.
    assert "pca" in phases and "graph" in phases
    leiden = [(d, t) for p, d, t in seen if p == "leiden"]
    assert leiden, "Leiden sweep reported no progress"
    assert [d for d, _ in leiden] == [1, 2, 3]
    assert {t for _, t in leiden} == {3}


def test_revision_is_deterministic_and_config_sensitive() -> None:
    paths, mat, _ = _synthetic_library(n_genres=3, per_genre=15)
    blocks = {"maest_logits": mat}
    a = cl.cluster_tracks(paths, blocks, weights={"maest_logits": 1.0})
    b = cl.cluster_tracks(paths, blocks, weights={"maest_logits": 1.0})
    assert a is not None and b is not None
    assert a.revision == b.revision

    c = cl.cluster_tracks(paths, blocks, weights={"maest_logits": 0.5})
    assert c is not None
    assert c.revision != a.revision


def test_revision_ignores_input_ordering() -> None:
    """Row order must not change identity, or caches would miss spuriously."""
    paths = [f"g/{i}.mp3" for i in range(12)]
    rev_a = cl.compute_clustering_revision(
        paths, {"maest": 1.0}, ["maest"], [1.0], 64, 10
    )
    rev_b = cl.compute_clustering_revision(
        list(reversed(paths)), {"maest": 1.0}, ["maest"], [1.0], 64, 10
    )
    assert rev_a == rev_b


def test_name_clusters_uses_member_vote_mode() -> None:
    """Names follow the most common member prediction, not the mean logit."""
    labels = np.array([0] * 4 + [1] * 4)
    logits = np.zeros((8, 3), dtype=np.float32)
    # Cluster 0: three tracks top out on Jungle, one extreme outlier on Gabber —
    # the mean favours Gabber, the mode favours Jungle.
    logits[:3, 1] = 2.0
    logits[3, 2] = 100.0
    logits[4:, 2] = 3.0  # cluster 1: unanimous Gabber

    names, evidence = cl.name_clusters(
        labels,
        logits,
        ["Electronic---Common", "Electronic---Jungle", "Electronic---Gabber"],
        top_k=2,
    )
    assert names[0] == "Jungle"
    assert names[1] == "Gabber"
    assert evidence[0][0] == ("Electronic---Jungle", 0.75)


def test_centroid_tracks_picks_member_closest_to_cluster_mean() -> None:
    labels = np.array([0, 0, 0, 1, 1], dtype=np.int32)
    coords = np.array(
        [[0.0, 0.0], [2.0, 0.0], [10.0, 0.0], [5.0, 5.0], [5.0, 6.0]],
        dtype=np.float32,
    )
    paths = [f"p{i}.mp3" for i in range(5)]
    centroids = cl.centroid_tracks(labels, coords, paths)
    # Cluster 0 centroid is (4, 0): p1 (2,0) is closest, p2 (10,0) is farther.
    assert centroids[0] == "p1.mp3"
    # Cluster 1 centroid is (5, 5.5): p3 (5,5) is closer than p4 (5,6).
    assert centroids[1] == "p3.mp3"


def test_name_clusters_tolerates_missing_logits() -> None:
    labels = np.array([0, 0, 1, 1])
    assert cl.name_clusters(labels, None, ["a", "b"]) == ({}, {})
    assert cl.name_clusters(labels, np.zeros((4, 2), np.float32), None) == ({}, {})


def _logits_from_top_styles(
    rows: list[list[int]], n_styles: int = 8
) -> np.ndarray:
    """One-hot-ish logits whose argmax per row is the requested style index."""
    out = np.zeros((len(rows), n_styles), dtype=np.float32)
    for i, choices in enumerate(rows):
        for style in choices:
            out[i, style] = 1.0
    return out


def test_name_clusters_ignores_unsupported_tail_styles() -> None:
    """A 2% tail style must never name a cluster when stronger styles exist."""
    # Cluster 0: Hardcore 56%, Happy Hardcore 12%, Hard Trance 10%, then tails.
    # Cluster 1: unanimous Dubstep.
    rows = (
        [[0]] * 28
        + [[1]] * 6
        + [[2]] * 5
        + [[3]] * 4
        + [[4]] * 3
        + [[5]] * 2
        + [[6]] * 1
        + [[7]] * 1
        + [[6]] * 5
    )
    labels = np.array([0] * 50 + [1] * 5, dtype=np.int32)
    style_names = [
        "Electronic---Hardcore",
        "Electronic---Happy Hardcore",
        "Electronic---Hard Trance",
        "Electronic---Drum n Bass",
        "Electronic---Techno",
        "Electronic---Psy-Trance",
        "Electronic---Dubstep",
        "Electronic---Trap",
    ]
    names, _evidence = cl.name_clusters(
        labels, _logits_from_top_styles(rows), style_names
    )
    assert names[0] == "Hardcore / Happy Hardcore"
    assert names[1] == "Dubstep"


def test_name_clusters_keeps_style_phrases_atomic() -> None:
    """Do not token-strip a multi-word style to avoid repeating a prefix."""
    rows = [[0]] * 30 + [[1]] * 10
    labels = np.zeros(40, dtype=np.int32)
    names, _ = cl.name_clusters(
        labels,
        _logits_from_top_styles(rows, n_styles=2),
        ["Electronic---House", "Electronic---Deep House"],
    )
    assert names[0] == "House / Deep House"


def test_name_clusters_adds_contrastive_terms_to_single_name_duplicates() -> None:
    """Two single-name siblings both get a slash + the style that differentiates them."""
    rows = (
        [[0]] * 16 + [[1]] * 3 + [[2]] * 1
        + [[0]] * 16 + [[3]] * 3 + [[4]] * 1
    )
    labels = np.array([0] * 20 + [1] * 20, dtype=np.int32)
    styles = [
        "Electronic---Dubstep",
        "Electronic---Drum n Bass",
        "Electronic---Techno",
        "Electronic---Trap",
        "Electronic---Halftime",
    ]
    names, _ = cl.name_clusters(
        labels, _logits_from_top_styles(rows, n_styles=5), styles
    )
    assert names[0] == "Dubstep / Drum n Bass"
    assert names[1] == "Dubstep / Trap"


def test_name_clusters_flips_weakest_confidence_double_name_to_contrastive() -> None:
    """Only the weaker double-named sibling has its second label flipped."""
    rows = (
        [[0]] * 12 + [[1]] * 8
        + [[0]] * 8 + [[1]] * 6 + [[2]] * 4 + [[3]] * 2
    )
    labels = np.array([0] * 20 + [1] * 20, dtype=np.int32)
    styles = [
        "Electronic---Deep House",
        "Electronic---House",
        "Electronic---Tech House",
        "Electronic---Disco",
    ]
    names, _ = cl.name_clusters(
        labels, _logits_from_top_styles(rows, n_styles=4), styles
    )
    assert names[0] == "Deep House / House"
    assert names[1] == "Deep House / Tech House"


def test_name_clusters_keeps_duplicate_names_plain_without_evidence() -> None:
    rows = [[0]] * 20
    labels = np.array([0] * 10 + [1] * 5 + [2] * 5, dtype=np.int32)
    names, evidence = cl.name_clusters(
        labels,
        _logits_from_top_styles(rows, n_styles=1),
        ["Electronic---Dubstep"],
    )
    assert names == {0: "Dubstep", 1: "Dubstep", 2: "Dubstep"}
    # Evidence stays plain style data.
    assert evidence[1] == [("Electronic---Dubstep", 1.0)]


def test_build_cluster_tree_adds_relative_display_names() -> None:
    coarse = cl.ClusterLevel(
        resolution=0.4,
        labels=np.array([0, 0, 0, 1, 1, 1], dtype=np.int32),
        n_clusters=2,
        sizes={0: 3, 1: 3},
        names={0: "Deep House / Tech House", 1: "Dub / Dancehall"},
    )
    fine = cl.ClusterLevel(
        resolution=1.5,
        labels=np.array([2, 2, 3, 3, 4, 4], dtype=np.int32),
        n_clusters=3,
        sizes={2: 2, 3: 2, 4: 2},
        names={2: "Deep House / House", 3: "Tech House / Trance", 4: "Dub / Dancehall"},
    )
    tree = cl.build_cluster_tree([fine, coarse])
    by_name = {n["name"]: n for n in tree}
    # Ancestor labels are hidden in the displayed label, but the intrinsic
    # name stays intact.
    assert by_name["Deep House / Tech House"]["display_name"] == "Deep House / Tech House"
    children = {
        n["name"]: n["display_name"]
        for n in by_name["Deep House / Tech House"]["children"]
    }
    assert children == {
        "Deep House / House": "House",
        "Tech House / Trance": "Trance",
    }
    # No distinct label left once the parent already said everything.
    fine_root = by_name["Dub / Dancehall"]["children"][0]
    assert fine_root["name"] == "Dub / Dancehall"
    assert fine_root["display_name"] == "Dub / Dancehall"


def test_cluster_result_level_picks_nearest_resolution() -> None:
    paths, mat, _ = _synthetic_library(n_genres=3, per_genre=15)
    result = cl.cluster_tracks(
        paths, {"maest_logits": mat}, weights={"maest_logits": 1.0},
        resolutions=(0.2, 1.0, 5.0),
    )
    assert result is not None
    assert result.level(0.9).resolution == 1.0
    assert result.level(100.0).resolution == 5.0


def test_assignments_cover_every_path() -> None:
    paths, mat, _ = _synthetic_library(n_genres=3, per_genre=15)
    result = cl.cluster_tracks(paths, {"maest_logits": mat}, weights={"maest_logits": 1.0})
    assert result is not None
    assignments = result.assignments()
    assert len(assignments) == len(paths)
    assert {a.path for a in assignments} == set(paths)
    for a in assignments:
        assert set(a.by_resolution) == {lv.resolution for lv in result.levels}


@pytest.mark.skipif(not cl.leiden_available(), reason="leidenalg not installed")
def test_leiden_reports_modularity() -> None:
    paths, mat, _ = _synthetic_library(n_genres=4, per_genre=25)
    result = cl.cluster_tracks(paths, {"maest_logits": mat}, weights={"maest_logits": 1.0})
    assert result is not None
    assert any(lv.modularity is not None for lv in result.levels)


def test_reduce_dimensions_randomized_matches_full_svd_subspace() -> None:
    rng = np.random.default_rng(0)
    n, dim = 80, 24
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    scales = 2.0 ** (-np.arange(dim) / 2.0)
    x = (rng.normal(size=(n, dim)) * scales) @ q.T
    x = x.astype(np.float32)
    k = 8
    red = cl.reduce_dimensions(x, k)
    # Deterministic across calls.
    assert np.array_equal(red, cl.reduce_dimensions(x, k))
    centred = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    ref = (centred @ vt[:k].T).astype(np.float32)

    def _standardize(mat: np.ndarray) -> np.ndarray:
        mu = mat.mean(axis=0, keepdims=True)
        sd = mat.std(axis=0, keepdims=True)
        sd[sd < 1e-9] = 1.0
        return (mat - mu) / sd

    # Leading subspace parity (signs can differ between solvers).
    cos = np.linalg.svd(_standardize(red).T @ _standardize(ref), compute_uv=False)
    assert cos.min() > 0.9


def test_cluster_tracks_reuses_previous_result_on_same_revision(monkeypatch) -> None:
    paths, mat, _ = _synthetic_library(n_genres=3, per_genre=15, seed=4)
    blocks = {"maest_logits": mat}
    first = cl.cluster_tracks(paths, blocks, weights={"maest_logits": 1.0})
    assert first is not None

    def fail_reduce(*_args, **_kwargs):
        raise AssertionError("PCA should be skipped when revision is unchanged")

    monkeypatch.setattr(cl, "reduce_dimensions", fail_reduce)
    second = cl.cluster_tracks(
        paths, blocks, weights={"maest_logits": 1.0}, previous_result=first
    )
    assert second is first


def test_features_block_uses_tuned_recipe_and_matches_map_encoding() -> None:
    """Clustering's features block matches the map for a tuned blend/mask."""
    import backend.embeddings.layout as layout

    rng = np.random.default_rng(11)
    raw = rng.uniform(size=(12, 6)).astype(np.float32)
    mask = np.array([1, 0, 1, 1, 0, 1], dtype=np.float32)
    blend = 0.7
    present = np.array([True] * 10 + [False, False])
    block = raw.copy()
    block[~present] = 0.0

    mat, used, _ = cl.build_weighted_matrix(
        {"features": block},
        {"features": 0.3},
        source_present={"features": present},
        feature_mask=mask,
        features_blend=blend,
    )
    assert used == ["features"]
    expected_rows = [
        layout.prepare_feature_row(raw[i], mask, blend) for i in range(10)
    ] + [np.zeros(6, dtype=np.float32), np.zeros(6, dtype=np.float32)]
    expected = np.stack(expected_rows) * float(np.sqrt(0.3))
    assert np.allclose(mat, expected, atol=1e-5)
    # Masked columns are zero and present rows carry the tuned blend norm.
    assert np.all(mat[:, [1, 4]] == 0.0)
    assert np.allclose(
        np.linalg.norm(mat[:10], axis=1), blend * np.sqrt(0.3), atol=1e-5
    )
    assert np.all(mat[10:] == 0.0)


def test_cluster_revision_tracks_features_recipe_when_block_is_used() -> None:
    paths, mat, _ = _synthetic_library(n_genres=3, per_genre=10, dim=6)
    blocks = {"features": mat}
    weights = {"features": 1.0}
    base = cl.cluster_tracks(paths, blocks, weights=weights)
    assert base is not None
    masked = cl.cluster_tracks(
        paths,
        blocks,
        weights=weights,
        feature_mask=np.array([1, 1, 1, 1, 1, 0], dtype=np.float32),
    )
    assert masked is not None and masked.revision != base.revision
    adjusted = cl.cluster_tracks(
        paths, blocks, weights=weights, features_blend=0.8
    )
    assert adjusted is not None and adjusted.revision != base.revision
    assert base.features_blend == pytest.approx(0.42)
    assert base.feature_mask == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert adjusted.features_blend == pytest.approx(0.8)
    assert masked.feature_mask == [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]

    # With the features block unused the recipe cannot change the space.
    other = cl.cluster_tracks(
        paths,
        {"features": mat, "maest_logits": mat},
        weights={"maest_logits": 1.0, "features": 0.0},
    )
    other_tuned = cl.cluster_tracks(
        paths,
        {"features": mat, "maest_logits": mat},
        weights={"maest_logits": 1.0, "features": 0.0},
        feature_mask=np.array([1, 1, 1, 1, 1, 0], dtype=np.float32),
        features_blend=0.8,
    )
    assert other is not None and other_tuned is not None
    assert other.revision == other_tuned.revision


# ─── external-track nearest-cluster assignment ──────────────


def _genre_centroids(mat: np.ndarray, truth: np.ndarray) -> dict[int, np.ndarray]:
    return {
        int(g): mat[truth == g].mean(axis=0).astype(np.float32)
        for g in sorted(set(truth.tolist()))
    }


def _majority_cluster(labels: np.ndarray, truth: np.ndarray, genre: int) -> int:
    vals, counts = np.unique(labels[truth == genre], return_counts=True)
    return int(vals[int(np.argmax(counts))])


def test_external_tracks_are_assigned_to_nearest_library_cluster() -> None:
    paths, mat, truth = _synthetic_library(n_genres=4, per_genre=30, dim=32, spread=0.4, seed=5)
    centroids = _genre_centroids(mat, truth)
    genres = sorted(centroids)
    ext_mat = np.stack([centroids[g] for g in genres], axis=0)
    ext_paths = [f"ext/g{g}.mp3" for g in genres]
    result = cl.cluster_tracks(
        paths,
        {"maest_logits": mat},
        weights={"maest_logits": 1.0},
        resolutions=(0.15, 0.4),
        external_paths=ext_paths,
        external_blocks={"maest_logits": ext_mat},
    )
    assert result is not None
    # Externals never enter the fitted track set, sizes or tree membership.
    assert result.paths == paths
    assert result.n_tracks == len(paths)
    assert result.external_paths == ext_paths
    for lv in result.levels:
        assigned = result.external_labels[lv.resolution]
        assert len(assigned) == len(ext_paths)
        assert sum(lv.sizes.values()) == len(paths)
        for g, cid in zip(genres, assigned):
            assert cid == _majority_cluster(lv.labels, truth, g)


def test_external_assignment_tolerates_missing_optional_blocks() -> None:
    paths, mat, truth = _synthetic_library(n_genres=3, per_genre=25, dim=24, spread=0.4, seed=8)
    centroids = _genre_centroids(mat, truth)
    genres = sorted(centroids)
    ext_mat = np.stack([centroids[g] for g in genres], axis=0)
    ext_paths = [f"ext/g{g}.mp3" for g in genres]
    result = cl.cluster_tracks(
        paths,
        {"maest_logits": mat, "maest": mat * 0.5},
        weights={"maest_logits": 0.6, "maest": 0.4},
        resolutions=(0.15, 0.4),
        external_paths=ext_paths,
        # Only logits supplied; the missing maest block must stay zero.
        external_blocks={"maest_logits": ext_mat},
    )
    assert result is not None
    for lv in result.levels:
        assigned = result.external_labels[lv.resolution]
        assert len(assigned) == len(genres)
        for g, cid in zip(genres, assigned):
            assert cid == _majority_cluster(lv.labels, truth, g)


def test_external_assignment_ignores_bad_block_shapes() -> None:
    paths, mat, _ = _synthetic_library(n_genres=3, per_genre=20, dim=16, seed=2)
    result = cl.cluster_tracks(
        paths,
        {"maest_logits": mat},
        weights={"maest_logits": 1.0},
        external_paths=["ext/x.mp3"],
        external_blocks={"maest_logits": np.ones((2, 99), dtype=np.float32)},
    )
    assert result is not None
    # Bad rows are zeroed rather than crashing or misassigning from garbage.
    assert result.external_labels == {}


def test_revision_includes_external_track_set() -> None:
    paths, mat, truth = _synthetic_library(n_genres=3, per_genre=15, dim=16, seed=3)
    centroids = _genre_centroids(mat, truth)
    ext = np.stack([centroids[0]], axis=0)
    base = cl.cluster_tracks(
        paths,
        {"maest_logits": mat},
        weights={"maest_logits": 1.0},
        external_paths=["ext/a.mp3"],
        external_blocks={"maest_logits": ext},
    )
    assert base is not None
    library_only = cl.cluster_tracks(
        paths, {"maest_logits": mat}, weights={"maest_logits": 1.0}
    )
    assert library_only is not None and library_only.revision != base.revision
    more = cl.cluster_tracks(
        paths,
        {"maest_logits": mat},
        weights={"maest_logits": 1.0},
        external_paths=["ext/a.mp3", "ext/b.mp3"],
        external_blocks={"maest_logits": np.repeat(ext, 2, axis=0)},
    )
    assert more is not None and more.revision != base.revision
    reused = cl.cluster_tracks(
        paths,
        {"maest_logits": mat},
        weights={"maest_logits": 1.0},
        external_paths=["ext/a.mp3"],
        external_blocks={"maest_logits": ext},
        previous_result=base,
    )
    assert reused is base
