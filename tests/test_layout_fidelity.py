"""Unit tests for the layout fidelity harness.

The harness scores a 2-D layout against its high-dimensional embedding; these
tests pin each metric's definition (an identical layout scores 1.0, a shuffled one
drops below 1.0), the weight hold-out control, the derivative residual order,
near-duplicate collapse, and the operational invariants (row permutation, scale,
insertion batches and byte-stable old coordinates).
"""

from __future__ import annotations

import numpy as np
import pytest

from backend.embeddings.layout_fidelity import (
    boundary_recall,
    derivative_correctness,
    near_duplicate_collapse,
    neighbourhood_recall,
    trustworthiness,
    weight_holdout_generalization,
)


def _clustered(n: int, d: int = 2, seed: int = 0) -> np.ndarray:
    """A matrix with two well-separated clusters, so neighbours are unambiguous."""
    rng = np.random.default_rng(seed)
    a = rng.normal(loc=0.0, scale=0.01, size=(n // 2, d))
    b = rng.normal(loc=5.0, scale=0.01, size=(n - n // 2, d))
    return np.vstack([a, b]).astype(np.float32)


def test_perfect_layout_scores_one():
    hi = _clustered(40)
    # The layout *is* the embedding: every neighbour is trivially kept.
    assert neighbourhood_recall(hi, hi, k=5) == pytest.approx(1.0)


def test_shuffled_layout_scores_below_one():
    hi = _clustered(40)
    lo = hi.copy()
    # Move one point across the clusters: some of its neighbours are lost.
    lo[0] = lo[-1]
    score = neighbourhood_recall(hi, lo, k=5)
    assert 0.0 <= score < 1.0


def test_neighbourhood_recall_is_bounded_by_k():
    hi = _clustered(20)
    # k above n-1 is clamped rather than raising.
    assert neighbourhood_recall(hi, hi, k=1000) == pytest.approx(1.0)


def test_mismatched_or_empty_inputs_score_zero():
    hi = _clustered(10)
    lo = _clustered(9)
    assert neighbourhood_recall(hi, lo, k=3) == 0.0
    assert neighbourhood_recall(np.empty((0, 4)), np.empty((0, 2)), k=3) == 0.0
    # A 1-D input is malformed, not a two-column layout.
    assert neighbourhood_recall(hi[:, 0], hi[:, 0], k=3) == 0.0


def test_sampling_is_deterministic():
    # An 8-D embedding laid out on its first two dims is not a perfect match,
    # so the sampled score is a real number rather than a trivial 1.0.
    hi = _clustered(60, d=8)
    lo = np.asarray(hi[:, :2], dtype=np.float32)
    a = neighbourhood_recall(hi, lo, k=5, sample=20, seed=1)
    b = neighbourhood_recall(hi, lo, k=5, sample=20, seed=1)
    assert 0.0 <= a < 1.0
    assert a == b


# ── trustworthiness ──────────────────────────────────────────────


def test_trustworthiness_perfect_layout_and_mismatch():
    hi = _clustered(40, d=6)
    assert trustworthiness(hi, hi, k=5) == pytest.approx(1.0)
    # A scrambled layout keeps at most a few true neighbours.
    rng = np.random.default_rng(3)
    shuffled = hi[rng.permutation(len(hi))]
    score = trustworthiness(hi, shuffled, k=5)
    assert 0.0 <= score < 1.0
    assert trustworthiness(hi, hi[:-1], k=5) == 0.0
    assert trustworthiness(np.empty((0, 3)), np.empty((0, 2)), k=5) == 0.0


def test_trustworthiness_matches_sklearn_full_definition():
    sklearn_manifold = pytest.importorskip("sklearn.manifold")
    rng = np.random.default_rng(7)
    hi = rng.normal(size=(90, 5)).astype(np.float32)
    lo = (hi[:, :2] + rng.normal(scale=0.2, size=(90, 2))).astype(np.float32)
    expected = float(
        sklearn_manifold.trustworthiness(hi, lo, n_neighbors=6, metric="euclidean")
    )
    assert trustworthiness(hi, lo, k=6) == pytest.approx(expected, abs=1e-9)


def test_trustworthiness_sampling_is_deterministic():
    hi = _clustered(80, d=8)
    lo = np.asarray(hi[:, :2], dtype=np.float32)
    a = trustworthiness(hi, lo, k=5, sample=24, seed=2)
    b = trustworthiness(hi, lo, k=5, sample=24, seed=2)
    assert 0.0 <= a <= 1.0
    assert a == b


# ── near-duplicate collapse ──────────────────────────────────────


def test_near_duplicate_collapse_measures_pairs_and_points():
    rng = np.random.default_rng(4)
    hi = rng.normal(size=(20, 8)).astype(np.float32)
    lo = rng.normal(scale=0.3, size=(20, 2)).astype(np.float32)
    # Four exact duplicate pairs in high-dim, collapsed onto one 2-D point each.
    for k in range(4):
        hi[2 * k + 1] = hi[2 * k]
        lo[2 * k + 1] = lo[2 * k]
    stats = near_duplicate_collapse(hi, lo, threshold=0.999, collapse_eps=1e-6)
    assert stats["near_duplicate_track_share"] == pytest.approx(8 / 20)
    assert stats["near_duplicate_pair_share"] == pytest.approx(4 / (20 * 19 / 2))
    assert stats["collapse_fraction"] == pytest.approx(1.0)
    assert stats["collapsed_track_share"] == pytest.approx(8 / 20)

    # Separate one duplicate pair in 2-D: only 3 of 4 near-duplicate pairs collapse.
    lo[1] += np.array([0.5, 0.0], dtype=np.float32)
    stats = near_duplicate_collapse(hi, lo, threshold=0.999, collapse_eps=1e-6)
    assert stats["collapse_fraction"] == pytest.approx(3 / 4)
    assert stats["collapsed_track_share"] == pytest.approx(6 / 20)

    # Raise the similarity threshold above the exact-duplicate floor? Exact
    # duplicates have cosine 1.0, so use a threshold above 1 to get no pairs.
    none = near_duplicate_collapse(hi, lo, threshold=1.01)
    assert none["near_duplicate_pair_share"] == 0.0
    assert none["collapse_fraction"] == 0.0


def test_near_duplicate_collapse_degenerate_and_sampling():
    hi = _clustered(20)
    zeros = near_duplicate_collapse(hi[:10], hi[:9])
    assert all(v == 0.0 for v in zeros.values())
    assert all(v == 0.0 for v in near_duplicate_collapse(hi[:1], hi[:1]).values())
    a = near_duplicate_collapse(hi, hi, threshold=0.999, sample=8, seed=5)
    b = near_duplicate_collapse(hi, hi, threshold=0.999, sample=8, seed=5)
    assert a == b


# ── weight hold-out generalization ───────────────────────────────


def _weighted_reference(blocks, weights):
    parts = []
    for s, block in blocks.items():
        scale = float(np.sqrt(max(float(weights.get(s, 1.0)), 0.0)))
        parts.append(np.asarray(block, dtype=np.float32) * scale)
    return np.concatenate(parts, axis=1)


def test_weight_holdout_rewards_a_weight_dependent_surface():
    rng = np.random.default_rng(12)
    n = 60
    # Two independent 1-D source signals; which pairs are nearest changes with
    # the weight ratio between them.
    blocks = {
        "a": rng.normal(size=(n, 1)).astype(np.float32),
        "b": rng.normal(size=(n, 1)).astype(np.float32),
    }
    w0 = {"a": 1.0, "b": 0.0}
    holdout = [
        {"a": 0.0, "b": 1.0},
        {"a": 0.05, "b": 1.0},
        {"a": 0.1, "b": 1.0},
    ]

    def responsive(w):
        return _weighted_reference(blocks, w)

    def stationary(w):
        return _weighted_reference(blocks, w0)

    good = weight_holdout_generalization(
        blocks, responsive, w0, holdout, k=3
    )
    assert good["mean_recall"] == pytest.approx(1.0)
    assert good["min_recall"] == pytest.approx(1.0)
    # A stationary map is perfectly smooth but fails the held-out weight check.
    assert good["stationary_recall"] < 0.8
    assert good["stationary_gain"] > 0.2

    flat = weight_holdout_generalization(blocks, stationary, w0, holdout, k=3)
    assert flat["mean_recall"] == pytest.approx(flat["stationary_recall"])
    assert flat["stationary_gain"] == pytest.approx(0.0)
    assert flat["mean_recall"] < 0.8


def test_weight_holdout_degenerate_inputs_return_zeros():
    zeros = {
        "mean_recall": 0.0,
        "min_recall": 0.0,
        "stationary_recall": 0.0,
        "stationary_gain": 0.0,
    }
    assert weight_holdout_generalization({}, lambda w: np.empty((0, 2)), {}, [{}]) == zeros
    blocks = {"a": np.zeros((5, 1), dtype=np.float32)}
    assert weight_holdout_generalization(blocks, lambda w: np.zeros((5, 2)), {"a": 1.0}, []) == zeros
    bad = {"a": np.zeros((5, 1), dtype=np.float32), "b": np.zeros((4, 1), dtype=np.float32)}
    assert weight_holdout_generalization(bad, lambda w: np.zeros((5, 2)), {"a": 1.0}, [{"a": 1.0}]) == zeros


# ── derivative correctness ────────────────────────────────────────


def _landmark_model(seed: int = 0, n: int = 80, m: int = 8):
    from backend.embeddings.landmark_projection import LandmarkModel

    rng = np.random.default_rng(seed)
    sources = ("a", "b", "c")
    return LandmarkModel(
        paths=[f"t{i}.mp3" for i in range(n)],
        sources=sources,
        delta={s: (rng.random((n, m)).astype(np.float32) * 4.0) for s in sources},
        coeffs=rng.normal(size=(m, 2)),
        base=rng.random((n, 2)).astype(np.float32),
        tau=1.0,
        weights0={"a": 0.4, "b": 0.35, "c": 0.25},
    )


def test_derivative_correctness_expects_quadratic_residual():
    model = _landmark_model(seed=1)
    result = derivative_correctness(
        model.evaluate,
        model.raw_jacobian,
        model.weights0,
        direction={"a": 1.0, "b": -0.4, "c": 0.25},
        steps=(1e-1, 1e-2, 1e-3),
    )
    residuals = result["residuals"]
    assert len(residuals) == 3
    assert residuals[1] < residuals[0] / 10
    assert residuals[2] < residuals[1] / 10
    assert result["observed_order"] == pytest.approx(2.0, abs=0.3)


def test_derivative_correctness_catches_a_stationary_derivative():
    model = _landmark_model(seed=2)
    zero_jac = {s: np.zeros_like(model.base) for s in model.sources}
    result = derivative_correctness(
        model.evaluate,
        zero_jac,
        model.weights0,
        direction={"a": 1.0, "b": 0.0, "c": 0.0},
        steps=(1e-2, 1e-3),
    )
    # A zero derivative does not converge; residual scales with the step (order 1).
    assert result["observed_order"] == pytest.approx(1.0, abs=0.2)
    assert result["residuals"][0] > 1e-3


def test_derivative_correctness_exact_linear_map_has_zero_residual():
    weights0 = {"a": 0.5}

    def evaluate(w):
        return np.column_stack([np.arange(10) * w["a"], np.ones(10)])

    jac = {"a": np.column_stack([np.arange(10), np.zeros(10)])}
    result = derivative_correctness(
        evaluate, jac, weights0, steps=(1e-1, 1e-2, 1e-3)
    )
    assert max(result["residuals"]) < 1e-12
    assert result["observed_order"] is None


# ── operational checks ────────────────────────────────────────────


def test_metrics_are_row_permutation_invariant():
    rng = np.random.default_rng(13)
    hi = rng.normal(size=(70, 5)).astype(np.float32)
    lo = rng.normal(size=(70, 2)).astype(np.float32)
    groups = (hi[:, 0] > 0).astype(np.int32)
    perm = rng.permutation(len(hi))

    assert neighbourhood_recall(hi, lo, k=5) == pytest.approx(
        neighbourhood_recall(hi[perm], lo[perm], k=5), abs=1e-12
    )
    assert trustworthiness(hi, lo, k=5) == pytest.approx(
        trustworthiness(hi[perm], lo[perm], k=5), abs=1e-9
    )
    a = near_duplicate_collapse(hi, lo, threshold=0.9)
    b = near_duplicate_collapse(hi[perm], lo[perm], threshold=0.9)
    for key in a:
        assert a[key] == pytest.approx(b[key], abs=1e-9)
    ba = boundary_recall(hi, lo, groups, k=5, sample=None)
    bb = boundary_recall(hi[perm], lo[perm], groups[perm], k=5, sample=None)
    for key in ba:
        assert ba[key] == pytest.approx(bb[key], abs=1e-12)


def test_harness_scales_to_a_few_thousand_points_on_synthetic_data():
    # A cheap scale check: no real library, sampled neighbour search only.
    rng = np.random.default_rng(14)
    n = 3000
    hi = rng.normal(size=(n, 8)).astype(np.float32)
    lo = hi[:, :2].copy()
    recall = neighbourhood_recall(hi, lo, k=10, sample=256, seed=42)
    trust = trustworthiness(hi, lo, k=10, sample=256, seed=42)
    collapse = near_duplicate_collapse(
        hi, lo, threshold=0.999, sample=128, seed=42
    )
    assert 0.0 <= recall <= 1.0
    assert 0.0 <= trust <= 1.0
    assert all(np.isfinite(v) for v in collapse.values())


class _StubFeatureCache:
    def __init__(self, clap, feats):
        self._maps = {"clap": clap, "features": feats}

    def get_all(self, source, fingerprints, version=0):
        del version
        m = self._maps.get(source, {})
        return {fp: m[fp] for fp in fingerprints if fp in m}


def _placement_fixture(n_base: int = 36, batches: tuple[int, ...] = (4, 5)):
    rng = np.random.default_rng(6)
    clap, feats, infos = {}, {}, []
    # Unique fingerprints: the composite gather keeps a process-wide prepared
    # source-row LRU keyed by fingerprint, so reusing "fp0…" would leak vectors
    # into other tests.
    for i in range(n_base):
        fp = f"fidfp{i}"
        clap[fp] = rng.standard_normal(6).astype(np.float32)
        feats[fp] = rng.standard_normal(6).astype(np.float32)
        infos.append({"path": f"a/b/t{i}.mp3", "fingerprint": fp})
    base_vecs = np.array([clap[t["fingerprint"]] for t in infos])
    base_vecs = base_vecs / (np.linalg.norm(base_vecs, axis=1, keepdims=True) + 1e-9)
    base = [
        {"path": t["path"], "x": float(base_vecs[i, 0]), "y": float(base_vecs[i, 1])}
        for i, t in enumerate(infos)
    ]
    extra_batches = []
    idx = 0
    for size in batches:
        batch = []
        for _ in range(size):
            fp = f"fidxfp{idx}"
            clap[fp] = rng.standard_normal(6).astype(np.float32)
            feats[fp] = rng.standard_normal(6).astype(np.float32)
            batch.append({"path": f"x/ext/t{idx}.mp3", "fingerprint": fp})
            idx += 1
        extra_batches.append(batch)
    return _StubFeatureCache(clap, feats), infos, base, extra_batches


def test_insertion_batches_keep_old_coordinates_byte_stable():
    from backend.embeddings.landmark_projection import build_landmark_model

    cache, infos, base, batches = _placement_fixture()
    kwargs = {
        "sources": ("clap", "features"),
        "feature_mask": np.ones(6, dtype=np.float32),
        "features_blend": 0.5,
        "n_landmarks": 16,
    }
    plain = build_landmark_model(infos, cache, base, **kwargs)
    first = build_landmark_model(infos, cache, base, place_infos=batches[0], **kwargs)
    both = build_landmark_model(
        infos, cache, base, place_infos=batches[0] + batches[1], **kwargs
    )
    assert plain is not None and first is not None and both is not None
    g0 = plain.evaluate(plain.weights0)
    g1 = first.evaluate(first.weights0)
    g2 = both.evaluate(both.weights0)
    assert len(first.paths) == len(infos) + len(batches[0])
    assert len(both.paths) == len(infos) + len(batches[0]) + len(batches[1])

    # Old rows are bit-identical after each insertion batch — the base chart and
    # earlier placed tracks never move when later batches arrive.
    assert g1[: len(infos)].tobytes() == g0.tobytes()
    assert g2[: g1.shape[0]].tobytes() == g1.tobytes()
