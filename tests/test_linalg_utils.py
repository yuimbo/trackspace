"""The SVD helper's fallback and the folder-PC guard against degenerate blocks.

The real trigger is a finite but numerically rank-deficient folder block, where LAPACK's
``gesdd`` (what ``np.linalg.svd`` drives) raises "SVD did not converge" while scipy's
``gesvd`` converges. The fallback is exercised deterministically here by forcing the
default driver to fail.
"""

from __future__ import annotations

import numpy as np
import pytest

from backend.embeddings import linalg_utils
from backend.embeddings.semantic_weighting import _folder_orthogonal_pc_directions


def test_svd_singular_matches_numpy_on_a_normal_matrix():
    mat = np.random.default_rng(0).normal(size=(10, 6))
    _, s, vt = linalg_utils.svd_singular(mat)
    _, s_ref, vt_ref = np.linalg.svd(mat, full_matrices=False)
    assert np.allclose(s, s_ref)
    assert vt.shape == vt_ref.shape


def test_svd_singular_falls_back_when_gesdd_fails(monkeypatch):
    mat = np.random.default_rng(1).normal(size=(12, 5))
    _, s_ref, _ = np.linalg.svd(mat, full_matrices=False)

    def boom(*_a, **_k):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "svd", boom)
    _, s, vt = linalg_utils.svd_singular(mat)
    assert np.allclose(s, s_ref)
    assert vt.shape == (5, 5)


def test_folder_pc_directions_skip_a_non_finite_block():
    # A NaN row must be skipped, not fed to the SVD (which would raise).
    block = np.random.default_rng(2).normal(size=(10, 6))
    block[0, 0] = np.nan
    d_unit = np.zeros(6)
    d_unit[0] = 1.0
    assert (
        _folder_orthogonal_pc_directions(
            block, d_unit, max_components=2, min_second_sv_ratio=0.18
        )
        == []
    )


# ── Iterative closest point refinement ───────────────────────


def test_icp_rigid_recovers_a_small_rotation_and_translation():
    rng = np.random.default_rng(4)
    dst = rng.normal(size=(120, 2)) * np.array([2.0, 0.7])
    ang = np.deg2rad(6.0)
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    # src is slightly rotated/shifted relative to dst; ICP should undo it.
    src = dst @ rot.T + np.array([0.05, -0.04])
    res = linalg_utils.icp_align(src, dst, mode="rigid", max_iter=50, tol=1e-6)
    assert res is not None
    assert res.converged
    assert res.iterations <= 50
    assert res.final_rmse < res.initial_rmse
    aligned = src @ res.linear.T + res.translation
    assert np.sqrt(np.mean(np.sum((aligned - dst) ** 2, axis=1))) < 0.02
    # Rigid only: pairwise distances are unchanged.
    d0 = np.linalg.norm(src[:, None] - src[None], axis=-1)
    d1 = np.linalg.norm(aligned[:, None] - aligned[None], axis=-1)
    mask = d0 > 1e-9
    assert np.allclose(d1[mask] / d0[mask], 1.0, atol=1e-9)
    assert abs(np.linalg.det(res.linear)) == pytest.approx(1.0, abs=1e-9)


def test_icp_affine_refines_a_mild_linear_distortion_better_than_rigid():
    rng = np.random.default_rng(5)
    dst = rng.normal(size=(150, 2)) * np.array([2.0, 0.7])
    ang = np.deg2rad(4.0)
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    shear = np.array([[1.0, 0.06], [0.0, 1.0]])
    src = dst @ (rot @ shear).T + np.array([0.03, -0.02])
    rigid = linalg_utils.icp_align(src, dst, mode="rigid")
    affine = linalg_utils.icp_align(src, dst, mode="affine")
    assert rigid is not None and affine is not None
    assert affine.iterations > 0
    assert affine.final_rmse <= affine.initial_rmse
    assert affine.final_rmse < rigid.final_rmse
    assert affine.final_rmse < 0.01


def test_icp_never_returns_worse_than_the_initial_alignment():
    rng = np.random.default_rng(6)
    src = rng.normal(size=(80, 2))
    dst = rng.normal(size=(80, 2)) * 3.0 + np.array([10.0, -5.0])
    for mode in ("rigid", "affine"):
        res = linalg_utils.icp_align(src, dst, mode=mode)
        assert res is not None
        assert res.final_rmse <= res.initial_rmse + 1e-12
    zero = linalg_utils.icp_align(src, dst, mode="rigid", max_iter=0)
    assert zero is not None
    assert zero.iterations == 0
    assert np.array_equal(zero.linear, np.eye(2))
    assert np.array_equal(zero.translation, np.zeros(2))
    assert zero.final_rmse == zero.initial_rmse


def test_icp_affine_condition_guard_rejects_distortion():
    rng = np.random.default_rng(7)
    dst = rng.normal(size=(100, 2)) * np.array([4.0, 0.5])
    src = dst * np.array([1.0, 1.0])  # already aligned; identity is fine
    # A condition cap at exactly 1 still accepts the identity (cond=1).
    res = linalg_utils.icp_align(src, dst, mode="affine", max_affine_condition=1.0)
    assert res is not None
    assert res.final_rmse <= res.initial_rmse
    # A cap below 1 rejects the fit without crashing or worsening alignment.
    rejected = linalg_utils.icp_align(
        src, dst, mode="affine", max_affine_condition=0.5
    )
    assert rejected is not None
    assert rejected.iterations == 0
    assert rejected.final_rmse == rejected.initial_rmse


def test_icp_degenerate_inputs_return_none_or_unchanged():
    assert linalg_utils.icp_align(np.zeros((0, 2)), np.zeros((4, 2))) is None
    assert linalg_utils.icp_align(np.zeros((1, 2)), np.zeros((4, 2))) is None
    bad = np.zeros((4, 2))
    bad[0, 0] = np.nan
    assert linalg_utils.icp_align(bad, np.ones((4, 2))) is None
    assert linalg_utils.icp_align(np.zeros((4, 2)), np.zeros((4, 3))) is None
    with pytest.raises(ValueError):
        linalg_utils.icp_align(np.zeros((4, 2)), np.ones((4, 2)), mode="bogus")
    collinear = np.column_stack([np.linspace(0, 1, 20), np.zeros(20)])
    res = linalg_utils.icp_align(collinear, collinear * 2.0, mode="affine")
    # A rank-deficient correspondence fit must not invent a transform; it may
    # return None or the unchanged initial alignment, never a divergent one.
    if res is not None:
        assert res.iterations == 0
        assert res.final_rmse == res.initial_rmse
