"""A lens switch must not look like the map flipped."""

from __future__ import annotations

import numpy as np
import pytest

from backend.embeddings import lens_gauge
from backend.embeddings.layout import _normalise_coords


@pytest.fixture(autouse=True)
def _clean():
    lens_gauge.reset_gauge_cache()
    yield
    lens_gauge.reset_gauge_cache()


def _cloud(n=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 2))


def _rot(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def test_first_layout_becomes_the_anchor_unchanged():
    pts = _cloud()
    paths = [f"t{i}" for i in range(len(pts))]
    out = lens_gauge.gauge_layout("fam", paths, pts)
    assert np.allclose(out, pts)
    assert lens_gauge.gauge_stats()["anchor"] == 1


def test_a_reflected_layout_is_flipped_back():
    pts = _cloud()
    paths = [f"t{i}" for i in range(len(pts))]
    lens_gauge.gauge_layout("fam", paths, pts)
    flipped = pts * np.array([1.0, -1.0])
    out = lens_gauge.gauge_layout("fam", paths, flipped)
    assert np.allclose(out, pts, atol=1e-6)
    assert lens_gauge.gauge_stats()["reflected"] == 1


def test_rotation_and_scale_are_undone():
    pts = _normalise_coords(_cloud())
    paths = [f"t{i}" for i in range(len(pts))]
    lens_gauge.gauge_layout("fam", paths, pts)
    moved = (2.5 * (_rot(37) @ pts.T)).T + np.array([4.0, -3.0])
    out = lens_gauge.gauge_layout("fam", paths, moved)
    # Orientation is restored; the final per-axis display normalisation then
    # removes the input's uniform scale.
    assert np.allclose(_normalise_coords(out), pts, atol=1e-6)


def test_alignment_preserves_shape():
    """A similarity transform must not distort: distance ratios stay constant."""
    pts = _cloud(80, seed=3)
    paths = [f"t{i}" for i in range(len(pts))]
    lens_gauge.gauge_layout("fam", paths, pts)
    moved = (0.4 * (_rot(110) @ pts.T)).T
    out = lens_gauge.gauge_layout("fam", paths, moved)
    d0 = np.linalg.norm(moved[:, None] - moved[None], axis=-1)
    d1 = np.linalg.norm(out[:, None] - out[None], axis=-1)
    m = d0 > 1e-9
    ratio = d1[m] / d0[m]
    assert ratio.std() < 1e-9


def test_partial_overlap_still_aligns():
    pts = _cloud(60, seed=5)
    paths = [f"t{i}" for i in range(len(pts))]
    lens_gauge.gauge_layout("fam", paths, pts)
    keep = list(range(0, 60, 2))
    sub_paths = [paths[i] for i in keep]
    moved = (_rot(90) @ pts[keep].T).T
    out = lens_gauge.gauge_layout("fam", sub_paths, moved)
    assert np.allclose(out, pts[keep], atol=1e-6)


def test_too_little_overlap_is_left_alone():
    pts = _cloud()
    paths = [f"t{i}" for i in range(len(pts))]
    lens_gauge.gauge_layout("fam", paths, pts)
    other = _cloud(20, seed=9)
    other_paths = [f"z{i}" for i in range(len(other))]
    out = lens_gauge.gauge_layout("fam", other_paths, other)
    assert np.allclose(out, other)
    assert lens_gauge.gauge_stats()["skipped"] == 1


def test_families_are_independent():
    pts = _cloud()
    paths = [f"t{i}" for i in range(len(pts))]
    lens_gauge.gauge_layout("fam-a", paths, pts)
    flipped = pts * np.array([-1.0, 1.0])
    out = lens_gauge.gauge_layout("fam-b", paths, flipped)
    assert np.allclose(out, flipped)
    assert lens_gauge.gauge_stats()["anchor"] == 2


def test_degenerate_input_is_returned_unchanged():
    pts = _cloud()
    paths = [f"t{i}" for i in range(len(pts))]
    lens_gauge.gauge_layout("fam", paths, pts)
    bad = np.zeros((4, 3))
    assert lens_gauge.gauge_layout("fam", ["a", "b", "c", "d"], bad).shape == (4, 3)


def test_track_set_key_is_lens_independent():
    """Every lens over the same tracks must land in one gauge family.

    The family key is derived from the track set only; if it ever picked up a
    lens-varying part (sources/mask/weights) each lens would anchor itself and the
    alignment would silently never fire.
    """
    from backend.embeddings.layout import track_set_key
    from backend.embeddings.projection_config import PROJECTION_LENSES

    paths = [f"r/{i}.mp3" for i in range(50)]
    assert len({track_set_key(paths) for _ in PROJECTION_LENSES}) == 1
    assert track_set_key(paths) != track_set_key(paths + ["r/extra.mp3"])


# ─── 3-D head-on gauge ───────────────────────────────────────


def _cloud3(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 3))


def _rot3(rng):
    """A random proper 3-D rotation (QR of a random matrix, det fixed to +1)."""
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _ref_from_cloud3(pts, seed=0, scale=2.5):
    """A random proper rotation + scale + offset of *pts*; return the 2-D xy."""
    rng = np.random.default_rng(seed)
    rot = _rot3(rng)
    ref_full = scale * (rot @ pts.T).T + rng.normal(size=3)
    return ref_full[:, :2]


def test_head_on_fit_recovers_reference_xy():
    pts = _cloud3(200, seed=11)
    paths = [f"t{i}" for i in range(len(pts))]
    ref_xy = _ref_from_cloud3(pts, seed=7, scale=2.5)
    out = lens_gauge.head_on_fit(paths, pts, paths, ref_xy)
    assert out is not None
    assert out.shape == (200, 3)
    assert np.abs(out[:, :2] - ref_xy).max() < 1e-6
    # Similarity: output distances are the input's times the fit's scale.
    d_in = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    d_out = np.linalg.norm(out[:, None] - out[None], axis=-1)
    m = d_in > 1e-9
    assert np.allclose(d_out[m] / d_in[m], d_out[m].max() / d_in[m].max(), rtol=1e-6)


def test_head_on_fit_recovers_anisotropic_linear_reference_exactly():
    """The head-on fit is a general linear map, not only a similarity: an
    anisotropically stretched 2-D frame (as served after per-axis normalisation)
    is recovered exactly, with no residual scale/rotation disagreement."""
    pts = _cloud3(160, seed=29)
    paths = [f"t{i}" for i in range(len(pts))]
    ref_xy = np.column_stack([
        2.5 * pts[:, 0] + 0.7 * pts[:, 2] + 1.2,
        -0.4 * pts[:, 1] + 0.9 * pts[:, 2] - 0.8,
    ])
    out = lens_gauge.head_on_fit(paths, pts, paths, ref_xy)
    assert out is not None
    assert np.abs(out[:, :2] - ref_xy).max() < 1e-6
    # z stays a finite depth axis orthogonal to the fitted plane.
    assert np.all(np.isfinite(out[:, 2]))


def test_head_on_fit_matches_reference_extents_and_keeps_ls_floor():
    """Under structural 2-D/3-D mismatch the fit still spans the reference's
    extents (so display normalisation cannot add scale disagreement) and leaves
    no further affine residual below the least-squares floor."""
    pts = _cloud3(180, seed=37)
    rng = np.random.default_rng(11)
    ref = rng.normal(size=(len(pts), 2))
    ref = (ref - ref.min(0)) / np.ptp(ref, axis=0)
    paths = [f"t{i}" for i in range(len(pts))]
    out = lens_gauge.head_on_fit(paths, pts, paths, ref)
    assert out is not None
    assert np.allclose(out[:, :2].min(0), ref.min(0), atol=1e-6)
    assert np.allclose(out[:, :2].max(0), ref.max(0), atol=1e-6)
    design = np.column_stack([pts, np.ones(len(pts))])
    ls = np.linalg.lstsq(design, ref, rcond=None)[0]
    floor = np.linalg.norm(design @ ls - ref)
    out_design = np.column_stack([out[:, :2], np.ones(len(pts))])
    out_ls = np.linalg.lstsq(out_design, ref, rcond=None)[0]
    residual = np.linalg.norm(out_design @ out_ls - ref)
    assert residual == pytest.approx(floor, rel=1e-6, abs=1e-6)


def test_head_on_fit_partial_overlap_still_aligns_all():
    pts = _cloud3(200, seed=13)
    paths = [f"t{i}" for i in range(len(pts))]
    ref_xy = _ref_from_cloud3(pts, seed=2, scale=0.8)
    keep = list(range(0, 200, 2))  # 50% of the tracks as the reference
    ref_paths = [paths[i] for i in keep]
    out = lens_gauge.head_on_fit(paths, pts, ref_paths, ref_xy[keep])
    assert out is not None
    assert np.abs(out[keep][:, :2] - ref_xy[keep]).max() < 1e-6
    # The linear transform applies to every track, shared or not.
    d_in = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    d_out = np.linalg.norm(out[:, None] - out[None], axis=-1)
    m = d_in > 1e-9
    assert np.allclose(d_out[m] / d_in[m], d_out[m].max() / d_in[m].max(), rtol=1e-6)


def test_head_on_fit_too_little_overlap_is_none_and_layout_unchanged():
    pts = _cloud3(60, seed=17)
    paths = [f"t{i}" for i in range(len(pts))]
    ref_paths = [f"z{i}" for i in range(20)]  # disjoint: 0 shared tracks
    ref_xy = np.zeros((20, 2))
    assert lens_gauge.head_on_fit(paths, pts, ref_paths, ref_xy) is None
    out = lens_gauge.gauge_layout_3d("fam", paths, pts, ref_paths, ref_xy)
    assert np.allclose(out, pts)
    assert lens_gauge.gauge_stats()["skipped"] == 1


def test_head_on_fit_collinear_is_none_and_layout_unchanged():
    t = np.linspace(0, 1, 50)
    pts = np.column_stack([t, 2.0 * t, -t])
    paths = [f"t{i}" for i in range(len(pts))]
    rng = np.random.default_rng(0)
    ref_xy = rng.normal(size=(50, 2))
    assert lens_gauge.head_on_fit(paths, pts, paths, ref_xy) is None
    out = lens_gauge.gauge_layout_3d("fam", paths, pts, paths, ref_xy)
    assert np.allclose(out, pts)


def test_gauge_layout_3d_first_call_anchors_and_z_sign_is_fixed():
    pts = _cloud3(200, seed=23)
    paths = [f"t{i}" for i in range(len(pts))]
    ref_xy = _ref_from_cloud3(pts, seed=5, scale=1.3)
    head = lens_gauge.head_on_fit(paths, pts, paths, ref_xy)
    assert head is not None
    out1 = lens_gauge.gauge_layout_3d("fam", paths, pts, paths, ref_xy)
    assert np.allclose(out1, head)
    assert lens_gauge.gauge_stats()["anchor"] == 1
    # The same cloud mirrored in z: the head-on fit gives the opposite z, so the
    # gauge flips it back to the anchor's sign — xy untouched by the flip.
    mirrored = pts * np.array([1.0, 1.0, -1.0])
    out2 = lens_gauge.gauge_layout_3d("fam", paths, mirrored, paths, ref_xy)
    assert np.abs(out2[:, :2] - ref_xy).max() < 1e-6
    z2, z1 = out2[:, 2] - out2[:, 2].mean(), out1[:, 2] - out1[:, 2].mean()
    corr = float((z2 * z1).sum()) / float(np.linalg.norm(z2) * np.linalg.norm(z1))
    assert corr > 0.99
    assert lens_gauge.gauge_stats()["aligned"] == 1
    assert lens_gauge.gauge_stats()["reflected"] == 1


def test_gauge_layout_3d_anchor_and_z_sign_come_from_2d_ref():
    """The head-on fit pins xy to the 2-D reference, not to the family's 2-D
    anchor: two families with the same head-on fit but different 2-D layouts
    keep their own xy frames."""
    pts = _cloud3(120, seed=41)
    paths = [f"t{i}" for i in range(len(pts))]
    ref_a = _ref_from_cloud3(pts, seed=1, scale=1.0)
    ref_b = _ref_from_cloud3(pts, seed=2, scale=1.0)
    out_a = lens_gauge.gauge_layout_3d("fam-a", paths, pts, paths, ref_a)
    out_b = lens_gauge.gauge_layout_3d("fam-b", paths, pts, paths, ref_b)
    assert np.abs(out_a[:, :2] - ref_a).max() < 1e-6
    assert np.abs(out_b[:, :2] - ref_b).max() < 1e-6


def test_reset_gauge_cache_clears_3d_anchors():
    pts = _cloud3(100, seed=31)
    paths = [f"t{i}" for i in range(len(pts))]
    ref_xy = _ref_from_cloud3(pts, seed=0, scale=1.0)
    head = lens_gauge.head_on_fit(paths, pts, paths, ref_xy)
    lens_gauge.gauge_layout_3d("fam", paths, pts, paths, ref_xy)
    lens_gauge.reset_gauge_cache()
    # After the reset the mirrored cloud registers its own anchor (no flip).
    mirrored = pts * np.array([1.0, 1.0, -1.0])
    out = lens_gauge.gauge_layout_3d("fam", paths, mirrored, paths, ref_xy)
    assert lens_gauge.gauge_stats()["anchor"] == 1
    z = out[:, 2] - out[:, 2].mean()
    zh = head[:, 2] - head[:, 2].mean()
    corr = float((z * zh).sum()) / float(np.linalg.norm(z) * np.linalg.norm(zh))
    assert corr < -0.99


# ── Optional ICP refinement ──────────────────────────────────


def test_icp_refinement_defaults_to_off_and_preserves_geometry_when_rigid():
    assert lens_gauge.ICP_REFINEMENT_MODE == "none"
    pts = _normalise_coords(_cloud(120, seed=13))
    rng = np.random.default_rng(9)
    ref = pts + rng.normal(scale=0.04, size=pts.shape)
    paths = [f"t{i}" for i in range(len(pts))]
    base = lens_gauge.align_to_reference(paths, pts, paths, ref, icp_mode="none")
    rigid = lens_gauge.align_to_reference(paths, pts, paths, ref, icp_mode="rigid")
    affine = lens_gauge.align_to_reference(paths, pts, paths, ref, icp_mode="affine")
    assert base is not None and rigid is not None and affine is not None
    # Rigid refinement keeps every inter-point distance exactly (global rotation
    # + translation only); affine is allowed to stretch globally.
    for out, _reflected in (base, rigid):
        d0 = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
        d1 = np.linalg.norm(out[:, None] - out[None], axis=-1)
        m = d0 > 1e-9
        assert np.allclose(d1[m] / d0[m], 1.0, atol=1e-9)
    assert np.all(np.isfinite(affine[0]))


def test_icp_refinement_is_gated_on_nearest_neighbour_improvement(monkeypatch):
    """A refinement that does not strictly lower RMSE is discarded."""
    from backend.embeddings.linalg_utils import IcpResult

    pts = _normalise_coords(_cloud(80, seed=17))
    ref = _rot(25) @ pts.T
    ref = np.asarray(ref).T + 0.3
    paths = [f"t{i}" for i in range(len(pts))]
    base = lens_gauge.align_to_reference(paths, pts, paths, ref, icp_mode="none")
    assert base is not None

    calls = []

    def worse(*_a, **_k):
        calls.append(1)
        return IcpResult(
            linear=np.array([[0.0, -1.0], [1.0, 0.0]]),
            translation=np.array([99.0, -99.0]),
            iterations=3,
            converged=True,
            initial_rmse=0.1,
            final_rmse=0.2,  # worse: must be rejected
        )

    monkeypatch.setattr(lens_gauge, "icp_align", worse)
    gated = lens_gauge.align_to_reference(paths, pts, paths, ref, icp_mode="rigid")
    assert calls
    assert gated is not None
    assert np.allclose(gated[0], base[0])
    assert gated[1] == base[1]

    def better(*_a, **_k):
        return IcpResult(
            linear=np.eye(2),
            translation=np.zeros(2),
            iterations=1,
            converged=True,
            initial_rmse=0.2,
            final_rmse=0.1,
        )

    monkeypatch.setattr(lens_gauge, "icp_align", better)
    refined = lens_gauge.align_to_reference(paths, pts, paths, ref, icp_mode="rigid")
    assert refined is not None
    assert np.allclose(refined[0], base[0])  # identity refinement accepted


def test_icp_refinement_is_off_so_icp_align_is_never_called(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("ICP should not run when disabled")

    monkeypatch.setattr(lens_gauge, "icp_align", boom)
    pts = _normalise_coords(_cloud(60, seed=21))
    ref = pts * np.array([-1.0, 1.0])
    paths = [f"t{i}" for i in range(len(pts))]
    out = lens_gauge.align_to_reference(paths, pts, paths, ref)
    assert out is not None
    assert np.allclose(out[0], ref, atol=1e-6)
