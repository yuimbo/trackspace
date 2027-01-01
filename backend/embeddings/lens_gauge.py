"""Put every lens's 2-D layout in one shared orientation (rotation + handedness).

t-SNE's objective is invariant to rotation, reflection and uniform scale, so two
lenses over the same library land in arbitrary, unrelated frames. Switching lens
then looks like the whole map flips, even though neighbourhoods are unchanged —
measured on the real library, 6 of 10 lens pairs differed by a *reflection*.

The fix is a Procrustes (Kabsch) fit against a reference lens, on the tracks the
two layouts share. Only the rotation (and reflection) is applied: uniform scale is
ignored, so a lens switch never resizes the map. The pipeline normalises each axis
to ``[0, 1]`` before this orientation fit and again after it, so the final served
map fills every axis of the view box. That second, per-axis normalisation is
deliberately anisotropic: it can stretch the short axis, so distance ratios in
the served frame are not preserved. What is preserved is the thing the gauge
exists for — the displayed orientation and handedness agree across lenses.

Two alternatives were measured and rejected:

- An anchor-free canonical gauge (each lens rotated onto its own PCA axes with a
  skew-based sign rule) only reached 0.479 and made 4 of 10 pairs *worse* — the
  principal axes are not stable when the cloud is near-isotropic.
- Axis flip/swap only (no rotation) was worse than Procrustes on every lens.

The reference is whichever layout is registered first for a given *stable family*
(the library scope plus cache generations, not the exact track set); which lens
that is barely matters (mean RMSE 0.299-0.316 across all five choices), so it is
deliberately not configurable. Fitting is robust to partial overlap: a fit on 5%
of the tracks scored 0.3756 vs 0.3723 on all of them. A family is shared by a
folder subset and the whole library slice, so an anchor registered by one is
usable by the other. Layouts with fewer than :data:`MIN_SHARED` tracks never
become the anchor (a tiny folder would otherwise strand the rest of the family).

3-D layouts follow the same rule, head-on: a 3-D t-SNE layout is also invariant to
rotation/reflection/scale, so its (x,y) is an arbitrary frame of the same lens's
2-D layout. `gauge_layout_3d` fits the best least-squares linear map from the 3-D
layout onto the served 2-D layout, absorbing the rotation and the anisotropic
scale of the display-normalised 2-D frame, and rescales each axis to the 2-D
reference's extents so the final per-axis normalisation leaves x/y unchanged. The
remaining x/y difference is only the irreducible structural difference between the
separate 2-D and 3-D fits — no avoidable linear scale/rotation disagreement is left
in the served frames. The z axis is the direction orthogonal to the fitted map's
row space, with its sign fixed against the family's first-registered 3-D layout so
"up" is consistent across lenses. The caller then normalises z for the unit cube.
A 3-D layout without a 2-D reference is left ungauged.

ICP refinement (``linalg_utils.icp_align``) can be layered on top of the
Procrustes orientation fit via :data:`ICP_REFINEMENT_MODE` (a per-call
``icp_mode`` argument overrides it). It is **off by default**: measured on the
five MERT musical lenses the rigid refinement slightly worsened pairwise RMSE
and the affine refinement only moved it within noise while distorting distance
ratios, so the Procrustes gauge remains the default. See ``audio_pipeline.md`` →
*Lens gauge* for the numbers.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict

import numpy as np

from .linalg_utils import (
    apply_procrustes,
    icp_align,
    matched_indices,
    procrustes,
)

log = logging.getLogger(__name__)

#: Reference frames kept, keyed by track-set family. Small: one per library slice.
_GAUGE_CACHE_MAX = 8

#: Minimum shared tracks before a fit is trustworthy. The same floor gates
#: anchor registration so a tiny folder can never define a family's frame.
MIN_SHARED = 8

#: Optional ICP refinement on top of the Procrustes gauge: ``"none"`` (current
#: default), ``"rigid"`` or ``"affine"``. Rigid ICP can only rotate/translate the
#: already-Procrustes-aligned shared tracks; affine also allows a global linear
#: stretch. Both are safeguarded by :func:`icp_align` (deterministic
#: nearest-neighbour correspondences, iteration cap, convergence tolerance and a
#: non-regression gate on the nearest-neighbour RMSE).
ICP_REFINEMENT_MODE = "none"
ICP_MAX_ITER = 50
ICP_TOLERANCE = 1e-6

#: Gauge semantics generation. Bumped whenever normalisation or the family rule
#: changes the coordinates stored for a family; it is part of the layout revision
#: and the family key, so persisted layout rows from the old semantics never seed
#: a reference frame.
GAUGE_VERSION2 = 3

_gauge_cache: OrderedDict[str, tuple[list[str], np.ndarray]] = OrderedDict()
_gauge_lock = threading.RLock()
_gauge_stats = {"anchor": 0, "aligned": 0, "reflected": 0, "skipped": 0}


def gauge_stats() -> dict[str, int]:
    """Counters: anchors registered, layouts aligned, reflections, skips."""
    with _gauge_lock:
        return dict(_gauge_stats)


def reset_gauge_cache() -> None:
    """Drop all reference frames and zero the counters (tests, config changes)."""
    with _gauge_lock:
        _gauge_cache.clear()
        for k in _gauge_stats:
            _gauge_stats[k] = 0


def reference(family: str) -> tuple[list[str], np.ndarray] | None:
    """The registered reference frame for *family*, or ``None``."""
    with _gauge_lock:
        entry = _gauge_cache.get(family)
        if entry is None:
            return None
        _gauge_cache.move_to_end(family)
        paths, coords = entry
        return list(paths), np.array(coords, dtype=np.float64, copy=True)


def has_reference(family: str) -> bool:
    """Whether *family* already has a registered reference frame."""
    with _gauge_lock:
        return family in _gauge_cache


def _register(family: str, paths: list[str], coords: np.ndarray) -> bool:
    """Register *coords* as *family*'s frame when it has none; ``True`` if new.

    An existing entry has no effect beyond marking it recently used, so a live
    family is never re-anchored.
    """
    with _gauge_lock:
        if family in _gauge_cache:
            _gauge_cache.move_to_end(family)
            return False
        _gauge_cache[family] = (list(paths), np.asarray(coords, dtype=np.float64))
        _gauge_cache.move_to_end(family)
        while len(_gauge_cache) > _GAUGE_CACHE_MAX:
            _gauge_cache.popitem(last=False)
        _gauge_stats["anchor"] += 1
        return True


def seed_reference(family: str, paths: list[str], coords: np.ndarray) -> bool:
    """Register *coords* as *family*'s reference only when none exists yet.

    Used to restore a persisted anchor on a cold start. An existing in-memory
    reference always wins, so repeated calls never re-anchor a live family. A
    layout with fewer than :data:`MIN_SHARED` tracks is never an anchor. Returns
    ``True`` when the entry was newly registered.
    """
    arr = np.asarray(coords, dtype=np.float64)
    if (
        len(paths) < MIN_SHARED
        or arr.ndim != 2
        or arr.shape[0] != len(paths)
        or arr.shape[1] not in (2, 3)
        or not np.all(np.isfinite(arr))
    ):
        return False
    return _register(family, paths, arr)


def align_to_reference(
    paths: list[str],
    coords: np.ndarray,
    ref_paths: list[str],
    ref_coords: np.ndarray,
    *,
    icp_mode: str | None = None,
) -> tuple[np.ndarray, bool] | None:
    """*coords* rotated/reflected into the reference frame, or ``None`` if not fittable.

    The fit uses only the tracks both layouts contain, then applies the resulting
    rotation and translation to every point. Uniform scale is deliberately ignored:
    the final per-axis normalisation owns the served extent, so scaling here would
    only add a redundant, cancellation-prone step. ``icp_mode`` optionally refines
    the shared-track alignment with :func:`icp_align` (``"rigid"`` or ``"affine"``;
    default :data:`ICP_REFINEMENT_MODE`, which is ``"none"``), keeping it only when
    it strictly lowers the nearest-neighbour RMSE. Returns ``(aligned, reflected)``.
    """
    mine, theirs = matched_indices(paths, ref_paths)
    if len(mine) < MIN_SHARED:
        return None
    rot, _scale, src_mu, dst_mu = procrustes(coords[mine], ref_coords[theirs])
    if not np.all(np.isfinite(rot)):
        return None
    aligned = apply_procrustes(coords, rot, 1.0, src_mu, dst_mu)
    if not np.all(np.isfinite(aligned)):
        return None
    mode = ICP_REFINEMENT_MODE if icp_mode is None else icp_mode
    if mode != "none":
        refined = icp_align(
            aligned[mine],
            ref_coords[theirs],
            mode=mode,
            max_iter=ICP_MAX_ITER,
            tol=ICP_TOLERANCE,
            allow_reflection=False,
        )
        if (
            refined is not None
            and refined.final_rmse < refined.initial_rmse
            and refined.iterations > 0
        ):
            candidate = aligned @ refined.linear.T + refined.translation
            if np.all(np.isfinite(candidate)):
                aligned = candidate
    return aligned, bool(np.linalg.det(rot) < 0)


def head_on_fit(
    paths: list[str],
    coords3: np.ndarray,
    ref_paths: list[str],
    ref_xy: np.ndarray,
) -> np.ndarray | None:
    """Best linear head-on fit of a 3-D layout onto a 2-D reference.

    The fit uses only the tracks both layouts contain, solves the least-squares
    affine map from *coords3* to *ref_xy* (``2×3`` linear part + translation), then
    rescales each output axis to the reference's own min/max extents so a following
    per-axis display normalisation leaves x/y unchanged. This absorbs rotation,
    reflection and the anisotropic scale of the served 2-D frame, leaving only the
    structural disagreement between the two fits. When the layouts are exactly
    consistent the map is a similarity and is recovered exactly.

    z is the out-of-plane direction orthogonal to the fitted map's row space (the
    SVD null vector), scaled to the map's RMS scale. Returns ``None`` when the
    shared tracks are too few or the layout is degenerate (collinear, zero-span
    reference axis, or non-finite input).
    """
    P = np.asarray(coords3, dtype=np.float64)
    Q = np.asarray(ref_xy, dtype=np.float64)
    if (
        P.ndim != 2
        or P.shape[1] != 3
        or Q.ndim != 2
        or Q.shape[1] != 2
        or len(paths) != P.shape[0]
        or len(ref_paths) != Q.shape[0]
    ):
        return None
    mine, theirs = matched_indices(paths, ref_paths)
    if len(mine) < MIN_SHARED:
        return None
    pm = P[mine]
    qm = Q[theirs]
    design = np.column_stack([pm, np.ones(len(pm))])
    try:
        sol, *_ = np.linalg.lstsq(design, qm, rcond=None)
    except np.linalg.LinAlgError:
        return None
    W = np.asarray(sol[:3].T, dtype=np.float64)  # 2×3 linear part
    if not np.all(np.isfinite(W)):
        return None
    _U, S, Vt = np.linalg.svd(W, full_matrices=True)
    if (
        S[0] <= 1e-12
        or S[1] < 1e-9 * S[0]
        or not np.all(np.isfinite(S))
    ):
        return None
    r3 = Vt[2]
    if not np.all(np.isfinite(r3)):
        return None
    # Rescale each output axis to the reference's extents; this is a diagonal
    # left-multiply of W, so its row space and the orthogonal z direction stay put.
    fitted = design @ sol
    W = W.copy()
    t = np.asarray(sol[3], dtype=np.float64)
    for j in range(2):
        lo, hi = float(qm[:, j].min()), float(qm[:, j].max())
        vmin, vmax = float(fitted[:, j].min()), float(fitted[:, j].max())
        span = vmax - vmin
        if span <= 1e-12 or not np.isfinite(span):
            return None
        factor = (hi - lo) / span
        if not np.isfinite(factor) or factor <= 0:
            return None
        W[j] *= factor
        t[j] = lo + (t[j] - vmin) * factor
    out_xy = P @ W.T + t
    z_scale = float(np.sqrt(np.mean(np.square(S))))
    if not np.isfinite(z_scale) or z_scale <= 0:
        return None
    c = P - pm.mean(0)
    out_z = z_scale * (c @ r3)
    out = np.column_stack([out_xy, out_z])
    if not np.all(np.isfinite(out)):
        return None
    return out


def gauge_layout_3d(
    family: str,
    paths: list[str],
    coords3: np.ndarray,
    ref_paths: list[str],
    ref_xy: np.ndarray,
) -> np.ndarray:
    """Return *coords3* with x,y optimally aligned to the lens's own 2-D layout.

    *family* is the family's full key (the caller namespaces 2-D and 3-D
    separately); the head-on linear fit pins x/y and leaves only the sign of z
    free, which is then fixed against the family's first-registered 3-D layout.
    Any failure returns *coords3* unchanged — an unaligned map is a cosmetic
    regression, never an error.
    """
    if coords3.ndim != 2 or coords3.shape[1] != 3 or len(paths) != coords3.shape[0]:
        return coords3
    try:
        aligned = head_on_fit(paths, coords3, ref_paths, ref_xy)
    except Exception:
        log.debug("3-D lens gauge head-on fit failed; leaving layout unaligned", exc_info=True)
        aligned = None
    if aligned is None:
        with _gauge_lock:
            _gauge_stats["skipped"] += 1
        return coords3
    with _gauge_lock:
        if _register(family, paths, aligned):
            return aligned
        anchor_paths, anchor_coords = _gauge_cache[family]
    mine, theirs = matched_indices(paths, anchor_paths)
    reflected = False
    if len(mine) >= MIN_SHARED:
        z = aligned[mine, 2]
        za = anchor_coords[theirs, 2]
        s = float(((z - z.mean()) * (za - za.mean())).sum())
        if s < 0:
            aligned = aligned.copy()
            aligned[:, 2] = -aligned[:, 2]
            reflected = True
    with _gauge_lock:
        _gauge_stats["aligned"] += 1
        if reflected:
            _gauge_stats["reflected"] += 1
    return aligned


def gauge_layout(
    family: str, paths: list[str], coords: np.ndarray
) -> np.ndarray:
    """Return *coords* in the shared gauge for *family*, registering it if first.

    *family* identifies the comparable set of layouts (same library slice and cache
    generation); lenses within one family are made mutually consistent, and a
    different family gets its own anchor. Any failure returns *coords* unchanged —
    an unaligned map is a cosmetic regression, never an error.
    """
    if coords.ndim != 2 or coords.shape[1] != 2 or len(paths) != coords.shape[0]:
        return coords
    if len(paths) < MIN_SHARED:
        # A layout with too few tracks to fit against must not define the family
        # frame; it stays in its own frame until a family anchor exists.
        with _gauge_lock:
            _gauge_stats["skipped"] += 1
        return coords
    with _gauge_lock:
        if _register(family, paths, coords):
            return coords
        ref_paths, ref_coords = _gauge_cache[family]
    try:
        out = align_to_reference(
            paths, np.asarray(coords, dtype=np.float64), ref_paths, ref_coords
        )
    except Exception:
        log.debug("lens gauge alignment failed; leaving layout unrotated", exc_info=True)
        out = None
    if out is None:
        with _gauge_lock:
            _gauge_stats["skipped"] += 1
        return coords
    aligned, reflected = out
    with _gauge_lock:
        _gauge_stats["aligned"] += 1
        if reflected:
            _gauge_stats["reflected"] += 1
    return aligned
