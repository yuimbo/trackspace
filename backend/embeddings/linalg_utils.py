"""Linear-algebra helpers shared by the embedding pipeline.

`np.linalg.svd` drives LAPACK's ``gesdd``, which raises "SVD did not converge" on
some finite but numerically rank-deficient matrices — common here because a folder's
tracks can be nearly collinear in the composite space. scipy's ``gesvd`` driver
converges on the same input, so a non-convergence retries with it instead of losing
the whole request to a 500.

`l2_normalize` is the one row-wise normaliser every similarity path (search, CLAP,
clustering, the supervised head) shares.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import scipy.linalg
from scipy.spatial import cKDTree

log = logging.getLogger(__name__)


def l2_normalize(mat: np.ndarray, axis: int = -1) -> np.ndarray:
    """L2-normalise *mat* along *axis*, with a floor so a zero row cannot divide by zero."""
    norms = np.linalg.norm(mat, axis=axis, keepdims=True)
    np.maximum(norms, 1e-9, out=norms)
    return mat / norms


def matched_indices(
    paths: list[str], ref_paths: list[str]
) -> tuple[list[int], list[int]]:
    """Index pairs of tracks present in both lists, in *paths* order.

    ``mine[i]`` indexes *paths* and ``theirs[i]`` the matching track in
    *ref_paths*, so ``coords[mine]`` and ``ref_coords[theirs]`` are the matched
    rows a Procrustes fit uses.
    """
    ref_index = {p: i for i, p in enumerate(ref_paths)}
    mine: list[int] = []
    theirs: list[int] = []
    for i, p in enumerate(paths):
        j = ref_index.get(p)
        if j is not None:
            mine.append(i)
            theirs.append(j)
    return mine, theirs


def procrustes(
    src: np.ndarray, dst: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Best ``(rotation, scale, src_centroid, dst_centroid)`` mapping *src* onto *dst*.

    Reflections are allowed: a flipped layout is exactly the case a gauge fix
    corrects, so constraining ``det(R) = +1`` would leave the flip in place.
    """
    src_mu = src.mean(axis=0)
    dst_mu = dst.mean(axis=0)
    a = src - src_mu
    b = dst - dst_mu
    u, s, vt = svd_singular(a.T @ b)
    rot = vt.T @ u.T
    denom = float((a**2).sum())
    scale = float(s.sum() / denom) if denom > 1e-12 else 1.0
    return rot, scale, src_mu, dst_mu


def apply_procrustes(
    coords: np.ndarray,
    rot: np.ndarray,
    scale: float,
    src_mu: np.ndarray,
    dst_mu: np.ndarray,
) -> np.ndarray:
    """Apply a :func:`procrustes` result to *coords* (column-vector form)."""
    return (scale * (rot @ (coords - src_mu).T)).T + dst_mu


def svd_singular(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(u, s, vt)`` for *mat*, robust to a ``gesdd`` non-convergence.

    Equivalent to ``np.linalg.svd(mat, full_matrices=False)``, with a scipy
    ``gesvd`` fallback when the default driver fails to converge.
    """
    try:
        return np.linalg.svd(mat, full_matrices=False)
    except np.linalg.LinAlgError:
        log.debug("gesdd did not converge on %s; retrying with gesvd", mat.shape)
        return scipy.linalg.svd(mat, full_matrices=False, lapack_driver="gesvd")


@dataclass(frozen=True)
class IcpResult:
    """Outcome of :func:`icp_align` (maps ``src`` onto candidate correspondences).

    ``linear``/``translation`` are an incremental transform in the frame the
    iteration started from: ``aligned = points @ linear.T + translation``.
    ``initial_rmse``/``final_rmse`` are the root-mean-square nearest-neighbour
    distances to the target before and after; the returned transform is never
    worse than the initial one (``final_rmse <= initial_rmse``).
    """

    linear: np.ndarray
    translation: np.ndarray
    iterations: int
    converged: bool
    initial_rmse: float
    final_rmse: float


def _nn_correspondences(
    cur: np.ndarray,
    dst: np.ndarray,
    max_dist: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic nearest-neighbour indices/distances and an inlier mask."""
    tree = cKDTree(dst)
    dist, idx = tree.query(cur, k=1)
    dist = np.asarray(dist, dtype=np.float64)
    idx = np.asarray(idx, dtype=np.intp)
    if max_dist is not None:
        mask = dist <= float(max_dist)
    else:
        mask = np.ones(len(cur), dtype=bool)
    return idx, dist, mask


def _fit_rigid(src: np.ndarray, dst: np.ndarray, allow_reflection: bool):
    """Least-squares rigid ``(linear, translation)`` mapping *src* onto *dst*.

    Unlike :func:`procrustes`, this returns the full affine ``R, t`` (scale is
    fixed at 1) and optionally forbids reflection. ``None`` on a degenerate or
    non-finite fit.
    """
    src_mu = src.mean(axis=0)
    dst_mu = dst.mean(axis=0)
    a = src - src_mu
    b = dst - dst_mu
    try:
        u, _s, vt = svd_singular(a.T @ b)
    except np.linalg.LinAlgError:
        return None
    rot = vt.T @ u.T
    if not allow_reflection and np.linalg.det(rot) < 0:
        # Flip the smallest singular direction to obtain a proper rotation.
        vt = vt.copy()
        vt[-1] *= -1.0
        rot = vt.T @ u.T
    if not np.all(np.isfinite(rot)):
        return None
    translation = dst_mu - rot @ src_mu
    if not np.all(np.isfinite(translation)):
        return None
    return rot, translation


def _fit_affine(src: np.ndarray, dst: np.ndarray):
    """Least-squares affine ``(linear, translation)`` mapping *src* onto *dst*."""
    if len(src) < src.shape[1] + 1:
        return None
    design = np.column_stack([src, np.ones(len(src), dtype=np.float64)])
    try:
        if np.linalg.matrix_rank(design) < design.shape[1]:
            return None
        sol, *_ = np.linalg.lstsq(design, dst, rcond=None)
    except np.linalg.LinAlgError:
        return None
    linear = np.asarray(sol[:-1].T, dtype=np.float64)
    translation = np.asarray(sol[-1], dtype=np.float64)
    if not (np.all(np.isfinite(linear)) and np.all(np.isfinite(translation))):
        return None
    return linear, translation


def icp_align(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    mode: str = "rigid",
    max_iter: int = 50,
    tol: float = 1e-6,
    allow_reflection: bool = False,
    max_corr_dist: float | None = None,
    max_affine_condition: float = 4.0,
) -> IcpResult | None:
    """Iterative closest point refinement from *src* onto *dst*.

    *src* is already in the target's frame (e.g. after Procrustes); this estimates
    the small residual transform that minimises the nearest-neighbour distance
    from *src* to *dst*, using deterministic KD-tree correspondences and
    point-to-point least squares. ``mode="rigid"`` constrains the incremental
    transform to a rotation+translation (scale fixed at 1; reflections allowed
    only with *allow_reflection*); ``mode="affine"`` allows a full linear part,
    rejected when its singular-value condition number exceeds
    *max_affine_condition* (guards collapse/shear blow-up).

    Converges when the nearest-neighbour assignment stops changing or the RMSE
    improvement falls below *tol* (relative), capped at *max_iter* iterations.
    The best transform seen is returned and is never worse than the initial
    alignment under the same objective. Degenerate/non-finite input returns
    ``None``.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if (
        src.ndim != 2
        or dst.ndim != 2
        or src.shape[1] != dst.shape[1]
        or src.shape[0] < 2
        or dst.shape[0] < 2
        or not np.all(np.isfinite(src))
        or not np.all(np.isfinite(dst))
    ):
        return None
    if mode not in ("rigid", "affine"):
        raise ValueError(f"unknown ICP mode: {mode!r}")
    if mode == "affine" and src.shape[0] < src.shape[1] + 1:
        return None
    max_iter = max(0, int(max_iter))
    dim = src.shape[1]
    linear = np.eye(dim, dtype=np.float64)
    translation = np.zeros(dim, dtype=np.float64)
    cur = src.copy()

    idx, dist, mask = _nn_correspondences(cur, dst, max_corr_dist)
    if int(mask.sum()) < 2:
        return None
    initial_rmse = float(np.sqrt(np.mean(np.square(dist[mask]))))
    if not np.isfinite(initial_rmse):
        return None
    best = (linear.copy(), translation.copy(), initial_rmse)
    prev_idx = idx
    prev_rmse = initial_rmse
    converged = max_iter == 0
    iterations = 0

    for it in range(max_iter):
        if mode == "rigid":
            fit = _fit_rigid(cur[mask], dst[idx[mask]], allow_reflection)
        else:
            fit = _fit_affine(cur[mask], dst[idx[mask]])
        if fit is None:
            break
        l_inc, t_inc = fit
        cand = cur @ l_inc.T + t_inc
        if not np.all(np.isfinite(cand)):
            break
        cand_linear = l_inc @ linear
        cand_translation = l_inc @ translation + t_inc
        if not (
            np.all(np.isfinite(cand_linear))
            and np.all(np.isfinite(cand_translation))
        ):
            break
        if mode == "affine":
            s = np.linalg.svd(cand_linear, compute_uv=False)
            if (
                not np.all(np.isfinite(s))
                or s[-1] <= 1e-9 * max(s[0], 1.0)
                or s[0] > max_affine_condition * s[-1]
            ):
                break
        idx2, dist2, mask2 = _nn_correspondences(cand, dst, max_corr_dist)
        if int(mask2.sum()) < 2:
            break
        rmse = float(np.sqrt(np.mean(np.square(dist2[mask2]))))
        if not np.isfinite(rmse):
            break
        iterations = it + 1
        if rmse <= best[2] + 1e-15:
            best = (cand_linear.copy(), cand_translation.copy(), rmse)
        cur = cand
        linear, translation = cand_linear, cand_translation
        improved = prev_rmse - rmse
        same_corr = np.array_equal(idx2, prev_idx)
        if same_corr and improved <= tol * max(prev_rmse, 1e-12):
            converged = True
            prev_idx = idx2
            prev_rmse = rmse
            break
        if improved <= tol * max(prev_rmse, 1e-12):
            # No meaningful progress: stop even if a tie shuffled assignments.
            converged = True
            prev_idx = idx2
            prev_rmse = rmse
            break
        prev_idx = idx2
        prev_rmse = rmse
        idx, dist, mask = idx2, dist2, mask2

    best_linear, best_translation, best_rmse = best
    return IcpResult(
        linear=best_linear,
        translation=best_translation,
        iterations=iterations,
        converged=converged,
        initial_rmse=initial_rmse,
        final_rmse=best_rmse,
    )
