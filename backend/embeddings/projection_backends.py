"""Projection backends: PCA preview and cuML / mlx-vis / scikit-learn t-SNE.

Extracted from ``layout``. The PCA reference-alignment state lives here too; it
keeps successive PCA previews in a stable orientation so dots do not spin between
incremental refreshes. The t-SNE backends are 2-D by default with an opt-in 3-D
path (openTSNE or scikit-learn only); the 3-D namespaces its fit cache and
revision independently so 2-D and 3-D layouts never collide.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import pickle
import platform
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .allmusiccaps import inference_lock as _inference_lock
from .hierarchical_layout import (
    DEFAULT_ALPHA,
    DEFAULT_BETA,
    DEFAULT_BRANCHING,
    DEFAULT_COARSE_ITERS,
    DEFAULT_KNN,
    DEFAULT_LEAF_SIZE,
    DEFAULT_LEVEL_ITERS,
    DEFAULT_TOP_K,
)
from .linalg_utils import apply_procrustes, procrustes, svd_singular
from .multilevel_tsne import (
    fit_multilevel,
    resolve_fraction_schedule,
    scale_initialization,
)
from .projection_config import (
    MAIN_TSNE_PERPLEXITY_CAP,
    MAIN_TSNE_PERPLEXITY_FLOOR,
    OPENTSNE_COARSE_EARLY_EXAGGERATION_ITER,
    OPENTSNE_COARSE_ITERATION_BUDGET,
    OPENTSNE_EARLY_EXAGGERATION_ITER,
    OPENTSNE_FFT_MIN_ROWS,
    OPENTSNE_FINAL_EXAGGERATION,
    OPENTSNE_MULTILEVEL_FRACTIONS,
    OPENTSNE_N_ITER,
    OPENTSNE_PERPLEXITY_GAMMA,
    OPENTSNE_PERPLEXITY_START_FRACTION,
    PERPLEXITY_OVERRIDE_MAX,
    PERPLEXITY_OVERRIDE_MIN,
    PROJECTION_RECIPE_VERSION,
    SCOPE_TSNE_PERPLEXITY_CAP,
    SCOPE_TSNE_PERPLEXITY_FLOOR,
)

log = logging.getLogger(__name__)

#: Bounded PCA reference-alignment LRU. Each entry is one (paths, coords)
#: snapshot; revisiting an earlier view re-aligns to that view's own
#: orientation instead of the last one computed.
_PCA_REF_CACHE_MAX = 4
_pca_ref_cache: OrderedDict[str, tuple[list[str], np.ndarray]] = OrderedDict()
_pca_ref_stats = {"hit": 0, "miss": 0, "evict": 0}


def _pca_ref_key(paths: list[str]) -> str:
    """Track-set digest for the PCA reference cache (shared with the layout cache)."""
    from .layout import track_set_key  # local: layout imports this module

    return track_set_key(paths)


def pca_ref_stats() -> dict[str, int]:
    """Hit / miss / eviction counters for the PCA reference-alignment cache."""
    return dict(_pca_ref_stats)


def reset_pca_ref_cache() -> None:
    """Drop all PCA reference state and zero the counters (tests, config changes)."""
    _pca_ref_cache.clear()
    for key in _pca_ref_stats:
        _pca_ref_stats[key] = 0


def _pca_ref_lookup(paths: list[str]) -> tuple[list[str], np.ndarray] | None:
    """Reference to align against: exact view if cached, else the most recent."""
    key = _pca_ref_key(paths)
    entry = _pca_ref_cache.get(key)
    if entry is not None:
        _pca_ref_cache.move_to_end(key)
        _pca_ref_stats["hit"] += 1
        return entry
    _pca_ref_stats["miss"] += 1
    if not _pca_ref_cache:
        return None
    return next(reversed(_pca_ref_cache.values()))


def _pca_ref_store(paths: list[str], coords: np.ndarray) -> None:
    key = _pca_ref_key(paths)
    _pca_ref_cache[key] = (list(paths), coords.copy())
    _pca_ref_cache.move_to_end(key)
    while len(_pca_ref_cache) > _PCA_REF_CACHE_MAX:
        _pca_ref_cache.popitem(last=False)
        _pca_ref_stats["evict"] += 1


def _pca_basis(centred: np.ndarray, dims: int) -> np.ndarray:
    """Top-*dims* PCA directions, randomized on the live hot path."""
    n_rows, n_features = centred.shape
    k = int(dims)
    if k >= 1 and min(n_rows, n_features) > k + 4:
        try:
            from sklearn.utils.extmath import randomized_svd

            return randomized_svd(centred, n_components=k, random_state=42)[2][:k]
        except (ImportError, np.linalg.LinAlgError, ValueError):
            pass
    return svd_singular(centred)[2][:k]


def _project_pca(mat: np.ndarray, paths: list[str] | None = None, dims: int = 2) -> np.ndarray:
    centred = mat - mat.mean(axis=0)
    Vt = _pca_basis(centred, dims)
    coords = centred @ Vt.T
    if coords.shape[1] < dims:
        coords = np.pad(coords, ((0, 0), (0, dims - coords.shape[1])))

    if paths is not None and dims == 2:
        ref_entry = _pca_ref_lookup(paths)
        if ref_entry is not None:
            ref_paths, ref = ref_entry
            if len(ref_paths) >= 2:
                ref_map = {p: i for i, p in enumerate(ref_paths)}
                idx_new, idx_ref = [], []
                for i, p in enumerate(paths):
                    if p in ref_map:
                        idx_new.append(i)
                        idx_ref.append(ref_map[p])
                if len(idx_new) >= 2:
                    # Rotation only: a PCA layout's scale is its own, so the fit
                    # aligns orientation and ignores the similarity's scale.
                    rot, _scale, a_mu, b_mu = procrustes(
                        coords[idx_new], ref[idx_ref]
                    )
                    coords = apply_procrustes(coords, rot, 1.0, a_mu, b_mu)
        _pca_ref_store(paths, coords)
    return coords


_cuml_projection_enabled: bool | None = None
_mlx_vis_projection_enabled: bool | None = None
_opentsne_projection_enabled: bool | None = None


def reset_projection_backend_cache() -> None:
    global _cuml_projection_enabled, _mlx_vis_projection_enabled
    global _opentsne_projection_enabled
    _cuml_projection_enabled = None
    _mlx_vis_projection_enabled = None
    _opentsne_projection_enabled = None


def _use_cuml_projection() -> bool:
    global _cuml_projection_enabled
    if _cuml_projection_enabled is not None:
        return _cuml_projection_enabled
    raw = os.environ.get("TRACKSPACE_CUML", "1").strip().lower()
    if raw in ("0", "false", "no"):
        _cuml_projection_enabled = False
        return False
    try:
        import cupy as cp
    except ImportError:
        _cuml_projection_enabled = False
        return False
    try:
        if not cp.cuda.is_available():
            _cuml_projection_enabled = False
            return False
    except Exception:
        _cuml_projection_enabled = False
        return False
    try:
        import cuml  # noqa: F401
    except ImportError:
        _cuml_projection_enabled = False
        return False
    _cuml_projection_enabled = True
    log.info("t-SNE: using RAPIDS cuML (CUDA)")
    return True


def _use_mlx_vis_projection() -> bool:
    global _mlx_vis_projection_enabled
    if _mlx_vis_projection_enabled is not None:
        return _mlx_vis_projection_enabled
    raw = os.environ.get("TRACKSPACE_MLX_VIS", "1").strip().lower()
    if raw in ("0", "false", "no"):
        _mlx_vis_projection_enabled = False
        return False
    if sys.platform != "darwin" or platform.machine() != "arm64":
        _mlx_vis_projection_enabled = False
        return False
    if importlib.util.find_spec("mlx") is None or importlib.util.find_spec(
        "mlx_vis",
    ) is None:
        _mlx_vis_projection_enabled = False
        return False
    _mlx_vis_projection_enabled = True
    log.info("t-SNE: using mlx-vis (Metal)")
    return True


def _mlx_tsne_pca_dim(
    n_features: int, override: int | None = None
) -> int | None:
    if n_features < 2:
        return None
    return max(2, min(override if override is not None else 50, n_features - 1))


def _mlx_tsne_max_points() -> int:
    raw = os.environ.get("TRACKSPACE_MLX_TSNE_MAX_POINTS", "10000").strip()
    try:
        v = int(raw)
    except ValueError:
        return 10_000
    return v


def _sklearn_tsne_pca_dim(
    n_features: int, override: int | None = None
) -> int | None:
    """PCA width to pre-reduce to before the scikit-learn t-SNE fallback.

    Raw composite vectors are ~2,000-D; Barnes-Hut t-SNE on that directly is
    minutes-slow at library scale, long enough that the real layout never lands and
    the map stays on the PCA preview. The openTSNE path already reduces to 50, so
    mirror it here. Set ``TRACKSPACE_SKLEARN_TSNE_PCA_DIM=0`` to disable.
    """
    if n_features < 2:
        return None
    if override is not None:
        return max(2, min(int(override), n_features - 1))
    raw = os.environ.get("TRACKSPACE_SKLEARN_TSNE_PCA_DIM", "50").strip()
    try:
        dim = int(raw)
    except ValueError:
        dim = 50
    if dim <= 0:
        return None
    return max(2, min(dim, n_features - 1))


def _perplexity_bounds(local_focus: bool) -> tuple[float, float]:
    if local_focus:
        return SCOPE_TSNE_PERPLEXITY_CAP, SCOPE_TSNE_PERPLEXITY_FLOOR
    return MAIN_TSNE_PERPLEXITY_CAP, MAIN_TSNE_PERPLEXITY_FLOOR


def _resolve_perplexity(
    n: int, *, local_focus: bool = False, override: float | None = None
) -> float:
    cap, floor = _perplexity_bounds(local_focus)
    value = (
        _tsne_perplexity(n, cap=cap, floor=floor)
        if override is None
        else float(override)
    )
    return min(value, max(1.0, (float(n) - 1.0) / 3.0 - 1e-6))


def _project_tsne_fallback(
    mat: np.ndarray,
    dims: int = 2,
    *,
    local_focus: bool = False,
    perplexity: float | None = None,
    pca_dim: int | None = None,
) -> np.ndarray:
    # 3-D is openTSNE/sklearn only: cuML and mlx-vis are 2-D-only (and the mlx-vis
    # 3-D path is unverified), so go straight to the sklearn Barnes-Hut fallback.
    if dims == 3:
        return _sklearn_tsne(
            mat,
            n_components=3,
            local_focus=local_focus,
            perplexity=perplexity,
            pca_dim=pca_dim,
        )
    global _cuml_projection_enabled, _mlx_vis_projection_enabled
    if _use_cuml_projection():
        try:
            from cuml.manifold import TSNE

            p = _resolve_perplexity(
                len(mat), local_focus=local_focus, override=perplexity
            )
            reducer = TSNE(
                n_components=2,
                perplexity=float(p),
                init="pca",
                random_state=42,
                method="fft",
                learning_rate_method="adaptive",
                output_type="numpy",
            )
            return np.asarray(
                reducer.fit_transform(np.asarray(mat, dtype=np.float32)),
                dtype=np.float32,
            )
        except Exception as e:
            log.warning("cuML t-SNE failed; using scikit-learn: %s", e)
            _cuml_projection_enabled = False
    cap = _mlx_tsne_max_points()
    if _use_mlx_vis_projection() and (cap <= 0 or len(mat) <= cap):
        mlx_pca_dim = _mlx_tsne_pca_dim(
            int(np.asarray(mat).shape[1]), pca_dim
        )
        if mlx_pca_dim is not None:
            try:
                from mlx_vis._tsne.tsne import TSNE

                n = len(mat)
                p = _resolve_perplexity(
                    n, local_focus=local_focus, override=perplexity
                )
                reducer = TSNE(
                    n_components=2,
                    perplexity=float(p),
                    random_state=42,
                    pca_dim=mlx_pca_dim,
                    normalize=False,
                )
                # Pass the *raw* composite: mlx-vis runs its own PCA and its
                # branch raises `UnboundLocalError` on an already-reduced float32
                # matrix, so pre-reducing here would break the fallback.
                x = np.asarray(mat, dtype=np.float32)
                # Keep the accelerator lock: mlx-vis runs on Metal and is not
                # self-contained across threads. fit_transform mutates MLX's
                # process-global RNG seed (`mx.random.seed`), uses the default
                # GPU stream with lazy eval, and dispatches Metal work that would
                # otherwise race torch MPS forwards and other fits. This is also
                # the documented inference_lock contract (see audio_pipeline.md).
                with _inference_lock:
                    y = reducer.fit_transform(x)
                return np.asarray(y, dtype=np.float32)
            except Exception as e:
                log.warning("mlx-vis t-SNE failed; using scikit-learn: %s", e)
                _mlx_vis_projection_enabled = False
    return _sklearn_tsne(
        mat,
        n_components=2,
        local_focus=local_focus,
        perplexity=perplexity,
        pca_dim=pca_dim,
    )


def _sklearn_tsne(
    mat: np.ndarray,
    n_components: int,
    *,
    local_focus: bool = False,
    perplexity: float | None = None,
    pca_dim: int | None = None,
) -> np.ndarray:
    """scikit-learn t-SNE after the same PCA pre-reduction as the openTSNE path.

    Raw composite vectors are ~2,000-D; Barnes-Hut t-SNE on that directly is
    minutes-slow at library scale, so the matrix is reduced first
    (``TRACKSPACE_SKLEARN_TSNE_PCA_DIM``, default 50; 0 disables). Used by the
    2-D fallback chain and the whole 3-D path.
    """
    from sklearn.manifold import TSNE  # lazy — heavy import
    width = _sklearn_tsne_pca_dim(int(np.asarray(mat).shape[1]), pca_dim)
    reduced = mat if width is None else _pca_reduce(mat, width)[0]
    p = _resolve_perplexity(
        len(reduced), local_focus=local_focus, override=perplexity
    )
    kwargs: dict = {
        "n_components": n_components,
        "perplexity": p,
        "learning_rate": "auto",
        "init": "pca",
        "random_state": 42,
    }
    if n_components == 3:
        # sklearn would auto-select the exact method for 3-D; Barnes-Hut is the
        # fast path the 2-D fallback uses, so pin it explicitly for 3-D too.
        kwargs["method"] = "barnes_hut"
    reducer = TSNE(**kwargs)
    return reducer.fit_transform(reduced)


# ─── openTSNE incremental t-SNE (prototype) ───────────────────
#
# openTSNE can place *new* points into an already-fitted embedding
# (``TSNEEmbedding.transform``) instead of refitting the whole library. That
# makes the common update — a generation batch finishes and only a few dozen
# tracks are new — cost seconds rather than a full refit.
#
# On by default: it is the only backend that can *place* new tracks into an
# already-fitted chart; see the projection section of ``audio_pipeline.md`` for
# the neighbourhood-recall measurements. Falls back to the cuML / mlx-vis /
# sklearn chain when unavailable, above the point cap, or on any error.
# CPU-only, so it needs no ``inference_lock`` (unlike mlx-vis).

#: Fitted embeddings kept in memory, one per vector config. The cap must hold
#: every built-in lens (``PROJECTION_LENSES`` + ``genre_full``) in both 2-D and
#: 3-D plus custom-weight variants, or a full prefetch cycle evicts the oldest
#: fit and refits it on the next pass.
_OPENTSNE_FIT_CACHE_MAX = 24
_tsne_fit_cache: OrderedDict[str, "_TsneFit"] = OrderedDict()
_tsne_fit_stats = {"fit": 0, "transform": 0, "reuse": 0, "evict": 0}
#: The fit cache is mutated from Flask request threads and the layout-prefetch
#: worker, so an unguarded `move_to_end` / eviction could corrupt it.
_fit_cache_lock = threading.RLock()


@dataclass
class _TsneFit:
    """A fitted openTSNE embedding plus the PCA basis that feeds it."""

    paths: list[str]
    coords: np.ndarray  # coords (2-D or 3-D) aligned with ``paths``
    pca: object  # fitted sklearn PCA, for projecting new rows
    embedding: object  # fitted openTSNE TSNEEmbedding, for .transform()
    opentsne_version: str  # installed openTSNE version the fit was produced with


def _opentsne_version() -> str:
    """Version of the installed openTSNE package, or ``"unknown"``."""
    import openTSNE  # lazy — heavy import

    return str(getattr(openTSNE, "__version__", "unknown"))


def reset_tsne_fit_cache() -> None:
    """Drop fitted embeddings and zero the counters (tests, config changes)."""
    with _fit_cache_lock:
        _tsne_fit_cache.clear()
    for key in _tsne_fit_stats:
        _tsne_fit_stats[key] = 0


def tsne_fit_stats() -> dict[str, int]:
    """Fit / transform / reuse / eviction counters for the openTSNE cache."""
    return dict(_tsne_fit_stats)


def _load_persisted_fit(feature_cache: object, key: str) -> "_TsneFit | None":
    """Read the fitted embedding persisted for *key*, or ``None``.

    The in-process fit cache dies with the process, so without this a restart
    refits every lens (~20 s each) even though the layout coordinates are
    already cached. An unreadable, older-recipe, or different-openTSNE-version
    blob reads as a miss: a library upgrade refits rather than loading an
    incompatible pickled ``TSNEEmbedding``.
    """
    getter = getattr(feature_cache, "get_tsne_fit", None)
    if getter is None:
        return None
    blob = getter(key)
    if not blob:
        return None
    try:
        fit = pickle.loads(blob)
    except Exception:
        log.warning("openTSNE fit: unreadable persisted fit for %s", key)
        return None
    if not isinstance(fit, _TsneFit):
        return None
    # Fits pickled before version tracking lack the attribute; treat those as a
    # mismatch too so an upgrade drops the column instead of failing at transform.
    fit_version = getattr(fit, "opentsne_version", None)
    current = _opentsne_version()
    if fit_version != current:
        log.warning(
            "openTSNE fit: version mismatch for %s (fit=%s installed=%s); refitting",
            key,
            fit_version,
            current,
        )
        return None
    return fit


def _store_persisted_fit(feature_cache: object, key: str, fit: "_TsneFit") -> None:
    """Persist *fit* under *key* (best-effort; the blob is opaque to the cache)."""
    putter = getattr(feature_cache, "put_tsne_fit", None)
    if putter is None:
        return
    try:
        putter(key, pickle.dumps(fit, protocol=pickle.HIGHEST_PROTOCOL))
    except Exception:
        log.debug("openTSNE fit: could not persist", exc_info=True)


def preload_tsne_fits(feature_cache: object) -> int:
    """Warm the in-memory fit cache from persisted fits for the current recipe.

    Called at startup so the first projection after a restart transforms instead
    of paying a cold refit. Only keys matching the current
    ``PROJECTION_RECIPE_VERSION`` are loaded, so stale blobs left by an older
    recipe are ignored without touching them. A missing openTSNE, an empty cache,
    or an unreadable blob is a no-op/miss, never an exception. Returns the number
    of fits loaded.
    """
    if feature_cache is None or not _use_opentsne():
        return 0
    lister = getattr(feature_cache, "tsne_fit_keys", None)
    if lister is None:
        return 0
    try:
        keys = lister()
    except Exception:
        log.warning("openTSNE fit preload: could not list persisted fits", exc_info=True)
        return 0
    recipe_token = f"opentsne_recipe={PROJECTION_RECIPE_VERSION}"
    loaded = 0
    t0 = time.perf_counter()
    for key in keys:
        if recipe_token not in str(key).split("|"):
            continue
        if _fit_cache_get(key) is not None:
            continue
        try:
            fit = _load_persisted_fit(feature_cache, key)
        except Exception:
            log.warning("openTSNE fit preload: could not load %s", key, exc_info=True)
            fit = None
        if fit is None:
            continue
        _fit_cache_put(key, fit)
        loaded += 1
    if loaded:
        log.info(
            "openTSNE fit preload: %d fit(s) in %.2fs",
            loaded,
            time.perf_counter() - t0,
        )
    return loaded


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no")


def _use_opentsne() -> bool:
    global _opentsne_projection_enabled
    if _opentsne_projection_enabled is not None:
        return _opentsne_projection_enabled
    if not _env_flag("TRACKSPACE_OPENTSNE", "1"):
        _opentsne_projection_enabled = False
        return False
    if importlib.util.find_spec("openTSNE") is None:
        _opentsne_projection_enabled = False
        return False
    _opentsne_projection_enabled = True
    log.info("t-SNE: using openTSNE (incremental)")
    return True


def _opentsne_pca_dim(
    n_features: int, override: int | None = None
) -> int:
    if override is not None:
        dim = int(override)
    else:
        raw = os.environ.get("TRACKSPACE_OPENTSNE_PCA_DIM", "50").strip()
        try:
            dim = int(raw)
        except ValueError:
            dim = 50
    return max(2, min(dim, max(2, n_features - 1)))


def _opentsne_max_points() -> int:
    raw = os.environ.get("TRACKSPACE_OPENTSNE_MAX_POINTS", "20000").strip()
    try:
        return int(raw)
    except ValueError:
        return 20_000


def _opentsne_refit_fraction() -> float:
    raw = os.environ.get("TRACKSPACE_OPENTSNE_REFIT_FRACTION", "0.3").strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 0.3


def _tsne_perplexity(
    n: int,
    *,
    cap: float = MAIN_TSNE_PERPLEXITY_CAP,
    floor: float = MAIN_TSNE_PERPLEXITY_FLOOR,
) -> float:
    return min(cap, max(floor, (n - 1) / 3.0))


def _pca_reduce(mat: np.ndarray, dim: int) -> tuple[np.ndarray, object]:
    """Fit PCA to *dim* components; return (reduced, fitted PCA)."""
    from sklearn.decomposition import PCA  # lazy — heavy import

    n_samples, n_features = mat.shape
    k = max(1, min(dim, n_features - 1, n_samples - 1))
    pca = PCA(n_components=k, svd_solver="randomized", random_state=42)
    return pca.fit_transform(mat), pca


def _fit_tsne(
    reduced: np.ndarray,
    dims: int = 2,
    *,
    tsne_n_iter: int = OPENTSNE_N_ITER,
    tsne_early_exaggeration_iter: int = OPENTSNE_EARLY_EXAGGERATION_ITER,
    n_jobs: int = -1,
    negative_gradient_method: str | None = None,
    theta: float | None = None,
    final_exaggeration: float | None = None,
    on_timings: Callable[[dict[str, float]], None] | None = None,
    local_focus: bool = False,
    perplexity: float | None = None,
    coarse_fractions: tuple[float, ...] | None = None,
    coarse_iteration_budget: int = OPENTSNE_COARSE_ITERATION_BUDGET,
    coarse_early_exaggeration_iter: int = OPENTSNE_COARSE_EARLY_EXAGGERATION_ITER,
    perplexity_gamma: float = OPENTSNE_PERPLEXITY_GAMMA,
) -> tuple[object, np.ndarray]:
    """Multilevel sample-init openTSNE fit; returns the final embedding object.

    The coarse chain is the production schedule from ``projection_config``: many
    small fraction levels split the fixed coarse budget, early exaggeration on the
    first, each expanding from the previous level's coordinates, then a full-data
    final fit at the caller's budget. The final fit uses the production perplexity
    rule ``min(75, max(5, (n−1)/3))`` (75 for n ≥ 226, clamped lower on tiny
    libraries) for the main map, or ``min(8, max(3, (n−1)/3))`` for a
    ``local_focus`` scope refinement. The returned ``TSNEEmbedding`` is fitted
    on all rows, so ``.transform`` can place new tracks afterwards.

    The keyword knobs after the production budget are a benchmark seam, not a
    production surface: callers that omit them get the production defaults
    (``n_jobs=-1``, size-dependent gradient method, backend-default
    ``theta``, late exaggeration 1.25). ``final_exaggeration`` sets openTSNE's *late*
    exaggeration on the full-data final fit only; ``None`` means the canonical
    production value, while an explicit number (e.g. ``1.0`` for the benchmark's
    control) is used verbatim. Early exaggeration and its iteration count stay at
    the recipe's values. ``on_timings`` receives the shared ``fit_multilevel``
    stage timings plus the total fit wall time.
    """
    from openTSNE import TSNE  # lazy — heavy import

    if final_exaggeration is None:
        final_exaggeration = OPENTSNE_FINAL_EXAGGERATION

    if dims == 3 and negative_gradient_method not in (None, "bh"):
        # openTSNE's FFT approximation is 2-D only.
        raise ValueError("3-D t-SNE is Barnes-Hut only")

    fractions = (
        tuple(coarse_fractions)
        if coarse_fractions is not None
        else OPENTSNE_MULTILEVEL_FRACTIONS
    )
    schedule = resolve_fraction_schedule(
        fractions,
        len(reduced),
        normal_budget=int(coarse_iteration_budget),
        gamma=float(perplexity_gamma),
        start_fraction=float(fractions[0]),
        early_iter=int(coarse_early_exaggeration_iter),
    )

    def _fit(
        subset: np.ndarray,
        n_iter: int,
        early: int,
        level_perplexity: float | None,
        init: np.ndarray | None,
        *,
        late_exaggeration: float | None = None,
    ) -> object:
        resolved_perplexity = _resolve_perplexity(
            len(subset),
            local_focus=local_focus,
            override=level_perplexity,
        )
        kwargs: dict = {
            "n_components": dims,
            "perplexity": resolved_perplexity,
            "random_state": 42,
            "n_jobs": int(n_jobs),
            "verbose": False,
            "n_iter": int(n_iter),
            "early_exaggeration_iter": int(early),
        }
        if negative_gradient_method is not None:
            kwargs["negative_gradient_method"] = negative_gradient_method
        elif dims == 3:
            # openTSNE auto-selects negative_gradient_method, but the fft it picks
            # above 10k points is 2-D only — pin Barnes-Hut for 3-D explicitly.
            kwargs["negative_gradient_method"] = "bh"
        else:
            kwargs["negative_gradient_method"] = (
                "bh" if len(subset) < OPENTSNE_FFT_MIN_ROWS else "fft"
            )
        if theta is not None:
            kwargs["theta"] = float(theta)
        if late_exaggeration is not None:
            # openTSNE's ``exaggeration`` is the *late* exaggeration. Pin the
            # early value explicitly so setting it does not also shift the early
            # phase through openTSNE's ``max(12, exaggeration)`` auto rule.
            kwargs["exaggeration"] = float(late_exaggeration)
            kwargs["early_exaggeration"] = 12
        if init is None:
            # A level this small cannot satisfy PCA's ``n_components <= n_samples``
            # requirement (openTSNE's default init), so start it randomly instead
            # of letting the whole chain fall back to another backend. Pass the
            # scheme to ``fit`` rather than the constructor: openTSNE logs a
            # misleading "Precomputed initialization provided" INFO line whenever
            # ``fit(initialization=None)`` falls back to the constructor value.
            fit_init: str | np.ndarray = (
                "random" if len(subset) <= dims else "pca"
            )
        else:
            fit_init = scale_initialization(init)
        tsne = TSNE(**kwargs)
        return tsne.fit(subset, initialization=fit_init)

    def fit_level(
        subset: np.ndarray,
        normal: int,
        early: int,
        perplexity: float | None,
        init: np.ndarray | None,
    ) -> np.ndarray:
        # Explicit array boundary: the shared chain consumes only coordinate
        # arrays for landmark expansion; the final fit keeps its embedding object.
        return np.asarray(_fit(subset, normal, early, perplexity, init))

    def fit_final(full: np.ndarray, init: np.ndarray | None) -> object:
        return _fit(
            full,
            tsne_n_iter,
            tsne_early_exaggeration_iter,
            perplexity,
            init,
            late_exaggeration=final_exaggeration,
        )

    t_fit = time.perf_counter()
    if local_focus:
        # Scope refinement is a classic single PCA -> t-SNE fit on the subset:
        # avoid the library-scale landmark chain and keep local clusters tight
        # with the lower scope perplexity.
        final = fit_final(reduced, None)
        coords = np.asarray(final, dtype=np.float32)
        timings = {
            "tsne_level0": 0.0,
            "tsne_expand": 0.0,
            "tsne_final": time.perf_counter() - t_fit,
        }
    else:
        final, coords, timings = fit_multilevel(
            reduced,
            schedule,
            fit_level=fit_level,
            fit_final=fit_final,
            seed=42,
            n_jobs=n_jobs,
        )
    if on_timings is not None:
        payload = dict(timings)
        payload["fit"] = time.perf_counter() - t_fit
        on_timings(payload)
    return final, np.asarray(coords, dtype=np.float32)


def _fit_hierarchical(
    reduced: np.ndarray,
    dims: int = 2,
    *,
    tsne_n_iter: int = OPENTSNE_N_ITER,
    tsne_early_exaggeration_iter: int = OPENTSNE_EARLY_EXAGGERATION_ITER,
    n_jobs: int = -1,
    final_exaggeration: float | None = None,
    on_timings: Callable[[dict[str, float]], None] | None = None,
    local_focus: bool = False,
    perplexity: float | None = None,
    coarse_fractions: tuple[float, ...] | None = None,
    coarse_iteration_budget: int = OPENTSNE_COARSE_ITERATION_BUDGET,
    coarse_early_exaggeration_iter: int = OPENTSNE_COARSE_EARLY_EXAGGERATION_ITER,
    perplexity_gamma: float = OPENTSNE_PERPLEXITY_GAMMA,
    hierarchy_top_k: int = DEFAULT_TOP_K,
    hierarchy_branching: int = DEFAULT_BRANCHING,
    hierarchy_leaf_size: int = DEFAULT_LEAF_SIZE,
    hierarchy_coarse_n_iter: int = DEFAULT_COARSE_ITERS[0],
    hierarchy_coarse_early_iter: int = DEFAULT_COARSE_ITERS[1],
    hierarchy_level_n_iter: int = DEFAULT_LEVEL_ITERS[0],
    hierarchy_level_early_iter: int = DEFAULT_LEVEL_ITERS[1],
    hierarchy_guidance: bool = False,
    hierarchy_alpha: float = DEFAULT_ALPHA,
    hierarchy_beta: float = DEFAULT_BETA,
    hierarchy_knn_k: int = DEFAULT_KNN,
    negative_gradient_method: str | None = None,
) -> tuple[object, np.ndarray]:
    """Production hierarchical k-means layout (jitter expansion).

    Scope refinement keeps the existing single PCA→t-SNE path; the main map uses
    the recursive cluster tree and finishes with the same full-data openTSNE
    embedding type as ``_fit_tsne`` so incremental ``.transform`` placement and
    fit caching work unchanged. ``negative_gradient_method`` forces one engine on
    every hierarchical openTSNE pass (benchmark control); ``None`` is production.
    """
    if local_focus:
        return _fit_tsne(
            reduced,
            dims=dims,
            tsne_n_iter=tsne_n_iter,
            tsne_early_exaggeration_iter=tsne_early_exaggeration_iter,
            n_jobs=n_jobs,
            negative_gradient_method=negative_gradient_method,
            final_exaggeration=final_exaggeration,
            on_timings=on_timings,
            local_focus=True,
            perplexity=perplexity,
            coarse_fractions=coarse_fractions,
            coarse_iteration_budget=coarse_iteration_budget,
            coarse_early_exaggeration_iter=coarse_early_exaggeration_iter,
            perplexity_gamma=perplexity_gamma,
        )
    from .hierarchical_layout import layout_hierarchical

    if final_exaggeration is None:
        final_exaggeration = OPENTSNE_FINAL_EXAGGERATION
    t0 = time.perf_counter()
    result = layout_hierarchical(
        reduced,
        dims=dims,
        guidance=bool(hierarchy_guidance),
        top_k=int(hierarchy_top_k),
        branching=int(hierarchy_branching),
        leaf_size=int(hierarchy_leaf_size),
        coarse_iters=(
            int(hierarchy_coarse_n_iter),
            int(hierarchy_coarse_early_iter),
        ),
        level_iters=(
            int(hierarchy_level_n_iter),
            int(hierarchy_level_early_iter),
        ),
        final_iters=(int(tsne_n_iter), int(tsne_early_exaggeration_iter)),
        final_exaggeration=final_exaggeration,
        final_perplexity=perplexity,
        alpha=float(hierarchy_alpha),
        beta=float(hierarchy_beta),
        knn_k=int(hierarchy_knn_k),
        seed=42,
        n_jobs=n_jobs,
        negative_gradient_method=negative_gradient_method,
    )
    elapsed = time.perf_counter() - t0
    if result.embedding is None:
        # Final incarnation disabled (e.g. an explicit zero budget): fall back
        # to the existing full-data embedding so incremental placement still works.
        return _fit_tsne(
            reduced,
            dims=dims,
            tsne_n_iter=tsne_n_iter,
            tsne_early_exaggeration_iter=tsne_early_exaggeration_iter,
            n_jobs=n_jobs,
            negative_gradient_method=negative_gradient_method,
            final_exaggeration=final_exaggeration,
            on_timings=on_timings,
            local_focus=False,
            perplexity=perplexity,
            coarse_fractions=coarse_fractions,
            coarse_iteration_budget=coarse_iteration_budget,
            coarse_early_exaggeration_iter=coarse_early_exaggeration_iter,
            perplexity_gamma=perplexity_gamma,
        )
    if on_timings is not None:
        payload = dict(result.timings)
        payload["fit"] = elapsed
        on_timings(payload)
    return result.embedding, np.asarray(result.coords, dtype=np.float32)


def _fit_cache_key(
    config_key: str,
    dims: int = 2,
    tsne_key_suffix: str = "",
    layout_mode: str = "tsne",
) -> str:
    """Namespace the fit cache so a recipe change cannot reuse a stale fit.

    Bumping ``PROJECTION_RECIPE_VERSION`` changes this suffix, so an embedding
    fitted under an older recipe — in memory or persisted on disk — is a miss
    and refits instead of being reused. A 3-D fit appends ``|dims=3`` so a 2-D
    and a 3-D embedding for the same vector config never share a key; 2-D keys
    are byte-identical to before the dims parameter existed. ``tsne_key_suffix``
    encodes a non-default openTSNE iteration budget (empty for the recipe default),
    so a user-chosen budget refits rather than reusing the default-budget fit.
    """
    key = f"{config_key}|opentsne_recipe={PROJECTION_RECIPE_VERSION}"
    if tsne_key_suffix:
        key += f"|budget={tsne_key_suffix}"
    if layout_mode != "tsne":
        key += f"|layout={layout_mode}"
    return key if dims == 2 else f"{key}|dims=3"


def _fit_cache_get(key: str) -> "_TsneFit | None":
    with _fit_cache_lock:
        entry = _tsne_fit_cache.get(key)
        if entry is not None:
            _tsne_fit_cache.move_to_end(key)
        return entry


def _fit_cache_put(key: str, fit: "_TsneFit") -> None:
    with _fit_cache_lock:
        _tsne_fit_cache[key] = fit
        _tsne_fit_cache.move_to_end(key)
        while len(_tsne_fit_cache) > _OPENTSNE_FIT_CACHE_MAX:
            _tsne_fit_cache.popitem(last=False)
            _tsne_fit_stats["evict"] += 1


def _fit_cache_remove(key: str) -> None:
    with _fit_cache_lock:
        _tsne_fit_cache.pop(key, None)


def _project_tsne_incremental(
    mat: np.ndarray,
    paths: list[str],
    config_key: str,
    *,
    cache_fit: bool = True,
    feature_cache: object = None,
    dims: int = 2,
    tsne_n_iter: int = OPENTSNE_N_ITER,
    tsne_early_exaggeration_iter: int = OPENTSNE_EARLY_EXAGGERATION_ITER,
    tsne_key_suffix: str = "",
    local_focus: bool = False,
    layout_mode: str = "tsne",
    perplexity: float | None = None,
    final_exaggeration: float | None = None,
    pca_dim: int | None = None,
    coarse_fractions: tuple[float, ...] | None = None,
    coarse_iteration_budget: int = OPENTSNE_COARSE_ITERATION_BUDGET,
    coarse_early_exaggeration_iter: int = OPENTSNE_COARSE_EARLY_EXAGGERATION_ITER,
    perplexity_gamma: float = OPENTSNE_PERPLEXITY_GAMMA,
    hierarchy_top_k: int = DEFAULT_TOP_K,
    hierarchy_branching: int = DEFAULT_BRANCHING,
    hierarchy_leaf_size: int = DEFAULT_LEAF_SIZE,
    hierarchy_coarse_n_iter: int = DEFAULT_COARSE_ITERS[0],
    hierarchy_coarse_early_iter: int = DEFAULT_COARSE_ITERS[1],
    hierarchy_level_n_iter: int = DEFAULT_LEVEL_ITERS[0],
    hierarchy_level_early_iter: int = DEFAULT_LEVEL_ITERS[1],
    hierarchy_guidance: bool = False,
    hierarchy_alpha: float = DEFAULT_ALPHA,
    hierarchy_beta: float = DEFAULT_BETA,
    hierarchy_knn_k: int = DEFAULT_KNN,
) -> np.ndarray:
    """Fit once per vector config, then transform only newly added tracks.

    *cache_fit* is False for the throwaway fits of the weight Jacobian, whose
    one-off configs would otherwise evict the live fit the map needs. The fit is
    also persisted under *config_key* (via *feature_cache*) so a restart can
    transform rather than refit; only the config decides that key, so adding tracks
    still reuses it. ``tsne_n_iter`` / ``tsne_early_exaggeration_iter`` set the
    openTSNE budget and ``tsne_key_suffix`` namespaces the fit key so two budgets
    never share a fitted embedding.
    """
    fit_key = _fit_cache_key(config_key, dims, tsne_key_suffix, layout_mode)
    fit = _fit_cache_get(fit_key)
    if fit is None and cache_fit:
        fit = _load_persisted_fit(feature_cache, fit_key)
        if fit is not None:
            _fit_cache_put(fit_key, fit)
    if fit is not None:
        index = {p: i for i, p in enumerate(fit.paths)}
        new_rows = [i for i, p in enumerate(paths) if p not in index]
        if not new_rows:
            # Same track set (e.g. a source toggle changed nothing here):
            # slice the cached coordinates, no compute at all.
            _tsne_fit_stats["reuse"] += 1
            return np.asarray([fit.coords[index[p]] for p in paths], dtype=np.float32)
        if len(new_rows) <= _opentsne_refit_fraction() * max(1, len(fit.paths)):
            try:
                coords = np.empty((len(paths), dims), dtype=np.float32)
                for i, p in enumerate(paths):
                    known = index.get(p)
                    if known is not None:
                        coords[i] = fit.coords[known]
                new_reduced = fit.pca.transform(mat[new_rows])
                partial = fit.embedding.transform(new_reduced)
                coords[new_rows] = np.asarray(partial, dtype=np.float32)
            except Exception as e:
                # A fit whose embedding cannot transform (e.g. left by an
                # incompatible openTSNE) must be dropped and refitted here, not
                # fall through to the non-incremental backend. The refit below
                # overwrites the persisted blob under the same key.
                log.warning(
                    "openTSNE transform failed for %s; refitting: %s", fit_key, e
                )
                _fit_cache_remove(fit_key)
                fit = None
            else:
                # ``transform`` recentres the fitted embedding in place; re-read it
                # so the cached reference frame stays consistent for the next update.
                fit.coords = np.asarray(fit.embedding, dtype=np.float32)
                _tsne_fit_stats["transform"] += 1
                return coords

    reduced, pca = _pca_reduce(mat, _opentsne_pca_dim(mat.shape[1], pca_dim))
    if layout_mode == "hierarchical":
        embedding, coords = _fit_hierarchical(
            reduced,
            dims=dims,
            tsne_n_iter=tsne_n_iter,
            tsne_early_exaggeration_iter=tsne_early_exaggeration_iter,
            local_focus=local_focus,
            perplexity=perplexity,
            final_exaggeration=final_exaggeration,
            coarse_fractions=coarse_fractions,
            coarse_iteration_budget=coarse_iteration_budget,
            coarse_early_exaggeration_iter=coarse_early_exaggeration_iter,
            perplexity_gamma=perplexity_gamma,
            hierarchy_top_k=hierarchy_top_k,
            hierarchy_branching=hierarchy_branching,
            hierarchy_leaf_size=hierarchy_leaf_size,
            hierarchy_coarse_n_iter=hierarchy_coarse_n_iter,
            hierarchy_coarse_early_iter=hierarchy_coarse_early_iter,
            hierarchy_level_n_iter=hierarchy_level_n_iter,
            hierarchy_level_early_iter=hierarchy_level_early_iter,
            hierarchy_guidance=hierarchy_guidance,
            hierarchy_alpha=hierarchy_alpha,
            hierarchy_beta=hierarchy_beta,
            hierarchy_knn_k=hierarchy_knn_k,
        )
    else:
        embedding, coords = _fit_tsne(
            reduced,
            dims=dims,
            tsne_n_iter=tsne_n_iter,
            tsne_early_exaggeration_iter=tsne_early_exaggeration_iter,
            local_focus=local_focus,
            perplexity=perplexity,
            final_exaggeration=final_exaggeration,
            coarse_fractions=coarse_fractions,
            coarse_iteration_budget=coarse_iteration_budget,
            coarse_early_exaggeration_iter=coarse_early_exaggeration_iter,
            perplexity_gamma=perplexity_gamma,
        )
    if cache_fit:
        fit = _TsneFit(
            list(paths), coords, pca, embedding, _opentsne_version()
        )
        _fit_cache_put(fit_key, fit)
        _store_persisted_fit(feature_cache, fit_key, fit)
    _tsne_fit_stats["fit"] += 1
    return coords


def _project_tsne(
    mat: np.ndarray,
    paths: list[str] | None = None,
    config_key: str | None = None,
    *,
    cache_fit: bool = True,
    feature_cache: object = None,
    dims: int = 2,
    tsne_n_iter: int = OPENTSNE_N_ITER,
    tsne_early_exaggeration_iter: int = OPENTSNE_EARLY_EXAGGERATION_ITER,
    tsne_key_suffix: str = "",
    local_focus: bool = False,
    layout_mode: str = "tsne",
    perplexity: float | None = None,
    final_exaggeration: float | None = None,
    pca_dim: int | None = None,
    coarse_fractions: tuple[float, ...] | None = None,
    coarse_iteration_budget: int = OPENTSNE_COARSE_ITERATION_BUDGET,
    coarse_early_exaggeration_iter: int = OPENTSNE_COARSE_EARLY_EXAGGERATION_ITER,
    perplexity_gamma: float = OPENTSNE_PERPLEXITY_GAMMA,
    hierarchy_top_k: int = DEFAULT_TOP_K,
    hierarchy_branching: int = DEFAULT_BRANCHING,
    hierarchy_leaf_size: int = DEFAULT_LEAF_SIZE,
    hierarchy_coarse_n_iter: int = DEFAULT_COARSE_ITERS[0],
    hierarchy_coarse_early_iter: int = DEFAULT_COARSE_ITERS[1],
    hierarchy_level_n_iter: int = DEFAULT_LEVEL_ITERS[0],
    hierarchy_level_early_iter: int = DEFAULT_LEVEL_ITERS[1],
    hierarchy_guidance: bool = False,
    hierarchy_alpha: float = DEFAULT_ALPHA,
    hierarchy_beta: float = DEFAULT_BETA,
    hierarchy_knn_k: int = DEFAULT_KNN,
) -> np.ndarray:
    # Tiny sets cannot support a useful neighbourhood. Keep the preview's
    # alignment cache independent of these one-off projections.
    if len(mat) < 6:
        return _project_pca(mat, dims=dims)
    if paths and config_key and _use_opentsne():
        cap = _opentsne_max_points()
        if cap <= 0 or len(mat) <= cap:
            try:
                return _project_tsne_incremental(
                    mat,
                    paths,
                    config_key,
                    cache_fit=cache_fit,
                    feature_cache=feature_cache,
                    dims=dims,
                    tsne_n_iter=tsne_n_iter,
                    tsne_early_exaggeration_iter=tsne_early_exaggeration_iter,
                    tsne_key_suffix=tsne_key_suffix,
                    local_focus=local_focus,
                    layout_mode=layout_mode,
                    perplexity=perplexity,
                    final_exaggeration=final_exaggeration,
                    pca_dim=pca_dim,
                    coarse_fractions=coarse_fractions,
                    coarse_iteration_budget=coarse_iteration_budget,
                    coarse_early_exaggeration_iter=coarse_early_exaggeration_iter,
                    perplexity_gamma=perplexity_gamma,
                    hierarchy_top_k=hierarchy_top_k,
                    hierarchy_branching=hierarchy_branching,
                    hierarchy_leaf_size=hierarchy_leaf_size,
                    hierarchy_coarse_n_iter=hierarchy_coarse_n_iter,
                    hierarchy_coarse_early_iter=hierarchy_coarse_early_iter,
                    hierarchy_level_n_iter=hierarchy_level_n_iter,
                    hierarchy_level_early_iter=hierarchy_level_early_iter,
                    hierarchy_guidance=hierarchy_guidance,
                    hierarchy_alpha=hierarchy_alpha,
                    hierarchy_beta=hierarchy_beta,
                    hierarchy_knn_k=hierarchy_knn_k,
                )
            except Exception as e:
                log.warning("openTSNE failed; using fitted-backend chain: %s", e)
    return _project_tsne_fallback(
        mat,
        dims=dims,
        local_focus=local_focus,
        perplexity=perplexity,
        pca_dim=pca_dim,
    )
