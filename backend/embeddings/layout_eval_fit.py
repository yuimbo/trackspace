"""Layout-evaluation fit primitives, multilevel schedule, and alignment.

Uncached fits that never touch the production projection caches. Heavy
libraries (umap-learn, openTSNE, scikit-learn) are imported lazily inside the
fit functions.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import Any

import numpy as np

from .layout_eval_recipes import Recipe
from .multilevel_tsne import (
    expand_landmark_init as _expand_landmark_init,
    fit_multilevel,
    resolve_fraction_schedule,
    scale_initialization,
)

log = logging.getLogger(__name__)


class MissingDependencyError(RuntimeError):
    """A recipe needs umap-learn or openTSNE and it is not installed."""


def _facade():
    """Resolve monkeypatchable public names through the compatibility facade."""
    from . import layout_evaluation

    return layout_evaluation


def _clamp_perplexity(requested: float, n_samples: int) -> float:
    # openTSNE needs k < n; clamp a requested perplexity down for small datasets
    # (a scalar or one scale of a multiscale mixture) so tiny fixtures stay valid.
    return min(float(requested), max(1.0, float(n_samples) - 1.0))


def _clamp_pca_dim(requested: int, n_samples: int, n_features: int) -> int:
    return max(1, min(int(requested), n_samples - 1, n_features - 1))


def _clamp_neighbors(requested: int, n_samples: int) -> int:
    return max(2, min(int(requested), n_samples - 1))


# ── fit primitives (uncached; never the production projection backends) ──────


def pca_reduce(mat: np.ndarray, dim: int, seed: int) -> tuple[np.ndarray, Any]:
    """Randomised-sklearn-PCA to *dim* components (clamped), returning (X, pca)."""
    from sklearn.decomposition import PCA  # lazy

    n_samples, n_features = mat.shape
    k = _clamp_pca_dim(dim, n_samples, n_features)
    pca = PCA(n_components=k, svd_solver="randomized", random_state=seed)
    return pca.fit_transform(mat), pca


def fit_opentsne(
    reduced: np.ndarray,
    *,
    recipe: Recipe,
    seed: int,
    n_jobs: int,
    init: np.ndarray | None = None,
) -> np.ndarray:
    """openTSNE fit with the recipe's own (frozen) iteration budget.

    The recipe carries its ``tsne_n_iter`` / ``tsne_early_exaggeration_iter`` as a
    reproducible control; the *production* fit uses the separate
    ``projection_config.OPENTSNE_*`` iteration constants and is not routed here.
    ``recipe.dims`` selects the output dimension (``None`` = 2); 3-D fits pin the
    Barnes-Hut negative-gradient method, since openTSNE's FFT approximation is
    2-D only.

    ``init`` is a precomputed starting embedding (used by the UMAP-init recipe);
    it is scaled to the small variance openTSNE recommends for custom initials so
    the optimisation starts from a sane scale.
    """
    try:
        from openTSNE import TSNE
    except ImportError as e:  # pragma: no cover - environment dependent
        raise MissingDependencyError(
            "openTSNE is required for the layout-evaluation t-SNE recipes; "
            "install it (pip install opentsne)."
        ) from e

    dims = recipe.dims or 2
    base_kwargs: dict[str, Any] = dict(
        n_components=dims,
        random_state=seed,
        n_jobs=n_jobs,
        verbose=False,
        n_iter=recipe.tsne_n_iter,
        early_exaggeration_iter=recipe.tsne_early_exaggeration_iter,
    )
    if dims == 3:
        base_kwargs["negative_gradient_method"] = "bh"

    def _scaled_init() -> np.ndarray | None:
        if init is None:
            return None
        return scale_initialization(init)

    perps = recipe.perplexities
    if perps is not None and len(perps) > 1:
        # Multiscale: openTSNE's explicit-affinity mixture blends several
        # perplexities, then the t-SNE optimises against that affinity matrix.
        from openTSNE.affinity import MultiscaleMixture

        perplexities = [
            _clamp_perplexity(p, len(reduced)) for p in perps
        ]
        affinities = MultiscaleMixture(
            reduced,
            perplexities=perplexities,
            n_jobs=n_jobs,
            random_state=seed,
        )
        tsne = TSNE(**base_kwargs)
        scaled = _scaled_init()
        kwargs = dict(X=reduced, affinities=affinities)
        if scaled is not None:
            kwargs["initialization"] = scaled
        return np.asarray(tsne.fit(**kwargs), dtype=np.float32)

    # Scalar perplexity: a fixed one from the recipe, else the production rule.
    if perps is None:
        # Production's rule lives in projection_backends. The import is local:
        # that module pulls torch via ``clap`` at import time, and the heavy
        # libraries stay lazy in this module.
        from .projection_backends import _tsne_perplexity

        perplexity = _tsne_perplexity(len(reduced))
    else:
        perplexity = _clamp_perplexity(perps[0], len(reduced))
    kwargs: dict[str, Any] = {**base_kwargs, "perplexity": perplexity}
    tsne = TSNE(**kwargs)
    scaled = _scaled_init()
    if scaled is None:
        return np.asarray(tsne.fit(reduced), dtype=np.float32)
    return np.asarray(tsne.fit(reduced, initialization=scaled), dtype=np.float32)


def _tsne_sample_indices(n: int, sample_n: int, seed: int) -> np.ndarray:
    """Deterministic sorted sample of ``min(sample_n, n)`` row indices.

    A fresh rng seeded with *seed* makes the sample independent of any other
    stage's rng usage.
    """
    k = min(int(sample_n), n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=k, replace=False))


def _normalise_sample_levels(
    levels: tuple[tuple[int, int, int], ...] | None,
    n: int,
) -> list[tuple[int, int, int]] | None:
    """Validate multilevel levels, keeping only the ones smaller than *n*.

    After the strictly-increasing positive-size / valid-budget validation, a
    level at or above *n* would duplicate the final full-data fit, so only
    ``size < n`` levels survive. ``None`` means nothing smaller than *n*
    remains — the caller then does a single full-data fit.
    """
    if levels is None:
        return None
    if not isinstance(levels, tuple) or not levels:
        raise ValueError(
            "tsne_sample_levels must be a non-empty tuple of (size, normal, early)"
        )
    prev_size = 0
    for entry in levels:
        if not isinstance(entry, tuple) or len(entry) != 3:
            raise ValueError(
                f"each tsne_sample_levels entry must be (size, normal, early): "
                f"{entry!r}"
            )
        size, normal, early = entry
        if not isinstance(size, int) or size <= 0:
            raise ValueError(f"tsne_sample_levels size must be a positive int: {size!r}")
        if size <= prev_size:
            raise ValueError("tsne_sample_levels sizes must be strictly increasing")
        prev_size = size
        if not isinstance(normal, int) or normal <= 0:
            raise ValueError(
                f"tsne_sample_levels 'normal' must be a positive int: {normal!r}"
            )
        if not isinstance(early, int) or early < 0:
            raise ValueError(
                f"tsne_sample_levels 'early' must be a nonnegative int: {early!r}"
            )
    return [lv for lv in levels if lv[0] < n] or None


def _validate_fraction_fields(recipe: Recipe) -> None:
    """Validate the size-adaptive fraction-mode fields of a multilevel recipe."""
    fracs = recipe.tsne_sample_fractions
    if not isinstance(fracs, tuple) or not fracs:
        raise ValueError(
            "tsne_sample_fractions must be a non-empty tuple of fractions"
        )
    if recipe.tsne_sample_levels is not None:
        raise ValueError(
            "tsne_sample_fractions and tsne_sample_levels are mutually exclusive"
        )
    prev = 0.0
    for f in fracs:
        if isinstance(f, bool) or not isinstance(f, (int, float)) \
                or not np.isfinite(float(f)):
            raise ValueError(f"tsne_sample_fractions must be finite: {f!r}")
        f = float(f)
        if not 0.0 < f < 1.0:
            raise ValueError(
                f"tsne_sample_fractions must satisfy 0 < f < 1: {f!r}"
            )
        if f <= prev:
            raise ValueError("tsne_sample_fractions must be strictly increasing")
        prev = f
    budget = recipe.tsne_coarse_iteration_budget
    if budget is not None:
        if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
            raise ValueError(
                f"tsne_coarse_iteration_budget must be a positive int: {budget!r}"
            )
    gamma = recipe.tsne_perplexity_gamma
    if gamma is not None:
        if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) \
                or not np.isfinite(float(gamma)) or float(gamma) < 0.0:
            raise ValueError(
                "tsne_perplexity_gamma must be a nonnegative finite number: "
                f"{gamma!r}"
            )
    start = recipe.tsne_perplexity_start_fraction
    if start is not None:
        if isinstance(start, bool) or not isinstance(start, (int, float)) \
                or not np.isfinite(float(start)) or not 0.0 < float(start) < 1.0:
            raise ValueError(
                "tsne_perplexity_start_fraction must satisfy 0 < f < 1: "
                f"{start!r}"
            )
        if gamma is None:
            raise ValueError(
                "tsne_perplexity_start_fraction requires tsne_perplexity_gamma"
            )


def resolve_multilevel_schedule(
    recipe: Recipe,
    n: int,
) -> list[tuple[int, int, int, float | None]]:
    """Resolve a multilevel recipe's effective coarse schedule for *n* rows.

    Returns a list of ``(count, normal, early, perp)`` tuples — one per
    surviving coarse level (``count < n``), ascending — where ``count`` is the
    level's row count, ``normal``/``early`` its normal/exaggeration-iteration
    budget, and ``perp`` the level's explicit perplexity (``None`` = production
    scalar rule). The final full-data fit is NOT included: it uses the recipe's
    own ``tsne_n_iter`` / ``tsne_early_exaggeration_iter`` / ``perplexities``.

    Fixed-level recipes (``tsne_sample_levels``) return their validated
    ``(size, normal, early)`` levels plus the per-level perplexity when
    ``tsne_level_perplexities`` is set (perps paired against the *original*
    levels so a tiny ``n`` that drops a level never shifts a perplexity onto a
    wrong neighbour). Fraction-mode recipes (``tsne_sample_fractions``) resolve
    their counts/budgets/perplexities from *n*. An empty list means no coarse
    level survives — the caller does a single full-data fit.
    """
    if recipe.tsne_sample_fractions is not None:
        _validate_fraction_fields(recipe)
        return resolve_fraction_schedule(
            recipe.tsne_sample_fractions,
            n,
            normal_budget=recipe.tsne_coarse_iteration_budget,
            gamma=recipe.tsne_perplexity_gamma,
            start_fraction=recipe.tsne_perplexity_start_fraction,
        )
    # Fixed-level path: the pre-existing behavior, byte-identical schedule.
    if recipe.tsne_sample_levels is None:
        raise ValueError(
            "a tsne_multilevel_init recipe must define tsne_sample_levels or "
            "tsne_sample_fractions"
        )
    # Fraction-mode-only fields are orphaned on a fixed-level recipe: silently
    # ignoring them would record a schedule that never used them. Reject instead.
    if recipe.tsne_coarse_iteration_budget is not None:
        raise ValueError(
            "tsne_coarse_iteration_budget requires tsne_sample_fractions "
            "(fraction mode); it is not applied to fixed tsne_sample_levels"
        )
    if recipe.tsne_perplexity_gamma is not None:
        raise ValueError(
            "tsne_perplexity_gamma requires tsne_sample_fractions "
            "(fraction mode); it is not applied to fixed tsne_sample_levels"
        )
    if recipe.tsne_perplexity_start_fraction is not None:
        raise ValueError(
            "tsne_perplexity_start_fraction requires tsne_sample_fractions "
            "(fraction mode); it is not applied to fixed tsne_sample_levels"
        )
    level_perps = recipe.tsne_level_perplexities
    if level_perps is not None:
        if len(level_perps) != len(recipe.tsne_sample_levels):
            raise ValueError(
                "tsne_level_perplexities must have one scalar per tsne_sample_levels "
                f"(got {len(level_perps)} for {len(recipe.tsne_sample_levels)} levels)"
            )
        for p in level_perps:
            if isinstance(p, bool) or not isinstance(p, (int, float)) \
                    or not float(p) > 0 or not np.isfinite(float(p)):
                raise ValueError(
                    f"tsne_level_perplexities must be positive finite numbers: {p!r}"
                )
    levels = _normalise_sample_levels(recipe.tsne_sample_levels, n)
    if levels is None:
        return []
    if level_perps is None:
        return [(sz, nm, er, None) for (sz, nm, er) in levels]
    surviving_perps = [
        level_perps[i]
        for i, lv in enumerate(recipe.tsne_sample_levels)
        if lv[0] < n
    ]
    return [
        (sz, nm, er, p)
        for (sz, nm, er), p in zip(levels, surviving_perps)
    ]


def _fit_tsne_sample_init(
    reduced: np.ndarray,
    *,
    recipe: Recipe,
    seed: int,
    n_jobs: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """Two-level sample init: coarse fit, NN expand, full refinement.

    When ``sample_n >= n`` the coarse/expand stages are pointless, so it falls
    through to a direct full-data fit. Returns ``(coords, stage_timings)`` keyed
    ``tsne_coarse`` / ``tsne_expand`` / ``tsne_refine`` (seconds).
    """
    n = len(reduced)
    k = min(int(recipe.tsne_sample_n), n)
    if k >= n:
        t0 = time.perf_counter()
        coords = _facade().fit_opentsne(reduced, recipe=recipe, seed=seed, n_jobs=n_jobs)
        dt = time.perf_counter() - t0
        return coords, {"tsne_coarse": 0.0, "tsne_expand": 0.0, "tsne_refine": dt}

    idx = _tsne_sample_indices(n, int(recipe.tsne_sample_n), seed)
    coarse_recipe = replace(
        recipe,
        method="tsne",
        tsne_n_iter=recipe.tsne_sample_n_iter,
        tsne_early_exaggeration_iter=recipe.tsne_sample_early_exaggeration_iter,
    )

    t0 = time.perf_counter()
    coarse = _facade().fit_opentsne(
        reduced[idx], recipe=coarse_recipe, seed=seed, n_jobs=n_jobs
    )
    coarse_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    expanded = _expand_landmark_init(
        reduced, idx, coarse, np.arange(n), seed=seed, n_jobs=n_jobs
    )
    expand_t = time.perf_counter() - t0

    t0 = time.perf_counter()
    coords = _facade().fit_opentsne(
        reduced, recipe=recipe, seed=seed, n_jobs=n_jobs, init=expanded
    )
    refine_t = time.perf_counter() - t0
    return coords, {
        "tsne_coarse": coarse_t,
        "tsne_expand": expand_t,
        "tsne_refine": refine_t,
    }


def _fit_tsne_multilevel_init(
    reduced: np.ndarray,
    *,
    recipe: Recipe,
    seed: int,
    n_jobs: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """Multilevel nested sample init: coarse fit, then expand+refine up, then full.

    The effective coarse schedule comes from :func:`resolve_multilevel_schedule`
    (fixed ``tsne_sample_levels`` or size-adaptive ``tsne_sample_fractions``),
    so the fixed-level path is byte-identical to before the fraction fields
    existed. A missing schedule is rejected (not a silent plain fallback); when
    no level is smaller than the dataset the coarse chain is pointless, so it
    falls through to a single full-data fit. Returns ``(coords, stage_t)`` keyed
    ``tsne_level0..`` / ``tsne_expand`` / ``tsne_final`` (seconds).
    """
    schedule = resolve_multilevel_schedule(recipe, len(reduced))

    def _level_recipe(normal: int, early: int, perp: float | None) -> Recipe:
        if perp is None:
            # Production-rule level: no ``perplexities`` change, so a
            # production-scalar level fit is byte-identical to before the
            # per-level-perplexity field existed.
            return replace(
                recipe, method="tsne", tsne_n_iter=normal,
                tsne_early_exaggeration_iter=early,
            )
        return replace(
            recipe, method="tsne", tsne_n_iter=normal,
            tsne_early_exaggeration_iter=early, perplexities=(float(perp),),
        )

    def _fit_level(
        subset: np.ndarray,
        normal: int,
        early: int,
        perplexity: float | None,
        level_init: np.ndarray | None,
    ) -> np.ndarray:
        return _facade().fit_opentsne(
            subset,
            recipe=_level_recipe(normal, early, perplexity),
            seed=seed,
            n_jobs=n_jobs,
            init=level_init,
        )

    def _fit_final(full: np.ndarray, final_init: np.ndarray | None) -> np.ndarray:
        return _facade().fit_opentsne(
            full, recipe=recipe, seed=seed, n_jobs=n_jobs, init=final_init
        )

    _final, coords, stage_t = fit_multilevel(
        reduced,
        schedule,
        fit_level=_fit_level,
        fit_final=_fit_final,
        seed=seed,
        n_jobs=n_jobs,
    )
    return coords, stage_t


def fit_umap(
    reduced: np.ndarray,
    *,
    n_components: int,
    n_neighbors: int,
    min_dist: float,
    seed: int,
    n_jobs: int,
) -> np.ndarray:
    """umap-learn 2-D (or intermediate) fit. Neighbours are clamped for small n."""
    try:
        import umap
    except ImportError as e:  # pragma: no cover - environment dependent
        raise MissingDependencyError(
            "umap-learn is required for the layout-evaluation UMAP recipes; "
            "install it (pip install umap-learn)."
        ) from e
    # UMAP's spectral initialisation needs dim + 1 < n_samples (its eigsh uses
    # k = dim + 1); on a tiny dataset (smoke tests) clamp the intermediate-dim
    # recipes down rather than letting that step raise. At real-library scale
    # this never triggers.
    dim = int(n_components)
    if dim >= len(reduced) - 1:
        dim = max(1, len(reduced) - 2)
    reducer = umap.UMAP(
        n_components=dim,
        n_neighbors=_clamp_neighbors(n_neighbors, len(reduced)),
        min_dist=float(min_dist),
        random_state=seed,
        n_jobs=n_jobs,
        compatibility_layout=True,
        verbose=False,
    )
    return np.asarray(reducer.fit_transform(reduced), dtype=np.float32)


def fit_recipe(mat: np.ndarray, recipe: Recipe, *, seed: int, n_jobs: int):
    """Fit one recipe's map from the (already gathered) composite *mat*.

    Returns ``(coords, timings)`` where ``coords`` is ``(n, recipe.dims or 2)``
    and timings has per-stage seconds (each recipe runs its own PCA, so the fair
    total includes the prerequisite cost). Only the multilevel t-SNE method
    supports 3-D; the other methods stay explicitly 2-D.
    """
    dims = recipe.dims or 2
    if dims not in (2, 3):
        raise ValueError(f"recipe {recipe.id!r} has unsupported dims {dims!r}")
    if dims == 3 and recipe.method != "tsne_multilevel_init":
        raise ValueError(
            f"recipe {recipe.id!r} requests 3-D output but method "
            f"{recipe.method!r} is 2-D only"
        )
    timings: dict[str, Any] = {}
    t0 = time.perf_counter()
    reduced, _pca = _facade().pca_reduce(mat, recipe.pca_dim, seed)
    timings["pca"] = time.perf_counter() - t0
    timings["tsne"] = 0.0
    timings["umap"] = 0.0

    if recipe.method == "pca":
        # Pure PCA map: the reduced coordinates already are the 2-D embedding.
        # A tiny dataset may clamp PCA to a single component (see
        # ``_clamp_pca_dim``); pad to a 2-D row so the map stays comparable.
        coords = np.asarray(reduced, dtype=np.float32)
        if coords.shape[1] < 2:
            pad = np.zeros((coords.shape[0], 2 - coords.shape[1]), dtype=np.float32)
            coords = np.concatenate([coords, pad], axis=1)
    elif recipe.method == "tsne":
        t0 = time.perf_counter()
        coords = _facade().fit_opentsne(reduced, recipe=recipe, seed=seed, n_jobs=n_jobs)
        timings["tsne"] = time.perf_counter() - t0
    elif recipe.method == "tsne_sample_init":
        # ``tsne`` is the whole coarse+expand+refine pipeline; the per-stage keys
        # are informational and never summed into ``total`` again.
        t0 = time.perf_counter()
        coords, stage_t = _fit_tsne_sample_init(
            reduced, recipe=recipe, seed=seed, n_jobs=n_jobs
        )
        timings["tsne"] = time.perf_counter() - t0
        timings.update(stage_t)
    elif recipe.method == "tsne_multilevel_init":
        # ``tsne`` is the whole chain (level fits + expansions + final); the
        # per-level stage keys are informational — never summed into ``total``.
        t0 = time.perf_counter()
        coords, stage_t = _fit_tsne_multilevel_init(
            reduced, recipe=recipe, seed=seed, n_jobs=n_jobs
        )
        timings["tsne"] = time.perf_counter() - t0
        timings.update(stage_t)
    elif recipe.method == "hierarchical":
        from .hierarchical_layout import (
            DEFAULT_BRANCHING,
            DEFAULT_COARSE_ITERS,
            DEFAULT_LEAF_SIZE,
            DEFAULT_LEVEL_ITERS,
            DEFAULT_TOP_K,
            layout_hierarchical,
        )

        t0 = time.perf_counter()
        result = layout_hierarchical(
            reduced,
            guidance=(
                True
                if recipe.hierarchy_guidance is None
                else bool(recipe.hierarchy_guidance)
            ),
            top_k=(
                DEFAULT_TOP_K
                if recipe.hierarchy_top_k is None
                else int(recipe.hierarchy_top_k)
            ),
            branching=(
                DEFAULT_BRANCHING
                if recipe.hierarchy_branching is None
                else int(recipe.hierarchy_branching)
            ),
            leaf_size=(
                DEFAULT_LEAF_SIZE
                if recipe.hierarchy_leaf_size is None
                else int(recipe.hierarchy_leaf_size)
            ),
            coarse_iters=(
                DEFAULT_COARSE_ITERS
                if recipe.hierarchy_coarse_iters is None
                else recipe.hierarchy_coarse_iters
            ),
            level_iters=(
                DEFAULT_LEVEL_ITERS
                if recipe.hierarchy_level_iters is None
                else recipe.hierarchy_level_iters
            ),
            final_iters=(
                int(recipe.tsne_n_iter),
                int(recipe.tsne_early_exaggeration_iter),
            ),
            seed=seed,
            n_jobs=n_jobs,
        )
        coords = result.coords
        timings["tsne"] = time.perf_counter() - t0
        timings.update(
            {k: float(v) for k, v in result.timings.items() if k != "total"}
        )
    elif recipe.method == "umap":
        t0 = time.perf_counter()
        coords = _facade().fit_umap(
            reduced,
            n_components=recipe.umap_n_components,
            n_neighbors=recipe.umap_n_neighbors,
            min_dist=recipe.umap_min_dist,
            seed=seed,
            n_jobs=n_jobs,
        )
        timings["umap"] = time.perf_counter() - t0
    elif recipe.method == "umap_tsne":
        t0 = time.perf_counter()
        intermediate = _facade().fit_umap(
            reduced,
            n_components=recipe.umap_n_components,
            n_neighbors=recipe.umap_n_neighbors,
            min_dist=recipe.umap_min_dist,
            seed=seed,
            n_jobs=n_jobs,
        )
        timings["umap"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        coords = _facade().fit_opentsne(intermediate, recipe=recipe, seed=seed, n_jobs=n_jobs)
        timings["tsne"] = time.perf_counter() - t0
    elif recipe.method == "tsne_umap_init":
        t0 = time.perf_counter()
        init = _facade().fit_umap(
            reduced,
            n_components=2,
            n_neighbors=recipe.umap_n_neighbors,
            min_dist=recipe.umap_min_dist,
            seed=seed,
            n_jobs=n_jobs,
        )
        timings["umap"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        coords = _facade().fit_opentsne(reduced, recipe=recipe, seed=seed, n_jobs=n_jobs, init=init)
        timings["tsne"] = time.perf_counter() - t0
    else:  # pragma: no cover - recipe set is fixed
        raise ValueError(f"unknown recipe method {recipe.method!r}")

    if not np.isfinite(coords).all():
        raise ValueError(f"recipe {recipe.id!r} produced non-finite coordinates")
    return coords, timings


# ── alignment + normalisation ─────────────────────────────────────────────────


def orthogonal_align_to(
    coords: np.ndarray,
    paths: list[str],
    ref_coords: np.ndarray,
    ref_paths: list[str],
) -> np.ndarray:
    """Rotate/reflect *coords* onto *ref_coords* using the shared tracks.

    Only an orthogonal (rotation + reflection) transform with translation — no
    scale, no warp — so the map's own geometry is preserved while its frame is
    made comparable to the reference. Both maps must have the same width: a 3-D
    map aligns onto the 3-D reference, never a 2-D one (the gauge is
    dimension-specific). Raises on a non-finite result (a degenerate alignment
    must not write NaN positions into an artifact).
    """
    if coords.shape[1] != ref_coords.shape[1]:
        raise ValueError(
            f"cannot align a {coords.shape[1]}-D map onto a "
            f"{ref_coords.shape[1]}-D reference"
        )
    facade = _facade()
    idx_new, idx_ref = facade.matched_indices(paths, ref_paths)
    if len(idx_new) < 2:
        return coords
    rot, _scale, src_mu, dst_mu = facade.procrustes(
        coords[idx_new], ref_coords[idx_ref]
    )
    aligned = facade.apply_procrustes(coords, rot, 1.0, src_mu, dst_mu)
    if not np.all(np.isfinite(aligned)):
        raise ValueError(
            "alignment produced non-finite coordinates "
            f"({len(idx_new)} shared tracks)"
        )
    return aligned


def normalise_aspect(coords: np.ndarray) -> np.ndarray:
    """Center *coords* and scale it uniformly into the unit square.

    ``[0, 1]`` in both axes with the aspect ratio preserved — a *uniform* scale
    (never a per-axis stretch), applied identically to every map.
    """
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    span = float(np.max(maxs - mins))
    if span <= 1e-12:
        span = 1.0
    center = (mins + maxs) / 2.0
    return ((coords - center) / span + 0.5).astype(np.float32)
