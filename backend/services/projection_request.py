from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from backend.embeddings.projection_config import (
    AVAILABLE_SOURCES,
    COARSE_EARLY_EXAGGERATION_ITER_MAX,
    COARSE_EARLY_EXAGGERATION_ITER_MIN,
    COARSE_ITERATION_BUDGET_MAX,
    COARSE_ITERATION_BUDGET_MIN,
    COARSE_LEVELS_MAX,
    COARSE_LEVELS_MIN,
    DEFAULT_PROJECTION_METHOD,
    DEFAULT_RECIPE_TSNE_EARLY_EXAGGERATION_ITER,
    DEFAULT_RECIPE_TSNE_N_ITER,
    FEATURES_BLEND_MAX,
    FEATURES_BLEND_MIN,
    FINAL_EXAGGERATION_MAX,
    FINAL_EXAGGERATION_MIN,
    FOLDER_BOOST_MAX,
    FOLDER_BOOST_MIN,
    FOLDER_DEPTH_BOOST_MAX,
    FOLDER_DEPTH_BOOST_MIN,
    FROZEN_FEATURE_MASK,
    FROZEN_FOLDER_BASIS_MODE,
    FROZEN_FOLDER_BOOST,
    FROZEN_FOLDER_DEPTH_BOOST,
    FROZEN_SCALE_FOLDERS,
    FROZEN_SOURCE_WEIGHTS,
    FROZEN_SOURCES,
    GENRE_FULL_SOURCES,
    HIERARCHY_ALPHA_MAX,
    HIERARCHY_ALPHA_MIN,
    HIERARCHY_BETA_MAX,
    HIERARCHY_BETA_MIN,
    HIERARCHY_BRANCHING_MAX,
    HIERARCHY_BRANCHING_MIN,
    HIERARCHY_ITER_MAX,
    HIERARCHY_ITER_MIN,
    HIERARCHY_KNN_K_MAX,
    HIERARCHY_KNN_K_MIN,
    HIERARCHY_LEAF_SIZE_MAX,
    HIERARCHY_LEAF_SIZE_MIN,
    HIERARCHY_TOP_K_MAX,
    HIERARCHY_TOP_K_MIN,
    MAIN_TSNE_PERPLEXITY_CAP,
    MAIN_TSNE_PERPLEXITY_FLOOR,
    MUSICAL_PROJECTIONS,
    OPENTSNE_COARSE_EARLY_EXAGGERATION_ITER,
    OPENTSNE_COARSE_ITERATION_BUDGET,
    OPENTSNE_FINAL_EXAGGERATION,
    OPENTSNE_MULTILEVEL_FRACTIONS,
    OPENTSNE_PCA_DIM_DEFAULT,
    OPENTSNE_PERPLEXITY_GAMMA,
    PCA_DIM_MAX,
    PCA_DIM_MIN,
    PERPLEXITY_GAMMA_MAX,
    PERPLEXITY_GAMMA_MIN,
    PERPLEXITY_OVERRIDE_MAX,
    PERPLEXITY_OVERRIDE_MIN,
    PROJECTION_RECIPE_IDS,
    TSNE_EARLY_EXAGGERATION_ITER_HI,
    TSNE_EARLY_EXAGGERATION_ITER_LO,
    TSNE_N_ITER_HI,
    TSNE_N_ITER_LO,
    PROJECTION_TUNING_DEFAULTS,
    projection_tuning_deviations,
    recipe_for,
    required_sources_for,
    single_lens_weights,
)
from backend.embeddings.semantic_weighting import FOLDER_BASIS_MODES
from backend.services.request_validation import ApiValidationError, one_of, weight_map
from backend.tuning import FROZEN_FEATURES_BLEND

#: Accepted projection methods. ``umap`` is the legacy alias for the default map
#: method; ``hierarchical`` is the default, ``tsne`` is the flat opt-in switch.
_METHODS: tuple[str, ...] = ("hierarchical", "tsne", "pca", "umap")

#: Query param carrying client source weights: ``w=maest_logits:0.45,maest:0.25,…``.
_WEIGHTS_PARAM = "w"

#: Query param selecting the lens's source blocks: ``sources=clap``.
_SOURCES_PARAM = "sources"

#: Query param selecting a canonical recipe id: ``recipe=genre_full``.
_RECIPE_PARAM = "recipe"

#: Query param overriding the openTSNE full-fit iteration count.
_TSNE_N_ITER_PARAM = "tsne_n_iter"

#: Query param overriding the openTSNE early-exaggeration iteration count.
_TSNE_EARLY_PARAM = "tsne_early_exaggeration_iter"

#: Query param overriding the final-fit perplexity.
_PERPLEXITY_PARAM = "perplexity"


@dataclass(frozen=True)
class ProjectionParams:
    method: str
    tag_names: list[str]
    explicit_folders: list[str]
    scale_folders: bool
    feature_mask: object  # np.ndarray
    features_blend: float
    folder_boost: float
    folder_depth_boost: float
    #: Source blocks this lens projects. A strict subset is a per-source lens;
    #: ``FROZEN_SOURCES`` is the combined lens.
    sources: tuple[str, ...]
    #: Sources a track must have to appear in this lens, derived from ``sources``.
    required_sources: tuple[str, ...]
    #: Client-supplied source weights (complete vector), or ``None`` for the frozen
    #: defaults. Part of ``layout_revision`` so a re-weighting refits the layout.
    source_weights: dict[str, float] | None = None
    #: Output dimensionality of the projection: 2 (default) or opt-in 3. Part of
    #: ``layout_revision`` and the fit-cache key, so 2-D and 3-D layouts never
    #: share cached positions or fitted embeddings.
    dims: int = 2
    #: Canonical recipe id (``None``/``"default"`` = the frozen app defaults, ``"genre_full"``
    #: = the opt-in pure-genre lens). Part of ``layout_revision`` and the fit-cache key.
    recipe_id: str | None = None
    #: openTSNE full-fit iteration budget (effective values; default 250/150 for
    #: both recipes unless overridden — the gallery 500/250 is an explicit
    #: override). A deviation from the recipe default is part of ``layout_revision``
    #: and the fit-cache key, so two iteration budgets never share a fitted embedding.
    tsne_n_iter: int = DEFAULT_RECIPE_TSNE_N_ITER
    tsne_early_exaggeration_iter: int = DEFAULT_RECIPE_TSNE_EARLY_EXAGGERATION_ITER
    #: Explicit final-fit perplexity override; ``None`` uses the production rule.
    perplexity: float | None = None
    #: Late exaggeration on the full-data final fit.
    final_exaggeration: float = OPENTSNE_FINAL_EXAGGERATION
    #: PCA pre-reduction width before the t-SNE fit.
    pca_dim: int = OPENTSNE_PCA_DIM_DEFAULT
    #: Folder semantic basis solver mode (``centroids`` / ``full`` / ``approx``).
    folder_basis_mode: str = FROZEN_FOLDER_BASIS_MODE
    #: Coarse multilevel sample-init schedule (flat t-SNE mode).
    coarse_levels: int = len(OPENTSNE_MULTILEVEL_FRACTIONS)
    coarse_min_fraction: float = OPENTSNE_MULTILEVEL_FRACTIONS[0]
    coarse_max_fraction: float = OPENTSNE_MULTILEVEL_FRACTIONS[-1]
    coarse_iteration_budget: int = OPENTSNE_COARSE_ITERATION_BUDGET
    coarse_early_exaggeration_iter: int = OPENTSNE_COARSE_EARLY_EXAGGERATION_ITER
    perplexity_gamma: float = OPENTSNE_PERPLEXITY_GAMMA
    #: Hierarchical cluster-tree layout geometry (hierarchical mode).
    hierarchy_top_k: int = PROJECTION_TUNING_DEFAULTS["hierarchy_top_k"]
    hierarchy_branching: int = PROJECTION_TUNING_DEFAULTS["hierarchy_branching"]
    hierarchy_leaf_size: int = PROJECTION_TUNING_DEFAULTS["hierarchy_leaf_size"]
    hierarchy_coarse_n_iter: int = PROJECTION_TUNING_DEFAULTS[
        "hierarchy_coarse_n_iter"
    ]
    hierarchy_coarse_early_iter: int = PROJECTION_TUNING_DEFAULTS[
        "hierarchy_coarse_early_iter"
    ]
    hierarchy_level_n_iter: int = PROJECTION_TUNING_DEFAULTS[
        "hierarchy_level_n_iter"
    ]
    hierarchy_level_early_iter: int = PROJECTION_TUNING_DEFAULTS[
        "hierarchy_level_early_iter"
    ]
    hierarchy_guidance: bool = False
    hierarchy_alpha: float = PROJECTION_TUNING_DEFAULTS["hierarchy_alpha"]
    hierarchy_beta: float = PROJECTION_TUNING_DEFAULTS["hierarchy_beta"]
    hierarchy_knn_k: int = PROJECTION_TUNING_DEFAULTS["hierarchy_knn_k"]


def embedding_projection_query_fingerprint(req: Any) -> str:
    """Stable hash of query args that affect coverage counts or layout_revision.

    Projection hyperparameters are server-fixed, so optional client args are ignored.
    """
    skip = frozenset({"folder", "recursive", "models_only"})
    parts: list[str] = []
    for key in sorted(req.args.keys()):
        if key in skip:
            continue
        parts.append(f"{key}={req.args.get(key, '')}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _parse_weight_spec(raw: str) -> dict[str, float]:
    """Parse ``maest_logits:0.45,maest:0.25`` into a raw ``{source: float}`` map.

    Shape errors (missing ``:``, non-numeric value) raise a client-safe 400; key and
    range validation happens in :func:`weight_map`.
    """
    parsed: dict[str, float] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        name, sep, value = part.partition(":")
        name = name.strip()
        if not sep or not name:
            raise ApiValidationError(
                f"field {_WEIGHTS_PARAM!r} must be a comma-separated list of "
                "source:weight pairs"
            )
        try:
            parsed[name] = float(value.strip())
        except ValueError:
            raise ApiValidationError(
                f"weight for {name!r} must be a number"
            ) from None
    if not parsed:
        raise ApiValidationError(
            f"field {_WEIGHTS_PARAM!r} must list at least one source"
        )
    return parsed


def _recipe_weight_override(
    raw: str, recipe, *, field: str
) -> dict[str, float]:
    """Complete a ``w=`` override for a canonical recipe into its full weight vector.

    Only the recipe's own canonical source keys may be overridden (``features`` is
    excluded from ``genre_full``), so an unknown source is a client-safe 400. The
    result is the recipe's *complete* weight vector with the override applied —
    the unspecified sources keep their recipe defaults (including the explicit
    zeros), so a request that happens to match the defaults hashes/caches
    identically to the bare recipe. An all-zero vector is rejected by
    :func:`weight_map`.
    """
    recipe_sources = tuple(recipe.sources)
    validated = weight_map(
        _parse_weight_spec(raw),
        allowed=recipe_sources,
        defaults={s: float(recipe.weights[s]) for s in recipe_sources},
        field=field,
    )
    # Restore the recipe's full vector (e.g. ``features: 0`` for genre_full) so
    # the completed override keeps the same key set as the canonical recipe.
    completed = dict(recipe.weights)
    completed.update(validated)
    return completed


#: (kind, min, max) specs for every tuning query param. ``kind`` drives parsing
#: and the error message; names match ``ProjectionParams`` attributes.
_TUNING_PARAM_SPECS: dict[str, tuple[str, float | int | None, float | int | None]] = {
    "final_exaggeration": ("float", FINAL_EXAGGERATION_MIN, FINAL_EXAGGERATION_MAX),
    "pca_dim": ("int", PCA_DIM_MIN, PCA_DIM_MAX),
    "features_blend": ("float", FEATURES_BLEND_MIN, FEATURES_BLEND_MAX),
    "features_mask": ("mask", None, None),
    "folder_basis_mode": ("choice", None, None),
    "folder_boost": ("float", FOLDER_BOOST_MIN, FOLDER_BOOST_MAX),
    "folder_depth_boost": ("float", FOLDER_DEPTH_BOOST_MIN, FOLDER_DEPTH_BOOST_MAX),
    "scale_folders": ("bool", None, None),
    "coarse_levels": ("int", COARSE_LEVELS_MIN, COARSE_LEVELS_MAX),
    "coarse_min_fraction": ("float", 1e-6, 0.999),
    "coarse_max_fraction": ("float", 1e-6, 0.999),
    "coarse_iteration_budget": (
        "int",
        COARSE_ITERATION_BUDGET_MIN,
        COARSE_ITERATION_BUDGET_MAX,
    ),
    "coarse_early_exaggeration_iter": (
        "int",
        COARSE_EARLY_EXAGGERATION_ITER_MIN,
        COARSE_EARLY_EXAGGERATION_ITER_MAX,
    ),
    "perplexity_gamma": ("float", PERPLEXITY_GAMMA_MIN, PERPLEXITY_GAMMA_MAX),
    "hierarchy_top_k": ("int", HIERARCHY_TOP_K_MIN, HIERARCHY_TOP_K_MAX),
    "hierarchy_branching": ("int", HIERARCHY_BRANCHING_MIN, HIERARCHY_BRANCHING_MAX),
    "hierarchy_leaf_size": ("int", HIERARCHY_LEAF_SIZE_MIN, HIERARCHY_LEAF_SIZE_MAX),
    "hierarchy_coarse_n_iter": ("int", HIERARCHY_ITER_MIN, HIERARCHY_ITER_MAX),
    "hierarchy_coarse_early_iter": ("int", HIERARCHY_ITER_MIN, HIERARCHY_ITER_MAX),
    "hierarchy_level_n_iter": ("int", HIERARCHY_ITER_MIN, HIERARCHY_ITER_MAX),
    "hierarchy_level_early_iter": ("int", HIERARCHY_ITER_MIN, HIERARCHY_ITER_MAX),
    "hierarchy_guidance": ("bool", None, None),
    "hierarchy_alpha": ("float", HIERARCHY_ALPHA_MIN, HIERARCHY_ALPHA_MAX),
    "hierarchy_beta": ("float", HIERARCHY_BETA_MIN, HIERARCHY_BETA_MAX),
    "hierarchy_knn_k": ("int", HIERARCHY_KNN_K_MIN, HIERARCHY_KNN_K_MAX),
}

_TUNING_ATTR: dict[str, str] = {
    "features_mask": "feature_mask",
}


def _tuning_attr(name: str) -> str:
    return _TUNING_ATTR.get(name, name)


def _parse_tuning_query(args: Any) -> dict[str, str]:
    """Parse and validate every optional projection tuning query param."""
    out: dict[str, str] = {}
    for name, (kind, lo, hi) in _TUNING_PARAM_SPECS.items():
        raw = args.get(name)
        if raw is None or not str(raw).strip():
            continue
        text = str(raw).strip()
        if kind == "float":
            try:
                value = float(text)
            except ValueError:
                raise ApiValidationError(f"field {name!r} must be a number") from None
            if not math.isfinite(value) or value < float(lo) or value > float(hi):
                raise ApiValidationError(
                    f"field {name!r} must be between {lo:g} and {hi:g}"
                )
            out[name] = f"{value:.6g}"
        elif kind == "int":
            try:
                value = int(text)
            except ValueError:
                raise ApiValidationError(f"field {name!r} must be an integer") from None
            if value < int(lo) or value > int(hi):
                raise ApiValidationError(
                    f"field {name!r} must be between {int(lo)} and {int(hi)}"
                )
            out[name] = str(value)
        elif kind == "bool":
            lowered = text.lower()
            if lowered not in ("0", "1", "false", "true"):
                raise ApiValidationError(f"field {name!r} must be 0 or 1")
            out[name] = "1" if lowered in ("1", "true") else "0"
        elif kind == "mask":
            want = int(FROZEN_FEATURE_MASK.size)
            if len(text) != want or any(c not in "01" for c in text):
                raise ApiValidationError(
                    f"field {name!r} must be a {want}-character 0/1 string"
                )
            out[name] = text
        else:  # choice
            one_of(text, FOLDER_BASIS_MODES, field=name)
            out[name] = text
    return out


def _apply_tuning_deviations(
    params: ProjectionParams, deviations: Mapping[str, str] | None
) -> ProjectionParams:
    """Apply canonical string deviations from the production tuning defaults."""
    if not deviations:
        return params
    updates: dict[str, Any] = {}
    for raw_name, text in deviations.items():
        name = "features_mask" if raw_name == "feature_mask" else raw_name
        if name not in _TUNING_PARAM_SPECS:
            continue
        kind = _TUNING_PARAM_SPECS[name][0]
        attr = _tuning_attr(name)
        if kind == "float":
            updates[attr] = float(text)
        elif kind == "int":
            updates[attr] = int(text)
        elif kind == "bool":
            updates[attr] = str(text).lower() in ("1", "true")
        elif kind == "mask":
            updates[attr] = np.array(
                [1.0 if c == "1" else 0.0 for c in str(text)], dtype=np.float32
            )
        else:
            updates[attr] = str(text)
    return replace(params, **updates)


def _validate_tuning_consistency(params: ProjectionParams) -> None:
    if params.coarse_min_fraction >= params.coarse_max_fraction:
        raise ApiValidationError(
            "field 'coarse_min_fraction' must be less than 'coarse_max_fraction'"
        )
    if params.coarse_iteration_budget < params.coarse_levels:
        raise ApiValidationError(
            "field 'coarse_iteration_budget' must be at least 'coarse_levels'"
        )


def projection_params_for_lens(
    sources: tuple[str, ...],
    source_weights: dict[str, float] | None,
    *,
    recipe_id: str | None = None,
    tsne_n_iter: int | None = None,
    tsne_early_exaggeration_iter: int | None = None,
    perplexity: float | None = None,
    tuning: Mapping[str, str] | None = None,
    default_n_iter: int = DEFAULT_RECIPE_TSNE_N_ITER,
    default_early: int = DEFAULT_RECIPE_TSNE_EARLY_EXAGGERATION_ITER,
) -> ProjectionParams:
    """Build the projection params for a lens.

    Shared by the HTTP route (after query parsing) and the layout-prefetch job, so a
    warmed layout is computed with exactly the parameters a later request would use.
    ``source_weights=None`` means the frozen defaults (the combined lens). An opt-in
    ``recipe_id`` and its openTSNE budget are threaded through; an explicit
    *tsne_n_iter* / *tsne_early_exaggeration_iter* overrides that default.
    """
    try:
        required_sources = required_sources_for(sources)
    except ValueError as e:
        raise ApiValidationError(str(e)) from None

    params = ProjectionParams(
        method=DEFAULT_PROJECTION_METHOD,
        tag_names=[],
        explicit_folders=[],
        scale_folders=FROZEN_SCALE_FOLDERS,
        feature_mask=FROZEN_FEATURE_MASK.copy(),
        features_blend=FROZEN_FEATURES_BLEND,
        folder_boost=FROZEN_FOLDER_BOOST,
        folder_depth_boost=FROZEN_FOLDER_DEPTH_BOOST,
        sources=sources,
        required_sources=required_sources,
        source_weights=source_weights,
        recipe_id=recipe_id,
        tsne_n_iter=tsne_n_iter if tsne_n_iter is not None else default_n_iter,
        tsne_early_exaggeration_iter=(
            tsne_early_exaggeration_iter
            if tsne_early_exaggeration_iter is not None
            else default_early
        ),
        perplexity=perplexity,
    )
    params = _apply_tuning_deviations(params, tuning)
    _validate_tuning_consistency(params)
    return params


def projection_params_for_recipe(
    recipe_id: str | None,
    *,
    genre_full_enabled: bool = False,
    tsne_n_iter: int | None = None,
    tsne_early_exaggeration_iter: int | None = None,
    perplexity: float | None = None,
    source_weights: dict[str, float] | None = None,
    tuning: Mapping[str, str] | None = None,
    for_status: bool = False,
) -> ProjectionParams:
    """Build the params for a canonical recipe id.

    Shared by the HTTP route and the layout-prefetch job so a warmed genre_full
    layout is computed with exactly the parameters a later request would use.
    ``genre_full_enabled`` gates the opt-in recipe: requesting it on a disabled
    server is a client-safe 400 (unless ``for_status``, the status capability
    bootstrap). Explicit *tsne_n_iter* / *tsne_early_exaggeration_iter*
    override the recipe's own openTSNE budget. *source_weights*, when given, is a
    validated override of the recipe's canonical weight vector (the request form
    ``recipe=genre_full + w``); it is used verbatim but the recipe still owns the
    identity/budget. The recipe's sources, weights and budget come from the
    canonical ``projection_config`` registry, not copies here.
    """
    rid = recipe_id or "default"
    if rid not in PROJECTION_RECIPE_IDS:
        raise ApiValidationError(f"unknown recipe {recipe_id!r}")
    if rid == "genre_full" and not genre_full_enabled and not for_status:
        raise ApiValidationError("genre_full recipe is not enabled on this server")

    recipe = recipe_for(rid)
    # ``default`` omits the weights (the client's frozen-defaults form); an opt-in
    # recipe carries its complete, explicit weight vector (the override replaces
    # the canonical vector but keeps every recipe-owned field).
    if rid == "default":
        weights = None
    elif source_weights is not None:
        weights = source_weights
    else:
        weights = dict(recipe.weights)
    return projection_params_for_lens(
        recipe.sources,
        weights,
        recipe_id=rid,
        tsne_n_iter=tsne_n_iter,
        tsne_early_exaggeration_iter=tsne_early_exaggeration_iter,
        perplexity=perplexity,
        tuning=tuning,
        default_n_iter=recipe.tsne_n_iter,
        default_early=recipe.tsne_early_exaggeration_iter,
    )


def effective_source_weights(params: ProjectionParams) -> dict[str, float]:
    """The weight vector the projection actually applies for *params*.

    The combined/default lens omits ``w=`` and uses the frozen defaults. A
    canonical recipe carries its complete weight vector. An explicit per-source
    lens fixes its blocks: when no ``w=`` is present, its own sources are 1 and
    everything else is 0, matching ``PROJECTION_LENSES`` and the client's
    ``lensWeights``.

    In every case the result is masked to the lens's active ``sources``: the
    gather only consumes those blocks, so a ``w=`` entry for an inactive source
    is not an influence. A weighted zero *inside* the lens is preserved (a
    canonical recipe's explicit zeros stay zero).
    """
    if params.source_weights is not None:
        weights = dict(params.source_weights)
    elif params.sources == FROZEN_SOURCES:
        weights = dict(FROZEN_SOURCE_WEIGHTS)
    else:
        weights = single_lens_weights(params.sources)
    active = set(params.sources)
    return {s: (float(w) if s in active else 0.0) for s, w in weights.items()}


def _editable_weight_keys(params: ProjectionParams) -> tuple[str, ...]:
    """Source keys ``w=`` may tune for *params*, using the request's own rules.

    A canonical genre recipe accepts exactly its eight tunable sources
    (``features`` is deliberately excluded). The combined/default lens accepts
    the complete frozen weight vector (including ``features``). An explicit
    per-source lens is fixed by ``sources=``; its weights are not editable.
    """
    if params.recipe_id == "genre_full":
        return GENRE_FULL_SOURCES
    if params.sources != FROZEN_SOURCES:
        return ()
    return tuple(FROZEN_SOURCE_WEIGHTS)


def projection_settings_payload(
    params: ProjectionParams,
    *,
    genre_full_enabled: bool,
    mert_enabled: bool,
) -> dict[str, Any]:
    """Describe the effective projection configuration for the current query.

    Read-only and cheap: every value comes from the parsed request or the frozen
    config. It never scans the library, loads a model, or computes a layout, so a
    runtime count (the final-fit perplexity) is a textual rule, not a number.
    """
    weights = effective_source_weights(params)
    full_weights = {s: float(weights.get(s, 0.0)) for s in AVAILABLE_SOURCES}
    editable_keys = _editable_weight_keys(params)
    recipe = recipe_for(params.recipe_id)

    available_by_source = {
        s: (
            genre_full_enabled
            if s == "maest_layer7"
            else mert_enabled
            if s.startswith("mert_")
            else True
        )
        for s in AVAILABLE_SOURCES
    }

    sources = [
        {
            "id": s,
            "weight": full_weights[s],
            "available": available_by_source[s],
            "in_lens": s in params.sources,
        }
        for s in AVAILABLE_SOURCES
    ]

    return {
        "ok": True,
        "method": params.method,
        "dims": int(params.dims),
        "recipe": params.recipe_id or "default",
        "pca_dim": int(params.pca_dim),
        "sources": sources,
        "weights_editable": bool(editable_keys),
        "weights_editable_keys": list(editable_keys),
        "budget": {
            "tsne_n_iter": int(params.tsne_n_iter),
            "tsne_early_exaggeration_iter": int(params.tsne_early_exaggeration_iter),
            "default_tsne_n_iter": int(recipe.tsne_n_iter),
            "default_tsne_early_exaggeration_iter": int(
                recipe.tsne_early_exaggeration_iter
            ),
            "final_exaggeration": float(params.final_exaggeration),
        },
        "folder_basis": {
            "mode": params.folder_basis_mode,
            "boost": float(params.folder_boost),
            "depth_boost": float(params.folder_depth_boost),
            "scale_folders": bool(params.scale_folders),
        },
        "coarse_schedule": {
            "fraction_count": int(params.coarse_levels),
            "min_fraction": float(params.coarse_min_fraction),
            "max_fraction": float(params.coarse_max_fraction),
            "iteration_budget": int(params.coarse_iteration_budget),
            "early_exaggeration_iter": int(params.coarse_early_exaggeration_iter),
            "perplexity_gamma": float(params.perplexity_gamma),
            "perplexity_rule": (
                f"min(30 + 50 * (1 - t) ** {float(params.perplexity_gamma):g}, "
                "(count - 1) / 3)"
            ),
        },
        "final_perplexity": {
            "rule": (
                f"min({MAIN_TSNE_PERPLEXITY_CAP:g}, "
                f"max({MAIN_TSNE_PERPLEXITY_FLOOR:g}, (n - 1) / 3))"
            ),
            "resolved": None,
            "override": params.perplexity,
            "default": float(MAIN_TSNE_PERPLEXITY_CAP),
            "min": float(PERPLEXITY_OVERRIDE_MIN),
            "max": float(PERPLEXITY_OVERRIDE_MAX),
            "note": (
                "explicit override" if params.perplexity is not None
                else "depends on the runtime track count; settings never scans"
            ),
        },
        "audio_features": {
            "blend": float(params.features_blend),
            "mask": [float(v) for v in params.feature_mask],
            "dim": int(FROZEN_FEATURE_MASK.size),
        },
        "tuning": projection_tuning_deviations(params),
    }


def parse_projection_params(
    req: Any,
    *,
    default_when_no_method: bool = False,
    genre_full_enabled: bool = False,
    for_status: bool = False,
) -> ProjectionParams:
    """Parse method (``pca`` preview vs ``tsne``), sources, optional weights, dims, recipe.

    All other fields are frozen. An unknown ``method`` is rejected with a structured
    400 rather than silently falling back to t-SNE, so client bugs surface instead of
    being masked. Weights, when present, are validated against the canonical sources
    and completed from the frozen defaults. ``dims`` is ``2`` unless ``3`` is asked
    for explicitly (an unknown value is a structured 400).

    ``recipe`` selects a canonical recipe: ``recipe=genre_full`` fixes the source
    set to the pure-genre lens and its 250/150 openTSNE budget (a disabled server
    rejects it with a 400). Its weights may be tuned with ``w=`` — only the
    recipe's canonical source keys are valid overrides, completed from the genre
    defaults, and the vector is still part of ``layout_revision`` so a re-weighting
    refits. ``sources=`` stays forbidden with a canonical recipe (the recipe fixes
    its source blocks). ``tsne_n_iter`` / ``tsne_early_exaggeration_iter``
    override the recipe's openTSNE budget within validated bounds.
    """
    del default_when_no_method
    raw_method = (req.args.get("method") or "").strip().lower()
    if not raw_method:
        method = DEFAULT_PROJECTION_METHOD
    else:
        one_of(raw_method, _METHODS, field="method")
        method = (
            DEFAULT_PROJECTION_METHOD if raw_method == "umap" else raw_method
        )

    raw_dims = (req.args.get("dims") or "2").strip()
    one_of(raw_dims, ("2", "3"), field="dims")
    dims = int(raw_dims)
    tuning = _parse_tuning_query(req.args)

    # The opt-in recipe id takes precedence over per-request sources/weights: a
    # canonical recipe is authoritative about its source set and budget.
    raw_recipe = (req.args.get(_RECIPE_PARAM) or "").strip().lower()
    if raw_recipe:
        one_of(raw_recipe, PROJECTION_RECIPE_IDS, field=_RECIPE_PARAM)
        recipe_id = raw_recipe
    else:
        recipe_id = None

    tsne_n_iter = _opt_tsne_int(
        req.args.get(_TSNE_N_ITER_PARAM),
        field=_TSNE_N_ITER_PARAM,
        lo=TSNE_N_ITER_LO, hi=TSNE_N_ITER_HI,
    )
    tsne_early = _opt_tsne_int(
        req.args.get(_TSNE_EARLY_PARAM),
        field=_TSNE_EARLY_PARAM,
        lo=TSNE_EARLY_EXAGGERATION_ITER_LO, hi=TSNE_EARLY_EXAGGERATION_ITER_HI,
    )
    perplexity = _opt_perplexity(req.args.get(_PERPLEXITY_PARAM))

    musical = (req.args.get("lens") or "").strip().lower()
    if musical:
        one_of(musical, tuple(MUSICAL_PROJECTIONS), field="lens")
        if recipe_id or req.args.get(_SOURCES_PARAM) or req.args.get(_WEIGHTS_PARAM):
            raise ApiValidationError("lens cannot be combined with recipe, sources or w")
        lens = MUSICAL_PROJECTIONS[musical]
        params = projection_params_for_lens(
            lens.sources, lens.weights, tsne_n_iter=tsne_n_iter,
            tsne_early_exaggeration_iter=tsne_early, perplexity=perplexity,
            tuning=tuning,
        )
    elif recipe_id and recipe_id != "default":
        # ``for_status`` (the ``/api/embeddings/status`` capability bootstrap)
        # tolerates a disabled genre_full so the client can still learn
        # ``genre_full_enabled`` (its absence in the payload) and reconcile away
        # from a genre map it cannot render. The projection route stays strict.
        if recipe_id == "genre_full" and not genre_full_enabled and not for_status:
            raise ApiValidationError("genre_full recipe is not enabled on this server")
        if req.args.get(_SOURCES_PARAM):
            raise ApiValidationError(
                f"recipe {recipe_id!r} fixes its source blocks; "
                f"do not also pass {_SOURCES_PARAM}"
            )
        # ``recipe=genre_full + w`` is the tunable genre weight preview: only the
        # recipe's canonical source keys may be overridden (features excluded),
        # completed from the genre defaults, and an all-zero vector is rejected.
        raw_weights = (req.args.get(_WEIGHTS_PARAM) or "").strip()
        source_weights = None
        if raw_weights:
            recipe = recipe_for(recipe_id)
            source_weights = _recipe_weight_override(
                raw_weights, recipe, field=_WEIGHTS_PARAM
            )
        params = projection_params_for_recipe(
            recipe_id,
            genre_full_enabled=genre_full_enabled,
            tsne_n_iter=tsne_n_iter,
            tsne_early_exaggeration_iter=tsne_early,
            perplexity=perplexity,
            source_weights=source_weights,
            tuning=tuning,
            for_status=for_status,
        )
    else:
        raw_sources = (req.args.get(_SOURCES_PARAM) or "").strip()
        sources = _parse_sources(raw_sources) if raw_sources else FROZEN_SOURCES

        raw_weights = (req.args.get(_WEIGHTS_PARAM) or "").strip()
        source_weights = (
            weight_map(
                _parse_weight_spec(raw_weights),
                allowed=FROZEN_SOURCE_WEIGHTS,
                defaults=FROZEN_SOURCE_WEIGHTS,
                field=_WEIGHTS_PARAM,
            )
            if raw_weights
            else None
        )

        params = projection_params_for_lens(
            sources,
            source_weights,
            tsne_n_iter=tsne_n_iter,
            tsne_early_exaggeration_iter=tsne_early,
            perplexity=perplexity,
            tuning=tuning,
        )

    if dims != 2:
        params = replace(params, dims=dims)
    return params if method == params.method else replace(params, method=method)


def _opt_perplexity(raw: str | None) -> float | None:
    """Parse optional final perplexity; absent/blank returns ``None``."""
    if raw is None or not str(raw).strip():
        return None
    try:
        value = float(str(raw).strip())
    except ValueError:
        raise ApiValidationError("field 'perplexity' must be a number") from None
    if not math.isfinite(value) or value < PERPLEXITY_OVERRIDE_MIN or value > PERPLEXITY_OVERRIDE_MAX:
        raise ApiValidationError(
            f"field 'perplexity' must be between "
            f"{PERPLEXITY_OVERRIDE_MIN:g} and {PERPLEXITY_OVERRIDE_MAX:g}"
        )
    return float(value)


def _opt_tsne_int(raw: str | None, *, field: str, lo: int, hi: int) -> int | None:
    """Parse an optional bounded openTSNE iteration count, or ``None`` when absent."""
    if raw is None or not str(raw).strip():
        return None
    try:
        value = int(str(raw).strip())
    except ValueError:
        raise ApiValidationError(f"field {field!r} must be an integer") from None
    if value < lo or value > hi:
        raise ApiValidationError(f"field {field!r} must be between {lo} and {hi}")
    return value


def _parse_sources(raw: str) -> tuple[str, ...]:
    """Parse ``sources=clap,rhythm`` into canonical frozen-source order.

    Unknown names and an empty list are client-safe 400s; a valid list is
    deduplicated and reordered to the canonical ``FROZEN_SOURCES`` order so two
    requests that name the same set share one layout revision.
    """
    names = [part.strip() for part in raw.split(",") if part.strip()]
    if not names:
        raise ApiValidationError(
            f"field {_SOURCES_PARAM!r} must list at least one source"
        )
    for name in names:
        if name not in FROZEN_SOURCES:
            raise ApiValidationError(
                f"field {_SOURCES_PARAM!r} has unknown source {name!r} "
                f"(allowed: {', '.join(FROZEN_SOURCES)})"
            )
    named = set(names)
    return tuple(s for s in FROZEN_SOURCES if s in named)
