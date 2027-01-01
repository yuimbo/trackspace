"""Default embedding-space layout recipe (weights are client-overridable).

``FROZEN_SOURCE_WEIGHTS`` is the *default* recipe: what the map uses when the
client sends no weights. The UI can override the source weights per request (the
``w=`` query param), and the effective weights are part of ``layout_revision``, so
each configuration caches its own coordinates. Sources and the audio-feature mask
remain fixed here.

The default source set follows the microgenre attack plan: MAEST's Discogs style
logits carry the genre signal, its hidden embedding carries audio semantics, and the
rhythm block carries the electronic-music groove distinctions that learned
semantic embeddings tend to blur. CLAP is retained at low weight because it is
the only source with a *text* encoder — the semantic folder/tag weighting in
``layout.py`` projects text directions into the CLAP column span.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from backend.tuning import FROZEN_FEATURES_BLEND

from .hierarchical_layout import (
    DEFAULT_ALPHA as HIERARCHY_DEFAULT_ALPHA,
    DEFAULT_BETA as HIERARCHY_DEFAULT_BETA,
    DEFAULT_BRANCHING as HIERARCHY_DEFAULT_BRANCHING,
    DEFAULT_COARSE_ITERS as HIERARCHY_DEFAULT_COARSE_ITERS,
    DEFAULT_KNN as HIERARCHY_DEFAULT_KNN,
    DEFAULT_LEAF_SIZE as HIERARCHY_DEFAULT_LEAF_SIZE,
    DEFAULT_LEVEL_ITERS as HIERARCHY_DEFAULT_LEVEL_ITERS,
    DEFAULT_TOP_K as HIERARCHY_DEFAULT_TOP_K,
)
from .librosa_audio_features import AUDIO_FEATURE_DIM

#: Shared lens registry (also imported by ``frontend/src/lib/lenses.ts``). The
#: projection lens order, durable musical job ids, source sets, genre recipe and
#: required sources live there so client and server cannot drift apart.
_LENS_REGISTRY_PATH = (
    Path(__file__).resolve().parents[2]
    / "frontend"
    / "src"
    / "lib"
    / "lens-registry.json"
)
_LENS_REGISTRY: dict[str, Any] = json.loads(
    _LENS_REGISTRY_PATH.read_text(encoding="utf-8")
)

# Bump in layout_revision.compute_layout_revision payload when this recipe changes.
PROJECTION_RECIPE_VERSION = 17

#: Map-layout methods accepted by the projection request. ``hierarchical`` is the
#: default production map; ``tsne`` keeps the flat multilevel chain available as
#: an opt-in switch. ``pca`` remains the transient preview method.
DEFAULT_PROJECTION_METHOD = "hierarchical"
PROJECTION_MAP_METHODS: tuple[str, ...] = ("hierarchical", "tsne")

#: User-facing final-perplexity override bounds (OpenTSNE's production rule is
#: still the default when omitted).
PERPLEXITY_OVERRIDE_MIN = 2.0
PERPLEXITY_OVERRIDE_MAX = 100.0

#: Switch 2-D fits to FFT above the small-map range where grid setup dominates.
OPENTSNE_FFT_MIN_ROWS = 5_000

#: openTSNE full-data (final) fit budget (the Balanced 250/150 profile);
#: evaluation recipes specify their own frozen budgets.
OPENTSNE_N_ITER = 250
OPENTSNE_EARLY_EXAGGERATION_ITER = 150

#: Final-fit perplexity bounds. The main map defaults to perplexity 75 at
#: library scale (the UI slider default); scope refinements keep the tighter
#: local-focus cap so a scope's internal clusters stay legible.
MAIN_TSNE_PERPLEXITY_CAP = 75.0
MAIN_TSNE_PERPLEXITY_FLOOR = 5.0
SCOPE_TSNE_PERPLEXITY_CAP = 8.0
SCOPE_TSNE_PERPLEXITY_FLOOR = 3.0

#: Default PCA pre-reduction width before the t-SNE fit (env overrides remain
#: available for the operational backend helpers; this is the request default).
OPENTSNE_PCA_DIM_DEFAULT = 50

#: Production folder weighting: the centroid-only hierarchical contrast basis
#: (no within-folder PC SVD), applied at 40% of the former 6.0 amplitude. Depth 3.0
#: keeps the deeper-sibling emphasis. The helper defaults stay ``full`` / 3.0 / 1.5
#: for the frozen evaluation and benchmark paths; these constants are the
#: production source of truth.
FROZEN_FOLDER_BOOST = 2.4
FROZEN_FOLDER_DEPTH_BOOST = 3.0
FROZEN_FOLDER_BASIS_MODE = "centroids"
FROZEN_SCALE_FOLDERS = True

#: Bounds for the user-exposed projection tuning query params. The UI clamps to
#: the same ranges; the parser rejects out-of-range values with a JSON 400.
FINAL_EXAGGERATION_MIN = 0.5
FINAL_EXAGGERATION_MAX = 5.0
PCA_DIM_MIN = 2
PCA_DIM_MAX = 512
FOLDER_BOOST_MIN = 0.0
FOLDER_BOOST_MAX = 12.0
FOLDER_DEPTH_BOOST_MIN = 1.0
FOLDER_DEPTH_BOOST_MAX = 3.0
FEATURES_BLEND_MIN = 0.05
FEATURES_BLEND_MAX = 1.0
COARSE_LEVELS_MIN = 2
COARSE_LEVELS_MAX = 32
COARSE_ITERATION_BUDGET_MIN = 1
COARSE_ITERATION_BUDGET_MAX = 1000
COARSE_EARLY_EXAGGERATION_ITER_MIN = 0
COARSE_EARLY_EXAGGERATION_ITER_MAX = 1000
PERPLEXITY_GAMMA_MIN = 0.0
PERPLEXITY_GAMMA_MAX = 20.0
HIERARCHY_TOP_K_MIN = 1
HIERARCHY_TOP_K_MAX = 256
HIERARCHY_BRANCHING_MIN = 2
HIERARCHY_BRANCHING_MAX = 16
HIERARCHY_LEAF_SIZE_MIN = 2
HIERARCHY_LEAF_SIZE_MAX = 500
HIERARCHY_ITER_MIN = 0
HIERARCHY_ITER_MAX = 2000
HIERARCHY_ALPHA_MIN = 0.0
HIERARCHY_ALPHA_MAX = 2.0
HIERARCHY_BETA_MIN = 0.0
HIERARCHY_BETA_MAX = 1.0
HIERARCHY_KNN_K_MIN = 1
HIERARCHY_KNN_K_MAX = 100

#: Late exaggeration on the full-data final fit only. The coarse chain keeps its
#: own early-exaggeration schedule; an explicit caller value (e.g. the benchmark's
#: 1.0 control) still wins.
OPENTSNE_FINAL_EXAGGERATION = 1.25

#: Production multilevel sample-init chain: 16 geometrically spaced fractions
#: from 1/256 to 1/16 of the runtime dataset (ratio 16 over 15 steps). The very
#: first level is ~28 rows on the 7153-track library, so the chain starts from a
#: cheap coarse map and expands up to the full fit. These are the *production*
#: schedule; evaluation recipes carry their own frozen fractions/budgets and must
#: never derive from these mutable constants.
OPENTSNE_MULTILEVEL_FRACTIONS: tuple[float, ...] = tuple(
    2.0 ** (-8.0 + 4.0 * i / 15.0) for i in range(16)
)

#: Total normal-iteration budget for the coarse chain. At the full 16-level
#: density each level gets exactly one iteration; a smaller surviving chain splits
#: the same budget by inverse-sqrt weight (at least one each).
OPENTSNE_COARSE_ITERATION_BUDGET = 16

#: Early exaggeration only on the first (coarsest) level.
OPENTSNE_COARSE_EARLY_EXAGGERATION_ITER = 100

#: Coarse-level perplexity schedule ``p(t)=30+50·(1−t)^gamma``, anchored at the
#: chain's bottom fraction (``t`` is the log-scaled position between ``n/256``
#: and ``n``). Gamma 4 keeps the coarse levels low for longer.
OPENTSNE_PERPLEXITY_GAMMA = 4.0
OPENTSNE_PERPLEXITY_START_FRACTION = OPENTSNE_MULTILEVEL_FRACTIONS[0]

# ──────────────────────────────────────────────────────────────
# Canonical projection recipes
# ──────────────────────────────────────────────────────────────
#
# A recipe is a complete, named projection configuration: the source blocks, their
# exact weights, and the openTSNE full-fit iteration budget. ``FROZEN_SOURCE_WEIGHTS``
# / ``clustering.DEFAULT_WEIGHTS`` / ``SUPERVISED_INPUT_WEIGHTS`` and the shared
# ``frontend/lib/cluster-weights.json`` are the app *defaults* and stay untouched;
# these recipes are a separate, opt-in registry the frontend selects by id.
#
# ``default`` is the frozen app behaviour (frozen sources + weights, openTSNE
# 250/150 multilevel final fit). ``genre_full`` is the pure-genre lens (logits
# .40 / maest .20 / layer-7 .25 / MERT-L19 .075 + L23 .075, the tunable
# rhythm/clap/supervised at 0, all other sources zero) with the same 250/150 budget. Genre is the default,
# so the recipe is always served; ``--no-genre-full`` disables the layer-7/MERT
# analysis blocks on the server side (the recipe id itself is not gated). The
# gallery 500/250 profile is an explicit client override, not the recipe default.

#: Every source the projection layer can consume, including the opt-in genre_full
#: blocks and the MERT L4 harmony source. ``FROZEN_SOURCES`` (the default recipe's
#: set) is the combined/subset production set — opt-in blocks appear only here
#: (they are not a suffix of ``FROZEN_SOURCES``).
AVAILABLE_SOURCES: tuple[str, ...] = (
    "maest_logits",
    "maest",
    "maest_layer7",
    "mert_l19",
    "mert_l14",
    "mert_l16",
    "mert_l21",
    "mert_l22",
    "mert_l23",
    "mert_l4",
    "rhythm",
    "clap",
    "supervised",
    "features",
)

#: The genre_full recipe's source set, in composite-gather order: the four genre
#: blocks plus the tunable non-genre contributors (rhythm/clap/supervised) that a
#: user can raise above zero in the weight preview. ``features`` stays excluded —
#: it is the audio-feature block, not a genre signal, and is never a valid genre
#: recipe override key.
GENRE_FULL_SOURCES: tuple[str, ...] = tuple(
    _LENS_REGISTRY["genre_full"]["recipe_sources"]
)

#: ``genre_full`` weights. The MERT genre budget (.15) is split evenly between
#: L19 (MTG-Jamendo genre) and L23 (GTZAN genre); non-genre sources stay zero.
#: The MAEST pair is required; layer-7 and both MERT blocks are optional zero-fill.
GENRE_FULL_RECIPE_WEIGHTS: dict[str, float] = dict(
    _LENS_REGISTRY["genre_full"]["weights"]
)

#: openTSNE iteration budget bounds for the opt-in quality fields. ``tsne_n_iter``
#: is the full-fit iteration count, ``tsne_early_exaggeration_iter`` the early
#: exaggeration phase (openTSNE accepts 0 to disable it). The floor stays below
#: the production default (250/150) so an explicit cheaper fit is still possible;
#: the multilevel sample-init chain carries the coarse layout quality.
TSNE_N_ITER_LO = 50
TSNE_N_ITER_HI = 2000
TSNE_EARLY_EXAGGERATION_ITER_LO = 0
TSNE_EARLY_EXAGGERATION_ITER_HI = 1000

#: Default recipe's openTSNE budget (the Balanced 250/150 profile).
DEFAULT_RECIPE_TSNE_N_ITER = OPENTSNE_N_ITER
DEFAULT_RECIPE_TSNE_EARLY_EXAGGERATION_ITER = OPENTSNE_EARLY_EXAGGERATION_ITER

#: genre_full recipe's openTSNE budget matches the default profile. Because the
#: genre budget is encoded *absolutely* in its cache keys, this default can move
#: without aliasing any earlier fit/layout.
GENRE_FULL_TSNE_N_ITER = DEFAULT_RECIPE_TSNE_N_ITER
GENRE_FULL_TSNE_EARLY_EXAGGERATION_ITER = DEFAULT_RECIPE_TSNE_EARLY_EXAGGERATION_ITER


@dataclass(frozen=True)
class ProjectionRecipe:
    """A complete, named projection configuration.

    ``weights`` is the complete vector over ``AVAILABLE_SOURCES`` so every source's
    contribution is explicit (a pure genre recipe zeros the non-genre blocks).
    ``tsne_n_iter`` / ``tsne_early_exaggeration_iter`` are the openTSNE full-fit
    budget used when the request does not override them.
    """

    id: str
    sources: tuple[str, ...]
    weights: dict[str, float]
    tsne_n_iter: int
    tsne_early_exaggeration_iter: int


FROZEN_SOURCES: tuple[str, ...] = (
    "maest_logits",
    "maest",
    "rhythm",
    "clap",
    "supervised",
    "features",
)

#: Plan §8 weighting. Mirrors ``clustering.DEFAULT_WEIGHTS`` so the 2-D map and
#: the cluster assignments describe the same space — a layout that disagreed
#: with the clustering would be actively misleading.
FROZEN_SOURCE_WEIGHTS: dict[str, float] = {
    "maest_logits": 0.45,
    "maest": 0.25,
    "rhythm": 0.15,
    "clap": 0.10,
    "supervised": 0.15,
    "features": 0.00,
}

#: Weights for the supervised head's *input*: every genre-relevant production
#: block the Projection layer can consume, excluding the head's own output
#: (feeding ``supervised`` back in would be circular). It mirrors the genre_full
#: recipe plus the rhythm/AllMusicCaps signals that capture non-genre structure.
#: Layer-7/MERT blocks are gathered only when their server stages are enabled;
#: otherwise the head records the subset that was available.
SUPERVISED_INPUT_WEIGHTS: dict[str, float] = {
    "maest_logits": 0.40,
    "maest": 0.20,
    "maest_layer7": 0.25,
    "mert_l19": 0.075,
    "mert_l23": 0.075,
    "rhythm": 0.15,
    "clap": 0.10,
}

#: Canonical order/source set for the supervised head input (single source of
#: truth shared by training, projection, fan-out and the imprint readiness UI).
SUPERVISED_INPUT_SOURCES: tuple[str, ...] = tuple(SUPERVISED_INPUT_WEIGHTS)


#: Canonical recipe registry. ``default`` is the frozen app behaviour; ``genre_full``
#: is the opt-in pure-genre lens. ``PROJECTION_RECIPES["default"]`` must stay in
#: lock-step with ``FROZEN_SOURCE_WEIGHTS`` / ``clustering.DEFAULT_WEIGHTS`` and the
#: shared ``frontend/lib/cluster-weights.json``.
PROJECTION_RECIPES: dict[str, ProjectionRecipe] = {
    "default": ProjectionRecipe(
        id="default",
        sources=FROZEN_SOURCES,
        weights=dict(FROZEN_SOURCE_WEIGHTS),
        tsne_n_iter=DEFAULT_RECIPE_TSNE_N_ITER,
        tsne_early_exaggeration_iter=DEFAULT_RECIPE_TSNE_EARLY_EXAGGERATION_ITER,
    ),
    "genre_full": ProjectionRecipe(
        id="genre_full",
        sources=GENRE_FULL_SOURCES,
        weights=dict(GENRE_FULL_RECIPE_WEIGHTS),
        tsne_n_iter=GENRE_FULL_TSNE_N_ITER,
        tsne_early_exaggeration_iter=GENRE_FULL_TSNE_EARLY_EXAGGERATION_ITER,
    ),
}

#: Recipe ids the projection request accepts.
PROJECTION_RECIPE_IDS: tuple[str, ...] = tuple(PROJECTION_RECIPES.keys())


def recipe_for(recipe_id: str | None) -> ProjectionRecipe:
    """The recipe for an opt-in id (``None``/``"default"`` → the frozen default)."""
    return PROJECTION_RECIPES.get(recipe_id or "default", PROJECTION_RECIPES["default"])


def geometric_fraction_schedule(
    levels: int, min_fraction: float, max_fraction: float
) -> tuple[float, ...]:
    """Geometrically spaced fraction levels from *min_fraction* to *max_fraction*.

    The default (16, 1/256, 1/16) reproduces the production
    ``OPENTSNE_MULTILEVEL_FRACTIONS`` grid.
    """
    n = int(levels)
    if n < COARSE_LEVELS_MIN:
        raise ValueError(f"coarse levels must be at least {COARSE_LEVELS_MIN}")
    lo = float(min_fraction)
    hi = float(max_fraction)
    if not (0.0 < lo < hi < 1.0):
        raise ValueError("coarse fractions must satisfy 0 < min < max < 1")
    ratio = hi / lo
    return tuple(lo * (ratio ** (i / (n - 1))) for i in range(n))


def _mask_bits(mask: Any) -> str:
    values = np.asarray(mask, dtype=np.float32).reshape(-1)
    return "".join("1" if float(v) >= 0.5 else "0" for v in values)


#: Defaults for every user-tunable projection processing knob. Keys match the
#: ``ProjectionParams`` attribute names (``feature_mask`` is encoded as its
#: six-bit string). A deviation from these defaults is encoded into the layout
#: revision and fit cache key; defaults add nothing so the bare default recipe
#: keeps its stable cache keys.
PROJECTION_TUNING_DEFAULTS: dict[str, Any] = {
    "final_exaggeration": float(OPENTSNE_FINAL_EXAGGERATION),
    "pca_dim": int(OPENTSNE_PCA_DIM_DEFAULT),
    "feature_mask": "1" * int(AUDIO_FEATURE_DIM),
    "features_blend": float(FROZEN_FEATURES_BLEND),
    "folder_basis_mode": str(FROZEN_FOLDER_BASIS_MODE),
    "folder_boost": float(FROZEN_FOLDER_BOOST),
    "folder_depth_boost": float(FROZEN_FOLDER_DEPTH_BOOST),
    "scale_folders": bool(FROZEN_SCALE_FOLDERS),
    "coarse_levels": len(OPENTSNE_MULTILEVEL_FRACTIONS),
    "coarse_min_fraction": float(OPENTSNE_MULTILEVEL_FRACTIONS[0]),
    "coarse_max_fraction": float(OPENTSNE_MULTILEVEL_FRACTIONS[-1]),
    "coarse_iteration_budget": int(OPENTSNE_COARSE_ITERATION_BUDGET),
    "coarse_early_exaggeration_iter": int(
        OPENTSNE_COARSE_EARLY_EXAGGERATION_ITER
    ),
    "perplexity_gamma": float(OPENTSNE_PERPLEXITY_GAMMA),
    "hierarchy_top_k": int(HIERARCHY_DEFAULT_TOP_K),
    "hierarchy_branching": int(HIERARCHY_DEFAULT_BRANCHING),
    "hierarchy_leaf_size": int(HIERARCHY_DEFAULT_LEAF_SIZE),
    "hierarchy_coarse_n_iter": int(HIERARCHY_DEFAULT_COARSE_ITERS[0]),
    "hierarchy_coarse_early_iter": int(HIERARCHY_DEFAULT_COARSE_ITERS[1]),
    "hierarchy_level_n_iter": int(HIERARCHY_DEFAULT_LEVEL_ITERS[0]),
    "hierarchy_level_early_iter": int(HIERARCHY_DEFAULT_LEVEL_ITERS[1]),
    "hierarchy_guidance": False,
    "hierarchy_alpha": float(HIERARCHY_DEFAULT_ALPHA),
    "hierarchy_beta": float(HIERARCHY_DEFAULT_BETA),
    "hierarchy_knn_k": int(HIERARCHY_DEFAULT_KNN),
}


def projection_tuning_deviations(params: Any) -> dict[str, str]:
    """Canonical stringly-encoded deviations from the production defaults.

    Only fields whose effective value differs from ``PROJECTION_TUNING_DEFAULTS``
    are included, so a default request yields ``{}`` and its revision/fit keys
    stay byte-identical to the bare recipe.
    """
    out: dict[str, str] = {}
    for key, default in PROJECTION_TUNING_DEFAULTS.items():
        raw = getattr(params, key, default)
        if key == "feature_mask":
            value: Any = raw if isinstance(raw, str) else _mask_bits(raw)
        else:
            value = raw
        if isinstance(default, bool):
            if bool(value) != default:
                out[key] = "1" if bool(value) else "0"
        elif isinstance(default, str):
            if str(value) != default:
                out[key] = str(value)
        elif isinstance(default, int):
            if int(value) != default:
                out[key] = str(int(value))
        else:
            if abs(float(value) - float(default)) > 1e-9:
                out[key] = f"{float(value):.6g}"
    return out


def projection_tuning_suffix(deviations: Mapping[str, str]) -> str:
    """Stable fit-key suffix for tuning deviations ('' when all defaults)."""
    return "|".join(f"t:{k}={deviations[k]}" for k in sorted(deviations))


#: Tuning fields not already forwarded by ``compute_lens_projection`` under their
#: own names (mask/blend/folder boost/flags are passed separately).
_COMPUTE_TUNING_KEYS: tuple[str, ...] = tuple(
    k
    for k in PROJECTION_TUNING_DEFAULTS
    if k
    not in (
        "feature_mask",
        "features_blend",
        "folder_boost",
        "folder_depth_boost",
        "scale_folders",
    )
)


def projection_tuning_kwargs(params: Any) -> dict[str, Any]:
    """Effective tuning values to forward to ``compute_projection``."""
    return {
        key: getattr(params, key, PROJECTION_TUNING_DEFAULTS[key])
        for key in _COMPUTE_TUNING_KEYS
    }


def tsne_iteration_suffix(
    tsne_n_iter: int,
    tsne_early_exaggeration_iter: int,
    recipe: ProjectionRecipe,
    perplexity: float | None = None,
) -> str:
    """Encode a deviation from *recipe*'s openTSNE budget for cache keys.

    Only a *deviation* from the recipe's default budget is encoded, so the default
    recipe at its default 250/150 produces an empty suffix, while a user-chosen
    faster/slower budget changes the fit-cache key and the layout revision so the
    two configurations never share a fit.

    ``genre_full`` is the exception: its *effective* budget is always encoded
    (absolute), because the recipe default moved repeatedly, while legacy defaults
    were stored under bare keys. Encoding the genre budget absolutely guarantees
    the current default never aliases an old fit/layout under the same key, and
    that any future default change (or an explicit override like the 500/250
    gallery profile) refits rather than reusing a stale fit. Every other recipe
    stays deviation-only so its default keys remain stable within one recipe
    generation.
    """
    absolute = recipe.id == "genre_full"
    parts: list[str] = []
    if absolute or tsne_n_iter != recipe.tsne_n_iter:
        parts.append(f"n{int(tsne_n_iter)}")
    if absolute or tsne_early_exaggeration_iter != recipe.tsne_early_exaggeration_iter:
        parts.append(f"e{int(tsne_early_exaggeration_iter)}")
    if perplexity is not None:
        parts.append(f"p{float(perplexity):g}")
    return "|".join(parts)


def single_lens_weights(sources: tuple[str, ...]) -> dict[str, float]:
    """Exact weight vector for a per-source lens.

    Frozen keys are always listed explicitly (0 except the lens's own), matching
    the frontend's ``lensWeights`` for existing lenses. An opt-in source outside
    the frozen set (e.g. ``mert_l4``) is appended with weight 1 so its lens has a
    complete, deterministic vector.
    """
    keys = tuple(dict.fromkeys((
        *FROZEN_SOURCE_WEIGHTS,
        *(s for s in sources if s not in FROZEN_SOURCE_WEIGHTS),
    )))
    return {k: (1.0 if k in sources else 0.0) for k in keys}


@dataclass(frozen=True)
class ProjectionLens:
    """One UI lens the backend can project.

    ``weights`` is ``None`` for the combined lens (the frozen defaults, which the
    client omits from the query string) and the complete explicit vector for a
    per-source lens.
    """

    id: str
    sources: tuple[str, ...]
    weights: dict[str, float] | None


# Stable musical names map to the same specs used by prefetch. Keep durable
# job ids separate so already queued jobs and legacy source requests still work.
# Layer-guide mappings (MERT-v2-30s): L14 instrument/timbre, L21 beat/rhythm,
# L16 mood/theme, L4 key/harmony, L22 tagging, L23 genre (GTZAN); Genre keeps
# L19 for MTG-Jamendo genre. Specs come from the shared lens registry.
def _projection_lens_from_registry(entry: Mapping[str, Any]) -> ProjectionLens:
    lens_id = str(entry.get("job_id", entry["id"]))
    sources = tuple(entry.get("sources", ()))
    if not sources:
        return ProjectionLens(lens_id, FROZEN_SOURCES, None)
    return ProjectionLens(lens_id, sources, single_lens_weights(sources))


_PROJECTION_REGISTRY_ENTRIES = tuple(
    entry for entry in _LENS_REGISTRY["lenses"] if entry["kind"] == "projection"
)

MUSICAL_PROJECTIONS: dict[str, ProjectionLens] = {
    entry["id"]: _projection_lens_from_registry(entry)
    for entry in _PROJECTION_REGISTRY_ENTRIES
    if entry.get("musical")
}

#: Projection lenses the layout-prefetch job warms, in E-cycle order from the
#: shared registry (``frontend/src/lib/lens-registry.json``).
PROJECTION_LENSES: tuple[ProjectionLens, ...] = tuple(
    _projection_lens_from_registry(entry)
    for entry in _PROJECTION_REGISTRY_ENTRIES
)

#: Lens ids the prefetch job warms, for enqueue/status convenience.
PROJECTION_LENS_IDS: tuple[str, ...] = tuple(l.id for l in PROJECTION_LENSES)

#: The opt-in genre_full projection lens, warmed only when the server enabled
#: genre_full. Kept out of ``PROJECTION_LENSES`` so a disabled server's prefetch
#: set is byte-identical to before (``PROJECTION_LENS_IDS`` is unchanged).
GENRE_FULL_LENS: ProjectionLens = ProjectionLens(
    "genre_full", GENRE_FULL_SOURCES, dict(GENRE_FULL_RECIPE_WEIGHTS)
)

#: Sources a track must have before it can be placed on the *combined* map.
REQUIRED_SOURCES: tuple[str, ...] = tuple(_LENS_REGISTRY["required_sources"])


def required_sources_for(sources: tuple[str, ...]) -> tuple[str, ...]:
    """Sources a track must have to be placed in a lens.

    A single-source lens requires exactly its own source: there is no fallback
    block to zero-fill, so requiring the MAEST pair would hide every track the
    lens is about.  A multi-source lens keeps the frozen MAEST requirement when
    it is present, and a lens with no required source at all is rejected — it would
    place every fingerprinted track and make the "analysis ready" gate meaningless.
    """
    srcs = tuple(s for s in sources if s in AVAILABLE_SOURCES)
    if len(srcs) == 1:
        return srcs
    required = tuple(s for s in REQUIRED_SOURCES if s in srcs)
    if not required:
        raise ValueError(
            "a multi-source projection must include a required source "
            f"(one of: {', '.join(REQUIRED_SOURCES)})"
        )
    return required

# Encoded order: camelot_x, camelot_y, spiral_x, spiral_y, energy, dance — all
# six are meaningful now, so the whole block is kept.
FROZEN_FEATURE_MASK = np.array([1, 1, 1, 1, 1, 1], dtype=np.float32)
assert int(FROZEN_FEATURE_MASK.size) == AUDIO_FEATURE_DIM

# The audio-feature blend (``FROZEN_FEATURES_BLEND``) lives in ``backend.tuning``
# alongside the other tunable thresholds — see that module for the single reference.
