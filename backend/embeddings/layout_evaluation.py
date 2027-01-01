"""Offline layout evaluation: precomputed maps from cached embeddings.

This module is the compatibility facade for the split layout-evaluation
implementation:

- :mod:`backend.embeddings.layout_eval_recipes` — recipe definitions and the
  gallery registry.
- :mod:`backend.embeddings.layout_eval_fit` — fit primitives, multilevel
  schedule resolution, and alignment/normalisation.
- :mod:`backend.embeddings.layout_eval_manifest` — identity hashes, atomic
  writes, manifest assembly, and artifact readers.
- :mod:`backend.embeddings.layout_eval_generation` — generation orchestration.

Existing imports, tests, and CLI entry points keep resolving the original names
from this module. Nothing runs at import time, and the heavy libraries
(umap-learn, openTSNE, scikit-learn) are imported lazily inside the fit
functions.
"""

from __future__ import annotations

import logging

from .linalg_utils import apply_procrustes, matched_indices, procrustes
from .layout_eval_fit import (
    MissingDependencyError,
    _clamp_neighbors,
    _clamp_pca_dim,
    _clamp_perplexity,
    _fit_tsne_multilevel_init,
    _fit_tsne_sample_init,
    _normalise_sample_levels,
    _tsne_sample_indices,
    _validate_fraction_fields,
    fit_opentsne,
    fit_recipe,
    fit_umap,
    normalise_aspect,
    orthogonal_align_to,
    pca_reduce,
    resolve_multilevel_schedule,
)
from .layout_eval_generation import _fit_one_recipe, run_generation
from .layout_eval_manifest import (
    SCHEMA_VERSION,
    _atomic_write_json,
    _backend_info,
    _iso_now,
    _source_versions,
    build_manifest,
    dataset_fingerprint,
    load_completed,
    load_recipe_json,
    manifest_dict,
    recipe_revision,
)
from .layout_eval_recipes import (
    _FRACTIONS_DENSITY4,
    _FRACTIONS_DENSITY8,
    _FRACTIONS_DENSITY16,
    _FRACTIONS_DENSITY256_16,
    ABLATION_RECIPES,
    BASELINE_ID,
    BASELINE_RECIPE,
    BUDGET_RECIPES,
    COMBINATION_3D_RECIPES,
    COMBINATION_RECIPES,
    CONTINUOUS16_RECIPE,
    EARLY_RECIPES,
    GALLERY_SETS,
    HIERARCHY_BUDGET_RECIPES,
    HIERARCHY_DENSITY_RECIPES,
    HIERARCHY_DEPTH_RECIPES,
    HIERARCHY_DISTRIBUTION_RECIPES,
    HIERARCHY_FRACTION_RECIPES,
    HIERARCHY_GAMMA_RECIPES,
    HIERARCHY_HEURISTIC_RECIPES,
    HIERARCHY_RECIPES,
    HIERARCHY_TREE_RECIPES,
    HIERARCHY_TUNING_RECIPES,
    MIX_RECIPES,
    MIN_TRACKS,
    RECIPES,
    RECIPES_BY_ID,
    SCALE_RECIPES,
    TSNE50_PLAIN,
    TSNE_BUDGET,
    TSNE_BUDGET100,
    TSNE_CHAIN50_250_1000,
    TSNE_CHAIN50_250_1000_FINAL50,
    TSNE_DENSITY4,
    TSNE_EARLY100,
    TSNE_GEO8_COMBINED,
    TSNE_SAMPLE1000_EARLY0,
    GallerySet,
    Recipe,
    _fraction_recipe,
    _geo_heuristic_recipe,
    _sample_recipe,
    _three_d,
    recipe_params,
    resolve_recipe_set,
    validate_recipe_sources_for,
)
from .multilevel_tsne import (
    expand_landmark_init as _expand_landmark_init,
    fit_multilevel,
    resolve_fraction_schedule,
    scale_initialization,
)

log = logging.getLogger(__name__)
