// ─── Projection tuning ────────────────────────────────────────
//
// Every user-facing projection processing knob (mirrors the defaults and
// validation bounds in `backend/embeddings/projection_config.py`). Stored on
// the model as the full struct; the projection query sends only fields that
// deviate from the defaults so the default URL/cache key stays stable.

export type FolderBasisMode = "centroids" | "full" | "approx";

export interface ProjectionTuning {
  finalExaggeration: number;
  pcaDim: number;
  featuresBlend: number;
  featuresMask: string;
  folderBasisMode: FolderBasisMode;
  folderBoost: number;
  folderDepthBoost: number;
  scaleFolders: boolean;
  coarseLevels: number;
  coarseMinFraction: number;
  coarseMaxFraction: number;
  coarseIterationBudget: number;
  coarseEarlyExaggerationIter: number;
  perplexityGamma: number;
  hierarchyTopK: number;
  hierarchyBranching: number;
  hierarchyLeafSize: number;
  hierarchyCoarseNIter: number;
  hierarchyCoarseEarlyIter: number;
  hierarchyLevelNIter: number;
  hierarchyLevelEarlyIter: number;
  hierarchyGuidance: boolean;
  hierarchyAlpha: number;
  hierarchyBeta: number;
  hierarchyKnnK: number;
}

export const DEFAULT_PROJECTION_TUNING: ProjectionTuning = {
  finalExaggeration: 1.25,
  pcaDim: 50,
  featuresBlend: 0.42,
  featuresMask: "111111",
  folderBasisMode: "centroids",
  folderBoost: 2.4,
  folderDepthBoost: 3.0,
  scaleFolders: true,
  coarseLevels: 16,
  coarseMinFraction: 1 / 256,
  coarseMaxFraction: 1 / 16,
  coarseIterationBudget: 16,
  coarseEarlyExaggerationIter: 100,
  perplexityGamma: 4,
  hierarchyTopK: 32,
  hierarchyBranching: 4,
  hierarchyLeafSize: 24,
  hierarchyCoarseNIter: 100,
  hierarchyCoarseEarlyIter: 100,
  hierarchyLevelNIter: 30,
  hierarchyLevelEarlyIter: 0,
  hierarchyGuidance: false,
  hierarchyAlpha: 0.8,
  hierarchyBeta: 0.15,
  hierarchyKnnK: 15,
};

/** Audio-feature mask dimensions in encoded order (backend librosa features). */
export const FEATURE_MASK_LABELS: readonly string[] = [
  "Camelot X",
  "Camelot Y",
  "Spiral X",
  "Spiral Y",
  "Energy",
  "Dance",
];

interface FieldSpec {
  param: string;
  kind: "float" | "int" | "bool" | "mask" | "choice";
  min?: number;
  max?: number;
  choices?: readonly string[];
}

/** Field ↔ query-param mapping plus validation bounds. */
export const PROJECTION_TUNING_SPECS: Record<
  keyof ProjectionTuning,
  FieldSpec
> = {
  finalExaggeration: {
    param: "final_exaggeration",
    kind: "float",
    min: 0.5,
    max: 5,
  },
  pcaDim: { param: "pca_dim", kind: "int", min: 2, max: 512 },
  featuresBlend: {
    param: "features_blend",
    kind: "float",
    min: 0.05,
    max: 1,
  },
  featuresMask: { param: "features_mask", kind: "mask" },
  folderBasisMode: {
    param: "folder_basis_mode",
    kind: "choice",
    choices: ["centroids", "full", "approx"],
  },
  folderBoost: { param: "folder_boost", kind: "float", min: 0, max: 12 },
  folderDepthBoost: {
    param: "folder_depth_boost",
    kind: "float",
    min: 1,
    max: 3,
  },
  scaleFolders: { param: "scale_folders", kind: "bool" },
  coarseLevels: { param: "coarse_levels", kind: "int", min: 2, max: 32 },
  coarseMinFraction: {
    param: "coarse_min_fraction",
    kind: "float",
    min: 1e-6,
    max: 0.999,
  },
  coarseMaxFraction: {
    param: "coarse_max_fraction",
    kind: "float",
    min: 1e-6,
    max: 0.999,
  },
  coarseIterationBudget: {
    param: "coarse_iteration_budget",
    kind: "int",
    min: 1,
    max: 1000,
  },
  coarseEarlyExaggerationIter: {
    param: "coarse_early_exaggeration_iter",
    kind: "int",
    min: 0,
    max: 1000,
  },
  perplexityGamma: {
    param: "perplexity_gamma",
    kind: "float",
    min: 0,
    max: 20,
  },
  hierarchyTopK: { param: "hierarchy_top_k", kind: "int", min: 1, max: 256 },
  hierarchyBranching: {
    param: "hierarchy_branching",
    kind: "int",
    min: 2,
    max: 16,
  },
  hierarchyLeafSize: {
    param: "hierarchy_leaf_size",
    kind: "int",
    min: 2,
    max: 500,
  },
  hierarchyCoarseNIter: {
    param: "hierarchy_coarse_n_iter",
    kind: "int",
    min: 0,
    max: 2000,
  },
  hierarchyCoarseEarlyIter: {
    param: "hierarchy_coarse_early_iter",
    kind: "int",
    min: 0,
    max: 2000,
  },
  hierarchyLevelNIter: {
    param: "hierarchy_level_n_iter",
    kind: "int",
    min: 0,
    max: 2000,
  },
  hierarchyLevelEarlyIter: {
    param: "hierarchy_level_early_iter",
    kind: "int",
    min: 0,
    max: 2000,
  },
  hierarchyGuidance: { param: "hierarchy_guidance", kind: "bool" },
  hierarchyAlpha: {
    param: "hierarchy_alpha",
    kind: "float",
    min: 0,
    max: 2,
  },
  hierarchyBeta: { param: "hierarchy_beta", kind: "float", min: 0, max: 1 },
  hierarchyKnnK: { param: "hierarchy_knn_k", kind: "int", min: 1, max: 100 },
};

const TYPED_FIELDS = Object.keys(
  PROJECTION_TUNING_SPECS,
) as (keyof ProjectionTuning)[];

type TuningValue = string | number | boolean;

function _sanitizeField(
  key: keyof ProjectionTuning,
  raw: unknown,
  fallback: TuningValue,
): TuningValue {
  const spec = PROJECTION_TUNING_SPECS[key];
  if (spec.kind === "bool") return typeof raw === "boolean" ? raw : fallback;
  if (spec.kind === "mask") {
    return typeof raw === "string" &&
      raw.length === FEATURE_MASK_LABELS.length &&
      /^[01]+$/.test(raw)
      ? raw
      : fallback;
  }
  if (spec.kind === "choice") {
    return typeof raw === "string" && spec.choices!.includes(raw)
      ? raw
      : fallback;
  }
  const n = typeof raw === "number" ? raw : Number(raw);
  if (raw === null || raw === undefined || raw === "" || !Number.isFinite(n)) {
    return fallback;
  }
  if (spec.kind === "int") {
    const v = Math.round(n);
    return Math.min(spec.max!, Math.max(spec.min!, v));
  }
  return Math.min(spec.max!, Math.max(spec.min!, n));
}

/** Clamp/repair a stored or partial tuning payload into a complete struct. */
export function sanitizeProjectionTuning(raw: unknown): ProjectionTuning {
  const obj =
    raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
  const out = { ...DEFAULT_PROJECTION_TUNING };
  for (const key of TYPED_FIELDS) {
    // Preserve the fallback's literal type; every field is number/bool/string.
    (out as unknown as Record<string, unknown>)[key] = _sanitizeField(
      key,
      obj[key],
      DEFAULT_PROJECTION_TUNING[key],
    );
  }
  // Enforce the backend's cross-field invariants so a stored/corrupt payload
  // can never produce a 400 projection request.
  if (out.coarseMinFraction >= out.coarseMaxFraction) {
    out.coarseMinFraction = DEFAULT_PROJECTION_TUNING.coarseMinFraction;
    out.coarseMaxFraction = DEFAULT_PROJECTION_TUNING.coarseMaxFraction;
  }
  if (out.coarseIterationBudget < out.coarseLevels) {
    out.coarseIterationBudget = Math.min(
      PROJECTION_TUNING_SPECS.coarseIterationBudget.max!,
      out.coarseLevels,
    );
  }
  return out;
}

/** True when *tuning* equals the production defaults. */
export function isDefaultProjectionTuning(t: ProjectionTuning): boolean {
  for (const key of TYPED_FIELDS) {
    if (values_equal(t[key], DEFAULT_PROJECTION_TUNING[key])) continue;
    return false;
  }
  return true;
}

function values_equal(a: unknown, b: unknown): boolean {
  if (typeof a === "number" && typeof b === "number") {
    return Math.abs(a - b) <= 1e-9;
  }
  return a === b;
}

/** Query string suffix for non-default tuning fields ('' when all defaults). */
export function projectionTuningQuery(t: ProjectionTuning): string {
  const parts: string[] = [];
  for (const key of TYPED_FIELDS) {
    if (values_equal(t[key], DEFAULT_PROJECTION_TUNING[key])) continue;
    const spec = PROJECTION_TUNING_SPECS[key];
    const value = t[key];
    const encoded =
      typeof value === "boolean" ? (value ? "1" : "0") : String(value);
    parts.push(`&${spec.param}=${encodeURIComponent(encoded)}`);
  }
  return parts.join("");
}
