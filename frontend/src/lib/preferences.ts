// ─── Persisted preferences ───────────────────────────────────
//
// One registry for the preferences mirrored to localStorage (key
// ``trackspace``): every entry declares its persisted key, default, parser and
// serializer, so saving and loading are driven by the same table instead of
// hand-cast reads/writes. Cross-key legacy migrations still live here as the
// parser for the field they migrate (e.g. ``colorMode`` reads the old
// ``colorByCluster`` boolean); fields the model never loads (``folder`` /
// ``recursive``) and the cross-field t-SNE budget migration stay explicit in
// the model.

import {
  BLOOM_RANGE_KEYS,
  DEFAULT_BLOOM_RANGE,
  type BloomRangeKey,
} from "./bloom";
import {
  DEFAULT_PERSPECTIVE,
  MAX_PERSPECTIVE,
  MAX_PITCH,
  type Orbit,
} from "./camera3d";
import { DEFAULT_COLOR_CONTRAST, sanitizeColorContrast } from "./colors";
import {
  isFilterAxisId,
  isFullFilterRange,
  passesFilterRange,
} from "./filter-axes";
import {
  COLOR_MODES,
  GENRE_FULL_LENS,
  GENRE_FULL_WEIGHTS,
  legacyToGenreLensId,
  musicalLensId,
  type ColorMode,
} from "./lenses";
import {
  DEFAULT_SHADING,
  sanitizeShadingTune,
  type ShadingTune,
} from "./point-layer";
import {
  DEFAULT_PROJECTION_TUNING,
  sanitizeProjectionTuning,
  type ProjectionTuning,
} from "./projection-tuning";
import {
  MOTION_EXPOSURE_MS,
  MOTION_MAX_PX,
  sanitizeMotionExposureMs,
  sanitizeMotionMaxPx,
} from "./screen-motion";
import { clamp01 } from "./util";
import clusterWeights from "./cluster-weights.json";

// ─── Model-facing constants re-exported by ``model.ts`` ──────

/** Default hover-preview slider position. Moderate, not full scale. */
export const DEFAULT_PREVIEW_VOLUME = 0.8;

/** Default opacity of the external-root dot layer. */
export const DEFAULT_EXTERNAL_OPACITY = 0.3;
export const EXTERNAL_OPACITY_MIN = 0.2;
export const EXTERNAL_OPACITY_MAX = 1;

/** Clamp an external-track opacity to its tunable range; invalid → default. */
export function sanitizeExternalOpacity(value?: number): number {
  if (value === undefined || !Number.isFinite(value)) {
    return DEFAULT_EXTERNAL_OPACITY;
  }
  return Math.min(EXTERNAL_OPACITY_MAX, Math.max(EXTERNAL_OPACITY_MIN, value));
}

/** Left-sidebar view tabs, in tab-strip order. */
export const SIDEBAR_TABS = ["folders", "clusters"] as const;
export type SidebarTab = (typeof SIDEBAR_TABS)[number];

/**
 * Client-side 3-D orbit view option (persisted). ``on`` arms the mode; the
 * projection and deterministic lenses stay 2-D regardless — see ``is3d``.
 * ``persp`` is the perspective strength (0 = orthographic), tunable live.
 */
export interface View3D extends Orbit {
  on: boolean;
  persp: number;
}

export const DEFAULT_VIEW3D: View3D = {
  on: false,
  yaw: 0.6,
  pitch: 0.35,
  persp: DEFAULT_PERSPECTIVE,
};

export const DEFAULT_PERPLEXITY = 75;
export const PERPLEXITY_MIN = 2;
export const PERPLEXITY_MAX = 100;

const DEFAULT_CLUSTER_WEIGHTS: Record<string, number> = clusterWeights;

/** Persisted t-SNE iteration budget override. */
export interface TsneBudget {
  nIter: number | null;
  early: number | null;
}

// ─── Registry shape ──────────────────────────────────────────

export interface PrefEntry<T> {
  /** Property name under the ``trackspace`` localStorage object. */
  key: string;
  default: T;
  /** Decode a stored value; ``stored`` is the whole persisted object for legacy migrations. */
  parse(raw: unknown, stored: Record<string, unknown>): T;
  serialize(value: T): unknown;
}

function pref<T>(
  key: string,
  defaultValue: T,
  parse: (raw: unknown, stored: Record<string, unknown>) => T,
  serialize: (value: T) => unknown = (v) => v,
): PrefEntry<T> {
  return { key, default: defaultValue, parse, serialize };
}

function boolPref<T extends boolean>(
  key: string,
  defaultValue: T,
  parse: (raw: unknown) => T,
): PrefEntry<T> {
  return pref(key, defaultValue, parse);
}

// ─── Parsers / legacy migrations ─────────────────────────────

const LEGACY_LIBROSA_AXIS_MAP: Record<string, string> = {
  "audio:tempo": "tempo",
  "audio:key": "key",
  "audio:mode": "mode",
  "audio:energy": "energy",
  "audio:danceability": "danceability",
};

function parseFilterRanges(raw: unknown): Record<string, [number, number]> {
  if (!raw || typeof raw !== "object") return {};
  const out: Record<string, [number, number]> = {};
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    const nk = LEGACY_LIBROSA_AXIS_MAP[k] ?? k;
    // Feature-axis filters only. Persisted custom-tag keys are stale and the
    // range is ignored when it keeps every value anyway.
    if (!isFilterAxisId(nk)) continue;
    if (!Array.isArray(v)) continue;
    const range = v as [number, number];
    if (isFullFilterRange(range, nk)) continue;
    // Old Mode ranges (e.g. the old generic 20–80 %) matched neither binary
    // value; drop them instead of hiding the whole library.
    if (
      nk === "mode" &&
      !passesFilterRange(nk, range, 0) &&
      !passesFilterRange(nk, range, 1)
    ) {
      continue;
    }
    out[nk] = range;
  }
  return out;
}

function parseWeights(
  raw: unknown,
  defaults: Record<string, number>,
): Record<string, number> {
  const out: Record<string, number> = { ...defaults };
  if (raw && typeof raw === "object") {
    for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
      if (!(k in out)) continue;
      const n = Number(v);
      if (Number.isFinite(n)) out[k] = clamp01(n);
    }
  }
  return out;
}

const COLOR_MODES_LOOKUP = new Set<string>(COLOR_MODES);

/** Read a persisted colour mode, falling back to the legacy cluster boolean. */
function parseColorMode(raw: unknown, legacyCluster?: unknown): ColorMode {
  if (typeof raw === "string" && COLOR_MODES_LOOKUP.has(raw)) {
    return raw as ColorMode;
  }
  return Boolean(legacyCluster) ? "cluster" : "folder";
}

function defaultBloomRanges(): Record<BloomRangeKey, number> {
  return Object.fromEntries(
    BLOOM_RANGE_KEYS.map((k) => [k, DEFAULT_BLOOM_RANGE]),
  ) as Record<BloomRangeKey, number>;
}

/**
 * Read the per-variable bloom ranges. A legacy scalar (the old shared
 * ``bloomRange`` or the older visual ``bloomAmount``) seeds every slot; a stored
 * record overrides slot by slot. A stored 0 is a real range (exact class), so only
 * a missing or non-numeric value falls back to the default.
 */
function parseBloomRanges(
  raw: unknown,
  legacy: unknown,
): Record<BloomRangeKey, number> {
  const out = defaultBloomRanges();
  if (typeof legacy === "number" && Number.isFinite(legacy)) {
    for (const k of BLOOM_RANGE_KEYS) out[k] = clamp01(legacy);
  }
  if (raw && typeof raw === "object") {
    const r = raw as Record<string, unknown>;
    for (const k of BLOOM_RANGE_KEYS) {
      const v = r[k];
      if (typeof v === "number" && Number.isFinite(v)) out[k] = clamp01(v);
    }
  }
  return out;
}

/**
 * Parse a stored orbit. Accepted only when it is fully valid: ``on`` must be
 * exactly true and both angles finite numbers. Anything else (missing key,
 * legacy shape, bad values) keeps the defaults — 3-D must never come on by
 * accident. ``persp`` is sanitised on its own, so a bad value cannot reject an
 * otherwise valid orbit.
 */
function parseView3d(raw: unknown): View3D {
  if (!raw || typeof raw !== "object") return { ...DEFAULT_VIEW3D };
  const r = raw as {
    on?: unknown;
    yaw?: unknown;
    pitch?: unknown;
    persp?: unknown;
  };
  const persp =
    typeof r.persp === "number" && Number.isFinite(r.persp)
      ? Math.max(0, Math.min(MAX_PERSPECTIVE, r.persp))
      : DEFAULT_PERSPECTIVE;
  if (
    r.on === true &&
    typeof r.yaw === "number" &&
    Number.isFinite(r.yaw) &&
    typeof r.pitch === "number" &&
    Number.isFinite(r.pitch)
  ) {
    return {
      on: true,
      yaw: r.yaw,
      pitch: Math.max(-MAX_PITCH, Math.min(MAX_PITCH, r.pitch)),
      persp,
    };
  }
  return { ...DEFAULT_VIEW3D, persp };
}

function asBudgetEntry(v: unknown): TsneBudget | null {
  if (!v || typeof v !== "object") return null;
  const e = v as { nIter?: unknown; early?: unknown };
  const nIter =
    typeof e.nIter === "number" && Number.isFinite(e.nIter) ? e.nIter : null;
  const early =
    typeof e.early === "number" && Number.isFinite(e.early) ? e.early : null;
  return nIter === null && early === null ? null : { nIter, early };
}

/**
 * Migrate a saved t-SNE iteration object to the per-dimensionality map. Legacy
 * shapes: a global ``{nIter, early}`` (unknowable view; lands on the active saved
 * dimensionality) and a per-view ``lensId:dN`` map (collapsed to one
 * representative per dimension: active lens / genre / first sorted).
 */
export function migrateTsneIteration(
  raw: unknown,
  active: { threeD: boolean; lensId: string },
): Record<string, TsneBudget> {
  const out: Record<string, TsneBudget> = {};
  if (!raw || typeof raw !== "object") return out;
  const ti = raw as Record<string, unknown>;
  if ("nIter" in ti || "early" in ti) {
    const e = asBudgetEntry(ti);
    if (e) out[`d${active.threeD ? 3 : 2}`] = e;
    return out;
  }
  const byDim: Record<2 | 3, Array<{ lens: string } & TsneBudget>> = {
    2: [],
    3: [],
  };
  for (const [key, val] of Object.entries(ti)) {
    const direct = /^d[23]$/.exec(key);
    const legacy = /^(.+):d([23])$/.exec(key);
    if (direct) {
      const e = asBudgetEntry(val);
      if (e) out[key] = e;
      continue;
    }
    if (!legacy) continue;
    const e = asBudgetEntry(val);
    if (!e) continue;
    const dim = legacy[2] === "3" ? 3 : 2;
    byDim[dim].push({ lens: musicalLensId(legacy[1]), ...e });
  }
  const activeDim = active.threeD ? 3 : 2;
  for (const dim of [2, 3] as const) {
    const list = byDim[dim];
    if (list.length === 0) continue;
    let chosen =
      dim === activeDim
        ? list.find((e) => e.lens === active.lensId)
        : undefined;
    chosen ??= list.find((e) => e.lens === GENRE_FULL_LENS.id);
    chosen ??= [...list].sort((a, b) => a.lens.localeCompare(b.lens))[0];
    out[`d${dim}`] = { nIter: chosen.nIter, early: chosen.early };
  }
  return out;
}

// ─── Registry ────────────────────────────────────────────────

export const PREFERENCES = {
  filterRanges: pref<Record<string, [number, number]>>(
    "filterRanges",
    {},
    (raw) => parseFilterRanges(raw),
  ),
  hoverPreview: boolPref("hoverPreview", false, (raw) =>
    typeof raw === "boolean" ? raw : false,
  ),
  // A stored 0 is indistinguishable from "never set" and reads as a broken,
  // silent preview, so it falls back to the default; mute is the M toggle.
  previewVolume: pref("previewVolume", DEFAULT_PREVIEW_VOLUME, (raw) =>
    typeof raw === "number" && Number.isFinite(raw) && raw > 0
      ? Math.min(1, raw)
      : DEFAULT_PREVIEW_VOLUME,
  ),
  lensId: pref("lensId", GENRE_FULL_LENS.id, (raw) =>
    typeof raw === "string" && !raw.startsWith("preset:")
      ? legacyToGenreLensId(raw)
      : GENRE_FULL_LENS.id,
  ),
  scopeLensId: pref("scopeLensId", "camelot", (raw) =>
    typeof raw === "string" ? legacyToGenreLensId(raw) : "camelot",
  ),
  clusterResolution: pref("clusterResolution", 1.5, (raw) => {
    const cr = Number(raw);
    return Number.isFinite(cr) && cr > 0 ? cr : 1.5;
  }),
  colorMode: pref<ColorMode>("colorMode", "folder", (raw, stored) =>
    parseColorMode(raw, stored.colorByCluster),
  ),
  selectionBloom: pref<ColorMode>("selectionBloom", "folder", (raw) =>
    parseColorMode(raw),
  ),
  // Legacy ``bloomAmount`` (a visual scale) and the single ``bloomRange`` both
  // predate the per-variable ranges; carry either over into every slot so an
  // existing value is not lost.
  bloomRanges: pref<Record<BloomRangeKey, number>>(
    "bloomRanges",
    defaultBloomRanges(),
    (raw, stored) =>
      parseBloomRanges(raw, stored.bloomRange ?? stored.bloomAmount),
  ),
  clusterBloomOffset: pref("clusterBloomOffset", 0, (raw) => {
    const cb = Number(raw);
    return Number.isInteger(cb) ? cb : 0;
  }),
  headColorConfident: boolPref("headColorConfident", true, (raw) =>
    raw !== false,
  ),
  clusterWeights: pref<Record<string, number>>(
    "clusterWeights",
    { ...DEFAULT_CLUSTER_WEIGHTS },
    (raw) => parseWeights(raw, DEFAULT_CLUSTER_WEIGHTS),
  ),
  genreWeights: pref<Record<string, number>>(
    "genreWeights",
    { ...GENRE_FULL_WEIGHTS },
    (raw) => parseWeights(raw, GENRE_FULL_WEIGHTS),
  ),
  trainFolders: pref<string[]>("trainFolders", [], (raw) =>
    Array.isArray(raw)
      ? raw.filter((p): p is string => typeof p === "string")
      : [],
  ),
  showExternal: boolPref("showExternal", false, (raw) => raw === true),
  sidebarTab: pref<SidebarTab>("sidebarTab", "folders", (raw) =>
    typeof raw === "string" &&
    (SIDEBAR_TABS as readonly string[]).includes(raw)
      ? (raw as SidebarTab)
      : "folders",
  ),
  view3d: pref<View3D>("view3d", DEFAULT_VIEW3D, (raw) => parseView3d(raw)),
  motionExposureMs: pref(
    "motionExposureMs",
    MOTION_EXPOSURE_MS,
    (raw) =>
      sanitizeMotionExposureMs(typeof raw === "number" ? raw : undefined),
  ),
  motionMaxPx: pref("motionMaxPx", MOTION_MAX_PX, (raw) =>
    sanitizeMotionMaxPx(typeof raw === "number" ? raw : undefined),
  ),
  // 0.5 was the previous shipped default; treat it as unset so the tightened
  // 30 % default reaches existing saved sessions.
  externalOpacity: pref("externalOpacity", DEFAULT_EXTERNAL_OPACITY, (raw) =>
    raw === 0.5
      ? DEFAULT_EXTERNAL_OPACITY
      : sanitizeExternalOpacity(typeof raw === "number" ? raw : undefined),
  ),
  colorContrast: pref("colorContrast", DEFAULT_COLOR_CONTRAST, (raw) =>
    sanitizeColorContrast(typeof raw === "number" ? raw : undefined),
  ),
  shading: pref<ShadingTune>("shading", { ...DEFAULT_SHADING }, (raw) =>
    sanitizeShadingTune(raw),
  ),
  layoutMode: pref<"hierarchical" | "tsne">(
    "layoutMode",
    "hierarchical",
    (raw) => (raw === "tsne" ? "tsne" : "hierarchical"),
  ),
  perplexity: pref<number | null>("perplexity", null, (raw) => {
    const n = Number(raw);
    return raw !== null &&
      raw !== undefined &&
      Number.isFinite(n) &&
      n >= PERPLEXITY_MIN &&
      n <= PERPLEXITY_MAX &&
      n !== DEFAULT_PERPLEXITY
      ? n
      : null;
  }),
  projectionTuning: pref<ProjectionTuning>(
    "projectionTuning",
    { ...DEFAULT_PROJECTION_TUNING },
    (raw) => sanitizeProjectionTuning(raw),
  ),
  moodXAxis: pref("moodXAxis", "melancholic", (raw) =>
    typeof raw === "string" ? raw : "melancholic",
  ),
  moodYAxis: pref("moodYAxis", "loungy", (raw) =>
    typeof raw === "string" ? raw : "loungy",
  ),
  moodSpread: boolPref("moodSpread", false, (raw) => raw === true),
} as const;

export type Preferences = {
  [K in keyof typeof PREFERENCES]: (typeof PREFERENCES)[K] extends PrefEntry<
    infer T
  >
    ? T
    : never;
};

const PREF_NAMES = Object.keys(PREFERENCES) as Array<keyof Preferences>;

/** Encode modelled preferences into the persisted localStorage object shape. */
export function encodePreferences(prefs: Preferences): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const name of PREF_NAMES) {
    const entry = PREFERENCES[name] as PrefEntry<unknown>;
    out[entry.key] = entry.serialize(prefs[name]);
  }
  return out;
}

/**
 * Decode a persisted localStorage object into modelled preferences. Missing,
 * malformed or non-object input yields the defaults.
 */
export function decodePreferences(stored: unknown): Preferences {
  const src =
    stored && typeof stored === "object" && !Array.isArray(stored)
      ? (stored as Record<string, unknown>)
      : {};
  const out: Record<string, unknown> = {};
  for (const name of PREF_NAMES) {
    const entry = PREFERENCES[name] as PrefEntry<unknown>;
    out[name] = entry.parse(src[entry.key], src);
  }
  return out as Preferences;
}
