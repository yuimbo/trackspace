import {
  COLOR_MODES,
  GENRE_FULL_LENS,
  availableLenses,
  defaultMapLensId,
  getLens,
  legacyToGenreLensId,
  musicalLensId,
  nextLensId,
  prevLensId,
  stepColorMode,
  trackKey,
  trackBpm,
  trackTempoNorm,
  type ColorMode,
  type Lens,
  type LensPreset,
  type MoodAxisOption,
} from "./lib/lenses";
import {
  BLOOM_RANGE_KEYS,
  DEFAULT_BLOOM_RANGE,
  bloomFolderLevels,
  bloomKeySteps,
  bloomRangeKey,
  bloomRangeLabel,
  bloomTempoPct,
  camelotSteps,
  folderAncestor,
  type BloomRangeKey,
} from "./lib/bloom";
import {
  DEFAULT_COLOR_CONTRAST,
  clusterColor,
  dirTagColors,
  keyColor,
  sanitizeColorContrast,
  tempoColor,
} from "./lib/colors";
import {
  DEFAULT_PERSPECTIVE,
  MAX_PERSPECTIVE,
  MAX_PITCH,
  type Orbit,
} from "./lib/camera3d";
import {
  DEFAULT_SHADING,
  sanitizeShadingTune,
  type ShadingTune,
} from "./lib/point-layer";
import {
  MOTION_EXPOSURE_MS,
  MOTION_MAX_PX,
  sanitizeMotionExposureMs,
  sanitizeMotionMaxPx,
} from "./lib/screen-motion";
import { displayFolderPath } from "./lib/path-presenter";
import type { EvalDims } from "./lib/layout-eval";
import { clamp01 } from "./lib/util";
import clusterWeights from "./lib/cluster-weights.json";
import { GENRE_FULL_WEIGHTS } from "./lib/lenses";
import {
  DEFAULT_PROJECTION_TUNING,
  sanitizeProjectionTuning,
  type ProjectionTuning,
} from "./lib/projection-tuning";

/** Cached librosa descriptors ([0,1]) when the fingerprint has a features row. */
export interface TrackAudioFeatures {
  tempo: number;
  /** Circle-of-fifths angle mapped to [0, 1). */
  key: number;
  mode: number;
  energy: number;
  danceability: number;
}

/** Coarse track structure from the ``structure`` stage; seconds, or null. */
export interface TrackStructure {
  /** Where the audio starts after lead-in silence (``0`` when it starts immediately). */
  intro_start?: number | null;
  intro_end: number | null;
  peak_start: number | null;
  peak_end: number | null;
  break_start: number | null;
  break_end: number | null;
  /** Track length in seconds, probed from the file header; the seekbar timeline. */
  duration?: number | null;
  /** Normalised RMS amplitude samples (0..1) across the track, or null. */
  waveform?: number[] | null;
  /** True when the track's excerpts disagree (intro vs drop). */
  genre_spanning?: boolean;
}

/** In-flight phase of a library-wide singleton stage (supervise/cluster). */
export interface QueueStageStatus {
  phase: string;
  done: number;
  total: number;
  at: number;
}

/** Counts for one job kind, as reported by ``/api/jobs/status``. */
export interface QueueKindStatus {
  label: string;
  pending: number;
  running: number;
  done: number;
  failed: number;
  total: number;
  finished: number;
  outstanding: number;
  last?: {
    path: string | null;
    ok: boolean | null;
    detail: Record<string, unknown>;
    at: number;
  };
  /** Present only while a singleton stage is mid-run. */
  stage?: QueueStageStatus;
}

/** Whole-queue snapshot; ``order`` lists kinds in pipeline order. */
export interface QueueStatus {
  kinds: Record<string, QueueKindStatus>;
  order: string[];
  outstanding: number;
  total: number;
  finished: number;
  active: boolean;
  epoch: number;
  models?: {
    maest_ready: boolean;
    maest_error: string | null;
    clap_ready?: boolean;
    clap_error?: string | null;
  };
  clusters?: { available: boolean; revision: string | null };
}

/** Slim upload status mirrored from the coordinator for the status bar/panel. */
export interface UploadProgressView {
  libraryId: string;
  libraryName?: string;
  state: "idle" | "uploading" | "paused" | "completed" | "failed" | "cancelled";
  filesTotal: number;
  importedCount: number;
  skippedCount: number;
  failedCount: number;
  rejectedCount: number;
  settledCount: number;
  bytesUploaded: number;
  bytesTotal: number;
  fraction: number;
  lastRelpath?: string;
  lastError?: string;
  authRequired?: boolean;
}

export interface Track {
  path: string;
  filename: string;
  folder: string;
  artist: string;
  title: string;
  fingerprint?: string | null;
  /** From cached librosa features when available (after embedding/analysis pass). */
  bpm?: number | null;
  /** Backend-selected tempo, separate from the original audio measurement. */
  resolved_bpm?: number | null;
  tempo_source?: "catalogue" | "sections" | "audio" | "tag";
  musical_key?: string | null;
  /** Canonical file tags and optional model fallback, kept separate from analysis. */
  embedded_key?: string | null;
  embedded_key_turns?: number | null;
  embedded_bpm?: number | null;
  predicted_key?: string | null;
  predicted_key_turns?: number | null;
  key_fused?: boolean;
  fused_bpm?: number;
  catalogue_key?: string;
  catalogue_bpm?: number;
  /** Same pipeline as embedding "Audio features"; snake_case from API. */
  audio_features?: TrackAudioFeatures | null;
}

/** Librosa analysis dimensions (reserved; not canvas-writable; listed under Features). */
export const LIBROSA_FEATURE_AXIS_IDS = [
  "tempo",
  "key",
  "mode",
  "energy",
  "danceability",
] as const;

const _LIBROSA_FEATURE_SET = new Set<string>(LIBROSA_FEATURE_AXIS_IDS);

const LEGACY_LIBROSA_AXIS_MAP: Record<string, string> = {
  "audio:tempo": "tempo",
  "audio:key": "key",
  "audio:mode": "mode",
  "audio:energy": "energy",
  "audio:danceability": "danceability",
};

/** True when *r* keeps every value, so it is not an active filter. */
export function isFullFilterRange(r: [number, number]): boolean {
  return r[0] <= 0 && r[1] >= 1;
}

function _migrateFilterRanges(
  raw: Record<string, [number, number]> | undefined,
): Record<string, [number, number]> {
  if (!raw) return {};
  const out: Record<string, [number, number]> = {};
  for (const [k, v] of Object.entries(raw)) {
    const nk = LEGACY_LIBROSA_AXIS_MAP[k] ?? k;
    // Feature-axis filters only. Persisted custom-tag keys are stale and the
    // range is ignored when it keeps every value anyway.
    if (!isAudioFeatureAxisId(nk)) continue;
    if (Array.isArray(v) && isFullFilterRange(v)) continue;
    out[nk] = v;
  }
  return out;
}

const _LIBROSA_AXIS_DISPLAY: Record<string, string> = {
  tempo: "Tempo",
  key: "Key",
  mode: "Mode",
  energy: "Energy",
  danceability: "Dance",
};

/**
 * Default per-source weights for clustering **and** the 2-D layout. The values
 * live in ``cluster-weights.json`` (shared with the server) — the map and the
 * clusters must describe the same space, so one user-controlled vector drives
 * both. Persisted; "Reset" restores these values.
 */
export const DEFAULT_CLUSTER_WEIGHTS: Record<string, number> = clusterWeights;

/** Slider labels, keyed by source name (insertion order = display order). */
export const CLUSTER_WEIGHT_LABELS: Record<string, string> = {
  maest_logits: "Genre",
  maest: "MAEST",
  rhythm: "Rhythm",
  clap: "AllMusicCaps",
  supervised: "Folders",
  features: "Audio",
  maest_layer7: "MAEST layer-7",
  mert_l19: "MERT L19",
  mert_l14: "MERT L14",
  mert_l16: "MERT L16",
  mert_l21: "MERT L21",
  mert_l22: "MERT L22",
  mert_l23: "MERT L23",
  mert_l4: "MERT L4",
};

/**
 * What each source actually encodes, for the slider hover help. Keep the wording
 * about *information*, not the model name: the sliders are the only place a user
 * sees the sources, and "MAEST" alone says nothing about what it contributes.
 */
export const CLUSTER_WEIGHT_DESCRIPTIONS: Record<string, string> = {
  maest_logits:
    "Discogs style/genre logits (519-D) — the primary genre signal; sparse, near one-hot",
  maest: "MAEST hidden embedding (768-D) — audio semantics",
  rhythm: "librosa/madmom DSP (14-D) — groove, tempo and onset",
  clap: "AllMusicCaps audio embedding (512-D) — text-aligned semantics; the only block with a text tower",
  supervised:
    "Folder-supervised head output (128-D) — your own folder organisation; derived, not an encoder",
  features:
    "Audio descriptors (tempo, energy, danceability) — the other three are masked out",
  maest_layer7: "MAEST layer-7 (2304-D) — the opt-in pure-genre block; only active in the genre_full recipe",
  mert_l19:
    "MERT layer-19 (1024-D) — the opt-in MERT genre block; only active in the genre_full recipe",
  mert_l14:
    "MERT layer-14 (1024-D) — instrument/timbre embedding; backs the Timbre similarity map",
  mert_l16:
    "MERT layer-16 (1024-D) — mood/theme embedding; backs the Mood similarity map",
  mert_l21:
    "MERT layer-21 (1024-D) — beat/rhythm embedding; backs the Rhythm similarity map",
  mert_l22:
    "MERT layer-22 (1024-D) — audio-tagging embedding; backs the Tagging similarity map",
  mert_l23:
    "MERT layer-23 (1024-D) — late genre embedding; combined with L19 in the unified Genre map",
  mert_l4:
    "MERT layer-4 (1024-D) — early harmonic/timbral embedding; backs the Harmony similarity map",
};

function _migrateClusterWeights(raw: unknown): Record<string, number> {
  const out: Record<string, number> = { ...DEFAULT_CLUSTER_WEIGHTS };
  if (raw && typeof raw === "object") {
    for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
      if (!(k in out)) continue;
      const n = Number(v);
      if (Number.isFinite(n)) out[k] = clamp01(n);
    }
  }
  return out;
}

/** Migrate a saved genre recipe weight vector, ignoring unknown/legacy keys. */
function _migrateGenreWeights(raw: unknown): Record<string, number> {
  const out: Record<string, number> = { ...GENRE_FULL_WEIGHTS };
  if (raw && typeof raw === "object") {
    for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
      if (!(k in out)) continue;
      const n = Number(v);
      if (Number.isFinite(n)) out[k] = clamp01(n);
    }
  }
  return out;
}

/** Saved lens ids the genre map replaced: ``combined``/``maest``/``supervised``
 *  now resolve to the genre recipe. Unknown ids pass through unchanged. */
function _migrateLegacyMapLensId(id: string): string {
  return legacyToGenreLensId(id);
}

/** Compact display / query-string form for a source weight (drops trailing zeros). */
export function formatSourceWeight(v: number): string {
  return Number(v.toFixed(4)).toString();
}

export function isAudioFeatureAxisId(tag: string): boolean {
  return _LIBROSA_FEATURE_SET.has(tag);
}

const COLOR_MODES_LOOKUP = new Set<string>(COLOR_MODES);

/** Read a persisted colour mode, falling back to the legacy cluster boolean. */
function _migrateColorMode(raw: unknown, legacyCluster?: unknown): ColorMode {
  if (typeof raw === "string" && COLOR_MODES_LOOKUP.has(raw)) {
    return raw as ColorMode;
  }
  return Boolean(legacyCluster) ? "cluster" : "folder";
}

/**
 * Read the per-variable bloom ranges. A legacy scalar (the old shared
 * ``bloomRange`` or the older visual ``bloomAmount``) seeds every slot; a stored
 * record overrides slot by slot. A stored 0 is a real range (exact class), so only
 * a missing or non-numeric value falls back to the default.
 */
function _migrateBloomRanges(
  raw: unknown,
  legacy: unknown,
): Record<BloomRangeKey, number> {
  const out = Object.fromEntries(
    BLOOM_RANGE_KEYS.map((k) => [k, DEFAULT_BLOOM_RANGE]),
  ) as Record<BloomRangeKey, number>;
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

function _migrateLensPresets(raw: unknown): LensPreset[] {
  if (!Array.isArray(raw)) return [];
  const out: LensPreset[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const p = item as Record<string, unknown>;
    if (typeof p.id !== "string" || typeof p.name !== "string") continue;
    out.push({
      id: p.id,
      name: p.name,
      // A legacy base lens (combined / maest / supervised) resolves to the genre
      // map, matching the scope-lens migration: the genre map replaced those maps.
      baseLens: legacyToGenreLensId(
        typeof p.baseLens === "string" ? p.baseLens : "combined",
      ),
      weights: _migrateClusterWeights(p.weights),
      colorMode: _migrateColorMode(p.colorMode, p.colorByCluster),
      clusterResolution:
        typeof p.clusterResolution === "number" && p.clusterResolution > 0
          ? p.clusterResolution
          : 1.5,
    });
  }
  return out;
}

/** Left-sidebar view tabs, in tab-strip order. */
export const SIDEBAR_TABS = ["search", "folders", "clusters"] as const;
export type SidebarTab = (typeof SIDEBAR_TABS)[number];

/**
 * One cluster in the cross-resolution hierarchy. Finer partitions are
 * independent Leiden cuts, so the link is the coarser cluster with the largest
 * overlap (``overlap`` tracks shared with the parent, <= ``size``).
 */
export interface ClusterTreeNode {
  resolution: number;
  cluster: number;
  /** Full, unique label for this cluster at its resolution. */
  name: string;
  /** Tree-local label with ancestor labels omitted; falls back to ``name``. */
  display_name?: string;
  size: number;
  overlap: number;
  children: ClusterTreeNode[];
}

/** Hover-preview audition section; cycled with **W** and highlighted in the tooltip. */
export type PreviewSection = "intro" | "drop" | "break";

/**
 * A list-like navigation element under the pointer: a folder row, a cluster row, a
 * card chip (key / BPM), or an overlay row whose class is a set of tracks (a bloom
 * cluster of BPMs / keys). One concept so the glow, **s**, **h**, **f** (select) and
 * **Shift+s** (exclude) affordances behave the same wherever the element is rendered.
 * See `design-patterns.md` → *Navigation targets*.
 */
export type HoverTarget =
  | { kind: "folder"; prefix: string }
  | { kind: "cluster"; id: number; resolution?: number }
  | { kind: "key"; value: string }
  | { kind: "bpm"; value: number }
  | { kind: "track"; path: string }
  /** An explicit path set (a bloom cluster); `color` tints the halo. */
  | { kind: "paths"; paths: string[]; color?: string; label?: string };

/** BPM window that counts as "the same tempo" for the BPM chip's hover target. */
export const BPM_MATCH_TOLERANCE = 2;

/** Shared empty fallback for a cluster level that has no assignment map. */
const EMPTY_CLUSTER_MAP: Map<string, number> = new Map();

/**
 * The class a Solo / Excluded chip filtered with, ready to render as a chip pill:
 * a folder path in its colour family, a cluster or key/BPM in its lens colour, or a
 * bare track / path set. ``title`` carries the elaboration the short value drops
 * (a full multi-folder list, a widened bloom range).
 */
export interface RuleChip {
  value: string;
  icon?: "folder" | "tag";
  colors?: string[];
  title?: string;
  /** Render a slash-separated cluster term in a weaker font weight. */
  splitValue?: boolean;
}

/**
 * Kinds of **active view modifier**: a reversible change to what the canvas
 * shows. Each kind is one chip in the corner stack; the chip's × and **Esc**
 * undo it. See `design-patterns.md` → *Active view modifiers*.
 */
export const VIEW_MODIFIER_KINDS = [
  "search",
  "proximity",
  "scope",
  "exclusions",
  "filters",
  "external",
] as const;
export type ViewModifierKind = (typeof VIEW_MODIFIER_KINDS)[number];

/**
 * One active view modifier. Session-only: the stack resets on reload, like the
 * exclusions and the scope it describes.
 */
export interface ViewModifier {
  id: string;
  kind: ViewModifierKind;
  /** Chip title, e.g. the query, `"42 hidden"`, or `"3 filters"`. */
  label: string;
  /** Optional secondary readout, e.g. `"nearest 40%"`. */
  detail?: string;
  /** Slider position 0–100 for a `proximity` chip. */
  value?: number;
  /** Active min/max (0–1 model units) for a `filters` chip's inline range control. */
  range?: [number, number];
  /** Toggle state for an `external` chip (refit with external). */
  checked?: boolean;
  /**
   * A chip with no × — a permanent view filter (the external toggle) that Esc and
   * a direct close must leave in place.
   */
  permanent?: boolean;
  /**
   * An exclusions chip's action glyph (◉ solo / ⊘ excluded), shown before the rule
   * readout that replaces the label.
   */
  glyph?: string;
  /** The rule the chip filtered with, rendered in place of the plain label. */
  rule?: RuleChip;
}

/**
 * One active view rule: a view modifier that may also filter visibility. A rule
 * without ``matches`` (a search fade, a scope re-layout) only changes what the
 * canvas draws; one with it also decides whether a track is shown. ``matches``
 * returns true to *keep* the track. See `design-patterns.md` → *Active view
 * modifiers*.
 */
export interface ViewRule extends ViewModifier {
  matches?(track: Track): boolean;
}

export interface Viewport {
  ox: number;
  oy: number;
  zoom: number;
}

/** Sphere centre in cube coordinates: the billboard anchor of a scope member's flat layout. */
export interface Billboard {
  cx: number;
  cy: number;
  cz: number;
}

/** A world position in the unit cube: 2-D or, with ``z``, the 3-D orbit input. */
export interface MapPos {
  x: number;
  y: number;
  z?: number;
  /**
   * Set on a sphere-scope member's flat layout position: it is drawn facing the
   * camera at this sphere centre (x,y are world offsets around (cx,cy)), not as
   * a cube position.
   */
  billboard?: Billboard;
  /**
   * In-flight move between two frames: the position `from` (another frame) is
   * blended into this one in VIEW space, weight `mix` (1 = entirely `from`,
   * 0 = entirely this position). Only ever set on animation overlay entries,
   * never persisted in scopePositions.
   */
  from?: MapPos;
  mix?: number;
}

/**
 * Client-side 3-D orbit view option (persisted). ``on`` arms the mode; the
 * projection and deterministic lenses stay 2-D regardless — see ``is3d``.
 * ``persp`` is the perspective strength (0 = orthographic), tunable live.
 */
export interface View3D extends Orbit {
  on: boolean;
  persp: number;
}

/** A region on the canvas whose tracks are re-laid-out by another lens. */
export interface Scope {
  /**
   * Region shape: a circle (X + scroll) or an axis-aligned box (X + drag) in the 2-D
   * map; a sphere in the 3-D view (the one shape that keeps its membership under
   * orbit).
   */
  shape: "circle" | "box" | "sphere";
  /** Centre in world coordinates. */
  cx: number;
  cy: number;
  /** Sphere centre depth in cube coordinates (sphere only; default 0.5). */
  cz?: number;
  /** Circle / sphere radius in world units (a box uses ``rx``/``ry`` instead). */
  r: number;
  /** Box half-width in world units (box only). */
  rx?: number;
  /** Box half-height in world units (box only). */
  ry?: number;
  /** Lens the in-scope tracks are laid out by. */
  lensId: string;
  /**
   * Explicit track membership for a selection/lasso scope: only these paths
   * belong to the scope even if other tracks' outer positions fall inside the
   * fitted bounding region. Session-only; absent = geometric membership.
   */
  members?: ReadonlySet<string>;
}

/** Half-width / half-height of a scope's region, in world units. */
export function scopeHalfExtents(scope: Scope): { hw: number; hh: number } {
  if (scope.shape === "box")
    return { hw: scope.rx ?? scope.r, hh: scope.ry ?? scope.r };
  return { hw: scope.r, hh: scope.r };
}

/**
 * True when a world position falls inside the scope's region.
 *
 * This is the single membership test: the coordinator uses it to pick the in-scope
 * set and the canvas uses it to hide in-region tracks the scope lens cannot place.
 * A circle/box lives in the flat map, so the canvas must draw its (possibly
 * non-circular) screen image — see ``CanvasView._drawScope``. A sphere is tested in
 * cube coordinates (``wz`` defaults to the centre plane), so orbiting never changes
 * its members.
 */
export function scopeContains(
  scope: Scope,
  wx: number,
  wy: number,
  wz = 0.5,
): boolean {
  if (scope.shape === "box") {
    const { hw, hh } = scopeHalfExtents(scope);
    return Math.abs(wx - scope.cx) <= hw && Math.abs(wy - scope.cy) <= hh;
  }
  if (scope.shape === "sphere") {
    const dx = wx - scope.cx;
    const dy = wy - scope.cy;
    const dz = wz - (scope.cz ?? 0.5);
    return dx * dx + dy * dy + dz * dz <= scope.r * scope.r;
  }
  const dx = wx - scope.cx;
  const dy = wy - scope.cy;
  return dx * dx + dy * dy <= scope.r * scope.r;
}

const LS_KEY = "trackspace";

// ─── Minimal event bus ───────────────────────────────────────
type EventCallback = (...args: unknown[]) => void;

class EventBus {
  private _h: Record<string, EventCallback[]> = {};

  on(e: string, fn: EventCallback): void {
    (this._h[e] ??= []).push(fn);
  }

  off(e: string, fn: EventCallback): void {
    const a = this._h[e];
    if (a) this._h[e] = a.filter((f) => f !== fn);
  }

  emit(e: string, ...a: unknown[]): void {
    for (const fn of this._h[e] ?? []) fn(...a);
  }
}

// ─── Hover preview volume ─────────────────────────────────────

/** Default hover-preview slider position. Moderate, not full scale. */
export const DEFAULT_PREVIEW_VOLUME = 0.8;

/**
 * Slider position → audio gain, with a perceptual taper: half the slider is a
 * quarter of full scale. A linear 0–1 mapping puts almost all of the usable range
 * in the top few pixels, so the preview jumps from inaudible to deafening.
 */
export function previewGain(volume: number): number {
  const v = clamp01(volume);
  return v * v;
}

// ─── External-track rendering ─────────────────────────────────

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

// ─── Inspector result count ──────────────────────────────────

/** Bounds for the user-tunable inspector `k` (shared by similar + describe). */
export const INSPECT_K_MIN = 1;
export const INSPECT_K_MAX = 20;
export const DEFAULT_INSPECT_K = 5;

/** Clamp a persisted/requested inspector `k`; missing/invalid → default. */
export function normalizeInspectK(value: unknown): number {
  const n =
    typeof value === "number"
      ? value
      : typeof value === "string" && value.trim() !== ""
        ? Number(value)
        : NaN;
  if (!Number.isFinite(n)) return DEFAULT_INSPECT_K;
  return Math.min(INSPECT_K_MAX, Math.max(INSPECT_K_MIN, Math.round(n)));
}

// ─── Describe phrases ────────────────────────────────────────

/** Max user-added description phrases (matches the server's validation bound). */
export const MAX_DESCRIBE_PHRASES = 32;
/** Max characters in one user-added description phrase. */
export const MAX_DESCRIBE_PHRASE_LEN = 80;

/** Trim, bound and case-insensitively dedupe stored/user description phrases. */
export function normalizeDescribePhrases(values: unknown): string[] {
  if (!Array.isArray(values)) return [];
  const out: string[] = [];
  const seen = new Set<string>();
  for (const raw of values) {
    if (typeof raw !== "string") continue;
    const text = raw.trim();
    if (!text || text.length > MAX_DESCRIBE_PHRASE_LEN) continue;
    const key = text.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(text);
    if (out.length >= MAX_DESCRIBE_PHRASES) break;
  }
  return out;
}

// ─── Model ───────────────────────────────────────────────────
/** Plain Set whose mutators report changes via a callback (kept non-enumerable). */
function trackedSelection(value: Iterable<string>, onChange: () => void): Set<string> {
  const set = new Set(value);
  const add = set.add.bind(set);
  const remove = set.delete.bind(set);
  const clear = set.clear.bind(set);
  Object.defineProperties(set, {
    add: {
      value(path: string) {
        if (!set.has(path)) {
          add(path);
          onChange();
        }
        return set;
      },
    },
    delete: {
      value(path: string) {
        const removed = remove(path);
        if (removed) onChange();
        return removed;
      },
    },
    clear: {
      value() {
        if (set.size > 0) {
          clear();
          onChange();
        }
      },
    },
  });
  return set;
}

export class Model extends EventBus {
  /** Bumped on every emitted model event, for cheap derived-state caches. */
  revision = 0;
  allTracks: Track[] = [];

  emit(e: string, ...a: unknown[]): void {
    this.revision++;
    super.emit(e, ...a);
  }
  /**
   * True while the read-only layout-evaluation gallery is active
   * (``?layout_eval=1``). Session-only, never persisted. Forces the view into the
   * embedding map and lets the canvas suppress lens chrome that would not make
   * sense for precomputed maps.
   */
  evalMode = false;
  /**
   * Server read-only mode: true when this page was served by the read-only
   * user port, false on the writable local admin port. Fixed per server; loaded
   * from `/api/settings/read-only` and never persisted in localStorage.
   */
  readOnly = false;
  /**
   * When set (eval gallery), the only paths eligible for the view: the artifact's
   * own paths that exist in the loaded library. Non-artifact library tracks are
   * filtered out so the eval universe is exactly the map's tracks.
   */
  evalUniverse: Set<string> | null = null;
  /**
   * Dimensionality of the layout-evaluation artifact on screen. Session-only,
   * defaults to 2 and resets when eval mode ends; it never touches the persisted
   * production ``view3d`` option.
   */
  evalDims: EvalDims = 2;
  /**
   * Sidebar focus: highlighted tree row and default parent for “+ Folder”.
   * Does **not** filter the canvas — the full loaded library is always in scope
   * (only per-session hides apply). Persisted as ``folder`` in localStorage.
   */
  folder = "";
  recursive = true;
  filterRanges: Record<string, [number, number]> = {};
  private _selectionVersion = 0;
  private _selected: Set<string> = trackedSelection(new Set(), () => {
    this._selectionVersion++;
  });
  get selected(): Set<string> {
    return this._selected;
  }
  set selected(value: Set<string>) {
    this._selected = trackedSelection(value, () => {
      this._selectionVersion++;
    });
    this._selectionVersion++;
  }
  /** Bumped on every selection mutation; lets listeners skip work when unchanged. */
  get selectionVersion(): number {
    return this._selectionVersion;
  }
  hoverPreview = false;
  /** Hover preview slider position [0, 1]; the audio gain is ``previewGain(this)``. */
  previewVolume = DEFAULT_PREVIEW_VOLUME;
  /**
   * Track currently being auditioned by the hover preview (in-memory only).
   * With ``previewSection`` it drives the tooltip chip highlight.
   */
  previewTrackPath: string | null = null;
  /** Section the hover preview is auditioning; ``null`` while not previewing. */
  previewSection: PreviewSection | null = null;
  /** Playback position of the hover preview, in seconds (in-memory only). */
  previewTime = 0;
  /** Duration of the auditioned track, in seconds; ``0`` until metadata loads. */
  previewDuration = 0;
  /** True while the preview audio element is playing (in-memory only). */
  previewPlaying = false;
  /** True while the current preview is still loading/buffering audio. */
  previewBuffering = false;
  vp: Viewport = { ox: 0, oy: 0, zoom: 1 };
  /**
   * Client-side 3-D orbit view option; persisted. Only a projection lens with
   * this on is actually 3-D — see ``is3d``.
   */
  view3d: View3D = {
    on: false,
    yaw: 0.6,
    pitch: 0.35,
    persp: DEFAULT_PERSPECTIVE,
  };
  /**
   * Camera blend 0..1 for the 2-D↔3-D transition: 0 = head-on orthographic,
   * 1 = the full orbit + perspective. Transient, never persisted: ``loadLS``
   * snaps it to ``view3d.on`` so a reload does not re-tween. The canvas renders
   * 3-D while ``shows3d`` is true, so the collapse tween keeps drawing the
   * rotated view until it lands back on head-on.
   */
  view3dBlend = 0;
  /**
   * Client-side rendering effects (View options → Rendering). Persisted.
   * Motion shutter exposure in ms (0 disables blur), sweep cap in px, opacity of
   * external-root dots, and the 3-D cel-shading sun/terminator tunables.
   */
  motionExposureMs = MOTION_EXPOSURE_MS;
  motionMaxPx = MOTION_MAX_PX;
  externalOpacity = DEFAULT_EXTERNAL_OPACITY;
  /** Hue-contrast multiplier for cluster/folder colour families; persisted. */
  colorContrast = DEFAULT_COLOR_CONTRAST;
  /** 3-D cel-shading state fed to the point shader; persisted. */
  shading: ShadingTune = { ...DEFAULT_SHADING };

  /**
   * Active lens id (built-in or preset). Every built-in is an embedding-space
   * lens. See `lib/lenses.ts`.
   */
  private _lensId = "genre_full";
  /** User presets: a base lens plus saved display options. Persisted. */
  lensPresets: LensPreset[] = [];

  /**
   * True when the server opted into the ``genre_full`` blocks (``--enable-genre-full``),
   * learned from ``/api/embeddings/status``. Gates the genre_full lens: when false
   * the built-in lens set (cycle + tabber) is exactly the pre-recipe one.
   */
  genreFullEnabled = false;

  /**
   * Per-dimensionality openTSNE iteration-budget overrides, keyed by ``d2``/``d3``.
   * Every embedding-map lens shares the budget for its dimensionality: a budget
   * chosen on the 2-D Genre map is shared by all other 2-D map lenses, and 3-D
   * keeps its own separate budget. Missing entries use the default Balanced
   * 250/150 profile. Sent as ``tsne_n_iter`` / ``tsne_early_exaggeration_iter``
   * when set (the default profile is sent explicitly so the request matches the
   * server's recipe default).
   */
  tsneIteration: Record<string, { nIter: number | null; early: number | null }> = {};

  /** Map layout mode. ``hierarchical`` (the k-means cluster-tree layout) is the
   *  production default; ``tsne`` keeps the flat multilevel chain as an opt-in. */
  layoutMode: "hierarchical" | "tsne" = "hierarchical";

  /** Explicit final-fit perplexity override; ``null`` uses the server recipe
   *  rule (default 75 for the main map, 8 for scope refinement). */
  perplexity: number | null = null;

  /** Projection processing knobs (View options → Advanced → Projection tuning).
   *  Stored as the complete struct; the query sends only deviations from the
   *  production defaults so the default URL and cache keys stay stable. */
  projectionTuning: ProjectionTuning = { ...DEFAULT_PROJECTION_TUNING };

  /** Calibrated semantic contrasts the backend exposes for the Mood axes lens. */
  moodAxisOptions: MoodAxisOption[] = [];
  /**
   * User-added AllMusicCaps description phrases (any language/dialect), ranked
   * alongside the built-in bank and library cluster labels. Persisted.
   */
  describePhrases: string[] = [];
  /** Rows requested for the inspector's similar rankings and Describe phrases. Persisted. */
  inspectK = DEFAULT_INSPECT_K;
  /** Selected positive-pole ids for the Mood axes x (horizontal) and y (vertical). */
  moodXAxis = "melancholic";
  moodYAxis = "loungy";
  /** Rank-spread the visible tracks across both Mood axes (and show distorted scale). */
  moodSpread = false;
  /** Currently displayed spread coordinates (visible Mood tracks, rank-normalised). */
  moodSpreadPositions: Map<string, { x: number; y: number }> = new Map();
  /** Current normalized tick positions for the 0/25/50/75/100% reference scale. */
  moodSpreadTicks: { x: number[]; y: number[] } = { x: [], y: [] };

  get lensId(): string {
    return this._lensId;
  }

  set lensId(id: string) {
    this._lensId = musicalLensId(id);
  }

  /**
   * True when the canvas should draw the 3-D orbit view: the client-side toggle
   * is on, the eval gallery is not active, and the lens is a projection lens
   * (only those have a z axis — deterministic lenses and the eval gallery stay
   * 2-D).
   */
  get is3d(): boolean {
    if (this.evalMode) return this.evalDims === 3;
    return (
      this.view3d.on &&
      this.lens().kind === "projection"
    );
  }

  /**
   * True while the canvas renders the 3-D view. Same gate as ``is3d`` but the
   * *mode* flag is replaced by "armed or still blending": true while the 2-D↔3-D
   * camera tween is mid-flight (``view3dBlend > 0``), so the collapse tween
   * keeps drawing the rotated view until it reaches head-on. ``is3d`` stays the
   * *mode* gate (query string, interactions, scope rules); this is the
   * *rendering* gate.
   */
  get shows3d(): boolean {
    if (this.evalMode) return this.evalDims === 3 || this.view3dBlend > 0;
    return (
      (this.view3d.on || this.view3dBlend > 0) &&
      this.lens().kind === "projection"
    );
  }

  /** The active lens, resolving a preset id to its base lens. */
  lens(): Lens {
    const preset = this.lensPresets.find((p) => p.id === this._lensId);
    return getLens(preset ? preset.baseLens : this._lensId);
  }

  /** Next built-in lens id for the **E** cycle. */
  nextLens(): string {
    const preset = this.lensPresets.find((p) => p.id === this._lensId);
    return nextLensId(
      this._lensId,
      preset?.baseLens,
      availableLenses(this.genreFullEnabled),
    );
  }

  /** Previous built-in lens id for the **Shift+E** cycle. */
  prevLens(): string {
    const preset = this.lensPresets.find((p) => p.id === this._lensId);
    return prevLensId(
      this._lensId,
      preset?.baseLens,
      availableLenses(this.genreFullEnabled),
    );
  }

  /** Built-in lens the active view is based on: a preset's base, else the lens id. */
  activeBaseLensId(): string {
    const preset = this.lensPresets.find((p) => p.id === this._lensId);
    return preset?.baseLens ?? this._lensId;
  }

  /** Per-dimensionality key for a budget override: ``d2``/``d3``. */
  static tsneIterationKey(dims: 2 | 3): string {
    return `d${dims}`;
  }

  /** Default openTSNE budget (the Balanced profile), shared by 2-D and 3-D. */
  static readonly DEFAULT_TSNE_ITERATION = { nIter: 250, early: 150 } as const;
  static readonly DEFAULT_LAYOUT_MODE = "hierarchical" as const;
  static readonly DEFAULT_PERPLEXITY = 75;
  static readonly PERPLEXITY_MIN = 2;
  static readonly PERPLEXITY_MAX = 100;

  /** Active map layout mode. */
  layoutModeFor(): "hierarchical" | "tsne" {
    return this.layoutMode;
  }

  setLayoutModeForActiveView(mode: "hierarchical" | "tsne"): void {
    this.layoutMode = mode === "tsne" ? "tsne" : "hierarchical";
  }

  /** Explicit final perplexity, or null when the server rule is in effect. */
  perplexityFor(): number | null {
    return this.perplexity;
  }

  setPerplexityForActiveView(value: number | null): void {
    if (value === null || value === Model.DEFAULT_PERPLEXITY) {
      this.perplexity = null;
    } else {
      this.perplexity = value;
    }
  }

  /** Replace the stored projection tuning vector (sanitized into bounds). */
  setProjectionTuningForActiveView(tuning: ProjectionTuning): void {
    this.projectionTuning = sanitizeProjectionTuning(tuning);
  }

  /** The active dimensionality's openTSNE budget, defaulting to Balanced
   *  250/150. Shared by every embedding-map lens of that dimensionality. The
   *  per-dimensionality lookup is hidden here so the projection query and the
   *  iteration control read one seam. */
  tsneIterationFor(): { nIter: number | null; early: number | null } {
    return (
      this.tsneIteration[Model.tsneIterationKey(this.is3d ? 3 : 2)] ?? {
        ...Model.DEFAULT_TSNE_ITERATION,
      }
    );
  }

  /** Persist a budget override for the *active* dimensionality (``d2``/``d3``),
   *  shared by all embedding-map lenses of that dimensionality. ``null``/``null``
   *  or the default Balanced profile clears the entry. The coordinator owns when
   *  to save/refetch; this only mutates the stored per-dimensionality value. */
  setTsneIterationForActiveView(nIter: number | null, early: number | null): void {
    const key = Model.tsneIterationKey(this.is3d ? 3 : 2);
    const d = Model.DEFAULT_TSNE_ITERATION;
    if (
      (nIter === null && early === null) ||
      (nIter === d.nIter && early === d.early)
    ) {
      delete this.tsneIteration[key];
    } else {
      this.tsneIteration[key] = { nIter, early };
    }
  }

  /** The default map lens: genre when enabled, else legacy combined. */
  defaultMapLensId(): string {
    return defaultMapLensId(this.genreFullEnabled);
  }

  /** Apply a saved preset: base lens plus its captured display options. */
  applyLensPreset(p: LensPreset): void {
    this._lensId = p.id;
    this.clusterWeights = { ...DEFAULT_CLUSTER_WEIGHTS, ...p.weights };
    this.colorMode = p.colorMode;
    this.clusterResolution = p.clusterResolution;
    this.emit("change");
  }

  /** Capture the current lens + display options as a new preset. */
  addLensPreset(name: string): LensPreset {
    const preset: LensPreset = {
      id: `preset:${Date.now().toString(36)}`,
      name,
      baseLens: this.lens().id,
      weights: { ...this.clusterWeights },
      colorMode: this.colorMode,
      clusterResolution: this.clusterResolution,
    };
    this.lensPresets = [...this.lensPresets, preset];
    this._lensId = preset.id;
    return preset;
  }

  deleteLensPreset(id: string): void {
    this.lensPresets = this.lensPresets.filter((p) => p.id !== id);
    if (this._lensId === id) this._lensId = this.defaultMapLensId();
  }

  embeddingPositions: Map<string, MapPos> = new Map();
  embeddingsReady = false;
  embeddingsGenerating = false;
  projectionPending = false;
  /**
   * Query string of the layout request currently in flight. ``layout_progress``
   * events echo their request's query, so a phase from an older overlapping
   * request is ignored instead of overwriting the newer one's progress.
   */
  pendingProjectionQuery: string | null = null;
  /** When the in-flight layout request started (ms), for an elapsed readout. */
  projectionStartedAt: number | null = null;
  /**
   * In-flight phase of a layout request, streamed on `/api/embeddings/stream`.
   * The layout is a plain request rather than a queued job, so it carries its own
   * phase here instead of riding `queueStatus`.
   */
  layoutProgress: { phase: string; done: number; total: number } | null = null;
  /**
   * In-flight phase of the folder colour anchors build, streamed on
   * `/api/jobs/stream` as ``colors_progress``. Like the layout it is a plain
   * background computation rather than a queued job, so it carries its own phase
   * instead of riding `queueStatus`.
   */
  colorsProgress: { phase: string; done: number; total: number } | null = null;
  /** True while the required models are not ready yet (embedding mode waits on `_pollModelReady`). */
  embeddingModelsLoading = false;
  /**
   * Active scope: a circle or box (world coordinates) whose tracks are re-laid-out
   * by ``lensId``. ``scopePositions`` holds only the in-scope tracks' scope-lens
   * positions, so membership is "has a scope position".
   */
  scope: Scope | null = null;
  scopePositions: Map<string, MapPos> = new Map();
  /** True while a semantic scope's subset refinement layout is in flight. */
  scopeRefining = false;
  /**
   * True during an active X+scroll scope resize (cleared shortly after the
   * gesture settles). The canvas skips the expensive frosted-glass blur while
   * the sphere is being dragged so the outline and dots stay responsive.
   */
  scopeResizing = false;
  /** Lens a newly drawn scope starts on; persisted so the last choice sticks. */
  scopeLensId = "camelot";
  libraryLoadProgress: {
    done: number;
    total: number;
    lastPath?: string;
    lastTitle?: string;
  } | null = null;

  /* ── Analysis queue ─────────────────────────────────────────
   * Mirrors ``/api/jobs/status``. Counts come from SQL aggregates on the
   * server, so they stay correct across restarts — the UI never has to
   * reconstruct progress from a stream of events it may have missed.
   */
  queueStatus: QueueStatus | null = null;

  /**
   * Active/recent folder upload, folded into the unified progress view. Lives
   * outside library-scoped state because an upload can keep running while the
   * user browses another library.
   */
  uploadProgress: UploadProgressView | null = null;

  /* ── Clustering ─────────────────────────────────────────────
   * ``clusterAssignments`` maps track path → cluster id at the currently
   * selected resolution; ``clusterNames`` labels those ids.
   */
  clusterAssignments: Map<string, number> = new Map();
  clusterNames: Map<number, string> = new Map();
  clusterSizes: Map<number, number> = new Map();
  /** Cluster id → member path closest to that cluster's centroid. */
  clusterCentroidPaths: Map<number, string> = new Map();
  /** Per-resolution snapshots, so hover/selection works at every depth. */
  clusterLevelAssignments: Map<number, Map<string, number>> = new Map();
  clusterLevelNames: Map<number, Map<number, string>> = new Map();
  clusterLevelSizes: Map<number, Map<number, number>> = new Map();
  clusterLevelCentroidPaths: Map<number, Map<number, string>> = new Map();
  /** Clusters nested across all resolutions (coarse roots → fine leaves). */
  clusterTree: ClusterTreeNode[] = [];
  /** Available Leiden resolutions (coarse → fine), from the server. */
  clusterResolutions: number[] = [];
  /** Currently displayed resolution; persisted. */
  clusterResolution = 1.5;
  /** How dots are coloured (folder, cluster, tempo, key); persisted. */
  colorMode: ColorMode = "folder";
  /**
   * Variable the selection-bloom cursor points at: hovering a dot blooms every
   * track that matches it on this variable. Independent of ``colorMode`` so the map
   * can be coloured by one variable while blooming by another; moved with **D** /
   * **Shift+D** across the colour tabs. Persisted.
   */
  selectionBloom: ColorMode = "folder";
  /**
   * Per-variable selection-bloom range [0,1]; **D + scroll** widens the range of
   * the cursor's current variable. Each variable keeps its own value so widening the
   * tempo bloom does not also widen the folder bloom; folder and predicted folder
   * share one slot. The meaning is per-variable (parent folders / ±BPM / ±key steps)
   * — see `lib/bloom.ts`. Persisted.
   */
  bloomRanges: Record<BloomRangeKey, number> = Object.fromEntries(
    BLOOM_RANGE_KEYS.map((k) => [k, DEFAULT_BLOOM_RANGE]),
  ) as Record<BloomRangeKey, number>;

  /** The bloom range for *mode* (default: the cursor's variable). */
  bloomRange(mode: ColorMode = this.selectionBloom): number {
    return this.bloomRanges[bloomRangeKey(mode)];
  }

  /** Set the bloom range for *mode* (default: the cursor's variable). */
  setBloomRange(value: number, mode: ColorMode = this.selectionBloom): void {
    this.bloomRanges[bloomRangeKey(mode)] = clamp01(value);
  }
  /**
   * Per-source weights for clustering and the layout; persisted. One vector drives
   * both pipelines so the map and cluster assignments describe the same space.
   * (The legacy Combined-map vector — only active when the server did not enable
   * the genre recipe.)
   */
  clusterWeights: Record<string, number> = { ...DEFAULT_CLUSTER_WEIGHTS };

  /* ── Genre map weights ──────────────────────────────────────
   * The genre_full recipe's tunable 8-key vector (logits / maest / layer-7 /
   * MERT / rhythm / clap / supervised). ``genreWeights`` is the *applied*,
   * persisted vector the map is currently fit at; ``genreDraft`` holds a live
   * slider draft that has only been *previewed* via the Jacobian and not yet
   * committed (null = no active draft). */
  genreWeights: Record<string, number> = { ...GENRE_FULL_WEIGHTS };
  /** Live slider draft, or null when the sliders match the applied vector. */
  genreDraft: Record<string, number> | null = null;
  /** True when the server enabled the MERT genre block. Derived from the status
   *  payload: the ``mert_l19`` coverage row is only reported when MERT is wired.
   *  Gates the MERT genre slider (a disabled block can never contribute). */
  mertEnabled = false;
  /** Per-source coverage from the last status poll, for genre-slider availability. */
  coverageSources: { id: string; done: number; pending: number }[] = [];
  clusterRevision: string | null = null;
  clustersAvailable = false;
  /**
   * Virtual folders the next head training run draws labels from; persisted.
   * Empty means every root (the server's default).
   */
  trainFolders: string[] = [];

  /* ── Predicted folders (folder head) ─────────────────────────
   * ``folderPredictions`` maps track path → the folder head's nearest learned
   * folder (a virtual path); ``folderPredictionMatches`` is the subset that also
   * clears its class's match floor. Fetched lazily the first time the "Predicted
   * folder" colour mode is selected, and invalidated when the head changes.
   */
  folderPredictions: Map<string, string> = new Map();
  folderPredictionMatches: Set<string> = new Set();
  folderPredictionsLoaded = false;
  folderPredictionsAvailable = false;
  /** True while the head's predictions are being fetched, for the status bar. */
  folderPredictionsLoading = false;
  /** Predicted-folder colour: confident matches only, or every nearest. Persisted. */
  headColorConfident = true;

  /* ── Track structure ────────────────────────────────────────
   * Coarse intro/drop/break timestamps, fetched lazily per path (the structure
   * stage backfills the cache in the background). Missing entries fall back to a
   * fixed preview position.
   */
  trackStructure: Map<string, TrackStructure> = new Map();

  /* ── Search match sections ─────────────────────────────────
   * Per path, the best-matching AllMusicCaps segment centre as a fraction of the track
   * duration, set by the current search. The hover preview seeks there instead of
   * the drop so a hit auditions the part that actually matched the query.
   */
  searchSections: Map<string, number> = new Map();

  /* ── Active view modifiers ─────────────────────────────────
   * The stack of reversible changes to what the canvas shows, oldest → newest.
   * **Esc** dismisses the newest; a chip's × dismisses one. Session-only, like
   * the exclusions and the scope a modifier may describe.
   */
  /**
   * Active view rules, oldest → newest. The chip stack the corner view renders;
   * the rules that carry a ``matches`` predicate are also what ``isVisible``
   * consults, so a filter chip and the visible set share one source.
   */
  viewRules: ViewRule[] = [];

  /** The descriptors the corner chip view renders (rules are modifiers + matcher). */
  get viewModifiers(): ViewModifier[] {
    return this.viewRules;
  }

  private _cache: Track[] | null = null;
  private _pathMap: Map<string, Track> | null = null;
  /**
   * Folder prefixes (and ``""``) that contain at least one visible track, derived
   * from ``tracks``. Cached because the folder tree asks "is this row excluded?"
   * once per row; scanning every track per row is O(rows × tracks) on each hover.
   */
  private _visibleTreePrefixes: Set<string> | null = null;

  /** Explicitly excluded by path (session-only; Alt+click / Shift+S). */
  hiddenPaths = new Set<string>();
  /**
   * Hidden by the distance-filter slider, tracked apart from ``hiddenPaths`` so
   * the Excluded chip counts only explicit exclusions and the two filters can be
   * dismissed independently. Session-only.
   */
  proximityHiddenPaths = new Set<string>();
  /** Hide every track in this folder and subfolders (normalised "", not "."). */
  hiddenFolderPrefixes = new Set<string>();
  /** Root ids whose role is "external" (not My library); from `/api/folders`. */
  externalRootIds = new Set<string>();
  /** Include external-root tracks in the view (persisted, default off). */
  showExternal = false;
  /**
   * Fit the projection with external-root tracks included (persisted, default
   * off). When off, showing externals keeps the library layout and places them
   * onto it by Nyström extension, so toggling visibility never moves the map.
   */
  externalInProjection = false;
  /** Active left-sidebar view tab (persisted). */
  sidebarTab: SidebarTab = "folders";

  /* ── Computed ──────────────────────────────────────────────── */

  /**
   * True when the track belongs to the current view scope. Under eval the
   * artifact universe is the authority: every artifact track is drawn, including
   * external-root tracks, and every non-artifact track is hidden — without
   * mutating ``showExternal``. Outside eval the normal external filter applies.
   */
  trackInViewUnion(t: Track): boolean {
    if (this.evalUniverse) return this.evalUniverse.has(t.path);
    return this.showExternal || !this.isExternalTrack(t);
  }

  /** True when *t* belongs to a root marked external (analysed, not My library). */
  isExternalTrack(t: Track): boolean {
    if (this.externalRootIds.size === 0) return false;
    const folder = t.folder ?? "";
    const slash = folder.indexOf("/");
    const rootId = slash >= 0 ? folder.slice(0, slash) : folder;
    return this.externalRootIds.has(rootId);
  }

  isExcludedTrack(t: Track): boolean {
    if (this.hiddenPaths.has(t.path)) return true;
    const tf = t.folder ?? "";
    for (const p of this.hiddenFolderPrefixes) {
      if (p === "") return true;
      if (tf === p || tf.startsWith(p + "/")) return true;
    }
    return false;
  }

  isTrackHidden(t: Track): boolean {
    return this.isExcludedTrack(t) || this.proximityHiddenPaths.has(t.path);
  }

  /**
   * True when the current view shows *t*: inside the view union, not excluded or
   * distance-filtered, and passing every active filter rule. The one predicate the
   * canvas and the fit/select paths share, so the chip stack and the visible set
   * cannot disagree.
   */
  isVisible(t: Track): boolean {
    if (!this.trackInViewUnion(t) || this.isTrackHidden(t)) return false;
    return this.passesViewRules(t);
  }

  /** The rule-filter part of `isVisible` for tracks already known to be in view. */
  passesViewRules(t: Track): boolean {
    if (!this.viewRules.length) return true;
    for (const r of this.viewRules) {
      if (!r.matches) continue;
      if (!r.matches(t)) return false;
    }
    return true;
  }

  /** True while any track or folder subtree is excluded from the current view. */
  get hasExclusions(): boolean {
    return this.hiddenPaths.size > 0 || this.hiddenFolderPrefixes.size > 0;
  }

  /** Visible tracks under ``prefix`` (``""`` or ``"a/b"``), respecting view union + hides. */
  hasVisibleTracksUnderTreePrefix(treePrefix: string): boolean {
    return this.visibleTreePrefixes().has(treePrefix);
  }

  /**
   * Every folder prefix (and ``""``) with at least one visible track under it, in one
   * pass over the tracks. The folder tree tests each rendered row against this set
   * rather than rescanning the library per row.
   */
  visibleTreePrefixes(): Set<string> {
    if (this._visibleTreePrefixes) return this._visibleTreePrefixes;
    const prefixes = new Set<string>();
    for (const t of this.allTracks) {
      if (!this.trackInViewUnion(t) || this.isTrackHidden(t)) continue;
      prefixes.add("");
      const folder = t.folder ?? "";
      const parts = folder.split("/");
      for (let i = 1; i <= parts.length; i++) {
        prefixes.add(parts.slice(0, i).join("/"));
      }
    }
    this._visibleTreePrefixes = prefixes;
    return prefixes;
  }

  get tracks(): Track[] {
    if (this._cache) return this._cache;
    const result = this.allTracks.filter((t) => {
      if (!this.trackInViewUnion(t) || this.isTrackHidden(t)) return false;
      return true;
    });
    this._cache = result;
    return result;
  }

  axisDisplayName(axis: string): string {
    return _LIBROSA_AXIS_DISPLAY[axis] ?? axis;
  }

  private _audioFeatureScalar(track: Track, axis: string): number | undefined {
    if (!isAudioFeatureAxisId(axis)) return undefined;
    if (axis === "tempo") return trackTempoNorm(track) ?? undefined;
    if (axis === "key" || axis === "mode") return trackKey(track).geometry?.[axis];
    const row = track.audio_features;
    if (!row) return undefined;
    const k = axis as keyof TrackAudioFeatures;
    const v = row[k];
    return typeof v === "number" ? v : undefined;
  }

  trackByPath(path: string): Track | undefined {
    if (!this._pathMap) {
      this._pathMap = new Map();
      for (const t of this.allTracks) this._pathMap.set(t.path, t);
    }
    return this._pathMap.get(path);
  }

  /** True when *track*'s feature-axis value is inside its active filter range. */
  passesFilterTag(track: Track, tag: string): boolean {
    const r = this.filterRanges[tag];
    if (!r) return true;
    if (!isAudioFeatureAxisId(tag)) return true;
    const [lo, hi] = r;
    const v = this._audioFeatureScalar(track, tag);
    if (v === undefined) return true;
    return v >= lo && v <= hi;
  }

  passesFilter(track: Track): boolean {
    for (const tag of Object.keys(this.filterRanges)) {
      if (!this.passesFilterTag(track, tag)) return false;
    }
    return true;
  }

  /* ── Internal ─────────────────────────────────────────────── */

  /** Invalidates library summaries even when tracks are changed in place. */
  private _libraryVersion = 0;
  get libraryVersion(): number {
    return this._libraryVersion;
  }

  /** Bumped whenever the visible track set changes (hides, view scope, reload). */
  private _viewVersion = 0;
  get viewVersion(): number {
    return this._viewVersion;
  }

  private _dirty(): void {
    this._libraryVersion++;
    this._invalidateView();
    this._pathMap = null;
  }

  /** Drop the view-derived caches (visible track list + visible folder prefixes). */
  private _invalidateView(): void {
    this._viewVersion++;
    this._cache = null;
    this._visibleTreePrefixes = null;
  }

  private _hasAnyVisibleInViewUnion(): boolean {
    for (const t of this.allTracks) {
      if (this.trackInViewUnion(t) && !this.isTrackHidden(t)) return true;
    }
    return false;
  }

  /** If every track in the view union is excluded, clear all exclusions (avoid a blank canvas). */
  private _clearExclusionsIfNoneVisible(): void {
    if (this._hasAnyVisibleInViewUnion()) return;
    if (!this.hasExclusions) return;
    this.hiddenPaths.clear();
    this.hiddenFolderPrefixes.clear();
  }

  /* ── Mutators ─────────────────────────────────────────────── */

  /** Enter/leave the read-only layout-evaluation gallery (session-only). */
  setEvalMode(on: boolean): void {
    if (this.evalMode === on) return;
    this.evalMode = on;
    this.evalDims = 2;
    // Production blend state is persisted through `view3d.on`; an eval session's
    // blend is transient, so leaving must not leave the production camera 3-D.
    this.view3dBlend = this.view3d.on ? 1 : 0;
    // Deliberately does NOT touch `_lensId`: the view-mode getter reports the
    // embedding map while eval is on, so a mid-eval `saveLS` still persists the
    // user's normal lens rather than overwriting it.
    this._invalidateView();
    this.emit("change");
  }

  /** Commit the eval artifact dimensionality (after its positions applied). */
  setEvalDims(dims: EvalDims): void {
    if (this.evalDims === dims) return;
    this.evalDims = dims;
    this._invalidateView();
    this.emit("change");
  }

  /**
   * Restrict the eval-view universe to *paths* (the artifact paths present in the
   * loaded library), or clear the restriction with ``null``. Invalidates the view.
   */
  setEvalUniverse(paths: Set<string> | null): void {
    this.evalUniverse = paths;
    this._invalidateView();
    this.emit("change");
  }

  setAllTracks(tracks: Track[]): void {
    this.allTracks = tracks;
    this._dirty();
    this.selected.clear();
    this.emit("change");
  }

  /**
   * Clear every library-scoped transient before switching to another library
   * in place (no page reload). Persistent view settings (lens, weights,
   * layout options, colour mode, folder-head training selection) stay; the
   * track set, selection, map positions, clusters, search sections, structure,
   * predictions, queue mirror and per-session filters/scopes/selection are
   * dropped so nothing from the previous library can leak into the new view.
   * The caller re-fetches folders/tracks/projection/clusters afterwards.
   */
  resetLibraryState(): void {
    this.allTracks = [];
    this._dirty();
    this.selected.clear();
    this.folder = "";
    this.scope = null;
    this.scopePositions = new Map();
    this.scopeRefining = false;
    this.scopeResizing = false;
    this.embeddingPositions = new Map();
    this.embeddingsReady = false;
    this.embeddingsGenerating = false;
    this.projectionPending = false;
    this.pendingProjectionQuery = null;
    this.projectionStartedAt = null;
    this.layoutProgress = null;
    this.colorsProgress = null;
    this.embeddingModelsLoading = false;
    this.queueStatus = null;
    this.clusterAssignments = new Map();
    this.clusterNames = new Map();
    this.clusterSizes = new Map();
    this.clusterCentroidPaths = new Map();
    this.clusterLevelAssignments = new Map();
    this.clusterLevelNames = new Map();
    this.clusterLevelSizes = new Map();
    this.clusterLevelCentroidPaths = new Map();
    this.clusterTree = [];
    this.clusterResolutions = [];
    this.clusterRevision = null;
    this.clustersAvailable = false;
    this.trackStructure = new Map();
    this.searchSections = new Map();
    this.folderPredictions = new Map();
    this.folderPredictionMatches = new Set();
    this.folderPredictionsLoaded = false;
    this.folderPredictionsAvailable = false;
    this.folderPredictionsLoading = false;
    this.hiddenPaths.clear();
    this.hiddenFolderPrefixes.clear();
    this.filterRanges = {};
    this.libraryLoadProgress = null;
    this.vp = { ox: 0, oy: 0, zoom: 1 };
    this.emit("change");
  }

  /** Append tracks without emitting "change" — caller controls when to redraw. */
  appendTracks(tracks: Track[]): void {
    for (const t of tracks) this.allTracks.push(t);
    this._dirty();
  }

  setRecursive(r: boolean): void {
    this.recursive = r;
    this._invalidateView();
    this.selected.clear();
    this.emit("change");
  }

  hidePaths(paths: Iterable<string>): void {
    this.hiddenPaths = new Set([...this.hiddenPaths, ...paths]);
    this._invalidateView();
    this._clearExclusionsIfNoneVisible();
    this.emit("change");
  }

  hideFolderTree(prefixNorm: string): void {
    this.hiddenFolderPrefixes.add(prefixNorm);
    this._invalidateView();
    this._clearExclusionsIfNoneVisible();
    this.emit("change");
  }

  /** Replace the external-root set (from `/api/folders`); no-op when unchanged. */
  setExternalRoots(ids: Iterable<string>): void {
    const next = new Set(ids);
    if (
      next.size === this.externalRootIds.size &&
      [...next].every((id) => this.externalRootIds.has(id))
    )
      return;
    this.externalRootIds = next;
    this._invalidateView();
    this._clearExclusionsIfNoneVisible();
    this.emit("change");
  }

  setShowExternal(show: boolean): void {
    if (this.showExternal === show) return;
    this.showExternal = show;
    this._invalidateView();
    this._clearExclusionsIfNoneVisible();
    this.emit("change");
  }

  setExternalInProjection(included: boolean): void {
    if (this.externalInProjection === included) return;
    this.externalInProjection = included;
    this.emit("change");
  }

  /** Hide every visible-until-now track that is not currently selected. */
  focusSelection(): void {
    this.focusPaths(this.selected);
  }

  /**
   * Hide every visible track whose path is not in *keep* (folder subtree, cluster
   * membership, or selection — all isolate actions reduce to a keep-set).
   */
  focusPaths(keep: ReadonlySet<string>): void {
    const add: string[] = [];
    for (const t of this.allTracks) {
      if (!this.trackInViewUnion(t) || this.isTrackHidden(t)) continue;
      if (keep.has(t.path)) continue;
      add.push(t.path);
    }
    this.hiddenPaths = new Set([...this.hiddenPaths, ...add]);
    this._invalidateView();
    this._clearExclusionsIfNoneVisible();
    this.emit("change");
  }

  /** True when some visible track lies outside *keep* (isolating would hide more). */
  hasVisibleTracksOutside(keep: ReadonlySet<string>): boolean {
    for (const t of this.allTracks) {
      if (!this.trackInViewUnion(t) || this.isTrackHidden(t)) continue;
      if (!keep.has(t.path)) return true;
    }
    return false;
  }

  /**
   * Neighbourhood-slider isolation: reveal what the previous slider step hid, then
   * hide every visible track outside *keep* — one update, so a drag stays smooth
   * (the alternative, `revealPaths` + `focusPaths`, emits "change" twice per step).
   * Returns the paths it hid, for the next step to reveal.
   */
  setProximityKeep(
    keep: ReadonlySet<string>,
    previouslyHidden: ReadonlySet<string>,
  ): Set<string> {
    const next = new Set(this.proximityHiddenPaths);
    for (const p of previouslyHidden) next.delete(p);
    const newlyHidden = new Set<string>();
    for (const t of this.allTracks) {
      if (!this.trackInViewUnion(t)) continue;
      if (keep.has(t.path)) continue;
      if (next.has(t.path)) continue;
      next.add(t.path);
      newlyHidden.add(t.path);
    }
    this.proximityHiddenPaths = next;
    this._invalidateView();
    this.emit("change");
    return newlyHidden;
  }

  /** Reveal every track the distance-filter slider hid (dismiss its chip). */
  clearProximityHidden(): void {
    if (this.proximityHiddenPaths.size === 0) return;
    this.proximityHiddenPaths = new Set();
    this._invalidateView();
    this.emit("change");
  }

  /** Every known track in *paths* is excluded (and at least one exists). */
  pathsFullyHidden(paths: Iterable<string>): boolean {
    let any = false;
    for (const p of paths) {
      const t = this.trackByPath(p);
      if (!t) continue;
      any = true;
      if (!this.isTrackHidden(t)) return false;
    }
    return any;
  }

  /** Track → cluster id map at *resolution* (falls back to the active level). */
  clusterAssignmentsAt(resolution: number): Map<string, number> {
    return (
      this.clusterLevelAssignments.get(resolution) ??
      (resolution === this.clusterResolution
        ? this.clusterAssignments
        : EMPTY_CLUSTER_MAP)
    );
  }

  /** Cluster label at *resolution*, falling back to the active level names. */
  clusterNameAt(resolution: number, id: number): string | undefined {
    const names = this.clusterLevelNames.get(resolution);
    return (
      names?.get(id) ??
      (resolution === this.clusterResolution
        ? this.clusterNames.get(id)
        : undefined)
    );
  }

  /** Centroid track path at *resolution*, falling back to the active level. */
  clusterCentroidPathAt(resolution: number, id: number): string | undefined {
    const centroids = this.clusterLevelCentroidPaths.get(resolution);
    return (
      centroids?.get(id) ??
      (resolution === this.clusterResolution
        ? this.clusterCentroidPaths.get(id)
        : undefined)
    );
  }

  /* ── Hover targets ────────────────────────────────────────── */

  /** Cached path sets for ``paths`` hover targets (membership is checked per point per frame). */
  private _hoverPathSets = new WeakMap<
    object,
    { paths: string[]; set: Set<string> }
  >();

  private _hoverPathSet(target: { paths: string[] }): Set<string> {
    const cached = this._hoverPathSets.get(target);
    if (cached && cached.paths === target.paths) return cached.set;
    const entry = { paths: target.paths, set: new Set(target.paths) };
    this._hoverPathSets.set(target, entry);
    return entry.set;
  }

  /** True when *track* belongs to the hovered navigation element. */
  trackMatchesHoverTarget(track: Track, target: HoverTarget | null): boolean {
    if (!target) return false;
    switch (target.kind) {
      case "folder": {
        const f = track.folder ?? "";
        return (
          target.prefix === "" ||
          f === target.prefix ||
          f.startsWith(target.prefix + "/")
        );
      }
      case "cluster": {
        const res = target.resolution ?? this.clusterResolution;
        return this.clusterAssignmentsAt(res).get(track.path) === target.id;
      }
      case "key":
        return target.value !== "" && trackKey(track).name === target.value;
      case "bpm": {
        const bpm = trackBpm(track);
        return bpm != null && Math.abs(bpm - target.value) <= BPM_MATCH_TOLERANCE;
      }
      case "track":
        return track.path === target.path;
      case "paths":
        return this._hoverPathSet(target).has(track.path);
    }
  }

  /**
   * True when *track* falls inside the hovered track's bloom on the selection
   * variable (``selectionBloom``) at the current ``bloomRange``, so hovering a dot
   * blooms its "family" the way the old same-folder rule did. Folder and predicted
   * folder climb ``bloomFolderLevels`` parent directories, tempo allows a
   * ``bloomTempoPct`` window, key allows ``bloomKeySteps`` Camelot steps; cluster
   * is an exact id match. A track the variable cannot place never blooms.
   */
  trackBloomsWith(track: Track, hovered: Track): boolean {
    switch (this.selectionBloom) {
      case "folder": {
        const lv = bloomFolderLevels(this.bloomRange());
        return (
          folderAncestor(track.folder ?? "", lv) ===
          folderAncestor(hovered.folder ?? "", lv)
        );
      }
      case "head": {
        const a = this.folderPredictions.get(track.path);
        const b = this.folderPredictions.get(hovered.path);
        if (a === undefined || b === undefined) return false;
        return folderAncestor(a, bloomFolderLevels(this.bloomRange())) ===
          folderAncestor(b, bloomFolderLevels(this.bloomRange()));
      }
      case "cluster": {
        const a = this.clusterAssignments.get(track.path);
        const b = this.clusterAssignments.get(hovered.path);
        return a !== undefined && a === b;
      }
      case "tempo": {
        const bpm = trackBpm(track);
        const center = trackBpm(hovered);
        if (bpm == null || center == null) return false;
        // The selection overlay groups tracks by their displayed whole BPM.
        const tol = (Math.round(center) * bloomTempoPct(this.bloomRange())) / 100;
        return Math.abs(Math.round(bpm) - Math.round(center)) <= tol + 1e-9;
      }
      case "key": {
        const steps = camelotSteps(track, hovered);
        return steps !== null && steps <= bloomKeySteps(this.bloomRange());
      }
    }
  }

  /** Step the selection-bloom cursor through the colour tabs (**D** / **Shift+D**). */
  moveSelectionBloom(dir: 1 | -1 = 1): void {
    this.selectionBloom = stepColorMode(this.selectionBloom, dir);
  }

  /**
   * Paths in the hovered dot's bloom class, for **S** to isolate. Folder colour
   * isolates the whole subtree under the bloom's ancestor — the left-browser
   * folder-click behaviour, so **S** over a folder behaves like clicking it in the
   * tree. Every other variable isolates the range-aware bloom set.
   */
  bloomPaths(hovered: Track): Set<string> {
    if (this.selectionBloom === "folder") {
      const prefix = folderAncestor(
        hovered.folder ?? "",
        bloomFolderLevels(this.bloomRange()),
      );
      return this.hoverTargetPaths({ kind: "folder", prefix });
    }
    const out = new Set<string>();
    for (const t of this.allTracks) {
      if (this.trackBloomsWith(t, hovered)) out.add(t.path);
    }
    return out;
  }

  /** Known paths belonging to *target*, hidden or not (the solo/fit keep-set). */
  hoverTargetPaths(target: HoverTarget | null): Set<string> {
    const out = new Set<string>();
    if (!target) return out;
    for (const t of this.allTracks) {
      if (this.trackMatchesHoverTarget(t, target)) out.add(t.path);
    }
    return out;
  }

  /* ── Rule readouts (Solo / Excluded chips) ─────────────────── */

  /**
   * The rule a hover target filters with, as a chip readout: a folder in its colour
   * family, a cluster or key/BPM in its lens colour, a bare track, or a path-set's
   * own label. ``null`` when the target has no short name.
   */
  hoverTargetRule(target: HoverTarget | null): RuleChip | null {
    if (!target) return null;
    switch (target.kind) {
      case "folder": {
        const path = target.prefix;
        const display = displayFolderPath(path);
        return {
          value: display,
          icon: "folder",
          colors: dirTagColors(path),
          title: display,
        };
      }
      case "cluster": {
        const res = target.resolution ?? this.clusterResolution;
        const name = this.clusterNameAt(res, target.id);
        return {
          value: name ?? `Cluster ${target.id}`,
          icon: "tag",
          colors: [clusterColor(target.id, res)],
          title: name ? `Cluster ${target.id}` : undefined,
          splitValue: true,
        };
      }
      case "key": {
        const t = this.allTracks.find(
          (tr) => trackKey(tr).name === target.value,
        );
        const af = t && trackKey(t).geometry;
        return {
          value: `Key ${target.value}`,
          colors: af ? [keyColor(af.key, af.mode)] : [],
        };
      }
      case "bpm": {
        const t = this.allTracks.find(
          (tr) => trackBpm(tr) === target.value && trackTempoNorm(tr) != null,
        );
        const tnorm = t ? trackTempoNorm(t) : null;
        return {
          value: `${Math.round(target.value)} BPM ±${BPM_MATCH_TOLERANCE}`,
          colors: tnorm != null ? [tempoColor(tnorm)] : [],
        };
      }
      case "track": {
        const t = this.trackByPath(target.path);
        return { value: t ? (t.title || "").trim() || t.filename : target.path };
      }
      case "paths":
        return {
          value:
            target.label ??
            `${target.paths.length} track${target.paths.length === 1 ? "" : "s"}`,
          icon: target.label ? "tag" : undefined,
          colors: target.color ? [target.color] : [],
        };
    }
  }

  /**
   * The rule the selection-bloom isolates at *hovered*: the bloom cursor's variable
   * at its current range, in the same words as the bloom HUD, coloured by the
   * feature lens. Only called when the hovered dot's bloom class is non-empty.
   */
  bloomRule(hovered: Track): RuleChip {
    const range = this.bloomRange();
    switch (this.selectionBloom) {
      case "folder": {
        const levels = bloomFolderLevels(range);
        const prefix = folderAncestor(hovered.folder ?? "", levels);
        return {
          value: displayFolderPath(prefix),
          icon: "folder",
          colors: dirTagColors(prefix),
          title: levels > 0 ? bloomRangeLabel("folder", range) ?? undefined : undefined,
        };
      }
      case "head": {
        const levels = bloomFolderLevels(range);
        const prefix = folderAncestor(
          this.folderPredictions.get(hovered.path) ?? "",
          levels,
        );
        const note = levels > 0 ? bloomRangeLabel("head", range) : null;
        return {
          value: displayFolderPath(prefix),
          icon: "folder",
          colors: dirTagColors(prefix),
          title: ["Projected folder", note].filter(Boolean).join(" · "),
        };
      }
      case "cluster": {
        const id = this.clusterAssignments.get(hovered.path);
        if (id === undefined) return { value: "Unclustered", icon: "tag" };
        const name = this.clusterNames.get(id);
        return {
          value: name ?? `Cluster ${id}`,
          icon: "tag",
          colors: [clusterColor(id, this.clusterResolution)],
          title: name ? `Cluster ${id}` : undefined,
          splitValue: true,
        };
      }
      case "tempo": {
        const bpm = trackBpm(hovered);
        const pct = bloomTempoPct(range);
        const tnorm = trackTempoNorm(hovered);
        return {
          value:
            bpm == null || !Number.isFinite(bpm)
              ? "Tempo"
              : `${Math.round(bpm)} BPM${pct ? ` ±${pct}%` : ""}`,
          colors: tnorm != null ? [tempoColor(tnorm)] : [],
        };
      }
      case "key": {
        const steps = bloomKeySteps(range);
        const { name, geometry: af } = trackKey(hovered);
        return {
          value: `Key ${name ?? "?"}${
            steps ? ` ±${steps} step${steps === 1 ? "" : "s"}` : ""
          }`,
          colors: af ? [keyColor(af.key, af.mode)] : [],
        };
      }
    }
  }

  /**
   * The rule a selection isolates: the folders its tracks live in, capped to two names
   * with the rest counted (the full list is the chip's hover title). A single folder
   * keeps its colour family; a set spanning folders has no single colour.
   */
  selectionRule(): RuleChip | null {
    const folders = new Set<string>();
    for (const t of this.allTracks) {
      if (this.selected.has(t.path)) folders.add(t.folder ?? "");
    }
    if (folders.size === 0) return null;
    const sorted = [...folders].sort();
    const shown = sorted.slice(0, 2).map((f) => displayFolderPath(f));
    const extra = sorted.length - shown.length;
    return {
      value: extra > 0 ? `${shown.join(", ")} +${extra} more` : shown.join(", "),
      icon: "folder",
      colors: sorted.length === 1 ? dirTagColors(sorted[0]) : [],
      title: sorted.map((f) => displayFolderPath(f)).join("\n"),
    };
  }

  /** Replace the selection with every visible track belonging to *target*. */
  selectOnlyHoverTarget(target: HoverTarget | null): void {
    if (!target) return;
    this.selected.clear();
    for (const t of this.tracks) {
      if (this.trackMatchesHoverTarget(t, target)) this.selected.add(t.path);
    }
    this.emit("change");
  }

  /**
   * Select the in-view tracks among *paths*: replace the current selection, or
   * (with ``append``) add them to it. A bare call over the target whose tracks
   * are already the whole selection clears it instead — mirroring how **S**
   * toggles an already-isolated target back to show-all. No-ops when the
   * selection would not change, so a redundant **F** press does not re-render.
   */
  selectPaths(paths: Iterable<string>, append: boolean): void {
    const wanted = new Set(paths);
    const next = append ? new Set(this.selected) : new Set<string>();
    for (const t of this.tracks) {
      if (wanted.has(t.path)) next.add(t.path);
    }
    const same =
      next.size === this.selected.size &&
      [...next].every((p) => this.selected.has(p));
    if (!append && this.selected.size > 0 && same) {
      this.selected.clear();
      this.emit("change");
      return;
    }
    if (same) return;
    this.selected.clear();
    for (const p of next) this.selected.add(p);
    this.emit("change");
  }

  /**
   * At least one track in the view union lies under ``prefixNorm``, and every such
   * track is excluded from the canvas.
   */
  folderSubtreeFullyExcluded(prefixNorm: string): boolean {
    let anyUnder = false;
    for (const t of this.allTracks) {
      if (!this.trackInViewUnion(t)) continue;
      const tf = t.folder ?? "";
      const under =
        prefixNorm === "" ||
        tf === prefixNorm ||
        tf.startsWith(prefixNorm + "/");
      if (!under) continue;
      anyUnder = true;
      if (!this.isTrackHidden(t)) return false;
    }
    return anyUnder;
  }

  private _mutateRevealFolderSubtree(prefixNorm: string): void {
    for (const p of [...this.hiddenFolderPrefixes]) {
      if (
        p === prefixNorm ||
        p === "" ||
        (p !== "" && (prefixNorm === p || prefixNorm.startsWith(p + "/")))
      ) {
        this.hiddenFolderPrefixes.delete(p);
      }
    }
    const next = new Set(this.hiddenPaths);
    for (const path of this.hiddenPaths) {
      const t = this.trackByPath(path);
      if (!t) {
        next.delete(path);
        continue;
      }
      const tf = t.folder ?? "";
      const under =
        prefixNorm === "" ||
        tf === prefixNorm ||
        tf.startsWith(prefixNorm + "/");
      if (under) next.delete(path);
    }
    this.hiddenPaths = next;
  }

  /**
   * Bring ``prefixNorm`` back into the view: remove folder exclusions and per-track
   * exclusions under that subtree (including ancestor folder exclusions that hide it).
   */
  revealFolderSubtree(prefixNorm: string): void {
    this._mutateRevealFolderSubtree(prefixNorm);
    this._invalidateView();
    this.emit("change");
  }

  clearExclusions(): void {
    if (!this.hasExclusions) return;
    this.hiddenPaths.clear();
    this.hiddenFolderPrefixes.clear();
    this._invalidateView();
    this.emit("change");
  }

  /**
   * Bring back a fully excluded path set, then exclude everything outside it
   * (single update). Used when **s** (isolate) is pressed on a hovered target that is
   * already entirely excluded.
   */
  revealThenFocusPaths(paths: Iterable<string>): void {
    const keep = new Set(paths);
    this._mutateRevealPaths(keep);
    this._invalidateView();
    this.focusPaths(keep);
  }

  /** Un-hide *paths* (and any folder prefix covering one) without changing the rest. */
  revealPaths(paths: Iterable<string>): void {
    this._mutateRevealPaths(paths);
    this._invalidateView();
    this.emit("change");
  }

  /** Shared reveal mutation: un-hide *paths* and any folder prefix that covers one. */
  private _mutateRevealPaths(paths: Iterable<string>): void {
    const keep = new Set(paths);
    for (const p of [...this.hiddenFolderPrefixes]) {
      if (p === "") {
        this.hiddenFolderPrefixes.delete(p);
        continue;
      }
      for (const path of keep) {
        const tf = this.trackByPath(path)?.folder ?? "";
        if (tf === p || tf.startsWith(p + "/")) {
          this.hiddenFolderPrefixes.delete(p);
          break;
        }
      }
    }
    const next = new Set(this.hiddenPaths);
    for (const path of keep) next.delete(path);
    this.hiddenPaths = next;
  }

  setFilterRange(tag: string, r: [number, number]): void {
    if (!isAudioFeatureAxisId(tag)) return;
    if (isFullFilterRange(r)) delete this.filterRanges[tag];
    else this.filterRanges[tag] = r;
    this.emit("change");
  }

  /* ── Selection ────────────────────────────────────────────── */

  selectAll(): void {
    for (const t of this.tracks) this.selected.add(t.path);
    this.emit("change");
  }

  clearSelection(): void {
    if (!this.selected.size) return;
    this.selected.clear();
    this.emit("change");
  }

  /**
   * Replace the whole selection with *paths*, dropping paths the model does not
   * know (e.g. a search hit for a file added since the last library load).
   * No-ops when the resulting set equals the current one.
   */
  replaceSelection(paths: Iterable<string>): void {
    const next = new Set<string>();
    for (const p of paths) {
      if (this.trackByPath(p)) next.add(p);
    }
    if (
      next.size === this.selected.size &&
      [...next].every((p) => this.selected.has(p))
    )
      return;
    this.selected.clear();
    for (const p of next) this.selected.add(p);
    this.emit("change");
  }

  selectInFolder(folderPath: string): void {
    const norm = !folderPath || folderPath === "." ? "" : folderPath;
    for (const t of this.allTracks) {
      if (!this.trackInViewUnion(t) || this.isTrackHidden(t)) continue;
      const tf = t.folder ?? "";
      if (norm === "" || tf === norm || tf.startsWith(norm + "/"))
        this.selected.add(t.path);
    }
    this.emit("change");
  }

  /**
   * Add every visible track under *any* of the folder roots (recursive) in one update.
   */
  addTracksUnderFolderPrefixes(paths: Iterable<string>): void {
    const norms = new Set<string>();
    for (const raw of paths) {
      norms.add(!raw || raw === "." ? "" : raw);
    }
    for (const t of this.allTracks) {
      if (!this.trackInViewUnion(t) || this.isTrackHidden(t)) continue;
      const tf = t.folder ?? "";
      for (const norm of norms) {
        if (norm === "" || tf === norm || tf.startsWith(norm + "/")) {
          this.selected.add(t.path);
          break;
        }
      }
    }
    this.emit("change");
  }

  /** Replace selection with every visible track in this folder (and subfolders). */
  selectOnlyInFolder(folderPath: string): void {
    const norm = !folderPath || folderPath === "." ? "" : folderPath;
    this.selectOnlyHoverTarget({ kind: "folder", prefix: norm });
  }

  /* ── Track mutations ──────────────────────────────────────── */

  applyFolderRename(oldRel: string, newRel: string): void {
    for (const t of this.allTracks) {
      if (t.folder === oldRel || t.folder.startsWith(oldRel + "/")) {
        t.folder = newRel + t.folder.slice(oldRel.length);
        t.path = (t.folder ? t.folder + "/" : "") + t.filename;
      }
    }
    const upd = (s: string) =>
      s === oldRel || s.startsWith(oldRel + "/")
        ? newRel + s.slice(oldRel.length)
        : s;
    if (
      this.folder === oldRel ||
      this.folder.startsWith(oldRel + "/")
    ) {
      this.folder = upd(this.folder);
    }
    this.hiddenFolderPrefixes = new Set(
      [...this.hiddenFolderPrefixes].map((p) => upd(p)),
    );
    const nh = new Set<string>();
    for (const p of this.hiddenPaths) {
      nh.add(
        p === oldRel || p.startsWith(oldRel + "/")
          ? newRel + p.slice(oldRel.length)
          : p,
      );
    }
    this.hiddenPaths = nh;
    this._dirty();
  }

  /** Update in-memory paths after a successful move (before library reload completes). */
  applyTracksMoved(oldPaths: string[], destFolder: string): void {
    const normDest =
      !destFolder || destFolder === "." ? "" : destFolder;
    for (const p of oldPaths) {
      const t = this.trackByPath(p);
      if (!t) continue;
      const fn = t.filename;
      const newPath = normDest ? `${normDest}/${fn}` : fn;
      if (this.hiddenPaths.has(p)) {
        this.hiddenPaths.delete(p);
        this.hiddenPaths.add(newPath);
      }
      t.folder = normDest;
      t.path = newPath;
    }
    this.selected.clear();
    this._dirty();
    this.emit("change");
  }

  /* ── Persistence ──────────────────────────────────────────── */

  saveLS(): void {
    // Eval mode is session-only: a mid-gallery save must never rewrite the
    // user's normal-mode preferences. In-memory state still changes for the
    // session; the next non-eval save persists the real values again.
    if (this.evalMode) return;
    localStorage.setItem(
      LS_KEY,
      JSON.stringify({
        folder: this.folder,
        recursive: this.recursive,
        filterRanges: this.filterRanges,
        hoverPreview: this.hoverPreview,
        previewVolume: this.previewVolume,
        lensId: this._lensId,
        lensPresets: this.lensPresets,
        scopeLensId: this.scopeLensId,
        clusterResolution: this.clusterResolution,
        colorMode: this.colorMode,
        selectionBloom: this.selectionBloom,
        bloomRanges: this.bloomRanges,
        headColorConfident: this.headColorConfident,
        clusterWeights: this.clusterWeights,
        genreWeights: this.genreWeights,
        trainFolders: this.trainFolders,
        showExternal: this.showExternal,
        externalInProjection: this.externalInProjection,
        sidebarTab: this.sidebarTab,
        view3d: this.view3d,
        motionExposureMs: this.motionExposureMs,
        motionMaxPx: this.motionMaxPx,
        externalOpacity: this.externalOpacity,
        colorContrast: this.colorContrast,
        shading: this.shading,
        tsneIteration: this.tsneIteration,
        layoutMode: this.layoutMode,
        perplexity: this.perplexity,
        projectionTuning: this.projectionTuning,
        describePhrases: this.describePhrases,
        inspectK: this.inspectK,
        moodXAxis: this.moodXAxis,
        moodYAxis: this.moodYAxis,
        moodSpread: this.moodSpread,
      }),
    );
  }

  loadLS(): void {
    // A fresh startup (no saved data) lands on the Genre map, the user-agreed
    // default; the saved-data block below overrides with a persisted / migrated
    // lens when one exists.
    this._lensId = "genre_full";
    try {
      const d = JSON.parse(localStorage.getItem(LS_KEY) ?? "null");
      if (d) {
        // Ignore legacy ``folder`` / ``viewFolders`` “library scope” — it only
        // hid tracks and is easy to get stuck via cached localStorage. Sidebar
        // focus resets to root until you click a folder label.
        this.folder = "";
        this.recursive = true;
        this.filterRanges = _migrateFilterRanges(d.filterRanges);
        this.hoverPreview = d.hoverPreview ?? false;
        // A stored 0 is indistinguishable from "never set" and reads as a broken,
        // silent preview, so it falls back to the default; mute is the M toggle.
        const rawPv = (d as { previewVolume?: unknown }).previewVolume;
        this.previewVolume =
          typeof rawPv === "number" && Number.isFinite(rawPv) && rawPv > 0
            ? Math.min(1, rawPv)
            : DEFAULT_PREVIEW_VOLUME;
        this.describePhrases = normalizeDescribePhrases(
          (d as { describePhrases?: unknown }).describePhrases,
        );
        this.inspectK = normalizeInspectK(
          (d as { inspectK?: unknown }).inspectK,
        );
        if (typeof (d as { moodXAxis?: unknown }).moodXAxis === "string") {
          this.moodXAxis = (d as { moodXAxis: string }).moodXAxis;
        }
        if (typeof (d as { moodYAxis?: unknown }).moodYAxis === "string") {
          this.moodYAxis = (d as { moodYAxis: string }).moodYAxis;
        }
        if (this.moodXAxis === this.moodYAxis) {
          this.moodYAxis = this.moodXAxis === "loungy" ? "melancholic" : "loungy";
        }
        this.moodSpread = (d as { moodSpread?: unknown }).moodSpread === true;
        this._lensId =
          typeof d.lensId === "string"
            ? _migrateLegacyMapLensId(d.lensId)
            : // A fresh startup (no saved lens) lands on the Genre map, the
              // user-agreed default; the coordinator reconciles it to the
              // combined fallback if the server did not enable genre.
              "genre_full";
        this.lensPresets = _migrateLensPresets(
          (d as { lensPresets?: unknown }).lensPresets,
        );
        if (typeof (d as { scopeLensId?: unknown }).scopeLensId === "string") {
          this.scopeLensId = _migrateLegacyMapLensId(
            (d as { scopeLensId: string }).scopeLensId,
          );
        }
        const cr = Number((d as { clusterResolution?: number }).clusterResolution);
        this.clusterResolution = Number.isFinite(cr) && cr > 0 ? cr : 1.5;
        this.colorMode = _migrateColorMode(
          (d as { colorMode?: unknown }).colorMode,
          (d as { colorByCluster?: unknown }).colorByCluster,
        );
        this.selectionBloom = _migrateColorMode(
          (d as { selectionBloom?: unknown }).selectionBloom,
        );
        // Legacy ``bloomAmount`` (a visual scale) and the single ``bloomRange``
        // both predate the per-variable ranges; carry either over into every
        // slot so an existing value is not lost.
        this.bloomRanges = _migrateBloomRanges(
          (d as { bloomRanges?: unknown }).bloomRanges,
          (d as { bloomRange?: unknown }).bloomRange ??
            (d as { bloomAmount?: unknown }).bloomAmount,
        );
        this.headColorConfident =
          (d as { headColorConfident?: unknown }).headColorConfident !== false;
        this.clusterWeights = _migrateClusterWeights(
          (d as { clusterWeights?: unknown }).clusterWeights,
        );
        this.genreWeights = _migrateGenreWeights(
          (d as { genreWeights?: unknown }).genreWeights,
        );
        const tf = (d as { trainFolders?: unknown }).trainFolders;
        this.trainFolders = Array.isArray(tf)
          ? tf.filter((p): p is string => typeof p === "string")
          : [];
        this.showExternal = Boolean(
          (d as { showExternal?: boolean }).showExternal,
        );
        this.externalInProjection = Boolean(
          (d as { externalInProjection?: boolean }).externalInProjection,
        );
        const sbTab = (d as { sidebarTab?: unknown }).sidebarTab;
        this.sidebarTab = SIDEBAR_TABS.includes(sbTab as SidebarTab)
          ? (sbTab as SidebarTab)
          : "folders";
        // A stored orbit is accepted only when it is fully valid: `on` must be
        // exactly true and both angles finite numbers. Anything else (missing
        // key, legacy shape, bad values) keeps the defaults — 3-D must never
        // come on by accident. `persp` is sanitised on its own, so a bad value
        // cannot reject an otherwise valid orbit.
        const v3 = (d as { view3d?: unknown }).view3d;
        if (v3 && typeof v3 === "object") {
          const r = v3 as {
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
            this.view3d = {
              on: true,
              yaw: r.yaw,
              pitch: Math.max(-MAX_PITCH, Math.min(MAX_PITCH, r.pitch)),
              persp,
            };
          } else {
            this.view3d.persp = persp;
          }
        }
        const rawExposure = (d as { motionExposureMs?: unknown })
          .motionExposureMs;
        this.motionExposureMs = sanitizeMotionExposureMs(
          typeof rawExposure === "number" ? rawExposure : undefined,
        );
        const rawMax = (d as { motionMaxPx?: unknown }).motionMaxPx;
        this.motionMaxPx = sanitizeMotionMaxPx(
          typeof rawMax === "number" ? rawMax : undefined,
        );
        const rawOpacity = (d as { externalOpacity?: unknown })
          .externalOpacity;
        // 0.5 was the previous shipped default; treat it as unset so the
        // tightened 30 % default reaches existing saved sessions.
        this.externalOpacity =
          rawOpacity === 0.5
            ? DEFAULT_EXTERNAL_OPACITY
            : sanitizeExternalOpacity(
                typeof rawOpacity === "number" ? rawOpacity : undefined,
              );
        const rawContrast = (d as { colorContrast?: unknown }).colorContrast;
        this.colorContrast = sanitizeColorContrast(
          typeof rawContrast === "number" ? rawContrast : undefined,
        );
        this.shading = sanitizeShadingTune(
          (d as { shading?: unknown }).shading,
        );
        const lm = (d as { layoutMode?: unknown }).layoutMode;
        this.layoutMode = lm === "tsne" ? "tsne" : "hierarchical";
        const rawPerplexity = (d as { perplexity?: unknown }).perplexity;
        const perplexity = Number(rawPerplexity);
        this.perplexity =
          rawPerplexity !== null &&
          rawPerplexity !== undefined &&
          Number.isFinite(perplexity) &&
          perplexity >= Model.PERPLEXITY_MIN &&
          perplexity <= Model.PERPLEXITY_MAX &&
          perplexity !== Model.DEFAULT_PERPLEXITY
            ? perplexity
            : null;
        this.projectionTuning = sanitizeProjectionTuning(
          (d as { projectionTuning?: unknown }).projectionTuning,
        );
        const ti = (d as { tsneIteration?: unknown }).tsneIteration;
        if (ti && typeof ti === "object") {
          // Legacy global override — a single ``{nIter, early}`` that used to apply
          // to every view. Its view is unknowable, so migrate it to the *active*
          // saved dimensionality only (2-D and 3-D keep separate budgets).
          // The per-dimensionality map is sanitised entry by entry.
          if ("nIter" in ti || "early" in ti) {
            const t = ti as { nIter?: unknown; early?: unknown };
            const nIter =
              typeof t.nIter === "number" && Number.isFinite(t.nIter)
                ? t.nIter
                : null;
            const early =
              typeof t.early === "number" && Number.isFinite(t.early)
                ? t.early
                : null;
            if (nIter !== null || early !== null) {
              this.tsneIteration[
                Model.tsneIterationKey(this.view3d.on ? 3 : 2)
              ] = { nIter, early };
            }
          } else {
            // Per-dimensionality map. ``d2``/``d3`` keys pass through; the older
            // per-view keys (``lensId:d2``/``lensId:d3``) are collapsed to one
            // representative per dimension: the active saved lens's own entry for
            // the active dimension, otherwise (and for the other dimension)
            // deterministically the genre lens, then the first sorted valid entry.
            const byDim: Record<2 | 3, Array<{ lens: string; nIter: number | null; early: number | null }>> =
              { 2: [], 3: [] };
            const entry = (
              v: unknown,
            ): { nIter: number | null; early: number | null } | null => {
              if (!v || typeof v !== "object") return null;
              const e = v as { nIter?: unknown; early?: unknown };
              const nIter =
                typeof e.nIter === "number" && Number.isFinite(e.nIter)
                  ? e.nIter
                  : null;
              const early =
                typeof e.early === "number" && Number.isFinite(e.early)
                  ? e.early
                  : null;
              return nIter === null && early === null ? null : { nIter, early };
            };
            for (const [key, val] of Object.entries(
              ti as Record<string, unknown>,
            )) {
              const direct = /^d[23]$/.exec(key);
              const legacy = /^(.+):d([23])$/.exec(key);
              const e = direct ? entry(val) : null;
              if (direct && e) {
                this.tsneIteration[key] = e;
                continue;
              }
              if (!legacy) continue;
              const v = entry(val);
              if (!v) continue;
              const dim = legacy[2] === "3" ? 3 : 2;
              byDim[dim].push({ lens: musicalLensId(legacy[1]), ...v });
            }
            const activeDim = this.view3d.on ? 3 : 2;
            const activeLens = this.activeBaseLensId();
            for (const dim of [2, 3] as const) {
              const list = byDim[dim];
              if (list.length === 0) continue;
              let chosen =
                dim === activeDim
                  ? list.find((e) => e.lens === activeLens)
                  : undefined;
              chosen ??= list.find((e) => e.lens === GENRE_FULL_LENS.id);
              chosen ??= [...list].sort((a, b) =>
                a.lens.localeCompare(b.lens),
              )[0];
              this.tsneIteration[Model.tsneIterationKey(dim)] = {
                nIter: chosen.nIter,
                early: chosen.early,
              };
            }
          }
        }
      }
    } catch {
      /* start fresh */
    }
    // The camera blend is transient: after a reload the view is fully 3-D or
    // fully 2-D — never mid-tween, which would look like a torn frame.
    this.view3dBlend = this.view3d.on ? 1 : 0;
  }
}
