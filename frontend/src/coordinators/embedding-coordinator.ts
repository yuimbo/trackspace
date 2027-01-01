// ─── EmbeddingCoordinator ─────────────────────────────────────
//
// Owns the embedding-space view: layout fetch/cache, the generation SSE stream,
// the model-ready poll, and every canvas *position* animation. Extracted from
// `Controller` — the embedding view is a self-contained mode whose state (layout
// cache, stream handles, animation frame) otherwise does not touch controller
// logic.
//
// Position animations all write the single `canvas.animPositions` overlay and
// share one requestAnimationFrame handle, so "a new animation cancels the
// previous one" is an invariant that must have exactly one owner.
//
// One camera-only exception to the one-frame rule: the 2-D↔3-D blend tween
// (`_blendFrame`) writes `model.view3dBlend` — a camera parameter, never a dot
// position — so it runs on its own frame and can animate alongside a position
// lerp (a toggle starts them together on the fetched layout) without either
// cancelling the other.
//
// Deps are minimal structural interfaces (not the concrete views) so the
// coordinator is unit-testable without the DOM-heavy component classes.

import { Model, type Billboard, type MapPos, type Scope, type Track, DEFAULT_CLUSTER_WEIGHTS, formatSourceWeight, scopeContains, scopeHalfExtents, SCOPE_MIN_R, SCOPE_MAX_R } from "../model";
import { type Lens, type MoodAxisOption, type SpreadAnchor, type SpreadOffsets, GENRE_FULL_LENS, GENRE_FULL_SOURCES, GENRE_FULL_WEIGHTS, getLens, moodAxisLabel, musicalLensId, lensWaitSources, lensWeights, embeddingSpreadOffsets } from "../lib/lenses";
import { alignScopeLayout, SCOPE_VIEW_MARGIN } from "../lib/procrustes";
import { toast } from "../lib/toast";
import { api, postJSON } from "../lib/api";
import { placeAt } from "../lib/dom";
import { syncKeyLegend, syncTempoLegend } from "../components/key-legend";
import { spreadPoints } from "../lib/mood-spread";
import { clamp, confirmAction } from "../lib/util";
import type { EvalDims } from "../lib/layout-eval";
import type { ProjectionSettings } from "../lib/projection-settings";
import {
  DEFAULT_PROJECTION_TUNING,
  FEATURE_MASK_LABELS,
  PROJECTION_TUNING_SPECS,
  projectionTuningQuery,
  sanitizeProjectionTuning,
  type ProjectionTuning,
} from "../lib/projection-tuning";
import { SseSubscription, keyedInFlight, latestSeq, throttle } from "../lib/async";
import type { ViewModifierSink } from "./view-modifier-coordinator";
import {
  approximatePositions,
  hasWeightDeltas,
  parseWeightJacobian,
  type WeightJacobian,
} from "../lib/weight-jacobian";

/** Subset of ``/api/embeddings/status`` used to avoid duplicate layout fetches. */
type EmbeddingLayoutStatusHint = {
  layout_revision?: string;
};

const LAYOUT_CACHE_MAX = 8;
/** Cap on cached projection-settings payloads (one per query string). */
const SETTINGS_CACHE_MAX = 16;

/**
 * Length of the 2-D↔3-D toggle. The camera blend tween and the dot-position
 * lerp run together at this length, so the switch reads as one gesture.
 */
const TOGGLE_MS = 550;

/** One per-source coverage row from ``GET /api/embeddings/status``. */
interface CoverageSource {
  id: string;
  label: string;
  done: number;
  pending: number;
  failed: number;
  /** Pending count restricted to library roots (the default map's fit scope). */
  library_pending?: number;
}

/**
 * Lens source name → coverage source id. The MAEST pair is one cache source
 * (``maest``), so a lens waiting on both must not count it twice.
 */
const COVERAGE_SOURCE: Record<string, string> = {
  maest_logits: "maest",
  maest: "maest",
  maest_layer7: "maest_layer7",
  mert_l4: "mert_l19",
  mert_l14: "mert_l19",
  mert_l16: "mert_l19",
  mert_l19: "mert_l19",
  mert_l21: "mert_l19",
  mert_l22: "mert_l19",
  mert_l23: "mert_l19",
  clap: "clap",
  rhythm: "rhythm",
  features: "features",
  supervised: "supervised",
};

/**
 * Lens source name → analysis job kind that writes it. Mirrors the backend's
 * ``PURGED_SOURCE_KINDS`` mapping: a successful job of a kind the active lens
 * waits on can make new tracks eligible for the in-flight map layout.
 */
const SOURCE_JOB_KIND: Record<string, string> = {
  maest_logits: "maest",
  maest: "maest",
  maest_layer7: "maest",
  mert_l4: "mert",
  mert_l14: "mert",
  mert_l16: "mert",
  mert_l19: "mert",
  mert_l21: "mert",
  mert_l22: "mert",
  mert_l23: "mert",
  clap: "clap",
  rhythm: "features",
  features: "features",
  supervised: "supervise",
};

/** Wait this long after newly-eligible progress before streaming a draft layout. */
const DRAFT_PROGRESS_DELAY_MS = 1500;
/** Minimum spacing between streaming draft refreshes while analysis runs. */
const DRAFT_PROGRESS_MIN_INTERVAL_MS = 5000;

/** True when *w* equals the frozen defaults, so the default query key is unchanged. */
function _weightsAreDefault(w: Record<string, number>): boolean {
  for (const [k, def] of Object.entries(DEFAULT_CLUSTER_WEIGHTS)) {
    if (Math.abs((w[k] ?? NaN) - def) > 1e-9) return false;
  }
  return true;
}

/** ``maest_logits:0.45,maest:0.25,…`` in canonical source order. */
function _encodeWeights(w: Record<string, number>): string {
  return Object.keys(DEFAULT_CLUSTER_WEIGHTS)
    .map((k) => `${k}:${formatSourceWeight(w[k] ?? 0)}`)
    .join(",");
}

/** True when *w* equals the genre recipe's frozen defaults (the ``w=`` is omitted). */
function _genreWeightsAreDefault(w: Record<string, number>): boolean {
  for (const k of GENRE_FULL_SOURCES) {
    if (Math.abs((w[k] ?? NaN) - (GENRE_FULL_WEIGHTS[k] ?? NaN)) > 1e-9) {
      return false;
    }
  }
  return true;
}

/** Genre recipe ``w=`` override, in the canonical 8-key order. */
function _encodeGenreWeights(w: Record<string, number>): string {
  return GENRE_FULL_SOURCES.map((k) => `${k}:${formatSourceWeight(w[k] ?? 0)}`).join(
    ",",
  );
}

/** Parse a numeric override field into an integer within ``[min, max]``.
 *
 *  Returns ``null`` for an empty field (clear the override), ``undefined`` for an
 *  out-of-range / non-integer / non-finite value (ignored), or the validated int.
 *  Both fields share this so the bound rule lives in one place. ``early`` may be
 *  ``0`` (0 disables early exaggeration); ``nIter`` starts at 50, the production
 *  default (the multilevel chain, not the final-fit count, carries the quality).
 */
function _parseBoundedOverride(
  text: string,
  min: number,
  max: number,
): number | null | undefined {
  if (text === "") return null;
  const n = Number(text);
  if (!Number.isInteger(n) || n < min || n > max) return undefined;
  return n;
}

interface CachedLayout {
  revision: string;
  positions: Map<string, MapPos>;
}

/** One deterministic lens's embedding-derived radial spread, cached per track set. */
interface SpreadCacheEntry {
  tracksRef: readonly Track[];
  trackCount: number;
  value: SpreadOffsets | null;
  promise: Promise<SpreadOffsets>;
}

function _hasSharedSpreadClass(anchors: readonly { cls: string }[]): boolean {
  const seen = new Set<string>();
  for (const anchor of anchors) {
    if (seen.has(anchor.cls)) return true;
    seen.add(anchor.cls);
  }
  return false;
}

/** Fixed deterministic coordinates plus any selection metadata they carry. */
interface FixedMap {
  positions: Map<string, MapPos>;
  axes?: MoodAxisOption[];
}

/** A single row of ``/api/embeddings/projection``'s ``positions`` array. */
type ProjectionPos = { path: string; x: number; y: number; z?: number };

/** ``/api/embeddings/projection`` returns ``{ positions, revision }`` (legacy bare array unsupported). */
function parseProjectionResponse(raw: unknown): {
  positions: ProjectionPos[];
  revision: string;
} {
  if (
    raw &&
    typeof raw === "object" &&
    "positions" in (raw as object) &&
    Array.isArray((raw as { positions: unknown }).positions)
  ) {
    const o = raw as { positions: ProjectionPos[]; revision?: string };
    return { positions: o.positions, revision: o.revision ?? "" };
  }
  return { positions: [], revision: "" };
}

/** Build a path → position map from a response's ``positions``, keeping ``z`` when sent. */
function toPositionMap(positions: ProjectionPos[]): Map<string, MapPos> {
  const out = new Map<string, MapPos>();
  for (const p of positions) {
    out.set(
      p.path,
      p.z === undefined ? { x: p.x, y: p.y } : { x: p.x, y: p.y, z: p.z },
    );
  }
  return out;
}

/** The frame a position lives in: null for the cube, else its billboard anchor. */
function frameOf(p: MapPos): Billboard | null {
  return p.billboard ?? null;
}

/** True when *a* and *b* draw in the same frame (same billboard anchor, or neither). */
function sameFrame(a: MapPos, b: MapPos): boolean {
  const fa = frameOf(a);
  const fb = frameOf(b);
  if (!fa || !fb) return fa === fb;
  return fa.cx === fb.cx && fa.cy === fb.cy && fa.cz === fb.cz;
}

/** A position without its own in-flight blend fields (the pure frame to blend from). */
function stripped(p: MapPos): MapPos {
  const out: MapPos = { x: p.x, y: p.y };
  if (p.z !== undefined) out.z = p.z;
  if (p.billboard) out.billboard = p.billboard;
  return out;
}

/**
 * Lerp two positions on the shared animation frame. ``z`` (the 3-D orbit axis)
 * is interpolated only when either side has one; a missing side reads as the
 * cube centre (0.5), so a 2-D↔3-D toggle tweens depth in while x/y slide.
 *
 * When the two positions live in DIFFERENT frames — one a cube position and one
 * a sphere-scope member's flat ``billboard`` layout, or two billboards with
 * different anchors — no single world position exists: the dot must move in
 * VIEW space. The result then carries the target frame ``b`` plus ``from`` (the
 * start position, stripped of any animation fields) and ``mix = 1 - e``; the
 * canvas blends the two frames' projections linearly, so at e = 1 the dot is
 * exactly ``b``'s frame and at e = 0 exactly ``a``'s. Same-frame positions keep
 * today's x/y (and z) lerp, and share the billboard anchor through.
 */
export function lerpPos(a: MapPos, b: MapPos, e: number): MapPos {
  if (!sameFrame(a, b)) {
    return {
      x: b.x,
      y: b.y,
      z: b.z,
      billboard: b.billboard,
      from: stripped(a),
      mix: 1 - e,
    };
  }
  const x = a.x + (b.x - a.x) * e;
  const y = a.y + (b.y - a.y) * e;
  if (a.billboard) return { x, y, billboard: a.billboard };
  if (a.z === undefined && b.z === undefined) return { x, y };
  return { x, y, z: (a.z ?? 0.5) + ((b.z ?? 0.5) - (a.z ?? 0.5)) * e };
}

export interface EmbeddingDeps {
  model: Model;
  /** Reflect view-mode / projection changes in the status bar. */
  status: { update(m: Model): void };
  /** The active-view-modifier stack: an open scope is one chip. */
  viewMods: ViewModifierSink;
  /** Refresh mode-scoped modifier chips after a lens/view-mode switch. */
  syncViewModifiers?(): void;
  /** The canvas overlay the position animations drive (mutable, not just a repaint). */
  canvas: {
    animPositions: Map<string, MapPos> | null;
    scheduleDraw(): void;
    /** Current resolved position (scope-aware), or null when hidden. */
    worldPosForTrack(t: Track): { wx: number; wy: number; wz?: number } | null;
    /** Position ignoring any scope, for membership and open/close anchors. */
    outerPosForTrack(t: Track): { wx: number; wy: number; wz?: number } | null;
    /** The focused selected track path, when there is one. */
    focusedPath?: string | null;
    /** A track hovered from a non-canvas row, when there is one. */
    hoveredPath?: string | null;
    /** Index into `model.tracks` for the hovered canvas dot, or -1. */
    hoveredIdx?: number;
    /** True while *t* projects inside the canvas viewport. */
    isTrackInView?(t: Track): boolean;
    /** Viewport-frame coords for a raw map position (camera/blend applied). */
    viewPosForMapPos?(pos: MapPos, blend?: number): { wx: number; wy: number };
  };
  /** Render the effective projection configuration in View options. A null
   *  *settings* means "nothing to show"; *error* explains an unavailable payload. */
  renderProjectionSettings?(
    settings: ProjectionSettings | null,
    error?: string,
  ): void;
  /** Apply a preset-restored cluster granularity to the cluster panel/sliders. */
  syncClusterResolution?(): void;
  /** Re-cluster after the audio-feature blend/mask sliders change. */
  onFeaturesRecipeChanged?(): void;
}

/** Newly created scopes open 1.5× larger than the drawn/fitted region. */
export const SCOPE_OPEN_SCALE = 1.5;
/**
 * Quiet period after the last X+scroll event before a changed scope membership
 * is refined on the server. The local preview follows every frame meanwhile, so
 * a scroll gesture sends one subset fit when it settles instead of one per tick.
 */
const SCOPE_REFINE_DEBOUNCE_MS = 140;
/** Quiet period after a visibility change before the Mood axes respread. */
const MOOD_SPREAD_DEBOUNCE_MS = 240;
/** Duration of the rank-spread position/tick tween. */
const MOOD_SPREAD_TWEEN_MS = 420;
const MOOD_SCALE_REFS = [0, 0.25, 0.5, 0.75, 1];

export class EmbeddingCoordinator {
  private _embedPollTimer = 0;
  private _embedStream = new SseSubscription();
  private _embedBatchCount = 0;
  private _projectionFetchPending = false;
  /**
   * Streaming draft state: while analysis runs on an existing map, newly
   * eligible tracks are placed into the current chart by a throttled
   * ``draft=1`` projection fetch instead of waiting for the final `done` refit.
   */
  private _draftTimer: ReturnType<typeof setTimeout> | null = null;
  private _draftDirty = false;
  private _draftInFlight = false;
  private _lastDraftAt = 0;
  /** Revision of the layout currently applied (full or draft); a draft with an
   *  unchanged revision is a no-op, so idle progress never animates the map. */
  private _appliedLayoutRevision: string | null = null;
  /** Query-string → {revision, positions} map so A→B→A revisits are instant. */
  private _layoutCache = new Map<string, CachedLayout>();
  /** Deterministic lens id → radial spread offsets from its embedding map. */
  private _spreadCache = new Map<string, SpreadCacheEntry>();
  /**
   * Track-set signature of the latest deterministic layout request. Used to
   * re-apply the lens when the library stream appends tracks after the first
   * layout pass (fresh load), and to skip duplicate requests for the same set.
   */
  private _deterministicKey: {
    lensId: string;
    tracksRef: Track[];
    trackCount: number;
  } | null = null;
  /** Query-string → effective projection settings (cheap, never evicts a fit). */
  private _settingsCache = new Map<string, ProjectionSettings>();
  /** Monotonic id so a slow settings fetch cannot overwrite a newer lens/view. */
  private _settingsSeq = latestSeq();
  /** What the influences panel currently shows (payload identity + error), so a
   *  resync of an unchanged view never recreates its rows or closes its folds. */
  private _renderedSettings:
    | { settings: ProjectionSettings | null; error?: string }
    | null = null;

  /** Source-weight Jacobian at the last fetched weights, for live drags. */
  private _weightJacobian: WeightJacobian | null = null;
  /** Query string the cached Jacobian was evaluated at (empty = none). Also
   *  gates application: the key carries ``dims=3``, so a Jacobian fetched for
   *  the other dimensionality is never applied to the current view. */
  private _jacobianKey = "";
  /** Monotonic id so a slow Jacobian fetch cannot overwrite a newer one. */
  private _jacobianSeq = latestSeq();
  /** Re-reads the iteration control from the model's per-dimensionality override; set by
   *  ``bindTsneIterationControl`` and invoked on lens/dims switch so every
   *  projection control reflects the active view's stored values. */
  private _resyncTsneControl: (() => void) | null = null;
  /** Re-reads the Mood axes selects from the model and fetched axis list. */
  private _resyncMoodControls: (() => void) | null = null;
  /** Close hook for the open on-canvas Mood axis list picker. */
  private _moodPickerClose: (() => void) | null = null;
  /** Close hook for the open saved-views preset menu. */
  private _presetMenuClose: (() => void) | null = null;

  private _animFrame = 0;
  /**
   * Own rAF handle for the 3-D camera-blend tween. Deliberately NOT the shared
   * `_animFrame`: it writes only `view3dBlend` (a camera parameter, never a dot
   * position), so it must be able to run alongside a position lerp — a 2-D↔3-D
   * toggle starts the blend tween and the position tween together on the new
   * layout, on their own frames — without either cancelling the other.
   */
  private _blendFrame = 0;
  /**
   * Camera-blend target (0 or 1) of an in-flight 2-D↔3-D toggle whose layout
   * has not applied yet. `_applyPositions` consumes it and starts the blend and
   * position tweens together; a re-toggle simply overwrites it, dropping the
   * old pending target. Null while no toggle is waiting on a layout.
   */
  private _toggleTarget: 0 | 1 | null = null;
  /** Monotonic request id; a slow projection must not overwrite a newer one. */
  private _projectionSeq = latestSeq();
  /**
   * Track whose on-screen position the next applied layout should keep (hovered
   * track first, else the focused selected track). Captured when a lens switch
   * or 2-D↔3-D toggle starts; consumed by `_applyPositions`.
   */
  private _alignAnchorPath: string | null = null;
  private _fixedMaps = new Map<string, Promise<FixedMap | null>>();
  /** Monotonic request id for scope recomputes (lens switch / resize). */
  private _scopeSeq = latestSeq();
  /** Id of the active `scope` modifier chip, or null when no scope is open. */
  private _scopeModifierId: string | null = null;
  /**
   * Selection cleared when a selection-fitted scope opened. Restored when the
   * scope exits, unless the user made another selection in the meantime.
   */
  private _scopeSelectionRestore: {
    paths: string[];
    /** Selected-paths snapshot while the scope owns an untouched empty selection. */
    baseline: string;
    dirty: boolean;
  } | null = null;
  /** Coalesce identical scope-subset projection requests (rapid resize). */
  private _scopeLayoutFlight = keyedInFlight<string, Map<string, MapPos>>();
  /** Raw subset-lens coordinates for the last fitted scope membership. */
  private _scopeRawCache: {
    signature: string;
    raw: Map<string, MapPos>;
    memberPaths: Set<string>;
  } | null = null;
  /** Cached outer (pre-scope) track positions for fast membership scans. */
  private _scopeOuterCache: {
    count: number;
    items: Array<{ track: Track; wx: number; wy: number; wz?: number }>;
    byPath: Map<string, { wx: number; wy: number; wz?: number }>;
  } | null = null;
  private _scopeRefineTimer: ReturnType<typeof setTimeout> | null = null;
  private _scopeResizeIdleTimer: ReturnType<typeof setTimeout> | null = null;
  private _scopeRefinePending: Scope | null = null;
  /** Retry timer for deterministic lenses whose server fetch is not ready yet. */
  private _fixedRetryTimer: ReturnType<typeof setTimeout> | null = null;
  /** Debounce timer for re-spreading the visible Mood axes subset. */
  private _moodSpreadTimer: ReturnType<typeof setTimeout> | null = null;
  /** Supercedes an in-flight Mood spread tween. */
  private _moodSpreadSeq = latestSeq();
  /** True while the shared frame is driving the Mood spread tween. */
  private _moodSpreadActive = false;
  /** Lens/source pairs already warned about a server-disabled source. */
  private _warnedDisabledSources = new Set<string>();
  /** Coalesce per-job SSE progress into one status/DOM tick per 100 ms. */
  private _progressFlush = throttle(() => {
    const m = this.deps.model;
    this.deps.status.update(m);
    this.deps.canvas.scheduleDraw();
  }, 100);

  /** Toggle the scope-refining state; the canvas draws the in-scope progress pill. */
  private _setScopeRefining(active: boolean): void {
    const m = this.deps.model;
    if (m.scopeRefining === active) return;
    m.scopeRefining = active;
    this.deps.canvas.scheduleDraw();
  }

  constructor(private deps: EmbeddingDeps) {
    this.deps.model.on("change", () => {
      this._onScopeSelectionChange();
      this._scheduleMoodSpread();
      this._refreshDeterministicLayout();
    });
  }

  /**
   * Re-run a deterministic lens when the track set changes after its layout was
   * built. Library loading streams batches after the first flush, and the
   * deterministic layout (including its embedding spread) is computed from the
   * tracks present at that moment; without this refresh later tracks never get
   * positions or arrive with stale/empty spread and collapse onto the exact
   * key/BPM markers on the guide.
   */
  private _refreshDeterministicLayout(): void {
    const m = this.deps.model;
    if (this._evalInert) return;
    const lens = m.lens();
    if (lens.kind !== "deterministic") return;
    // Wait for the library stream to finish; a partial layout would just flash
    // and be superseded by the next change event.
    if (!m.allTracks.length || m.libraryLoadProgress !== null) return;
    const key = this._deterministicKey;
    if (
      key &&
      key.lensId === lens.id &&
      key.tracksRef === m.allTracks &&
      key.trackCount === m.allTracks.length
    ) {
      return;
    }
    void this._applyDeterministic(lens);
  }

  /** Drop cached scope membership/raw layout (after outer layout or scope changes). */
  private _invalidateScopeCaches(clearOuter = true): void {
    this._scopeRawCache = null;
    if (clearOuter) this._scopeOuterCache = null;
  }

  /** Cancel pending debounced scope refinement and clear interactive-resize state. */
  private _clearScopeTimers(): void {
    if (this._scopeRefineTimer !== null) {
      clearTimeout(this._scopeRefineTimer);
      this._scopeRefineTimer = null;
    }
    if (this._scopeResizeIdleTimer !== null) {
      clearTimeout(this._scopeResizeIdleTimer);
      this._scopeResizeIdleTimer = null;
    }
    this._scopeRefinePending = null;
    const m = this.deps.model;
    if (m.scopeResizing) {
      m.scopeResizing = false;
      this.deps.canvas.scheduleDraw();
    }
  }

  /** Mark the rapid-resize window; the canvas uses it to skip the glass blur. */
  private _markScopeResizing(): void {
    const m = this.deps.model;
    m.scopeResizing = true;
    if (this._scopeResizeIdleTimer !== null) {
      clearTimeout(this._scopeResizeIdleTimer);
    }
    this._scopeResizeIdleTimer = setTimeout(() => {
      this._scopeResizeIdleTimer = null;
      if (!m.scopeResizing) return;
      m.scopeResizing = false;
      this.deps.canvas.scheduleDraw();
    }, SCOPE_REFINE_DEBOUNCE_MS);
  }

  /** Outer (pre-scope) positions for every placeable track, cached per layout. */
  private _scopeOuterPositions(): Array<{
    track: Track;
    wx: number;
    wy: number;
    wz?: number;
  }> {
    const m = this.deps.model;
    const n = m.allTracks.length;
    if (this._scopeOuterCache?.count === n) return this._scopeOuterCache.items;
    const items: Array<{ track: Track; wx: number; wy: number; wz?: number }> = [];
    const byPath = new Map<string, { wx: number; wy: number; wz?: number }>();
    for (const t of m.allTracks) {
      const p = this.deps.canvas.outerPosForTrack(t);
      if (p) {
        items.push({ track: t, wx: p.wx, wy: p.wy, wz: p.wz });
        byPath.set(t.path, { wx: p.wx, wy: p.wy, wz: p.wz });
      }
    }
    this._scopeOuterCache = { count: n, items, byPath };
    return items;
  }

  /** Stable identity of a scope lens + its in-scope track set. */
  private _scopeSignature(lensId: string, inScope: readonly Track[]): string {
    return `${lensId}|${inScope.map((t) => t.path).join("\u0000")}`;
  }

  private _selectionSnapshot(): string {
    return [...this.deps.model.selected].sort().join("\u0000");
  }

  private _onScopeSelectionChange(): void {
    const restore = this._scopeSelectionRestore;
    if (!restore || restore.dirty) return;
    if (this._selectionSnapshot() !== restore.baseline) restore.dirty = true;
  }

  private _maybeRestoreScopeSelection(): void {
    const restore = this._scopeSelectionRestore;
    this._scopeSelectionRestore = null;
    if (!restore || restore.dirty) return;
    if (this.deps.model.selected.size > 0) return;
    this.deps.model.replaceSelection(restore.paths);
  }

  /** Eval-gallery compute gate: no projection/lens/scope/weight work while active. */
  private get _evalInert(): boolean {
    return this.deps.model.evalMode;
  }

  /** Cancel the in-flight position animation, if any (shared overlay invariant). */
  cancelAnimation(): void {
    cancelAnimationFrame(this._animFrame);
    // The position overlay is owned by the shared frame; cancelling the frame
    // without clearing it would leave the map frozen on interpolated positions.
    this.deps.canvas.animPositions = null;
  }

  /**
   * Animate the viewport (camera) to *target* on the shared animation frame.
   *
   * A viewport move is not a *dot* position animation, but it shares the one frame
   * so a fit can never interleave with an in-flight position lerp. Re-fits during
   * the tween cancel it and start from wherever the camera has reached.
   */
  tweenViewport(
    target: { ox: number; oy: number; zoom: number },
    ms = 420,
  ): void {
    const m = this.deps.model;
    const cv = this.deps.canvas;
    cancelAnimationFrame(this._animFrame);
    cv.animPositions = null;
    const from = { ox: m.vp.ox, oy: m.vp.oy, zoom: m.vp.zoom };
    const t0 = performance.now();
    const step = () => {
      const t = Math.min(1, (performance.now() - t0) / Math.max(1, ms));
      const e = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
      m.vp.ox = from.ox + (target.ox - from.ox) * e;
      m.vp.oy = from.oy + (target.oy - from.oy) * e;
      m.vp.zoom = from.zoom + (target.zoom - from.zoom) * e;
      cv.scheduleDraw();
      if (t < 1) {
        this._animFrame = requestAnimationFrame(step);
      } else {
        m.vp.ox = target.ox;
        m.vp.oy = target.oy;
        m.vp.zoom = target.zoom;
        m.saveLS();
        cv.scheduleDraw();
      }
    };
    this._animFrame = requestAnimationFrame(step);
  }

  /** Stop background work: the model-ready poll and the generation SSE stream. */
  stop(): void {
    this.closeMoodAxisPicker();
    this.closeLensPresetMenu();
    this._clearMoodSpread();
    clearTimeout(this._embedPollTimer);
    this._embedPollTimer = 0;
    if (this._fixedRetryTimer !== null) {
      clearTimeout(this._fixedRetryTimer);
      this._fixedRetryTimer = null;
    }
    this._progressFlush.cancel();
    this._cancelDraft();
    // A projection / draft request still in flight belongs to the stopped
    // library scope; its response must not land on the next one.
    this._projectionSeq.next();
    this._projectionFetchPending = false;
    this._appliedLayoutRevision = null;
    this._closeEmbeddingStream();
    cancelAnimationFrame(this._blendFrame);
    this.cancelAnimation();
  }

  /** Drop all cached layouts (e.g. after a full library reload).
   *
   *  A layout revision change also invalidates the weight Jacobian: its base
   *  positions are tied to the *old* layout, so it must be re-fetched at the new
   *  revision or a live drag would approximate around a stale frame.
   */
  invalidateLayoutCache(): void {
    this._layoutCache.clear();
    this._spreadCache.clear();
    this._deterministicKey = null;
    this._fixedMaps.clear();
    this._appliedLayoutRevision = null;
    this._cancelDraft();
    this.invalidateWeightJacobian();
  }

  /**
   * Apply a precomputed eval-artifact position map (the layout-evaluation
   * gallery), animating from the current positions on the one shared animation
   * frame. Intentionally independent of lens/weights: the map is read-only and
   * never triggers a projection fetch. Switching maps animates the transition the
   * same way a lens switch does, so selection/colour/filters stay stable.
   *
   * *dims* commits the artifact dimensionality only after its positions are
   * applied; a paired 2-D↔3-D switch also tweens the camera blend through the
   * existing `_tweenBlend` frame so the dots and the orbit arrive together.
   */
  applyPrecomputedPositions(
    positions: Map<string, { x: number; y: number; z?: number }>,
    dims: EvalDims = 2,
  ): void {
    const m = this.deps.model;
    m.embeddingsReady = true;
    const targetBlend = dims === 3 ? 1 : 0;
    const toggles =
      m.evalMode && (m.evalDims !== dims || m.view3dBlend !== targetBlend);
    // `_animatePositionUpdate` snapshots the current positions first, then sets
    // the new map and lerps between them on the shared frame.
    this._animatePositionUpdate(positions, toggles ? TOGGLE_MS : undefined);
    if (!m.evalMode) return;
    m.setEvalDims(dims);
    this._tweenBlend(targetBlend);
  }

  /** Refetch the layout after a weight change (the query string carries them).
   *
   *  Safe to call from any view mode: when the map has never been drawn there is
   *  nothing to refresh (the next entry fetches with the new weights), and when it
   *  has, the new positions are stored so switching to the map animates to them.
   */
  refreshProjection(): Promise<void> {
    if (this._evalInert) return Promise.resolve();
    const m = this.deps.model;
    if (m.lens().kind !== "projection") return Promise.resolve();
    // The applied weights/budget are part of the settings query, so refresh even
    // when there is no layout to refetch yet.
    void this.refreshProjectionSettings();
    if (!m.embeddingsReady) return Promise.resolve();
    return this._fetchProjection();
  }

  /**
   * Fetch the effective projection configuration for the active query.
   *
   * The backend parses the same query as the layout route and returns every
   * source's influence, including fixed/disabled blocks, so the influences panel
   * never re-derives recipe rules. Cached per query string; a response for a
   * stale lens/dimensionality/budget is dropped by sequence. Eval galleries are
   * compute-inert: they show a fixed note and never hit production endpoints.
   */
  async refreshProjectionSettings(): Promise<void> {
    if (!this.deps.renderProjectionSettings) return;
    if (this._evalInert) {
      this._settingsSeq.next();
      this._renderSettings(
        null,
        "Fixed evaluation configuration — see the gallery metadata.",
      );
      return;
    }
    const m = this.deps.model;
    if (m.lens().kind !== "projection") {
      this._settingsSeq.next();
      this._renderSettings(null);
      return;
    }
    const qs = this._projectionQueryString();
    const cached = this._settingsCache.get(qs);
    if (cached) {
      this._renderSettings(cached);
      return;
    }
    const seq = this._settingsSeq.next();
    try {
      // Inline error below: a failed settings read must not also toast.
      const settings = await api<ProjectionSettings>(
        `/api/embeddings/projection-settings?${qs}`,
        undefined,
        true,
      );
      // A newer request (lens/dimensionality/budget) or a moved view wins.
      if (!this._settingsSeq.isCurrent(seq)) return;
      if (qs !== this._projectionQueryString()) return;
      this._settingsCache.delete(qs);
      this._settingsCache.set(qs, settings);
      if (this._settingsCache.size > SETTINGS_CACHE_MAX) {
        const oldest = this._settingsCache.keys().next().value;
        if (oldest !== undefined) this._settingsCache.delete(oldest);
      }
      this._renderSettings(settings);
    } catch {
      // Never leave an older payload on screen pretending it describes this view.
      if (!this._settingsSeq.isCurrent(seq)) return;
      if (qs !== this._projectionQueryString()) return;
      this._settingsCache.delete(qs);
      this._renderSettings(
        null,
        "Projection settings unavailable — switch lens to retry.",
      );
    }
  }

  /**
   * Publish the settings payload to the panel unless it is already on screen.
   *
   * A repeated resync resolves the *same* cached payload object, so identity is
   * an exact "nothing changed" test: re-rendering would rebuild every influence
   * row and collapse the open *Processing (effective)* fold for no reason.
   */
  private _renderSettings(
    settings: ProjectionSettings | null,
    error?: string,
  ): void {
    const shown = this._renderedSettings;
    if (shown && shown.settings === settings && shown.error === error) return;
    this._renderedSettings = { settings, error };
    if (error === undefined) this.deps.renderProjectionSettings?.(settings);
    else this.deps.renderProjectionSettings?.(settings, error);
  }

  /**
   * Set the openTSNE iteration-budget override for the *active* dimensionality
   * (``d2``/``d3``) and refetch the layout. ``nIter`` / ``early`` of ``null``
   * restores the recipe default (no override sent). Persisted through the model
   * per-dimensionality, so all 2-D map lenses share the 2-D budget and 3-D keeps
   * its own. Only the coordinator mutates projection state.
   */
  setTsneIteration(nIter: number | null, early: number | null): void {
    const m = this.deps.model;
    const cur = m.tsneIterationFor();
    if (cur.nIter === nIter && cur.early === early) return;
    m.setTsneIterationForActiveView(nIter, early);
    m.saveLS();
    if (this._evalInert) return;
    this.invalidateLayoutCache();
    void this.refreshProjection();
  }

  /** Switch the map layout mode and refetch when it changes. */
  setLayoutMode(mode: "hierarchical" | "tsne"): void {
    const m = this.deps.model;
    if (m.layoutModeFor() === mode) return;
    m.setLayoutModeForActiveView(mode);
    m.saveLS();
    if (this._evalInert) return;
    this.invalidateLayoutCache();
    void this.refreshProjection();
  }

  /** Set or clear the explicit final-perplexity override and refetch. */
  setPerplexity(perplexity: number | null): void {
    const m = this.deps.model;
    const target =
      perplexity === null || perplexity === Model.DEFAULT_PERPLEXITY
        ? null
        : perplexity;
    if (m.perplexityFor() === target) return;
    m.setPerplexityForActiveView(target);
    m.saveLS();
    if (this._evalInert) return;
    this.invalidateLayoutCache();
    void this.refreshProjection();
  }

  /** Patch one or more projection tuning knobs and refetch when they change. */
  setProjectionTuning(patch: Partial<ProjectionTuning>): void {
    const m = this.deps.model;
    const next = sanitizeProjectionTuning({ ...m.projectionTuning, ...patch });
    // Cross-field invariants mirror the backend parser: a bad edit is rejected
    // (leaving the stored value) instead of producing a 400 request.
    if (next.coarseMinFraction >= next.coarseMaxFraction) return;
    if (next.coarseIterationBudget < next.coarseLevels) return;
    if (JSON.stringify(next) === JSON.stringify(m.projectionTuning)) return;
    m.setProjectionTuningForActiveView(next);
    m.saveLS();
    if (this._evalInert) return;
    this.invalidateLayoutCache();
    void this.refreshProjection();
    if ("featuresBlend" in patch || "featuresMask" in patch) {
      void this.deps.onFeaturesRecipeChanged?.();
    }
  }

  /** Restore every projection setting to its default (tuning, layout, budget,
   *  perplexity, 2-D) and refetch once. Weight resets live in the analysis
   *  coordinator (they also own the server-side cluster rebuild). */
  resetProjectionDefaults(): void {
    const m = this.deps.model;
    m.setLayoutModeForActiveView(Model.DEFAULT_LAYOUT_MODE);
    m.setPerplexityForActiveView(null);
    // Clear both dimensionality budgets, not just the active one.
    m.tsneIteration = {};
    const featuresChanged =
      m.projectionTuning.featuresBlend !==
        DEFAULT_PROJECTION_TUNING.featuresBlend ||
      m.projectionTuning.featuresMask !==
        DEFAULT_PROJECTION_TUNING.featuresMask;
    m.setProjectionTuningForActiveView({ ...DEFAULT_PROJECTION_TUNING });
    m.saveLS();
    if (this._evalInert) return;
    this.invalidateLayoutCache();
    this._resyncTsneControl?.();
    if (featuresChanged) void this.deps.onFeaturesRecipeChanged?.();
    if (m.view3d.on) {
      void this.setView3D(false);
    } else {
      void this.refreshProjection();
    }
  }

  /** Named presets for the openTSNE iteration control.
   *
   *  Balanced (250/150) is the default production profile and matches the
   *  server recipe's budget; Fast and Gallery are cheaper/longer named profiles. */
  private static readonly TSNE_PRESETS: Record<
    string,
    { nIter: number; early: number }
  > = {
    fast: { nIter: 100, early: 100 },
    balanced: { nIter: 250, early: 150 },
    gallery: { nIter: 500, early: 250 },
  };

  /** Bind the Mood-axes X/Y selects in View options. Populated from the
   *  backend-exposed calibrated contrasts; the selects only mutate via
   *  :meth:`setMoodAxis`, the single owner of axis selection and refetch. */
  bindMoodAxisControls(): void {
    const $x = document.getElementById(
      "mood-x-axis-select",
    ) as HTMLSelectElement | null;
    const $y = document.getElementById(
      "mood-y-axis-select",
    ) as HTMLSelectElement | null;
    const $spread = document.getElementById(
      "mood-spread-toggle",
    ) as HTMLInputElement | null;
    if (!$x && !$y && !$spread) return;
    let optionsKey = "";
    const readModel = () => {
      const m = this.deps.model;
      const key = m.moodAxisOptions.map((a) => `${a.pos}:${a.neg}`).join("|");
      if (key !== optionsKey) {
        optionsKey = key;
        const fill = (select: HTMLSelectElement | null) => {
          if (!select) return;
          select.replaceChildren(
            ...m.moodAxisOptions.map((axis) => {
              const option = document.createElement("option");
              option.value = axis.pos;
              option.textContent = moodAxisLabel(axis);
              option.title = `Genre reliability |d| = ${axis.reliability.toFixed(2)}`;
              return option;
            }),
          );
        };
        fill($x);
        fill($y);
      }
      if ($x) $x.value = m.moodXAxis;
      if ($y) $y.value = m.moodYAxis;
      if ($spread) $spread.checked = m.moodSpread;
    };
    this._resyncMoodControls = readModel;
    readModel();
    $x?.addEventListener("change", () => {
      this.setMoodAxis("x", $x.value);
      readModel();
    });
    $y?.addEventListener("change", () => {
      this.setMoodAxis("y", $y.value);
      readModel();
    });
    $spread?.addEventListener("change", () => {
      this.setMoodSpread($spread.checked);
      readModel();
    });
  }

  /**
   * Bind the openTSNE iteration control in the view-options panel. The select
   * applies a named preset; the numeric fields allow an explicit budget. Both
   * mutate only via :meth:`setTsneIteration` (the single projection-owning seam).
   */
  bindTsneIterationControl(): void {
    const $preset = document.getElementById(
      "tsne-iteration-preset",
    ) as HTMLSelectElement | null;
    const $nIter = document.getElementById(
      "tsne-n-iter",
    ) as HTMLInputElement | null;
    const $early = document.getElementById(
      "tsne-early-iter",
    ) as HTMLInputElement | null;
    const $layout = document.getElementById(
      "layout-mode-select",
    ) as HTMLSelectElement | null;
    const $dims = document.getElementById(
      "dimensions-select",
    ) as HTMLSelectElement | null;
    const $perplexity = document.getElementById(
      "perplexity-slider",
    ) as HTMLInputElement | null;
    const $perplexityValue = document.getElementById("perplexity-value");
    // Projection tuning controls, keyed by model field. The input id is derived
    // from the query-param name (kebab-case) so the markup and the spec cannot
    // drift apart; the feature mask uses six checkboxes instead.
    const tuningInputs = new Map<keyof ProjectionTuning, HTMLElement>();
    for (const key of Object.keys(PROJECTION_TUNING_SPECS) as (keyof ProjectionTuning)[]) {
      if (key === "featuresMask") continue;
      const id = PROJECTION_TUNING_SPECS[key].param.replaceAll("_", "-");
      const el = document.getElementById(id) as HTMLElement | null;
      if (el) tuningInputs.set(key, el);
    }
    const maskBoxes = [
      ...document.querySelectorAll<HTMLInputElement>("[data-feature-mask]"),
    ];
    const $blendValue = document.getElementById("features-blend-value");
    if (
      !$preset &&
      !$nIter &&
      !$early &&
      !$layout &&
      !$dims &&
      !$perplexity &&
      tuningInputs.size === 0 &&
      maskBoxes.length === 0
    ) {
      return;
    }

    let lastBudgetKey = "";
    const readModel = (force = false) => {
      const m = this.deps.model;
      const ti = m.tsneIterationFor();
      const layout = m.layoutModeFor();
      const perplexity =
        m.perplexityFor() ?? Model.DEFAULT_PERPLEXITY;
      const tuning = m.projectionTuning;
      // Writing the fields is a *resync*, not a repaint: it must not run on an
      // unchanged tick, or a half-typed budget is replaced under the cursor. Only
      // a changed stored value / active dimensionality rewrites them.
      const key = `${layout}:${m.is3d ? "3" : "2"}:${ti.nIter}:${ti.early}:${perplexity}:${JSON.stringify(tuning)}`;
      if (!force && key === lastBudgetKey) return;
      lastBudgetKey = key;
      if ($layout) $layout.value = layout;
      if ($dims) $dims.value = m.is3d ? "3" : "2";
      if ($perplexity) $perplexity.value = String(perplexity);
      if ($perplexityValue) $perplexityValue.textContent = String(perplexity);
      if ($nIter) $nIter.value = ti.nIter == null ? "" : String(ti.nIter);
      if ($early) $early.value = ti.early == null ? "" : String(ti.early);
      if ($preset) {
        const presetId = Object.entries(EmbeddingCoordinator.TSNE_PRESETS).find(
          ([, v]) => v.nIter === ti.nIter && v.early === ti.early,
        )?.[0];
        // An explicit budget that matches no named preset reads as Custom, not as
        // Default: the stored override must be visible after a reopen/reload.
        $preset.value = presetId ?? "custom";
      }
      for (const [field, el] of tuningInputs) {
        const value = tuning[field];
        if (el instanceof HTMLInputElement && el.type === "checkbox") {
          el.checked = Boolean(value);
        } else if (el instanceof HTMLInputElement || el instanceof HTMLSelectElement) {
          el.value = String(value);
        }
      }
      for (const box of maskBoxes) {
        const idx = Number(box.dataset.featureMask);
        box.checked = tuning.featuresMask[idx] === "1";
      }
      if ($blendValue) {
        $blendValue.textContent = tuning.featuresBlend.toFixed(2);
      }
    };
    this._resyncTsneControl = readModel;
    readModel();

    $layout?.addEventListener("change", () => {
      this.setLayoutMode($layout.value === "tsne" ? "tsne" : "hierarchical");
      readModel(true);
    });
    $dims?.addEventListener("change", () => {
      void this.setView3D($dims.value === "3");
      readModel(true);
    });
    $perplexity?.addEventListener("input", () => {
      if ($perplexityValue) $perplexityValue.textContent = $perplexity.value;
    });
    $perplexity?.addEventListener("change", () => {
      const value = _parseBoundedOverride(
        $perplexity.value.trim(),
        Model.PERPLEXITY_MIN,
        Model.PERPLEXITY_MAX,
      );
      if (value === undefined || value === null) {
        readModel(true);
        return;
      }
      this.setPerplexity(value);
      readModel(true);
    });
    $preset?.addEventListener("change", () => {
      // ``custom`` is display-only; membership decides whether this is a preset.
      if (!($preset.value in EmbeddingCoordinator.TSNE_PRESETS)) return;
      const p = EmbeddingCoordinator.TSNE_PRESETS[$preset.value];
      this.setTsneIteration(p.nIter, p.early);
      readModel(true);
    });
    $nIter?.addEventListener("change", () => {
      const nIter = _parseBoundedOverride($nIter.value.trim(), 50, 2000);
      if (nIter === undefined) {
        // Invalid (out of range, decimal, non-numeric): show the actual stored
        // budget rather than leaving the rejected text in the field.
        readModel(true);
        return;
      }
      this.setTsneIteration(nIter, this.deps.model.tsneIterationFor().early);
      readModel(true);
    });
    $early?.addEventListener("change", () => {
      const early = _parseBoundedOverride($early.value.trim(), 0, 1000);
      if (early === undefined) {
        readModel(true);
        return;
      }
      this.setTsneIteration(this.deps.model.tsneIterationFor().nIter, early);
      readModel(true);
    });

    for (const [field, el] of tuningInputs) {
      const spec = PROJECTION_TUNING_SPECS[field];
      if (el instanceof HTMLInputElement && el.type === "range") {
        el.addEventListener("input", () => {
          if (field === "featuresBlend" && $blendValue) {
            $blendValue.textContent = Number(el.value).toFixed(2);
          }
        });
      }
      el.addEventListener("change", () => {
        let value: ProjectionTuning[keyof ProjectionTuning];
        if (spec.kind === "bool") {
          value = (el as HTMLInputElement).checked;
        } else if (spec.kind === "choice") {
          value = (el as HTMLSelectElement).value;
        } else if (spec.kind === "int") {
          const parsed = _parseBoundedOverride(
            (el as HTMLInputElement).value.trim(),
            spec.min!,
            spec.max!,
          );
          if (parsed === undefined || parsed === null) {
            readModel(true);
            return;
          }
          value = parsed;
        } else {
          const raw = (el as HTMLInputElement).value.trim();
          const parsed = Number(raw);
          if (
            raw === "" ||
            !Number.isFinite(parsed) ||
            parsed < spec.min! ||
            parsed > spec.max!
          ) {
            readModel(true);
            return;
          }
          value = parsed;
        }
        // Rejected edits (out-of-range / cross-field invariant) leave the
        // model unchanged; readModel(true) restores the stored value.
        this.setProjectionTuning({ [field]: value } as Partial<ProjectionTuning>);
        readModel(true);
      });
    }
    if (maskBoxes.length > 0) {
      const commitMask = () => {
        const bits = Array.from({ length: FEATURE_MASK_LABELS.length }, (_, i) => {
          const box = maskBoxes.find((b) => Number(b.dataset.featureMask) === i);
          return box?.checked ? "1" : "0";
        }).join("");
        this.setProjectionTuning({ featuresMask: bits });
        readModel(true);
      };
      for (const box of maskBoxes) box.addEventListener("change", commitMask);
    }
  }

  /**
   * Toggle the 3-D orbit view. A projection lens is refetched so the positions
   * carry z; deterministic lenses stay 2-D and the flag just flips without
   * a fetch. Layouts are cached by query string (with vs. without `dims=3`), so
   * a back-and-forth toggle is instant. The camera blend tween and the position
   * lerp start together, at the same length, once the toggled layout is in hand
   * (`_applyPositions` consumes `_toggleTarget`): entering fades from head-on
   * orthographic out to the orbit angle while the dots gain depth, leaving
   * reverses both. If the fetch never applies (failure, superseded, nothing to
   * place), `finally` still runs the camera tween alone so the blend completes.
   *
   * An open scope survives the toggle: its shape converts with the view (circle
   * → sphere entering, sphere → circle leaving) and it re-lays out over the NEW
   * outer layout once the refetch has landed — membership is decided in the
   * dimensionality being entered. The scope chip stays put.
   */
  async setView3D(on: boolean): Promise<void> {
    const m = this.deps.model;
    if (this._evalInert || m.view3d.on === on) return;
    const anchorPath = this._lensAlignAnchor();
    m.view3d.on = on;
    m.saveLS();
    this.deps.status.update(m);
    this.deps.canvas.scheduleDraw();
    // The view-options folds depend on the dimensionality (iteration budget,
    // perspective strength), and the settings fetch is part of the same sync.
    this.syncLensChrome();
    if (m.lens().kind === "projection") {
      // Hold the blend target until the toggled layout is in hand: the camera
      // tween and the position lerp then start together (see `_applyPositions`),
      // so the switch reads as one gesture instead of rotate-then-move. A
      // re-toggle just overwrites the target; a fetch that never applies
      // (failure, superseded, nothing to place) still completes the camera in
      // `finally` below.
      this._alignAnchorPath = anchorPath;
      this._toggleTarget = on ? 1 : 0;
      try {
        if (m.embeddingPositions.size === 0) await this.ensureAndProject();
        else await this._fetchProjection();
      } finally {
        const target = this._toggleTarget;
        this._toggleTarget = null;
        if (target !== null) {
          this._alignAnchorPath = null;
          this._tweenBlend(target);
        }
      }
    } else {
      // Deterministic lenses never render 3-D: flip the blend instantly.
      this._tweenBlend(on ? 1 : 0);
    }
    // Convert and re-lay out an open scope over the new outer positions. Only a
    // projection lens ever renders 3-D, so `is3d` (not the bare flag) picks the
    // shape: on a deterministic lens the toggle is a no-op and the scope keeps
    // its 2-D shape.
    if (m.scope) {
      const next = this._convertScopeShape(m.scope);
      if (next !== m.scope) {
        this._clearScopeTimers();
        this._invalidateScopeCaches();
        const start = new Map(m.scopePositions);
        m.scope = next;
        const targets = await this._relayoutScope(next);
        if (targets) this._animateOverlay(start, targets);
      }
    }
  }

  /**
   * Tween the 3-D camera blend (`view3dBlend`) to *target* (0 = head-on
   * orthographic, 1 = full orbit + perspective) on its OWN frame (`_blendFrame`),
   * so a re-toggle cancels the in-flight tween and continues from wherever the
   * blend has reached. A 2-D↔3-D toggle starts it from `_applyPositions`
   * alongside the position lerp at the same length, so the camera and the dots
   * arrive together. On a non-projection production lens nothing ever renders
   * 3-D, so the blend is set instantly instead of animating a no-op; the eval
   * gallery is the exception (its artifact, not the lens, decides).
   */
  private _tweenBlend(target: number, ms = TOGGLE_MS): void {
    const m = this.deps.model;
    const cv = this.deps.canvas;
    // Eval galleries can pair a 3-D artifact with any production lens, so the
    // dimensionality — not the lens kind — decides whether the blend animates.
    if (!m.evalMode && m.lens().kind !== "projection") {
      m.view3dBlend = target;
      return;
    }
    const from = m.view3dBlend;
    if (from === target) return;
    cancelAnimationFrame(this._blendFrame);
    const t0 = performance.now();
    const step = () => {
      const t = Math.min(1, (performance.now() - t0) / ms);
      const e = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
      m.view3dBlend = from + (target - from) * e;
      cv.scheduleDraw();
      if (t < 1) {
        this._blendFrame = requestAnimationFrame(step);
      } else {
        m.view3dBlend = target;
        cv.scheduleDraw();
      }
    };
    this._blendFrame = requestAnimationFrame(step);
  }

  /** Fetch the source-weight Jacobian at the current weights, once per weights.
   *
   *  The server evaluates it at the weights it is queried with, so the base
   *  vector must match the one the drag starts from. It costs one projection per
   *  source, so the result is cached by the query string — 2-D and 3-D payloads
   *  cache separately, as the key carries ``dims=3``: reopening the panel or
   *  dragging back to the same weights must not recompute it. A failed fetch
   *  leaves the approximation unavailable and the drag falls back to the full
   *  recompute.
   */
  async fetchWeightJacobian(): Promise<void> {
    if (this._evalInert) return;
    const m = this.deps.model;
    if (!m.embeddingsReady || m.lens().kind !== "projection") return;
    const qs = this._projectionQueryString();
    if (this._weightJacobian && this._jacobianKey === qs) return;
    // Capture the query key at request start: by response time the view may have
    // changed dimensionality/sources/iteration/scope, or the baseline weights may
    // have been re-applied. A response for a stale key must not be cached.
    const seq = this._jacobianSeq.next();
    try {
      const raw = await api<unknown>(
        `/api/embeddings/projection?${qs}&jacobian=1`,
      );
      // A newer fetch started (a re-apply while this was in flight), or the view
      // moved on (dims/sources/iteration/scope/baseline): drop this response.
      if (!this._jacobianSeq.isCurrent(seq)) return;
      if (qs !== this._projectionQueryString()) return;
      const jac = parseWeightJacobian(raw);
      // Guard the response's baseline: the Jacobian's base positions step from a
      // specific layout revision, so a response computed at an older revision than
      // the layout currently in hand must not be cached (a drag would approximate
      // around a stale frame).
      if (jac && this._jacobianBaselineCurrent(jac)) {
        this._weightJacobian = jac;
        this._jacobianKey = qs;
      }
    } catch {
      // Only clear the cache for the fetch that is still current — a stale
      // failure must not wipe a newer, valid Jacobian.
      if (this._jacobianSeq.isCurrent(seq)) {
        this._weightJacobian = null;
        this._jacobianKey = "";
      }
    }
  }

  /** Drop the cached Jacobian (the applied weights changed, so its base is stale). */
  invalidateWeightJacobian(): void {
    this._jacobianSeq.next();
    this._weightJacobian = null;
    this._jacobianKey = "";
  }

  /** Approximate positions for a live slider drag; false when unavailable.
   *
   *  The Jacobian carries the base positions it was evaluated at, so repeated
   *  drag events each step from that same base rather than compounding. It is
   *  only applied when its query key matches the current projection query, so a
   *  Jacobian fetched for the other dimensionality (2-D vs 3-D) is never applied
   *  to the wrong view.
   */
  applyApproximateWeights(weights: Record<string, number>): boolean {
    if (this._evalInert) return false;
    const m = this.deps.model;
    if (
      !this._weightJacobian ||
      // An empty Jacobian (e.g. the 3-D degenerate fallback) has no derivative;
      // holding the exact baseline is not a preview.
      !hasWeightDeltas(this._weightJacobian) ||
      // A Jacobian fetched for the other dimensionality (2-D vs 3-D) must never
      // be applied: the key carries ``dims=3``, so it only matches the current
      // projection query.
      this._jacobianKey !== this._projectionQueryString() ||
      // The layout moved on (a revision change with the same query, e.g. new
      // analysis work): a Jacobian whose base is the old layout must not steer
      // the new one.
      !this._jacobianBaselineCurrent(this._weightJacobian) ||
      m.embeddingPositions.size === 0
    )
      return false;
    m.embeddingPositions = approximatePositions(this._weightJacobian, weights);
    this.deps.canvas.scheduleDraw();
    return true;
  }

  /**
   * Restore the map to the exact positions at the currently-applied weights,
   * without a server round-trip.
   *
   * Used by the genre-weight Reset: when a live drag could not be approximated
   * (no Jacobian, or a stale one), the dots would otherwise stay at the dragged
   * positions even after Reset. Pulls the applied baseline straight from the
   * layout cache (cheap); returns false on a cache miss so the caller can fall
   * back to a refetch.
   */
  restoreExactWeightBaseline(): boolean {
    if (this._evalInert) return false;
    const cached = this._layoutCache.get(this._projectionQueryString());
    if (!cached) return false;
    this._applyPositions(new Map(cached.positions));
    return true;
  }

  /** Whether a Jacobian's base still describes the layout currently on screen.
   *
   *  The base positions step from one exact layout revision; a drag must never
   *  approximate around a stale frame. When both the cached layout and the
   *  Jacobian carry a revision, they must match. When a revision is missing on
   *  either side, fall back to comparing the base positions with the applied
   *  layout (x/y, which define the shape frame) — a missing revision with
   *  matching positions is a robust invalidation fallback.
   */
  private _jacobianBaselineCurrent(jac: WeightJacobian): boolean {
    const cached = this._layoutCache.get(this._projectionQueryString());
    // Prefer the revision when both sides carry one.
    if (cached?.revision && jac.revision) {
      return jac.revision === cached.revision;
    }
    // No reliable revision on one side: the base positions are the only check. If
    // they match the applied layout exactly, the baseline is still good.
    const cur = cached?.positions ?? this.deps.model.embeddingPositions;
    if (cur.size === 0) return true;
    for (let i = 0; i < jac.paths.length; i++) {
      const p = jac.base[i];
      const c = cur.get(jac.paths[i]);
      if (!p || !c) continue;
      if (p.x !== c.x || p.y !== c.y) return false;
    }
    return true;
  }

  /** LRU bump + cap for _layoutCache. */
  private _layoutCachePut(qs: string, entry: CachedLayout): void {
    this._layoutCache.delete(qs);
    this._layoutCache.set(qs, entry);
    if (this._layoutCache.size > LAYOUT_CACHE_MAX) {
      const oldest = this._layoutCache.keys().next().value;
      if (oldest !== undefined) this._layoutCache.delete(oldest);
    }
  }

  /** Entry point: check status, then generate embeddings or fetch a layout. */
  async ensureAndProject(): Promise<void> {
    const m = this.deps.model;
    if (this._evalInert) return;
    const lens = m.lens();
    if (lens.kind === "deterministic") {
      await this._applyDeterministic(lens);
      return;
    }
    try {
      const status = await api<{
        model_ready: boolean;
        maest_model_ready?: boolean;
        maest_error?: string | null;
        generating: boolean;
        embedding_version?: number;
        layout_revision?: string;
        genre_full_enabled?: boolean;
        required_sources?: string[];
        sources?: CoverageSource[];
      }>(`/api/embeddings/status?${this._projectionQueryString()}`);

      if (m.lens() !== lens) return;
      // Learn the server's genre_full gate from status so the genre_full lens
      // (and its coverage rows) only surface when the server enabled it. A
      // status request with ``recipe=genre_full`` is tolerated by the backend on
      // a disabled server (it omits ``genre_full_enabled``), so the gate is
      // always learnable — no 400 short-circuits the fallback.
      const genreOn = status.genre_full_enabled === true;
      // MERT is only reported (as a ``mert_l19`` coverage row) when the server
      // enabled it; derive the gate from that row's presence, simplest form.
      const mertOn = (status.sources ?? []).some((s) => s.id === "mert_l19");
      const genreChanged = m.genreFullEnabled !== genreOn;
      const mertChanged = m.mertEnabled !== mertOn;
      m.genreFullEnabled = genreOn;
      m.mertEnabled = mertOn;
      // A settings payload from the previous capability state would keep
      // describing a source as available/unavailable after the gate moved.
      if (genreChanged || mertChanged) this._settingsCache.clear();
      // Reconcile the active lens with the learned gate in BOTH directions: a
      // genre map on a disabled server falls back to combined; a legacy map lens
      // on an enabled server converts to the genre map. Returns whether the lens
      // changed (so the coverage gate and fetch below use the reconciled lens).
      const lensChanged = this._reconcileLensWithGenre(genreOn);
      if (genreChanged || lensChanged) {
        this.syncLensChrome();
        this.deps.canvas.scheduleDraw();
      }
      if (lensChanged) {
        // The active lens moved (e.g. genre_full → combined on a disabled
        // server); restart so the wait-sources gate and projection use it.
        await this.ensureAndProject();
        return;
      }

      // Only a lens that needs MAEST waits on the MAEST model: a AllMusicCaps/rhythm
      // lens must still render on a server where MAEST is loading or disabled —
      // blocking on it left the canvas stuck on "loading models…" forever.
      const waitSources = status.required_sources ?? lensWaitSources(lens);
      const needsMaest = waitSources.some(
        (s) => s === "maest" || s === "maest_logits",
      );
      const modelsBlocked = needsMaest && status.maest_model_ready === false;
      m.embeddingModelsLoading = modelsBlocked;
      if (modelsBlocked) {
        toast(status.maest_error || "MAEST model loading…", "ok");
        this._pollModelReady();
        this.deps.canvas.scheduleDraw();
        return;
      }

      m.embeddingModelsLoading = false;

      if (
        lens.sources?.includes("supervised") &&
        (this._coverageSource(status, "supervised")?.done ?? 0) === 0
      ) {
        toast("Train the folder head to use this lens", "warn");
      }

      // One pending count per coverage source, deduped across lens sources that
      // share one (maest_logits and maest are the same stage). The default map
      // fits library roots only, so the layout gate follows ``library_pending``
      // while pending external roots keep analysing in the background.
      const pending = new Map<
        string,
        { pending: number; libraryPending: number; label: string }
      >();
      for (const s of waitSources) {
        const row = this._coverageSource(status, s);
        if (!row) {
          if (COVERAGE_SOURCE[s]) {
            const warnKey = `${lens.id}:${s}`;
            if (!this._warnedDisabledSources.has(warnKey)) {
              this._warnedDisabledSources.add(warnKey);
              toast(
                `${lens.label} needs ${s}, which is disabled on this server`,
                "warn",
              );
            }
          }
          continue;
        }
        const cur = pending.get(row.id);
        pending.set(row.id, {
          pending: (cur?.pending ?? 0) + row.pending,
          libraryPending:
            (cur?.libraryPending ?? 0) + (row.library_pending ?? row.pending),
          label: row.label,
        });
      }
      const needsWork = [...pending.values()].some((v) => v.pending > 0);
      const libraryNeedsWork = [...pending.values()].some(
        (v) => v.libraryPending > 0,
      );

      if (needsWork && !status.generating) {
        const total = Math.max(...[...pending.values()].map((v) => v.pending));
        const workParts = [...pending.values()]
          .filter((v) => v.pending > 0)
          .map((v) => `${v.pending} ${v.label}`);
        const detail =
          workParts.length > 1 ? ` (${workParts.join(", ")})` : "";
        toast(`Analysing ${total} tracks${detail}…`, "ok");
        m.embeddingsGenerating = true;
        this.deps.canvas.scheduleDraw();

        await postJSON("/api/embeddings/generate", {
          folder: "",
          recursive: true,
          priority_paths: this._priorityPaths(),
        });
        this._listenEmbeddingStream();
        if (libraryNeedsWork) return;
        // Only external roots still need work: fetch the library layout rather
        // than holding a PCA preview until they finish.
        await this._fetchProjection({ status });
        return;
      }

      if (status.generating) {
        m.embeddingsGenerating = true;
        this.deps.canvas.scheduleDraw();
        this._listenEmbeddingStream();
        // Keep showing the last stable layout while embeddings regenerate; only
        // fetch a layout when we have no positions yet (first-time progressive PCA)
        // or once this lens's required sources are satisfied for the library fit
        // while optional blocks (e.g. MERT/layer-7) or external roots are still
        // running — the layout revision's optional coverage token refits the map
        // when those rows arrive.
        if (m.embeddingPositions.size === 0) {
          void this._fetchProjection();
        } else if (!libraryNeedsWork) {
          await this._fetchProjection({ status });
        }
        return;
      }

      await this._fetchProjection({ status });
    } catch {
      /* api() already toasted */
    } finally {
      m.embeddingModelsLoading = false;
    }
  }

  /** Selected paths first, then visible ones — analysed ahead of the queue. */
  private _priorityPaths(): string[] {
    const m = this.deps.model;
    const out: string[] = [];
    const seen = new Set<string>();
    for (const p of m.selected) {
      if (out.length >= 200) break;
      out.push(p);
      seen.add(p);
    }
    for (const t of m.allTracks) {
      if (out.length >= 200) break;
      if (seen.has(t.path)) continue;
      if (m.isVisible(t)) out.push(t.path);
    }
    return out;
  }

  /** A full map and any scopes share one fixed coordinate system per library.
   *  Returns ``null`` when the fetch failed. An empty map is not cached so a
   *  later retry/visit can succeed once server-side analysis completes. */
  private _fixedMap(url: string): Promise<FixedMap | null> {
    const cached = this._fixedMaps.get(url);
    if (cached) return cached;
    const pending = api<{ positions: ProjectionPos[]; axes?: MoodAxisOption[] }>(
      url,
      undefined,
      true,
    )
      .then(({ positions, axes }) => {
        const map = toPositionMap(positions);
        if (map.size === 0 && this._fixedMaps.get(url) === pending) {
          this._fixedMaps.delete(url);
        }
        return { positions: map, axes };
      })
      .catch(() => {
        if (this._fixedMaps.get(url) === pending) this._fixedMaps.delete(url);
        return null;
      });
    this._fixedMaps.set(url, pending);
    return pending;
  }

  /** Effective fixed-coordinate URL: the Mood lens carries the selected axes. */
  private _fixedMapUrl(lens: Lens): string | undefined {
    if (!lens.positionsUrl) return undefined;
    if (lens.guide !== "mood") return lens.positionsUrl;
    const m = this.deps.model;
    return `${lens.positionsUrl}?x=${encodeURIComponent(m.moodXAxis)}&y=${encodeURIComponent(m.moodYAxis)}`;
  }

  /** Sync the Mood axis selects from the model and fetched axis metadata. */
  private _syncMoodAxisControls(): void {
    this._resyncMoodControls?.();
  }

  /** Toggle rank-spread; animates into/out of the spread coordinates. */
  setMoodSpread(on: boolean): void {
    const m = this.deps.model;
    if (m.moodSpread === on) return;
    m.moodSpread = on;
    m.saveLS();
    if (this._evalInert) {
      this._clearMoodSpread();
      return;
    }
    this._scheduleMoodSpread(0);
  }

  /** Debounce a Mood spread recompute after visibility/lens changes. */
  private _scheduleMoodSpread(delay = MOOD_SPREAD_DEBOUNCE_MS): void {
    if (this._moodSpreadTimer !== null) {
      clearTimeout(this._moodSpreadTimer);
      this._moodSpreadTimer = null;
    }
    const m = this.deps.model;
    if (this._evalInert || m.lens().guide !== "mood") return;
    const hasState =
      m.moodSpreadPositions.size > 0 ||
      m.moodSpreadTicks.x.length > 0 ||
      this._moodSpreadActive;
    if (!m.moodSpread && !hasState) return;
    this._moodSpreadTimer = setTimeout(() => {
      this._moodSpreadTimer = null;
      this._applyMoodSpread();
    }, delay);
  }

  /** Rank-spread target for the currently visible Mood points, plus scale ticks. */
  private _moodSpreadTarget(): {
    positions: Map<string, MapPos>;
    ticks: { x: number[]; y: number[] };
  } | null {
    const m = this.deps.model;
    const points = [];
    for (const t of m.tracks) {
      if (!m.passesViewRules(t)) continue;
      const p = m.embeddingPositions.get(t.path);
      if (p) points.push({ path: t.path, x: p.x, y: p.y });
    }
    const spread = spreadPoints(points);
    if (!spread) return null;
    return {
      positions: new Map(spread.positions),
      ticks: {
        x: MOOD_SCALE_REFS.map((p) => spread.xCdf(p)),
        y: MOOD_SCALE_REFS.map((p) => spread.yCdf(p)),
      },
    };
  }

  private _moodSpreadMatches(
    positions: Map<string, MapPos>,
    ticks: { x: number[]; y: number[] },
  ): boolean {
    const m = this.deps.model;
    if (m.moodSpreadPositions.size !== positions.size) return false;
    for (const [path, p] of positions) {
      const cur = m.moodSpreadPositions.get(path);
      if (!cur || cur.x !== p.x || cur.y !== p.y) return false;
    }
    if (m.moodSpreadTicks.x.length !== ticks.x.length) return false;
    for (let i = 0; i < ticks.x.length; i++) {
      if (m.moodSpreadTicks.x[i] !== ticks.x[i]) return false;
      if (m.moodSpreadTicks.y[i] !== ticks.y[i]) return false;
    }
    return true;
  }

  /** Apply (or animate back from) the spread target after the debounce fires. */
  private _applyMoodSpread(): void {
    const m = this.deps.model;
    if (this._evalInert || m.lens().guide !== "mood") {
      this._clearMoodSpread();
      return;
    }
    const target = m.moodSpread ? this._moodSpreadTarget() : null;
    if (!target) {
      const hasState =
        m.moodSpreadPositions.size > 0 ||
        m.moodSpreadTicks.x.length > 0 ||
        this._moodSpreadActive;
      if (!hasState) return;
      const raw = new Map<string, MapPos>();
      for (const t of m.tracks) {
        if (!m.passesViewRules(t)) continue;
        const p = m.embeddingPositions.get(t.path);
        if (p) raw.set(t.path, { x: p.x, y: p.y });
      }
      this._tweenMoodSpread(raw, {
        x: [...MOOD_SCALE_REFS],
        y: [...MOOD_SCALE_REFS],
      }, true);
      return;
    }
    if (!this._moodSpreadActive && this._moodSpreadMatches(target.positions, target.ticks)) {
      return;
    }
    this._tweenMoodSpread(target.positions, target.ticks, false);
  }

  /** Animate coordinates and scale ticks to the target on the shared frame. */
  private _tweenMoodSpread(
    target: Map<string, MapPos>,
    ticks: { x: number[]; y: number[] },
    revert: boolean,
  ): void {
    const m = this.deps.model;
    const cv = this.deps.canvas;
    const start = new Map<string, MapPos>();
    for (const path of target.keys()) {
      const cur =
        cv.animPositions?.get(path) ??
        m.moodSpreadPositions.get(path) ??
        m.embeddingPositions.get(path);
      if (cur) start.set(path, { ...cur });
    }
    const oldTicks = m.moodSpreadTicks;
    const uniform = [...MOOD_SCALE_REFS];
    const startTicks =
      oldTicks.x.length === uniform.length &&
      oldTicks.y.length === uniform.length
        ? { x: [...oldTicks.x], y: [...oldTicks.y] }
        : { x: [...uniform], y: [...uniform] };
    const seq = this._moodSpreadSeq.next();
    cancelAnimationFrame(this._animFrame);
    cv.animPositions = start.size > 0 ? new Map(start) : null;
    this._moodSpreadActive = true;
    const t0 = performance.now();
    const duration = MOOD_SPREAD_TWEEN_MS;
    const step = () => {
      if (!this._moodSpreadSeq.isCurrent(seq)) return;
      const t = Math.min(1, (performance.now() - t0) / duration);
      const ease = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
      if (cv.animPositions) {
        for (const [path, pos] of target) {
          const s = start.get(path);
          if (s) cv.animPositions.set(path, lerpPos(s, pos, ease));
        }
      }
      m.moodSpreadTicks = {
        x: ticks.x.map((v, i) => startTicks.x[i] + (v - startTicks.x[i]) * ease),
        y: ticks.y.map((v, i) => startTicks.y[i] + (v - startTicks.y[i]) * ease),
      };
      cv.scheduleDraw();
      if (t < 1) {
        this._animFrame = requestAnimationFrame(step);
      } else {
        cv.animPositions = null;
        this._moodSpreadActive = false;
        if (revert) {
          m.moodSpreadPositions = new Map();
          m.moodSpreadTicks = { x: [], y: [] };
        } else {
          m.moodSpreadPositions = new Map(target);
          m.moodSpreadTicks = { x: [...ticks.x], y: [...ticks.y] };
        }
        cv.scheduleDraw();
      }
    };
    this._animFrame = requestAnimationFrame(step);
  }

  /** Cancel any pending spread work and clear its transient coordinates. */
  private _clearMoodSpread(): void {
    if (this._moodSpreadTimer !== null) {
      clearTimeout(this._moodSpreadTimer);
      this._moodSpreadTimer = null;
    }
    this._moodSpreadSeq.next();
    if (this._moodSpreadActive) {
      cancelAnimationFrame(this._animFrame);
      this.deps.canvas.animPositions = null;
      this._moodSpreadActive = false;
      this.deps.canvas.scheduleDraw();
    }
    const m = this.deps.model;
    m.moodSpreadPositions = new Map();
    m.moodSpreadTicks = { x: [], y: [] };
  }

  /** Set one Mood axis (``x`` horizontal / ``y`` vertical) and refetch if visible.
   *
   *  Choosing the axis already on the other side swaps them, so the two axes can
   *  never collapse onto the same contrast. Persisted with the other view state. */
  setMoodAxis(which: "x" | "y", id: string): void {
    const m = this.deps.model;
    if (!m.moodAxisOptions.some((a) => a.pos === id)) return;
    const current = which === "x" ? m.moodXAxis : m.moodYAxis;
    if (current === id) return;
    if (which === "x") {
      if (m.moodYAxis === id) m.moodYAxis = current;
      m.moodXAxis = id;
    } else {
      if (m.moodXAxis === id) m.moodXAxis = current;
      m.moodYAxis = id;
    }
    m.saveLS();
    this._syncMoodAxisControls();
    this.deps.canvas.scheduleDraw();
    if (m.lens().guide === "mood" && !this._evalInert) {
      void this._applyDeterministic(m.lens());
    }
  }

  /** Close the Mood-axis list picker, if open. */
  closeMoodAxisPicker(): void {
    this._moodPickerClose?.();
  }

  /** Close the saved-views menu, if open. */
  closeLensPresetMenu(): void {
    this._presetMenuClose?.();
  }

  /** Open the saved-views menu: save the current view, or apply/delete a saved one. */
  openLensPresetMenu(clientX: number, clientY: number): void {
    const m = this.deps.model;
    this.closeLensPresetMenu();
    const menu = document.createElement("div");
    menu.id = "lens-preset-menu";
    menu.className = "lens-preset-menu";
    menu.setAttribute("role", "dialog");
    menu.setAttribute("aria-label", "Saved views");
    const heading = document.createElement("div");
    heading.className = "lens-preset-menu-heading";
    heading.textContent = "Saved views";
    menu.appendChild(heading);
    const form = document.createElement("form");
    form.className = "lens-preset-menu-form";
    const input = document.createElement("input");
    input.id = "lens-preset-name";
    input.type = "text";
    input.placeholder = "View name";
    input.setAttribute("aria-label", "View name");
    const save = document.createElement("button");
    save.type = "submit";
    save.className = "btn-primary";
    save.textContent = "Save";
    form.append(input, save);
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const name = input.value.trim();
      if (!name) {
        input.focus();
        return;
      }
      m.addLensPreset(name);
      m.saveLS();
      this.deps.canvas.scheduleDraw();
      this.closeLensPresetMenu();
    });
    menu.appendChild(form);
    const list = document.createElement("div");
    list.className = "lens-preset-menu-list";
    if (!m.lensPresets.length) {
      const empty = document.createElement("div");
      empty.className = "ds-empty lens-preset-menu-empty";
      empty.textContent = "No saved views yet.";
      list.appendChild(empty);
    }
    for (const preset of m.lensPresets) {
      const row = document.createElement("div");
      row.className = "lens-preset-menu-row";
      const apply = document.createElement("button");
      apply.type = "button";
      apply.className = "lens-preset-menu-apply";
      apply.classList.toggle("active", m.lensId === preset.id);
      apply.dataset.presetId = preset.id;
      apply.textContent = preset.name;
      apply.title = `Switch to ${preset.name} (${getLens(preset.baseLens).label})`;
      apply.addEventListener("click", () => {
        this.closeLensPresetMenu();
        void this.switchToLens(preset.id);
      });
      const del = document.createElement("button");
      del.type = "button";
      del.className = "lens-preset-menu-delete";
      del.dataset.presetId = preset.id;
      del.textContent = "×";
      del.title = `Delete ${preset.name}`;
      del.setAttribute("aria-label", `Delete view ${preset.name}`);
      del.addEventListener("click", () => {
        if (!confirmAction(`Delete saved view "${preset.name}"?`)) return;
        const wasActive = m.lensId === preset.id;
        m.deleteLensPreset(preset.id);
        m.saveLS();
        this.deps.canvas.scheduleDraw();
        this.closeLensPresetMenu();
        if (wasActive) void this.switchToLens(m.defaultMapLensId(), true);
      });
      row.append(apply, del);
      list.appendChild(row);
    }
    menu.appendChild(list);
    document.body.appendChild(menu);
    const onDocDown = (e: MouseEvent) => {
      if (!menu.contains(e.target as Node)) this.closeLensPresetMenu();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.stopImmediatePropagation();
      this.closeLensPresetMenu();
    };
    document.addEventListener("mousedown", onDocDown, true);
    document.addEventListener("keydown", onKey, true);
    this._presetMenuClose = () => {
      document.removeEventListener("mousedown", onDocDown, true);
      document.removeEventListener("keydown", onKey, true);
      menu.remove();
      this._presetMenuClose = null;
    };
    placeAt(
      menu,
      { left: clientX, right: clientX, top: clientY, bottom: clientY },
      { side: "below", gap: 4 },
    );
    input.focus();
  }

  /** Open a list picker for one Mood axis at a viewport point (client coords). */
  openMoodAxisPicker(which: "x" | "y", clientX: number, clientY: number): void {
    const m = this.deps.model;
    this.closeMoodAxisPicker();
    if (!m.moodAxisOptions.length) return;
    const picker = document.createElement("div");
    picker.id = "mood-axis-picker";
    picker.className = "mood-axis-picker";
    picker.setAttribute("role", "listbox");
    picker.setAttribute("aria-label", which === "x" ? "X axis" : "Y axis");
    const heading = document.createElement("div");
    heading.className = "mood-axis-picker-heading";
    heading.textContent = which === "x" ? "X axis" : "Y axis";
    picker.appendChild(heading);
    const columns = document.createElement("div");
    columns.className = "mood-axis-picker-columns";
    const groups = new Map<string, MoodAxisOption[]>();
    for (const axis of m.moodAxisOptions) {
      const category = axis.category || "Mood";
      const list = groups.get(category) ?? [];
      list.push(axis);
      groups.set(category, list);
    }
    const order = ["Structure", "Timbre", "Density", "Energy", "Mood", "Voice"];
    const rank = (name: string) => {
      const i = order.indexOf(name);
      return i < 0 ? order.length : i;
    };
    const current = which === "x" ? m.moodXAxis : m.moodYAxis;
    for (const category of [...groups.keys()].sort(
      (a, b) => rank(a) - rank(b) || a.localeCompare(b),
    )) {
      const column = document.createElement("div");
      column.className = "mood-axis-picker-column";
      column.setAttribute("role", "group");
      column.setAttribute("aria-label", category);
      const catHeading = document.createElement("div");
      catHeading.className = "mood-axis-picker-category";
      catHeading.textContent = category;
      column.appendChild(catHeading);
      for (const axis of groups.get(category)!) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "mood-axis-option";
        btn.setAttribute("role", "option");
        const active = axis.pos === current;
        btn.setAttribute("aria-selected", String(active));
        if (active) btn.classList.add("active");
        btn.dataset.axis = axis.pos;
        btn.textContent = moodAxisLabel(axis);
        btn.title = `Genre reliability |d| = ${axis.reliability.toFixed(2)}`;
        btn.addEventListener("click", () => {
          this.setMoodAxis(which, axis.pos);
          this.closeMoodAxisPicker();
        });
        column.appendChild(btn);
      }
      columns.appendChild(column);
    }
    picker.appendChild(columns);
    document.body.appendChild(picker);
    const onDocDown = (e: MouseEvent) => {
      if (!picker.contains(e.target as Node)) this.closeMoodAxisPicker();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.stopImmediatePropagation();
      this.closeMoodAxisPicker();
    };
    document.addEventListener("mousedown", onDocDown, true);
    document.addEventListener("keydown", onKey, true);
    this._moodPickerClose = () => {
      document.removeEventListener("mousedown", onDocDown, true);
      document.removeEventListener("keydown", onKey, true);
      picker.remove();
      this._moodPickerClose = null;
    };
    placeAt(
      picker,
      { left: clientX, right: clientX, top: clientY, bottom: clientY },
      { side: "below", gap: 4 },
    );
    picker
      .querySelector<HTMLButtonElement>(".mood-axis-option.active")
      ?.focus();
  }

  private async _applyDeterministic(lens: Lens): Promise<void> {
    const m = this.deps.model;
    const seq = this._projectionSeq.next();
    this._projectionFetchPending = false;
    if (this._fixedRetryTimer !== null) {
      clearTimeout(this._fixedRetryTimer);
      this._fixedRetryTimer = null;
    }
    // The library stream appends tracks in batches; a deterministic layout built
    // mid-stream would only cover part of them (or stack the rest on the class
    // markers). Wait for the final library change, which triggers the refresh.
    if (m.libraryLoadProgress !== null) {
      this._settleProjection(seq);
      return;
    }
    const url = this._fixedMapUrl(lens);
    if (url) {
      m.projectionPending = true;
      m.pendingProjectionQuery = url;
      m.projectionStartedAt = Date.now();
      this.deps.canvas.scheduleDraw();
    } else {
      // This lens needs no fetch; make sure a previous lens's pending pill
      // cannot stay stuck after its sequence was superseded.
      this._settleProjection(seq);
    }
    const fixed = url ? await this._fixedMap(url) : { positions: new Map<string, MapPos>() };
    if (!this._projectionSeq.isCurrent(seq) || m.lens() !== lens) return;
    if (fixed?.axes?.length) {
      m.moodAxisOptions = fixed.axes;
      this._syncMoodAxisControls();
    }
    const positions = fixed?.positions ?? null;
    const notReady =
      positions === null ||
      (url !== undefined && positions.size === 0);
    if (notReady) {
      // e.g. Mood axes 503/empty while AllMusicCaps analysis is pending: leave
      // the lens in its visible wait state and retry instead of marking it ready.
      m.layoutProgress = { phase: "waiting for semantic model", done: 0, total: 0 };
      this.deps.status.update(m);
      this.deps.canvas.scheduleDraw();
      this._fixedRetryTimer = setTimeout(() => {
        this._fixedRetryTimer = null;
        if (this._projectionSeq.isCurrent(seq) && m.lens() === lens) {
          void this._applyDeterministic(lens);
        }
      }, 3000);
      return;
    }
    if (!positions) return;
    this._settleProjection(seq);
    const tracksRef = m.allTracks;
    const tracks = tracksRef.slice();
    this._deterministicKey = {
      lensId: lens.id,
      tracksRef,
      trackCount: tracks.length,
    };
    let spread: SpreadOffsets | undefined;
    if (lens.compute && lens.spreadSource) {
      spread = await this._spreadOffsets(lens, tracks, tracksRef);
      if (!this._projectionSeq.isCurrent(seq) || m.lens() !== lens) return;
    }
    if (lens.compute) {
      for (const t of tracks) {
        const p = lens.compute(t, spread);
        if (p) positions.set(t.path, p);
      }
    }
    m.embeddingsReady = true;
    this._applyPositions(positions);
  }

  /** Embedding-derived radial offsets for a deterministic lens, cached per track set. */
  private _spreadOffsets(
    lens: Lens,
    tracks: readonly Track[] = this.deps.model.allTracks,
    tracksRef: Track[] = this.deps.model.allTracks,
  ): Promise<SpreadOffsets> {
    if (!lens.spreadSource || !lens.spreadAnchor || !lens.spreadRadius) {
      return Promise.resolve(new Map());
    }
    const cached = this._spreadCache.get(lens.id);
    if (cached && cached.tracksRef === tracksRef && cached.trackCount === tracks.length) {
      return cached.promise;
    }
    const anchorOf = lens.spreadAnchor;
    const anchors: ({ path: string } & SpreadAnchor)[] = [];
    for (const t of tracks) {
      const anchor = anchorOf(t);
      if (anchor) anchors.push({ path: t.path, ...anchor });
    }
    const source = getLens(lens.spreadSource);
    const radius = lens.spreadRadius;
    const interpolation = lens.spreadInterpolation ?? 0;
    const raw: Promise<SpreadOffsets> = _hasSharedSpreadClass(anchors)
      ? this._fetchLensPositions(source, true).then((embedding) =>
          embeddingSpreadOffsets(anchors, embedding, radius, interpolation),
        )
      : Promise.resolve(new Map());
    const entry: SpreadCacheEntry = {
      tracksRef,
      trackCount: tracks.length,
      value: null,
      promise: Promise.resolve(new Map()),
    };
    entry.promise = raw
      .then((value) => {
        entry.value = value;
        return value;
      })
      .catch(() => {
        this._spreadCache.delete(lens.id);
        return new Map();
      });
    this._spreadCache.set(lens.id, entry);
    return entry.promise;
  }

  /** Already-resolved spread for synchronous deterministic scope resizes. */
  private _resolvedSpread(lens: Lens): SpreadOffsets | undefined {
    return this._spreadCache.get(lens.id)?.value ?? undefined;
  }

  /** The coverage row for a lens source, or undefined when it has none. */
  private _coverageSource(
    status: { sources?: CoverageSource[] },
    source: string,
  ): CoverageSource | undefined {
    const id = COVERAGE_SOURCE[source];
    return status.sources?.find((s) => s.id === id);
  }

  /** Reconcile the active lens with the learned genre gate; true when it changed.
   *
   *  Mirrors the symmetric migration: a genre map lens on a disabled server falls
   *  back to the legacy combined map, and an active legacy map lens
   *  (``combined``/``maest``/``supervised``) on an enabled server converts to the
   *  genre map. Presets resolve through their base lens.
   */
  private _reconcileLensWithGenre(genreOn: boolean): boolean {
    const m = this.deps.model;
    const base = m.activeBaseLensId();
    if (!genreOn && base === GENRE_FULL_LENS.id) {
      // The genre map is unavailable: fall back to the legacy combined map.
      m.lensId = "combined";
      return true;
    }
    if (
      genreOn &&
      (base === "combined" || base === "maest" || base === "supervised")
    ) {
      m.lensId = GENRE_FULL_LENS.id;
      return true;
    }
    return false;
  }

  private _pollModelReady(): void {
    clearTimeout(this._embedPollTimer);
    this._embedPollTimer = setTimeout(async () => {
      try {
        const status = await api<{
          model_ready: boolean;
          maest_model_ready?: boolean;
        }>("/api/embeddings/status?folder=&recursive=1&models_only=1");
        if (status.maest_model_ready !== false) {
          toast("Models ready", "ok");
          await this.ensureAndProject();
        } else {
          this._pollModelReady();
        }
      } catch {
        this._pollModelReady();
      }
    }, 3000) as unknown as number;
  }

  /** Open an SSE connection to stream embedding generation progress. */
  private _listenEmbeddingStream(): void {
    this._embedBatchCount = 0;

    const es = this._embedStream.open("/api/embeddings/stream");

    es.addEventListener("decode_warning", ((e: MessageEvent) => {
      const data = JSON.parse(e.data) as { path: string; message: string };
      toast(`${data.path}: ${data.message}`, "warn");
    }) as EventListener);

    es.addEventListener("progress", ((e: MessageEvent) => {
      const data = JSON.parse(e.data) as {
        done: number;
        total: number;
        kind?: string;
        ok?: boolean;
      };
      const m = this.deps.model;
      void this._progressFlush.call();

      this._embedBatchCount++;
      const interval = Math.max(5, Math.floor(data.total / 10));
      if (
        data.done >= 2 &&
        (this._embedBatchCount >= interval || data.done === data.total) &&
        m.lens().kind === "projection" &&
        m.embeddingPositions.size === 0 &&
        !this._projectionFetchPending
      ) {
        this._embedBatchCount = 0;
        void this._fetchProjectionIncremental();
      }
      // An existing map streams newly eligible tracks into the current chart
      // instead of freezing until the final `done` refit.
      if (data.ok === true && typeof data.kind === "string") {
        this._noteEligibleProgress(data.kind);
      }
    }) as EventListener);

    es.addEventListener("done", () => {
      this._closeEmbeddingStream();
      this._cancelDraft();
      const m = this.deps.model;
      m.embeddingsGenerating = false;
      this.invalidateLayoutCache();
      toast("Embeddings ready", "ok");
      this.deps.status.update(m);
      this.deps.canvas.scheduleDraw();
      if (m.lens().kind === "projection") {
        void this._fetchProjection();
      } else if (m.lens().kind === "deterministic") {
        void this._applyDeterministic(m.lens());
      }
    });

    es.addEventListener("error", () => {
      this._closeEmbeddingStream();
      this._cancelDraft();
      const m = this.deps.model;
      m.embeddingsGenerating = false;
      this.deps.status.update(m);
      this.deps.canvas.scheduleDraw();
    });
  }

  private _closeEmbeddingStream(): void {
    this._embedStream.close();
  }

  private _projectionQueryString(
    methodOverride?: string,
    lensOverride?: Lens,
    dimsOverride?: 2 | 3,
  ): string {
    const m = this.deps.model;
    const method = methodOverride ?? m.layoutModeFor();
    const lens = lensOverride ?? m.lens();
    const base = `folder=&recursive=1&method=${method}`;
    // External roots' positions ride along with every chart so toggling their
    // visibility is a redraw, not a refetch: they are Nyström-placed onto the
    // library chart, which never changes its fit. `fit_scope=all` is the only
    // option that refits with them, so only it may move the library.
    const ext = m.externalRootIds.size > 0 ? "&include_external=1" : "";
    const fit =
      m.showExternal && m.externalInProjection ? "&fit_scope=all" : "";
    // The opt-in genre_full lens is a canonical recipe: the backend fixes its
    // sources, weights and Balanced 250/150 multilevel budget, so the query names
    // the recipe id and omits the per-request sources/weights. When the applied
    // genre weights deviate from the recipe defaults, the override rides as
    // ``w=<7 keys>`` in canonical order; the default key stays recipe-only.
    const recipe =
      lens.id === GENRE_FULL_LENS.id ? "&recipe=genre_full" : "";
    // A per-source lens projects only its own blocks; the combined lens omits the
    // param so its default query key stays stable.
    const src = lens.musical ? `&lens=${lens.id}` :
      !recipe && lens.sources ? `&sources=${lens.sources.join(",")}` : "";
    // Only append weights when they differ from the defaults: the default query
    // key must stay stable so existing cached layouts remain valid.
    const w = lensWeights(lens, m.clusterWeights);
    const wq = lens.musical ? "" : recipe
      ? !_genreWeightsAreDefault(m.genreWeights)
        ? `&w=${_encodeGenreWeights(m.genreWeights)}`
        : ""
      : !_weightsAreDefault(w)
        ? `&w=${_encodeWeights(w)}`
        : "";
    // The openTSNE iteration budget for the *active* dimensionality (defaults to
    // Balanced 250/150). Reads the per-dimensionality (d2/d3) budget so 2-D and
    // 3-D carry their own budget in the query.
    const ti = m.tsneIterationFor();
    const ts =
      ti.nIter != null ? `&tsne_n_iter=${ti.nIter}` : "";
    const te =
      ti.early != null ? `&tsne_early_exaggeration_iter=${ti.early}` : "";
    const perplexity = m.perplexityFor();
    const tq =
      perplexity != null ? `&perplexity=${perplexity}` : "";
    const tune = projectionTuningQuery(m.projectionTuning);
    // 3-D is a client-side toggle with a server z axis, so it gets its own
    // query key: 2-D and 3-D layouts cache separately. A scope lens layout is
    // always 2-D — a sphere's contents are a flat map, and the 2-D key is the
    // one a plain 2-D request uses — so `_fetchLensPositions` overrides the
    // dimensionality; everything else follows the view.
    const dim = dimsOverride ?? (m.is3d ? 3 : 2);
    const dims = dim === 3 ? "&dims=3" : "";
    return `${base}${src}${wq}${ts}${te}${tq}${recipe}${ext}${fit}${dims}${tune}`;
  }

  /**
   * Cancel the pending draft timer and drop the dirty flag. An in-flight draft
   * request is invalidated by sequence when a newer projection starts (or by
   * `stop`); its `finally` still resets `_draftInFlight`.
   */
  private _cancelDraft(): void {
    if (this._draftTimer !== null) {
      clearTimeout(this._draftTimer);
      this._draftTimer = null;
    }
    this._draftDirty = false;
  }

  /**
   * A successful per-track job of a stage the active lens waits on may have
   * made new tracks eligible. Throttle a draft refresh rather than reacting to
   * every progress event in a batch.
   */
  private _noteEligibleProgress(kind: string): void {
    if (this._evalInert) return;
    const m = this.deps.model;
    if (!m.embeddingsGenerating || m.embeddingPositions.size === 0) return;
    const lens = m.lens();
    if (lens.kind !== "projection") return;
    // Multi-source lenses gate on the MAEST pair (same as the server's
    // required_sources); a musical lens is a single MERT-layer projection
    // (backend MUSICAL_PROJECTIONS), so its eligibility advances on MERT jobs.
    const relevant = lens.musical
      ? ["mert"]
      : lensWaitSources(lens)
          .map((s) => SOURCE_JOB_KIND[s])
          .filter(Boolean);
    if (!relevant.includes(kind)) return;
    this._draftDirty = true;
    this._scheduleDraftFetch(DRAFT_PROGRESS_DELAY_MS);
  }

  private _scheduleDraftFetch(delay: number): void {
    if (this._draftTimer !== null || this._draftInFlight) return;
    if (this._projectionFetchPending) return;
    const since = Date.now() - this._lastDraftAt;
    const wait = Math.max(delay, DRAFT_PROGRESS_MIN_INTERVAL_MS - since);
    this._draftTimer = setTimeout(() => {
      this._draftTimer = null;
      void this._runDraftFetch();
    }, Math.max(0, wait));
  }

  /**
   * Streaming draft placement: fetch the layout for the tracks eligible right
   * now without the server persisting the partial revision or warming other
   * lenses. Existing dots stay where they are (the server's fit cache slices
   * them and transforms only the new rows); new dots appear at their placed
   * coordinates. The final `done` fetch still refits and replaces the map.
   */
  private async _runDraftFetch(): Promise<void> {
    this._draftDirty = false;
    const m = this.deps.model;
    if (
      this._evalInert ||
      !m.embeddingsGenerating ||
      m.embeddingPositions.size === 0 ||
      m.lens().kind !== "projection"
    ) {
      return;
    }
    if (this._draftInFlight || this._projectionFetchPending) {
      this._draftDirty = true;
      return;
    }
    this._draftInFlight = true;
    this._lastDraftAt = Date.now();
    const reqSeq = this._projectionSeq.next();
    try {
      const qs = `${this._projectionQueryString()}&draft=1`;
      const raw = await api<unknown>(`/api/embeddings/projection?${qs}`);
      if (!this._projectionSeq.isCurrent(reqSeq)) return;
      const { positions, revision } = parseProjectionResponse(raw);
      if (!positions.length) return;
      if (revision && revision === this._appliedLayoutRevision) return;
      this._appliedLayoutRevision = revision || null;
      m.embeddingsReady = true;
      if (m.scope) this._invalidateScopeCaches();
      this._animatePositionUpdate(toPositionMap(positions));
    } catch (e) {
      console.warn("[trackspace] draft layout fetch failed:", e);
    } finally {
      this._draftInFlight = false;
      if (this._draftDirty) this._scheduleDraftFetch(DRAFT_PROGRESS_DELAY_MS);
    }
  }

  /** Fetch PCA positions during ongoing generation, animating the transition.
   *
   *  Context (semantic weighting) is intentionally skipped: PCA is a quick
   *  preview and the AllMusicCaps model is busy with audio inference on the generation
   *  thread — concurrent text inference can fail on MPS / CUDA.
   */
  private async _fetchProjectionIncremental(): Promise<void> {
    this._projectionFetchPending = true;
    const m = this.deps.model;
    const reqSeq = this._projectionSeq.next();
    const qs = this._projectionQueryString("pca");
    m.projectionPending = true;
    m.pendingProjectionQuery = qs;
    m.projectionStartedAt = Date.now();
    m.layoutProgress = null;
    this.deps.canvas.scheduleDraw();
    try {
      const raw = await api<unknown>(
        `/api/embeddings/projection?${qs}`,
      );
      // A newer projection (a lens switch, or the full layout after the batch)
      // may have started; its response must win, not this stale PCA preview.
      if (!this._projectionSeq.isCurrent(reqSeq)) return;
      const { positions } = parseProjectionResponse(raw);
      if (!positions.length) return;

      const isFirst = m.embeddingPositions.size === 0;
      const newPositions = toPositionMap(positions);
      m.embeddingsReady = true;

      if (isFirst) {
        m.embeddingPositions = newPositions;
        this._animateToEmbeddings();
      } else {
        this._animatePositionUpdate(newPositions);
      }
    } catch (e) {
      console.warn("[trackspace] incremental PCA fetch failed:", e);
    } finally {
      if (this._projectionSeq.isCurrent(reqSeq)) {
        this._projectionFetchPending = false;
      }
      this._settleProjection(reqSeq);
    }
  }

  /**
   * Smoothly lerp from current embedding positions to *newPositions*. A 2-D↔3-D
   * toggle passes TOGGLE_MS so the dots arrive in step with the camera blend
   * tween (see `_applyPositions`); every other transition keeps 260 ms.
   */
  private _animatePositionUpdate(
    newPositions: Map<string, MapPos>,
    ms = 260,
    viewportTarget?: { ox: number; oy: number; zoom: number } | null,
  ): void {
    const cv = this.deps.canvas;
    const m = this.deps.model;
    const vpFrom = viewportTarget
      ? { ox: m.vp.ox, oy: m.vp.oy, zoom: m.vp.zoom }
      : null;
    const applyVp = (e: number): void => {
      if (!viewportTarget || !vpFrom) return;
      m.vp.ox = vpFrom.ox + (viewportTarget.ox - vpFrom.ox) * e;
      m.vp.oy = vpFrom.oy + (viewportTarget.oy - vpFrom.oy) * e;
      m.vp.zoom = vpFrom.zoom + (viewportTarget.zoom - vpFrom.zoom) * e;
    };

    const startPos = new Map<string, MapPos>();
    for (const [path] of newPositions) {
      const cur =
        cv.animPositions?.get(path) ??
        m.moodSpreadPositions.get(path) ??
        m.embeddingPositions.get(path);
      if (cur) startPos.set(path, { ...cur });
    }

    m.embeddingPositions = newPositions;

    if (startPos.size === 0) {
      cv.animPositions = null;
      if (viewportTarget) {
        Object.assign(m.vp, viewportTarget);
        m.saveLS();
      }
      cv.scheduleDraw();
      return;
    }

    cv.animPositions = new Map(startPos);
    const DURATION = ms;
    const t0 = performance.now();

    cancelAnimationFrame(this._animFrame);
    const step = () => {
      const elapsed = performance.now() - t0;
      const t = Math.min(1, elapsed / DURATION);
      const ease = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;

      for (const [path, start] of startPos) {
        const target = m.embeddingPositions.get(path);
        if (!target) continue;
        cv.animPositions!.set(path, lerpPos(start, target, ease));
      }
      for (const [path, pos] of m.embeddingPositions) {
        if (!startPos.has(path)) cv.animPositions!.set(path, pos);
      }
      applyVp(ease);
      cv.scheduleDraw();
      if (t < 1) {
        this._animFrame = requestAnimationFrame(step);
      } else {
        cv.animPositions = null;
        if (viewportTarget) {
          Object.assign(m.vp, viewportTarget);
          m.saveLS();
        }
        cv.scheduleDraw();
      }
    };
    this._animFrame = requestAnimationFrame(step);
  }

  /** Full t-SNE layout.  Checks the client-side layout cache
   * (keyed by query string + server revision) for instant revisits.
   * Falls back to ``/api/embeddings/projection`` on miss.  The server also
   * has a revision-keyed LRU so repeated requests are fast even without client
   * cache (e.g. after page reload). */
  private async _fetchProjection(opts?: {
    status?: EmbeddingLayoutStatusHint;
  }): Promise<void> {
    const m = this.deps.model;
    const qs = this._projectionQueryString();
    const reqSeq = this._projectionSeq.next();

    // --- Client-side cache check ---
    const cached = this._layoutCache.get(qs);
    if (cached && m.embeddingPositions.size > 0) {
      let rev = opts?.status?.layout_revision;
      if (rev === undefined) {
        if (m.embeddingsGenerating) {
          // Eligibility / revision can move while the batch fills in; confirm with server.
          try {
            const s = await api<EmbeddingLayoutStatusHint>(
              `/api/embeddings/status?${qs}`,
            );
            rev = s.layout_revision;
          } catch {
            /* status failed; fall through to full projection */
          }
        } else {
          // No generation running and cache was invalidated on SSE `done` or library reload:
          // `/status` would repeat the full server scan only to compare this hash — skip it.
          rev = cached.revision;
        }
      }
      if (rev != null && rev === cached.revision) {
        if (this._projectionSeq.isCurrent(reqSeq)) {
          this._appliedLayoutRevision = cached.revision;
          this._applyPositions(cached.positions);
          this._settleProjection(reqSeq);
        }
        return;
      }
    }

    // --- Full projection fetch ---
    m.projectionPending = true;
    m.pendingProjectionQuery = qs;
    m.projectionStartedAt = Date.now();
    m.layoutProgress = null;
    // Keep the incremental-generation progress handler from launching a PCA
    // preview that would supersede this full t-SNE request (and be shown instead
    // of it while the fit is in flight, e.g. after a hot reload during analysis).
    this._projectionFetchPending = true;
    this.deps.canvas.scheduleDraw();
    try {
      const raw = await api<unknown>(
        `/api/embeddings/projection?${qs}`,
      );
      // A newer projection was requested while this one was in flight (a refit
      // takes seconds); its response must win, not this stale one.
      if (!this._projectionSeq.isCurrent(reqSeq)) return;
      const { positions, revision } = parseProjectionResponse(raw);
      const newPositions = toPositionMap(positions);
      if (revision) {
        this._layoutCachePut(qs, { revision, positions: newPositions });
      }
      this._appliedLayoutRevision = revision || null;
      m.embeddingsReady = true;
      this._applyPositions(newPositions);
    } catch {
      /* api() already toasted */
    } finally {
      if (this._projectionSeq.isCurrent(reqSeq)) {
        this._projectionFetchPending = false;
        // Progress may have arrived while the full layout was in flight; stream
        // any newer eligible tracks once this request no longer holds the slot.
        if (this._draftDirty) this._scheduleDraftFetch(DRAFT_PROGRESS_DELAY_MS);
      }
      this._settleProjection(reqSeq);
    }
  }

  /** Clear the "Loading <lens>" pill once the newest projection request settles.
   *
   *  Ownership is by sequence, not by which request happens to finish: a cache hit
   *  can apply the final positions while an older, slower fit is still in flight,
   *  and that stale fit must not leave the pill up (nor take it down twice). */
  private _settleProjection(reqSeq: number): void {
    if (!this._projectionSeq.isCurrent(reqSeq)) return;
    const m = this.deps.model;
    m.projectionPending = false;
    m.pendingProjectionQuery = null;
    m.projectionStartedAt = null;
    m.layoutProgress = null;
    this.deps.canvas.scheduleDraw();
  }

  /**
   * Apply a positions map to the model, animating the transition. Every layout
   * application funnels through here (fetches and client-cache hits alike), so a
   * pending 2-D↔3-D toggle target is consumed here: its camera blend tween and
   * the position lerp start together at TOGGLE_MS — one gesture — instead of the
   * camera rotating ahead of a slow refetch. A re-toggle overwrote the target,
   * so the newest toggle always wins.
   */
  private _applyPositions(newPositions: Map<string, MapPos>): void {
    const m = this.deps.model;
    if (m.scope) this._invalidateScopeCaches();
    const target = this._toggleTarget;
    this._toggleTarget = null;
    const alignPath = this._alignAnchorPath;
    this._alignAnchorPath = null;
    const viewportTarget =
      alignPath !== null
        ? this._anchorViewportTarget(
            alignPath,
            newPositions,
            target ?? undefined,
          )
        : null;
    if (m.embeddingPositions.size > 0) {
      this._animatePositionUpdate(
        newPositions,
        target !== null ? TOGGLE_MS : undefined,
        viewportTarget,
      );
    } else {
      m.embeddingPositions = newPositions;
      this._animateToEmbeddings();
    }
    if (target !== null) this._tweenBlend(target, TOGGLE_MS);
    if (m.lens().guide === "mood") this._scheduleMoodSpread();
  }

  /** Path of the track currently under the pointer (canvas dot or hovered row). */
  private _hoveredTrackPath(): string | null {
    const cv = this.deps.canvas;
    if (cv.hoveredPath) return cv.hoveredPath;
    if (cv.hoveredIdx !== undefined && cv.hoveredIdx >= 0) {
      return this.deps.model.tracks[cv.hoveredIdx]?.path ?? null;
    }
    return null;
  }

  /** The track path that is visible and in view for *path*, if usable. */
  private _alignableTrackPath(
    path: string | null,
    requireSelected: boolean,
  ): string | null {
    if (!path) return null;
    const m = this.deps.model;
    if (requireSelected && !m.selected.has(path)) return null;
    const track = m.trackByPath(path);
    if (!track || !m.isVisible(track)) return null;
    if (this.deps.canvas.isTrackInView && !this.deps.canvas.isTrackInView(track)) {
      return null;
    }
    return path;
  }

  /**
   * Track in view to keep fixed across a lens switch: the hovered track wins
   * over the focused selected track.
   */
  private _lensAlignAnchor(): string | null {
    return (
      this._alignableTrackPath(this._hoveredTrackPath(), false) ??
      this._alignableTrackPath(this.deps.canvas.focusedPath ?? null, true)
    );
  }

  /**
   * Viewport pan that keeps *path* at its current on-screen position once the
   * new lens layout lands. Same zoom; only the world origin moves, matching the
   * screen-space delta between the old and new positions.
   */
  private _anchorViewportTarget(
    path: string,
    newPositions: Map<string, MapPos>,
    blend?: number,
  ): { ox: number; oy: number; zoom: number } | null {
    const m = this.deps.model;
    const track = m.trackByPath(path);
    if (!track || !m.isVisible(track)) return null;
    const next = newPositions.get(path);
    if (!next) return null;
    const oldView = this.deps.canvas.worldPosForTrack(track);
    if (!oldView) return null;
    const newView = this.deps.canvas.viewPosForMapPos?.(next, blend) ?? {
      wx: next.x,
      wy: next.y,
    };
    const dx = newView.wx - oldView.wx;
    const dy = newView.wy - oldView.wy;
    if (!Number.isFinite(dx) || !Number.isFinite(dy)) return null;
    return { ox: m.vp.ox + dx, oy: m.vp.oy + dy, zoom: m.vp.zoom };
  }

  private _animateToEmbeddings(): void {
    const cv = this.deps.canvas;
    const m = this.deps.model;

    // Capture current screen positions as starting points
    const startPos = new Map<string, MapPos>();
    for (const t of m.tracks) {
      if (m.embeddingPositions.has(t.path)) {
        const existing = cv.animPositions?.get(t.path);
        if (existing) startPos.set(t.path, { ...existing });
      }
    }

    cv.animPositions = startPos;
    const DURATION = 340;
    const t0 = performance.now();

    cancelAnimationFrame(this._animFrame);
    const step = () => {
      const elapsed = performance.now() - t0;
      const t = Math.min(1, elapsed / DURATION);
      const ease = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;

      for (const [path, start] of startPos) {
        const target = m.embeddingPositions.get(path);
        if (!target) continue;
        cv.animPositions!.set(path, lerpPos(start, target, ease));
      }
      cv.scheduleDraw();
      if (t < 1) {
        this._animFrame = requestAnimationFrame(step);
      } else {
        cv.animPositions = null;
        cv.scheduleDraw();
      }
    };
    this._animFrame = requestAnimationFrame(step);
  }

  /** Advance the lens cycle; *dir* is +1 for **E**, -1 for **Shift+E**. */
  async cycleLens(dir: 1 | -1 = 1): Promise<void> {
    if (this._evalInert) return;
    const m = this.deps.model;
    await this.switchToLens(dir === 1 ? m.nextLens() : m.prevLens());
  }

  /**
   * Switch to a lens (built-in id or preset id), animating the transition.
   *
   * With a hovered track (or else a focused selected track) in view, the
   * viewport pans with the layout so that track keeps its on-screen position;
   * otherwise the camera stays where it is. Map → map and feature → feature
   * animate through the shared `animPositions` overlay between their stored
   * positions.
   */
  async switchToLens(target: string, force = false): Promise<void> {
    const m = this.deps.model;
    if (this._evalInert) return;
    target = musicalLensId(target);
    if (m.lensId === target && !force) return;
    this._alignAnchorPath = this._lensAlignAnchor();
    // A scope re-lays out its tracks over the *outer* lens; switching that lens
    // would leave the scope's positions describing a space that is no longer shown.
    if (m.scope) {
      this._scopeSeq.next();
      this._clearScopeTimers();
      this._invalidateScopeCaches();
      m.scope = null;
      m.scopePositions = new Map();
      this.deps.viewMods.remove(this._scopeModifierId);
      this._scopeModifierId = null;
      this._setScopeRefining(false);
      this._maybeRestoreScopeSelection();
    }
    m.lensId = target;
    // A preset carries the display options it was saved with; applying them here
    // keeps the select and the weights panel consistent with the canvas.
    const preset = m.lensPresets.find((p) => p.id === target);
    if (preset) {
      m.applyLensPreset(preset);
      this.deps.syncClusterResolution?.();
    }
    const lens = m.lens();
    m.embeddingModelsLoading = false;

    // Feedback first: the persistent tabber and status must land before the
    // (async) layout, so a slow fit never makes the switch feel unresponsive.
    m.saveLS();
    this.deps.status.update(m);
    this.syncLensChrome();

    if (lens.kind === "deterministic") {
      await this._applyDeterministic(lens);
    } else if (m.embeddingPositions.size === 0) {
      // First entry into map space: fetch the layout (may trigger analysis).
      await this.ensureAndProject();
    } else {
      // Map → map: animate from the current positions to the new lens's layout.
      await this._fetchProjection();
    }
  }

  /** Sync every View options fold and the panel's visibility. Single owner so
   *  the lens/colour/dimensionality rules cannot drift between coordinators. */
  syncLensChrome(): void {
    const m = this.deps.model;
    const lens = m.lens();
    this.deps.syncViewModifiers?.();
    // Source weights only re-weight the combined lens; a per-source lens fixes
    // them, so hide the editable editor where it would do nothing. The read-only
    // influences list below still shows every source and why it is fixed.
    const editableCombined = lens.kind === "projection" && !lens.musical && !lens.sources;
    const fold = document.getElementById("cluster-weights-fold");
    if (fold) fold.classList.toggle("hidden", !editableCombined);
    // The genre map weight preview lives in view-options, shown only for the
    // genre lens when the server enabled it.
    const genre = document.getElementById("genre-weights-fold");
    if (genre) {
      genre.classList.toggle(
        "hidden",
        !(m.genreFullEnabled && lens.id === GENRE_FULL_LENS.id),
      );
    }
    // Every projection lens exposes all influences, including the fixed ones.
    const influences = document.getElementById("influences-fold");
    if (influences) influences.classList.toggle("hidden", lens.kind !== "projection");
    // Layout mode, perplexity and the iteration budget only affect a projection fit.
    const layout = document.getElementById("layout-mode-fold");
    if (layout) layout.classList.toggle("hidden", lens.kind !== "projection");
    const perplexity = document.getElementById("perplexity-fold");
    if (perplexity) {
      perplexity.classList.toggle("hidden", lens.kind !== "projection");
    }
    const tsne = document.getElementById("tsne-iteration-fold");
    if (tsne) tsne.classList.toggle("hidden", lens.kind !== "projection");
    const tuning = document.getElementById("projection-tuning-fold");
    if (tuning) tuning.classList.toggle("hidden", lens.kind !== "projection");
    syncKeyLegend(m.colorMode === "key" && !m.evalMode);
    syncTempoLegend(m.colorMode === "tempo" && !m.evalMode);
    // The confident gate only exists while predicted-folder colouring is active.
    const confident = document.getElementById("head-confident-fold");
    if (confident) confident.classList.toggle("hidden", m.colorMode !== "head");
    const mood = document.getElementById("mood-axes-fold");
    if (mood) mood.classList.toggle("hidden", lens.guide !== "mood");
    if (lens.guide !== "mood") {
      this.closeMoodAxisPicker();
      this._clearMoodSpread();
    }
    this._syncMoodAxisControls();
    void this.refreshProjectionSettings();
    this._syncViewOptionsVisibility();
    // The iteration control reflects the active dimensionality's per-dimension
    // budget; re-read it when the lens (or a model change) shifts which
    // dimensionality is active.
    this._resyncTsneControl?.();
  }

  /** Show the view-options panel while any of its options is relevant. */
  private _syncViewOptionsVisibility(): void {
    const opts = document.getElementById("view-options");
    if (!opts) return;
    const advanced = document.getElementById("view-advanced");
    if (advanced) {
      const anyAdvanced = [...advanced.querySelectorAll(".view-option")].some(
        (el) => !el.classList.contains("hidden"),
      );
      advanced.classList.toggle("hidden", !anyAdvanced);
    }
    const anyVisible = [...opts.querySelectorAll(".view-option")].some(
      (el) => !el.classList.contains("hidden"),
    );
    opts.classList.toggle("hidden", !anyVisible);
    const toggle = document.getElementById("view-options-toggle");
    toggle?.classList.toggle("hidden", !anyVisible);
    if (!anyVisible) {
      const popout = document.getElementById("view-options-popout");
      popout?.classList.add("hidden");
      toggle?.classList.remove("active");
      toggle?.setAttribute("aria-expanded", "false");
    }
  }

  /**
   * Open a scope: re-lay out the tracks inside its region by ``lensId``.
   *
   * Membership is decided from the tracks' outer positions (where the user drew
   * the region), then frozen into ``scopePositions`` so the re-layout cannot move
   * a track across the boundary. Tracks the scope lens cannot place are hidden
   * (the canvas hides in-region dots that have no scope position).
   */
  async openScope(
    scope: Scope,
    lensId: string,
    allowEmpty = false,
    restoreSelection?: readonly string[],
  ): Promise<void> {
    if (this._evalInert) return;
    const m = this.deps.model;
    this._clearScopeTimers();
    this._invalidateScopeCaches();
    const restore = restoreSelection ? [...restoreSelection] : [];
    if (restore.length > 0) {
      // The selection becomes the scope: clear it now (baseline empty) and remember
      // what to restore when the scope exits if no other selection is made.
      this._scopeSelectionRestore = {
        paths: restore,
        baseline: "",
        dirty: false,
      };
      m.replaceSelection([]);
    } else {
      this._scopeSelectionRestore = null;
    }
    lensId = musicalLensId(lensId);
    const active = this._expandScopeForOpen({ ...scope, lensId });
    const lens = getLens(lensId);
    const seq = this._scopeSeq.next();
    // Show the outline and the scope chip immediately; keep the in-scope dots at
    // their previous (outer) positions while a refined layout loads — never blank,
    // and the scope itself carries the non-blocking progress pill.
    m.scopeLensId = lensId;
    m.scope = active;
    if (this._scopeModifierId) {
      this.deps.viewMods.update(this._scopeModifierId, { label: lens.label });
    } else {
      this._scopeModifierId = this.deps.viewMods.push(
        { kind: "scope", label: lens.label },
        () => {
          this._scopeModifierId = null;
          this._closeScopeState();
        },
      );
    }
    const initialMembers = this._scopeMembers(active);
    const seeded = new Map<string, MapPos>();
    for (const t of initialMembers) {
      const p =
        this._scopeOuterCache?.byPath.get(t.path) ??
        this.deps.canvas.outerPosForTrack(t);
      if (p) {
        seeded.set(
          t.path,
          p.wz === undefined
            ? { x: p.wx, y: p.wy }
            : { x: p.wx, y: p.wy, z: p.wz },
        );
      }
    }
    m.scopePositions = seeded;
    this.deps.canvas.scheduleDraw();

    const fail = (message: string): void => {
      this._clearScopeTimers();
      this._invalidateScopeCaches();
      if (this._scopeModifierId) {
        const id = this._scopeModifierId;
        this._scopeModifierId = null;
        this.deps.viewMods.remove(id);
      }
      m.scope = null;
      m.scopePositions = new Map();
      this._setScopeRefining(false);
      this._maybeRestoreScopeSelection();
      toast(message, "warn");
    };

    const { raw, inScope } = await this._computeScopeRaw(
      active,
      seq,
      initialMembers,
    );
    if (!this._scopeSeq.isCurrent(seq)) return;
    if (inScope.length === 0 && !allowEmpty) {
      fail("No tracks inside the scope");
      return;
    }
    if (raw.size === 0 && !allowEmpty) {
      fail("That lens has no positions for these tracks");
      return;
    }
    const mapped = this._mapIntoScope(raw, active);
    const refined = lens.kind === "projection" && !lens.compute;
    const targets = refined
      ? alignScopeLayout(mapped, seeded, active)
      : mapped;
    const start = this._startFromOuter(targets.keys());
    m.scopePositions = targets;
    if (start.size > 0) this._animateOverlay(start, targets);
    else this.deps.canvas.scheduleDraw();
  }

  /**
   * Re-lay the open scope with a different lens, morphing between them.
   *
   * Membership is unchanged (the circle did not move), so only the lens positions
   * are recomputed; a lens the tracks have no data for leaves them at their outer
   * positions.
   */
  async setScopeLens(lensId: string): Promise<void> {
    if (this._evalInert) return;
    const m = this.deps.model;
    const scope = m.scope;
    lensId = musicalLensId(lensId);
    if (!scope || scope.lensId === lensId) return;
    this._clearScopeTimers();
    this._scopeRawCache = null;
    m.scopeLensId = lensId;
    const next = { ...scope, lensId };
    // Show the newly chosen lens immediately; the previous scopePositions stay
    // on screen as the stale-while-refining embedding until the new layout lands.
    m.scope = next;
    if (this._scopeModifierId) {
      this.deps.viewMods.update(this._scopeModifierId, {
        label: getLens(lensId).label,
      });
    }
    this.deps.canvas.scheduleDraw();
    const seq = this._scopeSeq.next();
    const { raw } = await this._computeScopeRaw(next, seq);
    if (!this._scopeSeq.isCurrent(seq)) return;
    const mapped = this._mapIntoScope(raw, next);
    const lens = getLens(lensId);
    const refined = lens.kind === "projection" && !lens.compute;
    const start = new Map(m.scopePositions);
    const targets = refined ? alignScopeLayout(mapped, start, next) : mapped;
    m.scopePositions = targets;
    this._animateOverlay(start, targets);
  }

  /**
   * Scale the open scope (X + scroll). The region updates synchronously so a
   * rapid scroll accumulates; positions get an immediate local preview (rescaled
   * from the previous layout, seeded from outer positions for newly included
   * tracks) and, when membership changes under a semantic lens, one debounced
   * server refinement after the gesture settles.
   */
  resizeScope(factor: number): Promise<void> {
    const m = this.deps.model;
    const scope = m.scope;
    if (!scope) return Promise.resolve();
    return this._applyScopeResize(this._scaleScope(scope, factor));
  }

  /**
   * Resize a box scope to explicit bounds (dragging an edge/corner handle).
   * Each axis is clamped independently; the flow matches a scroll resize so a
   * drag gets the same immediate preview and debounced refinement.
   */
  resizeScopeBox(bounds: {
    cx: number;
    cy: number;
    rx: number;
    ry: number;
  }): Promise<void> {
    const scope = this.deps.model.scope;
    if (!scope || scope.shape !== "box") return Promise.resolve();
    return this._applyScopeResize(this._resizeBoxScope(scope, bounds));
  }

  /** Shared apply/preview/refine pipeline for every scope resize. */
  private _applyScopeResize(next: Scope): Promise<void> {
    if (this._evalInert) return Promise.resolve();
    const m = this.deps.model;
    const previous = m.scope;
    if (!previous) return Promise.resolve();
    m.scope = next;
    // Supersede any in-flight scope work; a stale response must never overwrite
    // the immediate preview.
    this._scopeSeq.next();
    this._cancelPendingScopeRefine();
    this._markScopeResizing();

    const lens = getLens(next.lensId);
    if (lens.kind !== "projection" && lens.compute) {
      // Deterministic lenses compute locally and instantly: no server fit.
      const inScope = this._scopeMembers(next);
      const spread = lens.spreadSource ? this._resolvedSpread(lens) : undefined;
      const raw = new Map<string, MapPos>();
      for (const t of inScope) {
        const p = lens.compute(t, spread);
        if (p) raw.set(t.path, p);
      }
      m.scopePositions = this._mapIntoScope(raw, next);
      this.deps.canvas.scheduleDraw();
      return Promise.resolve();
    }
    if (lens.kind !== "projection") {
      return this._relayoutScope(next).then(() => undefined);
    }

    const inScope = this._scopeMembers(next);
    if (inScope.length === 0) {
      m.scopePositions = new Map();
      this.deps.canvas.scheduleDraw();
      return Promise.resolve();
    }
    const cache = this._scopeRawCache;
    const sameMembership =
      cache !== null &&
      cache.raw.size > 0 &&
      cache.memberPaths.size === inScope.length &&
      inScope.every((t) => cache.memberPaths.has(t.path));
    // Rescale the visible layout immediately (preserving its orientation); newly
    // included tracks are seeded from their outer positions.
    this._previewScopeResize(previous, next, inScope);
    if (!sameMembership) this._scheduleScopeRefine(next);
    this.deps.canvas.scheduleDraw();
    return Promise.resolve();
  }

  /** Cancel a pending debounced refinement (new resize, lens switch, close). */
  private _cancelPendingScopeRefine(): void {
    if (this._scopeRefineTimer !== null) {
      clearTimeout(this._scopeRefineTimer);
      this._scopeRefineTimer = null;
    }
    this._scopeRefinePending = null;
  }

  /**
   * One rAF-free local preview during a semantic scope resize: scale the current
   * layout with the region and seed newly included tracks from their outer
   * positions. Exact server refinement follows after the scroll settles.
   */
  private _previewScopeResize(
    previous: Scope,
    next: Scope,
    inScope: readonly Track[],
  ): void {
    const m = this.deps.model;
    const prevExt = scopeHalfExtents(previous);
    const nextExt = scopeHalfExtents(next);
    const sx = prevExt.hw > 1e-9 ? nextExt.hw / prevExt.hw : 1;
    const sy = prevExt.hh > 1e-9 ? nextExt.hh / prevExt.hh : 1;
    const bb =
      next.shape === "sphere"
        ? { cx: next.cx, cy: next.cy, cz: next.cz ?? 0.5 }
        : undefined;
    const out = new Map<string, MapPos>();
    for (const t of inScope) {
      const prev = m.scopePositions.get(t.path);
      if (prev) {
        const x = next.cx + (prev.x - previous.cx) * sx;
        const y = next.cy + (prev.y - previous.cy) * sy;
        out.set(t.path, bb ? { x, y, billboard: bb } : { x, y });
        continue;
      }
      const p =
        this._scopeOuterCache?.byPath.get(t.path) ??
        this.deps.canvas.outerPosForTrack(t);
      if (!p) continue;
      out.set(
        t.path,
        bb
          ? { x: p.wx, y: p.wy, billboard: bb }
          : p.wz === undefined
            ? { x: p.wx, y: p.wy }
            : { x: p.wx, y: p.wy, z: p.wz },
      );
    }
    m.scopePositions = out;
  }

  /** Coalesce rapid resizes into one server subset fit after the gesture settles. */
  private _scheduleScopeRefine(next: Scope): void {
    this._scopeRefinePending = next;
    if (this._scopeResizeIdleTimer !== null) {
      clearTimeout(this._scopeResizeIdleTimer);
      this._scopeResizeIdleTimer = null;
    }
    this._scopeRefineTimer = setTimeout(() => {
      this._scopeRefineTimer = null;
      const pending = this._scopeRefinePending;
      this._scopeRefinePending = null;
      const m = this.deps.model;
      if (!pending || this._evalInert || m.scope !== pending) {
        if (m.scopeResizing) {
          m.scopeResizing = false;
          this.deps.canvas.scheduleDraw();
        }
        return;
      }
      void this._relayoutScope(pending)
        .catch((e) => {
          console.warn("[trackspace] scope refine failed:", e);
        })
        .finally(() => {
          if (m.scopeResizing) {
            m.scopeResizing = false;
            this.deps.canvas.scheduleDraw();
          }
        });
    }, SCOPE_REFINE_DEBOUNCE_MS);
  }

  /**
   * Recompute the open scope's positions over the current outer layout and
   * apply them (no animation — the caller animates when a tween is wanted).
   * Guarded by `_scopeSeq`: a newer scope op (resize, lens switch, 3-D toggle)
   * supersedes an in-flight recompute. Returns the new positions, or null when
   * a newer op won.
   */
  private async _relayoutScope(
    next: Scope,
  ): Promise<Map<string, MapPos> | null> {
    const m = this.deps.model;
    const seq = this._scopeSeq.next();
    const { raw } = await this._computeScopeRaw(next, seq);
    if (!this._scopeSeq.isCurrent(seq)) return null;
    const mapped = this._mapIntoScope(raw, next);
    const lens = getLens(next.lensId);
    const refined = lens.kind === "projection" && !lens.compute;
    const previous = new Map(m.scopePositions);
    const targets = refined ? alignScopeLayout(mapped, previous, next) : mapped;
    m.scopePositions = targets;
    this.deps.canvas.scheduleDraw();
    return targets;
  }

  /** Convert an open scope between its 2-D and 3-D shapes for the current view.
   *
   *  In 3-D a circle becomes the sphere inscribed at its centre, a box the
   *  sphere whose radius spans its longer half-extent; the reverse drops the
   *  3-D-only fields. A shape already matching the view is returned unchanged.
   */
  private _convertScopeShape(scope: Scope): Scope {
    const keepMembers = scope.members ? { members: scope.members } : {};
    if (this.deps.model.is3d) {
      if (scope.shape === "sphere") return scope;
      const { hw, hh } = scopeHalfExtents(scope);
      return {
        shape: "sphere",
        cx: scope.cx,
        cy: scope.cy,
        cz: 0.5,
        r: scope.shape === "box" ? Math.max(hw, hh) : scope.r,
        lensId: scope.lensId,
        ...keepMembers,
      };
    }
    if (scope.shape === "circle") return scope;
    return {
      shape: "circle",
      cx: scope.cx,
      cy: scope.cy,
      r: scope.r,
      lensId: scope.lensId,
      ...keepMembers,
    };
  }

  /** Close the active scope, animating its tracks back to their outer positions. */
  closeScope(): void {
    if (this._scopeModifierId) {
      const id = this._scopeModifierId;
      this._scopeModifierId = null;
      this.deps.viewMods.dismiss(id);
    } else {
      this._closeScopeState();
    }
  }

  /** The raw scope close: drop the scope and animate its tracks back out. */
  private _closeScopeState(): void {
    const m = this.deps.model;
    this._clearScopeTimers();
    this._invalidateScopeCaches();
    if (!m.scope) {
      this._setScopeRefining(false);
      this._maybeRestoreScopeSelection();
      return;
    }
    this._scopeSeq.next();
    const start = new Map<string, MapPos>();
    for (const path of m.scopePositions.keys()) {
      const p = m.scopePositions.get(path);
      if (p) start.set(path, { ...p });
    }
    m.scope = null;
    m.scopePositions = new Map();
    this._setScopeRefining(false);
    this._maybeRestoreScopeSelection();

    const targets = new Map<string, MapPos>();
    for (const path of start.keys()) {
      const t = m.trackByPath(path);
      if (!t) continue;
      const p = this.deps.canvas.outerPosForTrack(t);
      if (p) {
        targets.set(
          path,
          p.wz === undefined
            ? { x: p.wx, y: p.wy }
            : { x: p.wx, y: p.wy, z: p.wz },
        );
      }
    }
    this._animateOverlay(start, targets);
  }

  /** Tracks belonging to *scope* (explicit member set, else geometric test). */
  private _scopeMembers(scope: Scope): Track[] {
    const members = scope.members;
    const out: Track[] = [];
    for (const e of this._scopeOuterPositions()) {
      if (
        members
          ? members.has(e.track.path)
          : scopeContains(scope, e.wx, e.wy, e.wz)
      ) {
        out.push(e.track);
      }
    }
    return out;
  }

  /** In-scope tracks and their raw scope-lens positions, in the lens's own space. */
  private async _computeScopeRaw(
    scope: Scope,
    seq?: number,
    membersOverride?: Track[],
  ): Promise<{
    raw: Map<string, MapPos>;
    inScope: Track[];
  }> {
    const lens = getLens(scope.lensId);
    const inScope = membersOverride ?? this._scopeMembers(scope);
    const isProjection = lens.kind === "projection" && !lens.compute;
    const sig = isProjection ? this._scopeSignature(scope.lensId, inScope) : null;
    const cachedRaw =
      sig !== null && this._scopeRawCache?.signature === sig
        ? this._scopeRawCache.raw
        : null;
    // A semantic (projection) scope refines its subset on the server; show a
    // throbber only while a fit is actually needed (cached membership is free).
    const refining = isProjection && inScope.length > 0 && !cachedRaw;
    this._setScopeRefining(refining);
    let raw = new Map<string, MapPos>();
    try {
      if (lens.compute) {
        const spread = lens.spreadSource
          ? await this._spreadOffsets(lens)
          : undefined;
        for (const t of inScope) {
          const p = lens.compute(t, spread);
          if (p) raw.set(t.path, p);
        }
      } else if (isProjection) {
        if (cachedRaw) {
          raw = cachedRaw;
        } else if (inScope.length > 0) {
          // Semantic views refine their own subset: fresh PCA→t-SNE on the
          // in-scope tracks instead of reusing the library-wide lens layout.
          const all = await this._fetchSubsetLensPositions(lens, inScope);
          for (const t of inScope) {
            const p = all.get(t.path);
            if (p) raw.set(t.path, p);
          }
          if (sig !== null && (seq === undefined || this._scopeSeq.isCurrent(seq))) {
            this._scopeRawCache = {
              signature: sig,
              raw,
              memberPaths: new Set(inScope.map((t) => t.path)),
            };
          }
        }
      } else {
        const url = this._fixedMapUrl(lens);
        const fixed = url ? await this._fixedMap(url) : null;
        const all = url ? fixed?.positions ?? null : await this._fetchLensPositions(lens);
        if (all) {
          for (const t of inScope) {
            const p = all.get(t.path);
            if (p) raw.set(t.path, p);
          }
        }
      }
    } finally {
      if (
        refining &&
        (seq === undefined || this._scopeSeq.isCurrent(seq))
      ) {
        this._setScopeRefining(false);
      }
    }
    return { raw, inScope };
  }

  /** Outer positions for *paths*, as scope-open anchors. */
  private _startFromOuter(
    paths: Iterable<string>,
  ): Map<string, MapPos> {
    const m = this.deps.model;
    const out = new Map<string, MapPos>();
    for (const path of paths) {
      const cached = this._scopeOuterCache?.byPath.get(path);
      let p = cached;
      if (!p) {
        const t = m.trackByPath(path);
        if (!t) continue;
        p = this.deps.canvas.outerPosForTrack(t) ?? undefined;
      }
      if (p) {
        out.set(
          path,
          p.wz === undefined
            ? { x: p.wx, y: p.wy }
            : { x: p.wx, y: p.wy, z: p.wz },
        );
      }
    }
    return out;
  }

  /** Expand a freshly created scope region by the open scale (clamped). */
  private _expandScopeForOpen(scope: Scope): Scope {
    const clampR = (v: number) => clamp(v, SCOPE_MIN_R, SCOPE_MAX_R);
    if (scope.shape === "box") {
      const rx = clampR((scope.rx ?? scope.r) * SCOPE_OPEN_SCALE);
      const ry = clampR((scope.ry ?? scope.r) * SCOPE_OPEN_SCALE);
      return { ...scope, rx, ry, r: Math.max(rx, ry) };
    }
    return { ...scope, r: clampR(scope.r * SCOPE_OPEN_SCALE) };
  }

  /** Scale a scope's region by *factor*, clamped to the min/max size. */
  private _scaleScope(scope: Scope, factor: number): Scope {
    const clampR = (v: number) => clamp(v, SCOPE_MIN_R, SCOPE_MAX_R);
    const { hw, hh } = scopeHalfExtents(scope);
    if (scope.shape === "box") {
      const rx = clampR(hw * factor);
      const ry = clampR(hh * factor);
      return { ...scope, rx, ry, r: Math.max(rx, ry) };
    }
    if (scope.shape === "sphere") {
      return { ...scope, r: clampR(scope.r * factor) };
    }
    return { ...scope, r: clampR(hw * factor) };
  }

  /** Set a box scope's centre and half-extents, clamped per axis. */
  private _resizeBoxScope(
    scope: Scope,
    bounds: { cx: number; cy: number; rx: number; ry: number },
  ): Scope {
    const clampR = (v: number) => clamp(v, SCOPE_MIN_R, SCOPE_MAX_R);
    const rx = clampR(bounds.rx);
    const ry = clampR(bounds.ry);
    return {
      ...scope,
      shape: "box",
      cx: bounds.cx,
      cy: bounds.cy,
      rx,
      ry,
      r: Math.max(rx, ry),
    };
  }

  /**
   * Normalise a scope lens's subset and map it into the region.
   *
   * A box fills the box, so a wide or tall region uses its whole extent. A
   * circle and a sphere both fill their **disc**: the square-normalised layout is
   * bent onto the disc with the FG-squircle mapping, which stretches each axis to
   * the rim while keeping relative positions — a dot at an extreme of the map
   * lands on the outline instead of stopping at the inscribed square. A sphere's
   * contents are a flat map too: the sphere is the 3-D membership volume, but its
   * tracks are laid out in its radius around (cx, cy). Every scope maps to
   * {x, y} with no z; a sphere's positions additionally carry the sphere centre
   * as their `billboard` anchor, so the canvas can draw them facing the camera
   * without reading the (possibly already-closed) scope. The layout is pure world
   * geometry: the sphere's screen-space safe zone from the rim is the canvas's
   * job (`SCOPE_SAFE_ZONE_PX`).
   */
  private _mapIntoScope(
    raw: Map<string, MapPos>,
    scope: Scope,
  ): Map<string, MapPos> {
    if (raw.size === 0) return new Map();
    let minX = Infinity,
      maxX = -Infinity,
      minY = Infinity,
      maxY = -Infinity;
    for (const p of raw.values()) {
      minX = Math.min(minX, p.x);
      maxX = Math.max(maxX, p.x);
      minY = Math.min(minY, p.y);
      maxY = Math.max(maxY, p.y);
    }
    const rx = maxX - minX || 1;
    const ry = maxY - minY || 1;
    const { hw, hh } = scopeHalfExtents(scope);
    // Keep a visual margin inside the scope outline so edge dots never sit on
    // the dashed boundary.
    const inset = 1 - SCOPE_VIEW_MARGIN;
    const innerHw = hw * inset;
    const innerHh = hh * inset;
    const box = scope.shape === "box";
    const bb = scope.shape === "sphere" ? { cx: scope.cx, cy: scope.cy, cz: scope.cz ?? 0.5 } : undefined;
    const out = new Map<string, MapPos>();
    for (const [path, p] of raw) {
      // Unit-square coordinates, then either the box extents or the disc.
      const u = ((p.x - minX) / rx - 0.5) * 2;
      const v = ((p.y - minY) / ry - 0.5) * 2;
      let x: number;
      let y: number;
      if (box) {
        x = scope.cx + u * innerHw;
        y = scope.cy + v * innerHh;
      } else {
        // FG-squircle: the unit square maps onto the unit disc (corners included),
        // so the layout reaches the inset outline on every ray.
        const bendX = Math.sqrt(1 - (v * v) / 2);
        const bendY = Math.sqrt(1 - (u * u) / 2);
        x = scope.cx + u * bendX * innerHw;
        y = scope.cy + v * bendY * innerHh;
      }
      out.set(path, bb ? { x, y, billboard: bb } : { x, y });
    }
    return out;
  }

  /** Fetch one lens's layout without touching the active lens or its positions.
   *
   *  Always fetched in 2-D: a scope's contents are laid out as a flat map in
   *  every view dimensionality, and the key is the one a plain 2-D request
   *  uses, so toggling 3-D with a scope open hits the cache. */
  private async _fetchLensPositions(
    lens: Lens,
    silent = false,
  ): Promise<Map<string, MapPos>> {
    const qs = this._projectionQueryString(undefined, lens, 2);
    const cached = this._layoutCache.get(qs);
    if (cached) return new Map(cached.positions);
    const raw = await api<unknown>(
      `/api/embeddings/projection?${qs}`,
      undefined,
      silent,
    );
    const { positions, revision } = parseProjectionResponse(raw);
    const out = toPositionMap(positions);
    if (revision) this._layoutCachePut(qs, { revision, positions: out });
    return out;
  }

  /**
   * Fit a fresh 2-D projection for a scope's in-scope track subset.
   *
   * The server receives the paths in the POST body (keeps the query short and
   * lets it isolate the fit cache key) and runs PCA→t-SNE on just those tracks.
   * Results are cached per (lens query, path set) and in-flight identical
   * requests coalesce, so scroll-resizing does not hammer the fitter.
   */
  private async _fetchSubsetLensPositions(
    lens: Lens,
    tracks: readonly Track[],
  ): Promise<Map<string, MapPos>> {
    const paths = tracks.map((t) => t.path).sort();
    const qs = this._projectionQueryString(undefined, lens, 2);
    const cacheKey = `${qs}|scope:${paths.join("\n")}`;
    const cached = this._layoutCache.get(cacheKey);
    if (cached) return new Map(cached.positions);
    const out = await this._scopeLayoutFlight.run(cacheKey, async () => {
      const raw = await postJSON<unknown>(
        `/api/embeddings/projection?${qs}`,
        { paths },
      );
      const { positions, revision } = parseProjectionResponse(raw);
      const map = toPositionMap(positions);
      if (revision) this._layoutCachePut(cacheKey, { revision, positions: map });
      return map;
    });
    return new Map(out);
  }

  /** Lerp a set of tracks between two position maps on the shared frame. */
  private _animateOverlay(
    start: Map<string, MapPos>,
    targets: Map<string, MapPos>,
  ): void {
    const cv = this.deps.canvas;
    if (start.size === 0 || targets.size === 0) {
      cv.scheduleDraw();
      return;
    }
    cv.animPositions = new Map(start);
    const DURATION = 280;
    const t0 = performance.now();
    cancelAnimationFrame(this._animFrame);
    const step = () => {
      const t = Math.min(1, (performance.now() - t0) / DURATION);
      const e = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
      for (const [path, from] of start) {
        const to = targets.get(path);
        if (!to) continue;
        cv.animPositions!.set(path, lerpPos(from, to, e));
      }
      cv.scheduleDraw();
      if (t < 1) {
        this._animFrame = requestAnimationFrame(step);
      } else {
        cv.animPositions = null;
        cv.scheduleDraw();
      }
    };
    this._animFrame = requestAnimationFrame(step);
  }
}
