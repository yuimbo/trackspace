import type {
  Billboard,
  HoverTarget,
  MapPos,
  Model,
  PreviewSection,
  Track,
} from "../model";
import { clamp, clamp01 } from "../lib/util";
import { visibleCanvasRect } from "../lib/canvas-bounds";
import {
  blendCamera,
  orbitProject,
  orbitProjectTrig,
  orbitTrig,
  orbitUnproject,
  readPerspective,
  type Camera,
  type OrbitTrig,
} from "../lib/camera3d";
import { scopeContains, scopeHalfExtents } from "../model";
import {
  bloomClusterLabel,
  bloomClusterPosition,
  bloomFolderLevels,
  bloomRangeLabel,
  folderAncestor,
  trackCamelotFifths,
} from "../lib/bloom";
import {
  clusterColor,
  dirColor,
  keyColor,
  shiftOklchLightness,
  parseColor,
  tempoColor,
} from "../lib/colors";
import { cssToken, tokenAlpha } from "../lib/tokens";
import {
  BPM_HI,
  BPM_LO,
  CAMELOT_MAJOR_RADIUS,
  CAMELOT_MINOR_RADIUS,
  LENS_PRESET_SAVE_TAB,
  availableLenses,
  camelotGuide,
  colorModeTabs,
  getLens,
  moodAxisLabel,
  scopeLenses,
  spiralGuide,
  trackKey,
  trackBpm,
  trackTempoNorm,
  type ColorMode,
} from "../lib/lenses";
import { hotkeyLabel } from "../hotkeys";
import { pipelineProgress, phaseLabel, type PipelineProgress } from "../lib/pipeline";
import { GlowLayer, type GlowPoint } from "../lib/glow-layer";
import {
  POINT_RADIUS,
  PointLayer,
  sunDirection,
  type PointSpec,
  type Shading,
} from "../lib/point-layer";
import {
  createMotionTracker,
  motionConfigFromQuery,
  reducedMotionPreferred,
} from "../lib/screen-motion";
import {
  buildHoverPreview,
  refitFolderPaths,
  renderHoverPreview,
  updateSeekbar,
  updateSeekProgress,
  type HoverPreviewCard,
} from "../lib/tooltip";


// ─── Types ───────────────────────────────────────────────────
export interface DotPosition {
  idx: number;
  sx: number;
  sy: number;
  /** Normalised depth, 1 = nearest the viewer (always 1 in 2-D). */
  depth: number;
}

/** State rendered by the map-native proximity widget (A+scroll). */
export interface ProximityWidgetState {
  path: string;
  label: string;
  /** Bipolar level: >0 shrinks to the nearest (100 − level)%, <0 to the furthest (100 + level)%. */
  level: number;
  /** Last pointer position for the cursor-adjacent meter. */
  cursor?: { x: number; y: number };
}

/**
 * A track's resolved world position: a cube position, or a sphere-scope member's
 * flat ``billboard`` layout (see ``MapPos``). ``from``/``mix`` describe an
 * in-flight move between frames: the projection of ``from`` is blended into this
 * frame's projection with weight ``mix`` (1 = entirely ``from``, 0 = entirely
 * this position), so cross-frame animations are continuous in view space.
 */
interface ResolvedTrackPos {
  wx: number;
  wy: number;
  wz?: number;
  billboard?: Billboard;
  from?: { wx: number; wy: number; wz?: number; billboard?: Billboard };
  mix?: number;
}

/** One landmark sample point for the search field (path + query cosine). */
export interface SearchFieldPoint {
  path: string;
  score: number;
}

/** A clickable tab drawn on the canvas (a lens or colour-mode id). */
export interface TabHit {
  id: string;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  /** Tooltip naming the tab and its hotkey, when the tab has one. */
  title?: string;
}

export interface BoxSel {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/** Resize handle on a box scope: compass edge/corner names. */
export type ScopeBoxHandle = "n" | "s" | "e" | "w" | "ne" | "nw" | "se" | "sw";

interface ScopeBoxRect {
  left: number;
  top: number;
  right: number;
  bottom: number;
  cx: number;
  cy: number;
  rx: number;
  ry: number;
}

const SCOPE_HANDLE_SIZE = 8;
const SCOPE_HANDLE_HIT_PX = 7;

function scopeBoxHandlePoints(
  rect: ScopeBoxRect,
): Array<[ScopeBoxHandle, number, number]> {
  return [
    ["nw", rect.left, rect.top],
    ["ne", rect.right, rect.top],
    ["sw", rect.left, rect.bottom],
    ["se", rect.right, rect.bottom],
    ["n", rect.cx, rect.top],
    ["s", rect.cx, rect.bottom],
    ["w", rect.left, rect.cy],
    ["e", rect.right, rect.cy],
  ];
}

// ─── Constants ───────────────────────────────────────────────
const PAD = 40;
/** Smallest zoom allowed; zoom 1 fits the unit world square in the shorter inset side. */
const MIN_ZOOM = 0.1;
/** Bottom of the persistent top tabbers (lens, colour, preset rows); status pills dock below. */
const TOP_TABS_BOTTOM = 74;
/** Horizontal edge clearance (px) for canvas chrome tab rows. */
const TAB_EDGE_PAD = 6;
/** Tab row metrics (px): side padding, gap between tabs, and tab height. */
const TAB_PAD_X = 9;
const TAB_GAP = 6;
const TAB_H = 20;
/** Clickable Mood-axis pole label pill (px) + its dropdown caret glyph. */
const MOOD_AXIS_PAD_X = 6;
const MOOD_AXIS_H = 16;
const MOOD_AXIS_CARET = "▾";
const MOOD_AXIS_CARET_GAP = 3;
/** Gap between the lens row and the trailing 3-D toggle. */
const TAB_VIEW_GAP = 14;
const DOT_R = POINT_RADIUS;
const DOT_R_SEL = 6;
/** A track the folder head cannot place confidently, under "Confident only". */
export const CONFIDENT_MISS_COLOR = cssToken("--canvas-confident-miss");
const HIT_RADIUS = 10;
/** Hover hysteresis: keep the current dot unless a neighbour is clearly closer. */
const HIT_STICKY_MARGIN = 6;
/** Hover hysteresis in 3-D depth (normalized camera depth): only switch to a clearly front-most dot. */
const HIT_STICKY_DEPTH = 0.05;
/** Screen-grid cell for the blob-aware hit fallback; ~3×3 cells ≈ 72 px reach. */
const HIT_CELL = 24;
/** Extra screen pixels kept around the viewport before a dot is culled. */
const CULL_MARGIN = 64;
/** A 3-D scope gesture snaps to the nearest on-screen dot within this many px. */
const SNAP_PX = 20;
/**
 * Depth of the front-most splat is scaled into [DEPTH_FLOOR, 1]; the floor keeps a
 * point's depth strictly positive, because 0 means "no point" in the depth pre-pass.
 */
const DEPTH_FLOOR = 0.05;
/** Depth-cue extremes: how the colour scales at the back (0) vs front (1). */
const DEPTH_SHADE_MIN = 0.45;
const DEPTH_SHADE_SPAN = 0.55;
/** A wormhole-ghosted dot fades to this opacity at full influence (ghost = 1). */
const GHOST_FADE = 0.85;
/**
 * Distance fog: the far side of the cloud is a sphere's opposite pole, not
 * something the orbit view is looking at, so it fades into the background and
 * stops taking hits. *Fog start* is the depth (1 = nearest) where the fade
 * begins, *fog end* where a dot is fully fogged; both are receded by up to
 * `FOG_PAN_BIAS` when the view is panned off the cube centre (`fogAmount`).
 */
const FOG_START = 0.5;
const FOG_END = 0.3;
/** How much a full pan recedes the fog window, in depth units. */
const FOG_PAN_BIAS = 0.15;
/** A fully fogged dot keeps this fraction of its opacity (1 − this = fade). */
const FOG_FADE = 0.8;
/**
 * Fog at/after which a dot is *background*: drawn in the blurred depth-of-field
 * layer instead of the sharp field, and never hovered, clicked or lassoed.
 */
const FOG_BACKGROUND = 0.5;
/** DoF blur on the background layer, in CSS px (0 = no blur, alpha fade only). */
const FOG_BLUR_PX = 4;
/**
 * How far outside the rim the sphere scope's wormhole may park a non-member that
 * projects inside the disc, as a fraction of the sphere's screen radius. The
 * whole covered interior is squeezed into that thin band so the pushed dots hug
 * the rim instead of spraying into a wide halo; nothing is moved farther.
 */
export const WORMHOLE_BAND = 0.18;
/**
 * Screen px a sphere scope's members keep clear of the rim. The crowding this
 * guards against is splat-sized and the wormhole parks the pushed-out
 * non-members just outside the rim, so the clearance is a fixed px distance, not
 * a fraction of the radius: it stays the same visible gap at any zoom.
 */
export const SCOPE_SAFE_ZONE_PX = 10;
/**
 * Frosted-glass tint over the sphere scope at full blur: the disc softens the
 * outer blobs, and this tint dims what the blur leaves.
 */
export const GLASS_TINT = 0.5;
/**
 * Glass tint without a blur (the canvas `filter` is unavailable, e.g. Safari):
 * the tint alone must hide more, since nothing softens the covered content.
 */
export const GLASS_TINT_FLAT = 0.8;
/** Default sphere-scope glass blur radius in CSS px; `?glass=` tunes it live. */
export const GLASS_BLUR_PX = 7;
/** The glass blur is clamped to this ceiling (CSS px). */
export const MAX_GLASS_BLUR = 24;
/**
 * Sphere cues painted on the scope's glass, both deliberately faint so they hint
 * at a curved pane without competing with the contents: a specular glint where
 * the dome's normal faces the cel sun (core alpha, reach as a fraction of the
 * radius), and a fake environment reflection (sky above, ground below).
 */
const GLINT_ALPHA = 0.12;
const GLINT_R = 0.75;
const SKY_ALPHA = 0.05;
const GROUND_ALPHA = 0.09;

/** The view-row tabs: a single 3-D orbit toggle. */
const VIEW_TABS: readonly { id: string; label: string }[] = [
  { id: "3d", label: "3D" },
];

/** Halo colour for a key/BPM hover target (folders/clusters use their own colours). */
const TARGET_GLOW_COLOR = cssToken("--canvas-target-glow");
/** Search-result glow: accent RGB (matches `TARGET_GLOW_COLOR`) and splat radius in px. */
const FIELD_GLOW_RGB: [number, number, number] = parseColor(TARGET_GLOW_COLOR);
const FIELD_GLOW_R = 34;
/** Hover halo: a small flat core plus a soft edge. */
const HOVER_GLOW_R = (DOT_R + 20) * 0.4;
const HOVER_GLOW_CORE = 0.42;
const HOVER_GLOW_ALPHA = 0.64;
/** A slight SDF halo around every selected crisp dot. */
const SELECTION_GLOW_R = DOT_R_SEL + 8;
const SELECTION_GLOW_CORE = 0.38;
const SELECTION_GLOW_ALPHA = 0.3;
/**
 * The focused (inspected) selected track and the currently audible track get a
 * much stronger, track-coloured halo; the audible track pulses it at its BPM.
 */
const FOCUSED_GLOW_R = (DOT_R_SEL + 22) * 9;
const FOCUSED_GLOW_CORE = 0.11;
const FOCUSED_GLOW_ALPHA = 0.36;
const FOCUSED_PULSE_R = 30;
const FOCUSED_PULSE_ALPHA = 0.08;
const FOCUSED_DOT_R = DOT_R_SEL + 1;
/** Gap outside a focused selected dot before its accent ring, in screen px. */
const FOCUSED_RING_GAP = 4.5;
/**
 * Selected dots keep the track's own colour as their fill, lifted slightly in
 * OKLCH lightness, with one selection-colour iso-outline around the whole set.
 */
const SELECTION_FILL_LIFT = 0.12;
const SELECTION_RING_WIDTH = 1;
const SELECTION_OUTLINE_ALPHA = 0.8;
/** A glowing dot draws this much larger, in screen px (not perspective-scaled). */
const GLOW_DOT_GROW = 1.5;
/** Gap outside a hovered selected dot before its hover ring, in screen px. */
const HOVER_SELECTED_RING_GAP = 3.5;
/** The selection yellow: crisp selected dot border and selection halo. */
const SELECTED_COLOR = cssToken("--canvas-selection");
/**
 * A selection is the user's active working set, not depth context, so it takes
 * only this fraction of the distance fog: it stays sharp, near-full strength and
 * clickable even at the back of the cloud.
 */
const SELECTION_FOG_SCALE = 0.25;
/** Selection-bloom cursor ring when no dot is hovered (no class colour to borrow). */
const CURSOR_COLOR = tokenAlpha("--canvas-cursor", 0.95);

/**
 * Nearest track when the cursor sits inside a merged blob rather than on a single
 * dot. Returns ``-1`` unless the 3×3 screen-grid neighbourhood around the
 * cursor holds at least two points — a lone dot's cell is not a blob, so a far
 * isolated point is never grabbed. Pure, so the rule is unit-tested directly.
 */
export function nearestInBlob(
  grid: Map<string, DotPosition[]>,
  sx: number,
  sy: number,
  cell = HIT_CELL,
): number {
  const gx = Math.round(sx / cell);
  const gy = Math.round(sy / cell);
  let best = -1;
  let bestD = Infinity;
  let count = 0;
  for (let dx = -1; dx <= 1; dx++) {
    for (let dy = -1; dy <= 1; dy++) {
      const arr = grid.get(`${gx + dx},${gy + dy}`);
      if (!arr) continue;
      count += arr.length;
      for (const p of arr) {
        const d = Math.hypot(p.sx - sx, p.sy - sy);
        if (d < bestD) {
          bestD = d;
          best = p.idx;
        }
      }
    }
  }
  return count >= 2 ? best : -1;
}

/** Id of the tab under *sx,sy*, else null. Pure, so it is unit-tested directly. */
export function tabAt(
  tabs: readonly TabHit[],
  sx: number,
  sy: number,
): string | null {
  for (const t of tabs) {
    if (sx >= t.x0 && sx <= t.x1 && sy >= t.y0 && sy <= t.y1) return t.id;
  }
  return null;
}

/**
 * 3-D depth shade for a splat: how much brighter a point draws at *depth*
 * (0 back … 1 front) than a flat 2-D dot. The back of the cube is 45 % of the
 * colour; the front is full brightness. Point *size* no longer scales here —
 * perspective (the `scale` from `orbitProject`) owns that, so in 2-D every
 * point keeps its flat size. Pure, so it is unit-tested directly.
 *
 * *blend* scales the whole cue with the 2-D↔3-D camera blend: at 0 every depth
 * draws at full brightness (exactly the 2-D colours, so the toggle has no pop),
 * at 1 the full depth shade, linearly between.
 */
export function depthShade(depth: number, blend = 1): number {
  const b = clamp01(blend);
  const shade = DEPTH_SHADE_MIN + DEPTH_SHADE_SPAN * depth;
  // `shade * b + (1 - b)` (≡ 1 − (1 − shade)·b) keeps the blend-1 endpoint the
  // exact old value: 1 − (1 − shade) cancels catastrophically in floats.
  return shade * b + (1 - b);
}

/**
 * Clear the open sphere scope's disc of non-members: displace a point that
 * projects inside the circle radially OUT of it, ghosting it as it goes, so the
 * disc only ever holds the scope's own contents.
 *
 * Inside (`d < r`) maps monotonically onto `(r, r + WORMHOLE_BAND·r]`, keeping
 * each point's angular order around the rim instead of collapsing them onto one
 * radius: a point barely inside moves just clear of the rim, one the scope covers
 * completely is squeezed to the outer edge of the band. The band is thin, so the
 * displaced dots stay pinned to the rim rather than ringing the scope. The ghost
 * ramps 0 at the rim → 1 at the centre, so a hidden point arrives as a faint
 * silhouette. Points at or beyond the circle are returned unchanged. Pure, so it
 * is unit-tested directly.
 */
export function wormhole(
  p: { sx: number; sy: number },
  circle: { cx: number; cy: number; r: number },
): { sx: number; sy: number; ghost: number } {
  if (circle.r <= 0) return { sx: p.sx, sy: p.sy, ghost: 0 };
  const dx = p.sx - circle.cx;
  const dy = p.sy - circle.cy;
  const d2 = dx * dx + dy * dy;
  if (d2 >= circle.r * circle.r) return { sx: p.sx, sy: p.sy, ghost: 0 };
  const d = Math.sqrt(d2);
  const band = circle.r * WORMHOLE_BAND;
  // Reverse the order: the deeper inside, the farther out (continuous at the rim).
  const dOut = circle.r + band * (1 - d / circle.r);
  // Away from the centre (fixed +x for a point exactly at it, so deterministic).
  const [ux, uy] = d < 1e-3 ? [1, 0] : [dx / d, dy / d];
  return {
    sx: circle.cx + ux * dOut,
    sy: circle.cy + uy * dOut,
    ghost: 1 - d / circle.r,
  };
}

/**
 * How fogged a dot is at *depth* (0 = fully clear … 1 = fully fogged).
 *
 * The window starts behind the sphere's centre plane, so the visible near half and
 * the horizon band stay crisp while only the far cap fades. *bias* (0..1) recedes
 * the whole window for a panned view: the user is then looking off-axis at the
 * horizon they panned to, so more of the far side should stay legible. Pure, so it
 * is unit-tested directly.
 */
export function fogAmount(depth: number, bias = 0): number {
  const shift = FOG_PAN_BIAS * clamp01(bias);
  const start = FOG_START - shift;
  const end = FOG_END - shift;
  const t = clamp01((start - depth) / (start - end));
  return t * t * (3 - 2 * t);
}

/**
 * Read the sphere-scope glass blur radius from a query string's ``glass``
 * parameter: finite and clamped to [0, MAX_GLASS_BLUR], else GLASS_BLUR_PX.
 * ``search`` may be ``"?glass=12"`` or ``"glass=12"``; 0 = no blur, tint only.
 */
export function readGlassBlur(search: string): number {
  const m = /(?:^|[?&])glass=([^&]+)/.exec(search);
  if (!m) return GLASS_BLUR_PX;
  const v = Number(m[1]);
  if (!Number.isFinite(v)) return GLASS_BLUR_PX;
  return Math.max(0, Math.min(MAX_GLASS_BLUR, v));
}

/**
 * Beat pulse for a track's BPM at wall-clock *nowMs*: 1 on each beat, decaying
 * smoothly to 0 at the half-beat. Pure, so it is unit-tested directly.
 */
export function bpmPulse(nowMs: number, bpm: number): number {
  if (!Number.isFinite(bpm) || bpm <= 0) return 0;
  const phase = (nowMs / 1000) * (bpm / 60) * 2 * Math.PI;
  return 0.5 + 0.5 * Math.cos(phase);
}

export class CanvasView {
  model: Model;
  $canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  $tip: HTMLElement;

  positions: DotPosition[] = [];
  hoveredIdx = -1;
  /**
   * A track hovered via a non-canvas row (search hit / Properties row). It gets
   * the same glow, audition and info card as a canvas hover; the row's leave
   * clears it. Purely visual, so it lives here rather than on the model.
   */
  hoveredPath: string | null = null;
  /**
   * True while a search is live. Search-result highlights show only then, so a
   * dormant query never tints the map. Purely visual, so it lives here rather
   * than on the model (see `ui_conventions.md` → *Adding new interaction
   * surfaces*).
   */
  searchActive = false;
  /** Matched result paths with their relevance scores, drawn as glow halos. */
  searchField: SearchFieldPoint[] | null = null;
  /**
   * Paths the active search matched. Non-members are drawn faded while it is
   * set, so the results read against the rest of the map. ``null`` = no search.
   */
  searchResults: Set<string> | null = null;
  /**
   * Hovered navigation element — a folder row, cluster row, or card chip (key/BPM).
   * Owned by whichever list renders it (sidebar tree, cluster panel, inspector);
   * the canvas only reads it to glow matching dots. Purely visual, so it lives here
   * rather than on the model (see `ui_conventions.md` → *Adding new interaction surfaces*).
   */
  hoverTarget: HoverTarget | null = null;
  /** Hovered track: bloom every dot sharing its value on the selection cursor. */
  hoveredBloomTrack: Track | null = null;
  /**
   * The explicitly focused/inspected selected track (owned by Controller). It
   * keeps its stronger halo and accent ring apart from the rest of the selection.
   */
  focusedPath: string | null = null;
  /** True while an audible track's BPM pulse is animating (drives the glow-only loop). */
  private _beatPulsing = false;
  /** rAF id of the glow-only pulse animation, separate from full scene redraws. */
  private _pulseRafId = 0;
  /** rAF id for glow-only hover redraws. */
  private _glowRafId = 0;
  // The composited scatter survives hover frames, including fog and scope glass.
  private _scatterCtx: CanvasRenderingContext2D | null = null;
  private _retainedTracks: Track[] | null = null;
  private _retainedSelection = -1;
  private _retainedPreviewPath: string | null = null;
  private _hoverOnly = false;
  // Track order is stable across camera frames. Keep one path index and write
  // projections into dense slots instead of rebuilding a string map per frame.
  private _indexedTracks: Track[] | null = null;
  private _trackSlots = new Map<string, number>();
  private _projected: (DotPosition & { scale: number; fog?: number } | undefined)[] = [];

  private _projection(path: string) {
    const slot = this._trackSlots.get(path);
    return slot === undefined ? undefined : this._projected[slot];
  }
  private _drawnCrispKey = "";
  /**
   * Live playback position in seconds, wired by Controller to the shared audio
   * context. The pulse is evaluated against the music's clock, not wall time.
   */
  previewClock: (() => number) | null = null;
  /**
   * Realtime bass spectral-flux level (0..1) of the playing preview, wired by
   * Controller to the audio context's analyser. Drives halo flare.
   */
  previewFlux: ((nowMs?: number) => number) | null = null;
  /**
   * Actual normalized bass onset value (0..1) for the frame, wired by
   * Controller. Recorded continuously in the glow layer's ring history.
   */
  previewImpulse: ((nowMs?: number) => number) | null = null;
  /** Fires when the map's hover highlight state changes (connected row lists). */
  onHoverHighlightChange: (() => void) | null = null;
  /** Last hover state broadcast to connected lists, to dedupe draw frames. */
  private _hoverHighlightKey = "";
  private _lastHoverTarget: HoverTarget | null = null;
  private _lastHoverTargetKey = "";
  /** Identity of the rendered tooltip card, so pan/zoom frames do not rebuild it. */
  private _tipKey = "";
  /** Memoized hover-preview result; rebuilt only when its model inputs change. */
  private _tipCardCache: {
    track: Track;
    revision: number;
    structure: unknown;
    previewTrackPath: string | null;
    previewSection: PreviewSection | null;
    previewDuration: number;
    previewBuffering: boolean;
    bloomKey: string;
    card: HoverPreviewCard;
  } | null = null;
  /** Identity of the rendered seekbar portion (metadata / preview state). */
  private _seekKey = "";
  /** Anchor of the hovered track captured during this frame's scatter. */
  private _frameAnchor: { path: string; sx: number; sy: number } | null = null;
  /** Map-native proximity widget state (A+scroll); null while hidden. */
  private _proximityWidget: ProximityWidgetState | null = null;
  private _proximityAnchor: HTMLElement | null = null;
  /** Memoized tempo/key dot colours (OKLCH conversion is expensive per frame). */
  private _tempoColorCache = new Map<string, { tnorm: number; color: string }>();
  private _keyColorCache = new Map<
    string,
    { key: number; mode: number; color: string }
  >();
  /** Cached hover-bloom membership for the current hover/selection state. */
  private _frameBloomPaths: Set<string> | null = null;
  private _bloomIndexKey = "";
  private _bloomGroups = new Map<string | number, { sample: Track; paths: Set<string> }>();
  private _bloomTolerance = -1;
  private _bloomGroup: string | number | undefined;
  private _staticGlows: GlowPoint[] = [];
  private _drawnBloom: Set<string> | null = null;
  private _drawnPlaybackKey = "";
  private _bloomTracksRef: Track[] | null = null;
  private _bloomPredictionsRef: Map<string, string> | null = null;
  private _bloomClustersRef: Map<string, number> | null = null;
  /** Focused/playing tracks' projected halo positions captured during the scatter pass. */
  private _frameGlowAnchors = new Map<string, { x: number; y: number; fade: number }>();
  /** Cached membership set for the hover target (reused across draw/row sync). */
  private _frameHoverPaths: Set<string> | null = null;
  private _hoverPathsCache: Set<string> | null = null;
  private _hoverPathsRef: Map<string, number> | null = null;
  private _hoverPathsTracksRef: Track[] | null = null;
  private _hoverPathsListRef: string[] | null = null;
  private _hoverPathsKey = "";
  /** Frame-constant halo colour / parsed RGB for uniform-colour targets. */
  private _frameHoverColor: string | null = null;
  private _frameHoverRGB: [number, number, number] | null = null;
  /** Reused GlowPoint objects for glow passes (hover/selection halos). */
  private _hoverGlowPool: GlowPoint[] = [];
  private _selectionGlowPool: GlowPoint[] = [];
  /** Whether the previous motion update had no active sweeps. */
  private _motionSettled = true;
  private _inDrawFrame = false;
  /** Cached tooltip size; refreshed only when its content changes. */
  private _tipW = 0;
  private _tipH = 0;
  private _tipHideTimer = 0;
  private _canvasRect: DOMRect | null = null;
  /** Cached left inset reserved by a sidebar overlaying the tab band. */
  private _sidebarReserve: number | null = null;
  lassoPoints: [number, number][] = [];
  boxSel: BoxSel | null = null;
  /** True while a lasso/box drag is in intersect (AND) mode — shown in cyan. */
  intersectMode = false;
  dragGhosts: Map<string, { wx: number; wy: number; wz?: number; folder: string }> | null =
    null;
  /** In-progress scope drag: screen corners, plus the 3-D sphere origin. */
  scopeDrag: {
    x0: number;
    y0: number;
    x1: number;
    y1: number;
    /** Sphere centre in cube coords (3-D drags only; the release re-projects it). */
    sphere?: { cx: number; cy: number; cz: number };
  } | null = null;
  /** Clickable lens tabs drawn around the open scope (screen rects). */
  scopeTabs: TabHit[] = [];
  /** Clickable lens tabs in the persistent top tabber. */
  lensTabs: TabHit[] = [];
  /** Clickable view tabs (the 3-D toggle) in the persistent top tabber. */
  viewTabs: TabHit[] = [];
  /** Clickable colour-mode tabs in the persistent top tabber. */
  colorTabs: TabHit[] = [];
  /** Clickable saved-view tabs + the "Save view" tab in the top preset row. */
  presetTabs: TabHit[] = [];
  /** Clickable Mood-axis pole labels (id is "x" or "y"). */
  moodAxisHits: TabHit[] = [];
  private _waitTimer = 0;
  _rafId = 0;
  /** Bottom of the top tabbers this frame, so status pills dock below them. */
  private _topTabsBottom = TOP_TABS_BOTTOM;
  /** Perspective strength for the 3-D view; mirror of ``model.view3d.persp``. */
  private persp: number;
  /** Sphere-scope glass blur radius in CSS px; tunable live via ``?glass=…``. */
  private glassBlur = readGlassBlur(
    typeof location !== "undefined" ? location.search : "",
  );

  /** Transient per-track positions used during animated mode transitions. */
  animPositions: Map<string, MapPos> | null = null;

  /** Transparent WebGL overlay under the scatter: every glow is one additive SDF pass. */
  glow: GlowLayer;

  /**
   * Transparent WebGL layer that draws the scatter points as individual discs,
   * with analytic shutter motion blur. Its canvas is blitted under the overlays;
   * when unsupported the scatter falls back to plain 2-D dots.
   */
  points: PointLayer;
  /**
   * Analytic shutter motion blur: previous screen projection per track, fed
   * every visible track (offscreen too) once per draw.
   */
  private _motion = createMotionTracker<string>();
  private _motionLast = 0;
  /** Trailing redraw timer: draws the crisp settled frame once motion stops. */
  private _motionSettleTimer = 0;
  /** Reused per-frame PointSpec objects (cleared by count each frame). */
  private _specPool: PointSpec[] = [];
  private _specPoolUsed = 0;
  /** This frame's points for the blurred background (DoF) layer. */
  private _fogSpecs: PointSpec[] = [];
  /**
   * This frame's background (fogged) dots in screen space, so the glow pass can
   * still halo them — faded like the dots themselves.
   */
  private _backgroundDots: {
    idx: number;
    sx: number;
    sy: number;
    depth: number;
    fog: number;
  }[] = [];
  /** Base points. Hover can change without altering this list. */
  private _pointSpecs: PointSpec[] = [];
  /**
   * The open sphere scope's member points (3-D only), rendered in a second pass
   * above the scope's frosted glass; empty everywhere else.
   */
  private _scopeSpecs: PointSpec[] = [];
  /** Selected dots, plus hovered dots on the single-canvas path. */
  private _crispDots: {
    sx: number;
    sy: number;
    idx: number;
    depth: number;
    scale: number;
  }[] = [];
  /** Cached map background colour for the sphere-scope glass tint. */
  private _mapBg: string | null = null;
  /** Screen grid over the visible dots, for the blob-aware hit fallback. */
  private _hitGrid = new Map<string, DotPosition[]>();
  /**
   * Per-draw frame cache: canvas size, viewport extents, camera trig and
   * billboard anchor frames are constant across every track in one draw, so
   * computing them once avoids thousands of DOM reads / trig calls per frame.
   */
  private _frame3d = false;
  private _frameW = 0;
  private _frameH = 0;
  /** Px side of the centred unit-world square at zoom 1 (aspect-preserving base scale). */
  private _frameS = 1;
  private _frameTrig: OrbitTrig | null = null;
  private _framePersp = 0;
  private _billboardFrames: Map<
    Billboard,
    { rx: number; ry: number; d: number; scale: number }
  > | null = null;
  /** Per-draw cached projected sphere-scope circle (undefined until asked). */
  private _frameScopeCircle:
    | { cx: number; cy: number; r: number }
    | null
    | undefined = undefined;

  constructor(model: Model) {
    this.model = model;
    const search = typeof location !== "undefined" ? location.search : "";
    // Query knobs override the persisted rendering effects for this session only.
    this._motion.setConfig(
      motionConfigFromQuery(search, {
        exposureMs: model.motionExposureMs,
        maxPx: model.motionMaxPx,
      }),
    );
    // `?persp=` overrides the persisted setting for this session only.
    this.persp = readPerspective(search, model.view3d.persp);
    this.$canvas = document.getElementById("viewport") as HTMLCanvasElement;
    this.ctx = this.$canvas.getContext("2d")!;
    this.glow = new GlowLayer(
      this.$canvas.parentElement as HTMLElement,
      this.$canvas,
    );
    this.points = new PointLayer();
    this.$tip = document.getElementById("tooltip")!;
    if (typeof ResizeObserver !== "undefined") {
      // Side panels and chrome overlays change the visible canvas without a
      // window resize; re-measure and redraw when any of them change size.
      const ro = new ResizeObserver(() => {
        this.invalidateChromeLayout();
        this.scheduleDraw();
      });
      for (const id of [
        "library-rail",
        "sidebar",
        "right-panel",
        "selection-dock",
      ]) {
        const el = document.getElementById(id);
        if (el) ro.observe(el);
      }
    }
    // Late font swaps change the card's measured height/width; re-measure once.
    if (typeof document !== "undefined" && document.fonts) {
      document.fonts.addEventListener?.("loadingdone", () => {
        this._tipW = 0;
        this._tipH = 0;
        this.scheduleDraw();
      });
    }
  }

  /* ── Coordinate transforms ──────────────────────────────── */

  /**
   * The one world→screen transform. The unit world square maps to a centred
   * square of side ``_frameS`` at zoom 1 with the same pixels-per-world on both
   * axes, so a wide/tall viewport adds margin instead of stretching geometry or
   * anamorphically distorting the 3-D perspective.
   */
  w2s(wx: number, wy: number): [number, number] {
    const cached = this._frameW > 0;
    const w = cached ? this._frameW : this.$canvas.clientWidth;
    const h = cached ? this._frameH : this.$canvas.clientHeight;
    const s = cached
      ? this._frameS
      : Math.max(1e-6, Math.min(w, h) - 2 * PAD);
    const vp = this.model.vp;
    const k = vp.zoom * s;
    return [
      w / 2 - s / 2 + (wx - vp.ox) * k,
      h / 2 + s / 2 - (wy - vp.oy) * k,
    ];
  }

  /** Exact inverse of ``w2s``. */
  s2w(sx: number, sy: number): [number, number] {
    const cached = this._frameW > 0;
    const w = cached ? this._frameW : this.$canvas.clientWidth;
    const h = cached ? this._frameH : this.$canvas.clientHeight;
    const s = cached
      ? this._frameS
      : Math.max(1e-6, Math.min(w, h) - 2 * PAD);
    const vp = this.model.vp;
    const k = vp.zoom * s;
    return [
      (sx - (w / 2 - s / 2)) / k + vp.ox,
      ((h / 2 + s / 2) - sy) / k + vp.oy,
    ];
  }

  /** Apply live client-side motion-blur settings from View options → Rendering. */
  setMotionBlur(exposureMs: number, maxPx: number): void {
    this._cancelMotionSettle();
    this._motion.setConfig({ exposureMs, maxPx });
    this._motionLast = 0;
    this.scheduleDraw();
  }

  /**
   * A moving frame carries a trailing shutter vector; if no further frame is
   * requested after input stops (wheel burst, or mouseup racing a pending rAF),
   * that last blurred frame would stay on screen. Schedule one settle redraw
   * after a short quiet period; active frames keep pushing it forward.
   */
  private _scheduleMotionSettle(): void {
    this._cancelMotionSettle();
    this._motionSettleTimer = window.setTimeout(() => {
      this._motionSettleTimer = 0;
      this.scheduleDraw();
    }, 60);
  }

  private _cancelMotionSettle(): void {
    if (!this._motionSettleTimer) return;
    window.clearTimeout(this._motionSettleTimer);
    this._motionSettleTimer = 0;
  }

  /**
   * Set the 3-D perspective strength (status-bar slider). Clamping lives in the
   * model; the canvas just uses the value on the next frame.
   */
  setPerspective(persp: number): void {
    this.persp = persp;
    this.scheduleDraw();
  }

  /**
   * The camera for this frame: the user's orbit (and perspective strength)
   * scaled by the 2-D↔3-D blend. At blend 0 it is head-on orthographic; at
   * blend 1 the full orbit + perspective. Everything that projects — tracks,
   * the cube, world positions for fit — goes through this one camera so the
   * transition moves them together.
   */
  private _camera(): Camera {
    return blendCamera(this.model.view3d, this.model.view3dBlend, this.persp);
  }

  /**
   * Project a world position into the view frame: the rotated (rx, ry) that
   * feeds the viewport transform, the rotated depth ``d``, and the perspective
   * ``scale``. In 2-D this is the raw position with depth 0 and scale 1. Shared
   * by ``_trackScreen`` (which turns it into screen px + a depth shade), the
   * sphere scope drawing, which needs the view frame and scale to size its
   * screen circle, and ``worldPosForTrack``.
   *
   * A position carrying a ``billboard`` anchor (a sphere-scope member's flat 2-D
   * layout) is drawn as a disc facing the camera: it takes the anchor's
   * projection and lays the member's world offset out at the anchor's
   * perspective scale, so a member at world offset ``r`` lands on the sphere's
   * projected circle edge and the disc never rotates with the orbit. The offset
   * is then pulled ``SCOPE_SAFE_ZONE_PX`` screen px toward the anchor, so the
   * contents stop just short of the rim instead of crowding it. The anchor
   * rides on the position itself, so it survives the scope closing. In 2-D the
   * flag is ignored — the flat position is drawn as-is.
   *
   * This is the ONE place that blends frames: when ``pos.from`` is set, this
   * frame and the frame of ``from`` (itself from-less) are both projected and
   * their results blended linearly with weight ``mix``, so a cross-frame move
   * (a scope member leaving the cube or landing on the billboard) is continuous
   * in screen space.
   */
  private _viewFrame(pos: ResolvedTrackPos): {
    rx: number;
    ry: number;
    d: number;
    scale: number;
  } {
    let frame: { rx: number; ry: number; d: number; scale: number };
    if (!(this._inDrawFrame ? this._frame3d : this.model.shows3d)) {
      frame = { rx: pos.wx, ry: pos.wy, d: 0, scale: 1 };
    } else if (pos.billboard) {
      const anchor = pos.billboard;
      let c = this._billboardFrames?.get(anchor);
      if (!c) {
        c = this._viewFrame({
          wx: anchor.cx,
          wy: anchor.cy,
          wz: anchor.cz,
        });
        this._billboardFrames?.set(anchor, c);
      }
      const dx = (pos.wx - anchor.cx) * c.scale;
      const dy = (pos.wy - anchor.cy) * c.scale;
      // The offset in screen px, so the safe zone is measured in px like the
      // splats it protects. Scaling the view offset by `k` scales its screen
      // image by `k`, so the disc shrinks by exactly the safe zone. It eases in
      // with the 2-D↔3-D blend (like the depth shade), so a flat map at blend 0
      // keeps its exact positions and the toggle has no pop.
      const zoom = this.model.vp.zoom;
      const safe = SCOPE_SAFE_ZONE_PX * clamp01(this.model.view3dBlend);
      const cached = this._frameW > 0;
      const s = cached
        ? this._frameS
        : Math.max(
            1e-6,
            Math.min(this.$canvas.clientWidth, this.$canvas.clientHeight) - 2 * PAD,
          );
      const dPx = Math.hypot(dx, dy) * zoom * s;
      const k = dPx > safe ? 1 - safe / dPx : 0;
      frame = {
        rx: c.rx + dx * k,
        ry: c.ry + dy * k,
        d: c.d,
        scale: c.scale,
      };
    } else {
      let rx: number, ry: number, d: number, scale: number;
      if (this._frameTrig) {
        [rx, ry, d, scale] = orbitProjectTrig(
          this._frameTrig,
          pos.wx,
          pos.wy,
          pos.wz,
          this._framePersp,
        );
      } else {
        const cam = this._camera();
        [rx, ry, d, scale] = orbitProject(
          cam,
          pos.wx,
          pos.wy,
          pos.wz,
          cam.persp,
        );
      }
      frame = { rx, ry, d, scale };
    }
    if (pos.from && pos.mix !== undefined && pos.mix > 0) {
      const f = this._viewFrame({
        wx: pos.from.wx,
        wy: pos.from.wy,
        wz: pos.from.wz,
        billboard: pos.from.billboard,
      });
      const mix = pos.mix;
      return {
        rx: frame.rx * (1 - mix) + f.rx * mix,
        ry: frame.ry * (1 - mix) + f.ry * mix,
        d: frame.d * (1 - mix) + f.d * mix,
        scale: frame.scale * (1 - mix) + f.scale * mix,
      };
    }
    return frame;
  }

  /**
   * Project a track's world position to screen for drawing and hit testing. In
   * 3-D the unit cube is rotated about its centre first — the rotated (rx, ry)
   * feeds the existing viewport transform, and the rotated z becomes a depth in
   * [DEPTH_FLOOR, 1], 1 = nearest the viewer. Perspective scales the centred
   * offsets by `scale` (1 in 2-D, and at the cube centre in 3-D). In 2-D this
   * is plain `w2s` and depth/scale are 1. Renders 3-D whenever `shows3d` is
   * true, so the collapse tween keeps projecting until it lands on head-on.
   */
  private _trackScreen(pos: ResolvedTrackPos): {
    sx: number;
    sy: number;
    depth: number;
    scale: number;
  } {
    const { rx, ry, d, scale } = this._viewFrame(pos);
    const [sx, sy] = this.w2s(rx, ry);
    if (!(this._inDrawFrame ? this._frame3d : this.model.shows3d)) {
      return { sx, sy, depth: 1, scale: 1 };
    }
    const depth =
      DEPTH_FLOOR + (1 - DEPTH_FLOOR) * clamp01(0.5 + d / Math.sqrt(3));
    return { sx, sy, depth, scale };
  }

  /** Minimum zoom, independent of the viewport aspect (zoom 1 is the fitted unit square). */
  minZoom(): number {
    return MIN_ZOOM;
  }

  /** Width / height of the PAD-inset drawable area; fit view uses it to use wide space. */
  viewportAspect(): number {
    const iw = Math.max(1e-6, this.$canvas.clientWidth - 2 * PAD);
    const ih = Math.max(1e-6, this.$canvas.clientHeight - 2 * PAD);
    return iw / ih;
  }

  /* ── Sizing ─────────────────────────────────────────────── */

  resize(): void {
    const dpr = devicePixelRatio || 1;
    const pw = Math.max(
      1,
      Math.round(this.$canvas.clientWidth * dpr),
    );
    const ph = Math.max(
      1,
      Math.round(this.$canvas.clientHeight * dpr),
    );
    this._canvasRect = null;
    const changed = this.$canvas.width !== pw || this.$canvas.height !== ph;
    if (changed) {
      this.$canvas.width = pw;
      this.$canvas.height = ph;
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this._tipW = 0;
      this._tipH = 0;
    }
    this.glow.sync();
    this.points.sync(this.$canvas);
    if (this.points.supported) {
      if (!this._scatterCtx) {
        const layer = document.createElement("canvas");
        layer.setAttribute("aria-hidden", "true");
        // Stacking order: glow (z 0) < scatter dots (z 1) < interaction canvas
        // (z 2), so the glow always reads as light behind the dots.
        layer.style.cssText = "position:absolute;pointer-events:none;z-index:1";
        this._scatterCtx = layer.getContext("2d");
        if (this._scatterCtx) this.$canvas.before(layer);
      }
      if (this._scatterCtx) {
        const layer = this._scatterCtx.canvas;
        layer.style.left = this.$canvas.offsetLeft + "px";
        layer.style.top = this.$canvas.offsetTop + "px";
        layer.style.width = this.$canvas.clientWidth + "px";
        layer.style.height = this.$canvas.clientHeight + "px";
        if (layer.width !== pw || layer.height !== ph) {
          layer.width = pw;
          layer.height = ph;
        }
        this._scatterCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
        this._retainedTracks = null;
      }
    }
    if (changed) {
      // Screen coordinates jump on resize; never smear across the discontinuity.
      this._cancelMotionSettle();
      this._motion.reset();
      this._motionLast = 0;
    }
  }

  /** A full request always wins, regardless of which event arrived first. */
  scheduleHoverDraw(): void {
    this._queueDraw(true);
  }

  scheduleDraw(): void {
    this._queueDraw(false);
  }

  private _queueDraw(hoverOnly: boolean): void {
    if (this._rafId) {
      this._hoverOnly &&= hoverOnly;
      return;
    }
    this._hoverOnly = hoverOnly;
    if (this._glowRafId) {
      cancelAnimationFrame(this._glowRafId);
      this._glowRafId = 0;
    }
    this._rafId = requestAnimationFrame(() => {
      this._rafId = 0;
      this.draw(this._hoverOnly);
    });
  }

  /**
   * Request a redraw after a category-hover change that only affects the glow
   * layer (cluster/folder/key/BPM/paths). Falls back to a full draw when the
   * crisp hover dots changed or WebGL points are unavailable.
   */
  scheduleGlowDraw(): void {
    if (this._rafId) return;
    if (!this.points.supported || this._hoverCrispKey() !== this._drawnCrispKey) {
      this.scheduleHoverDraw();
      return;
    }
    if (this._glowRafId) return;
    this._glowRafId = requestAnimationFrame(() => {
      this._glowRafId = 0;
      this._redrawGlowFrame();
    });
  }

  /** Hover state that changes the scatter canvas itself (crisp dot/rings). */
  private _hoverCrispKey(): string {
    return [
      this.hoveredIdx,
      this.hoveredPath ?? "",
      this.hoverTarget?.kind === "track" ? this.hoverTarget.path : "",
    ].join("\u0000");
  }

  /** Glow-only frame: reuse the baked scatter, re-render just the glow canvas. */
  private _redrawGlowFrame(): void {
    if (this._hoverCrispKey() !== this._drawnCrispKey) {
      this.scheduleDraw();
      return;
    }
    this._beginDrawFrame();
    try {
      this._prepareHoverTarget();
      this._prepareHoverBloom();
      this._renderGlow(this.model.tracks, this._retainedTracks === this.model.tracks);
      this._syncHoverHighlight();
    } finally {
      this._endDrawFrame();
    }
    this._syncPulseLoop();
  }

  /* ── Viewport pan clamping ──────────────────────────────── */

  private _clampVP(): void {
    const vp = this.model.vp;
    const w = this.$canvas.clientWidth,
      h = this.$canvas.clientHeight;
    if (w <= 2 * PAD || h <= 2 * PAD) return;
    // The viewport centre sits at world ox + 1/(2·zoom); keep it inside [0,1].
    const margin = 1 / (2 * vp.zoom);
    vp.ox = Math.max(-margin, Math.min(1 - margin, vp.ox));
    vp.oy = Math.max(-margin, Math.min(1 - margin, vp.oy));
  }

  /* ── Hit testing ────────────────────────────────────────── */

  hitTest(sx: number, sy: number, preferIdx = -1): number {
    const is3d = this.model.shows3d;
    let best = -1,
      bestD2 = HIT_RADIUS * HIT_RADIUS,
      bestDepth = -Infinity;
    let preferD2 = Infinity,
      preferDepth = -Infinity;
    const test = (p: DotPosition): void => {
      const dx = p.sx - sx;
      const dy = p.sy - sy;
      const d2 = dx * dx + dy * dy;
      if (d2 >= HIT_RADIUS * HIT_RADIUS) return;
      if (p.idx === preferIdx) {
        preferD2 = d2;
        preferDepth = p.depth;
      }
      // In 3-D the front-most candidate wins and distance breaks ties; in 2-D
      // the nearest candidate wins, as always.
      const better = is3d
        ? p.depth > bestDepth || (p.depth === bestDepth && d2 < bestD2)
        : d2 < bestD2;
      if (better) {
        bestD2 = d2;
        bestDepth = p.depth;
        best = p.idx;
      }
    };
    // Build at most once per projection, and only if a pointer query needs it.
    // Zoom, orbit and position tweens can skip many grids between pointer moves.
    if (!this._hitGrid.size && this.points.supported) {
      for (const dot of this.positions) {
        const key = `${Math.round(dot.sx / HIT_CELL)},${Math.round(dot.sy / HIT_CELL)}`;
        const cell = this._hitGrid.get(key);
        if (cell) cell.push(dot);
        else this._hitGrid.set(key, [dot]);
      }
    }
    if (this._hitGrid.size > 0) {
      // HIT_CELL > 2 × HIT_RADIUS, so the 3×3 cell neighbourhood around the
      // cursor holds every possible hit; pointer moves stay O(1) instead of
      // scanning the whole visible set.
      const gx = Math.round(sx / HIT_CELL);
      const gy = Math.round(sy / HIT_CELL);
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          const cell = this._hitGrid.get(`${gx + dx},${gy + dy}`);
          if (cell) for (const p of cell) test(p);
        }
      }
    } else {
      // Fallback for the 2-D non-WebGL path, where there is no hit grid.
      for (const p of this.positions) test(p);
    }
    // Sticky hover: in dense clusters several tracks overlap inside the hit
    // radius, and exact-nearest flips to a different track on every 1 px wiggle
    // (rebuilding the card, glowing different folders, restarting audio). Keep
    // the current track unless another candidate is clearly better.
    if (preferIdx >= 0 && preferD2 < Infinity && best >= 0) {
      if (is3d) {
        if (preferDepth >= bestDepth - HIT_STICKY_DEPTH) return preferIdx;
      } else {
        const preferDist = Math.sqrt(preferD2);
        const bestDist = Math.sqrt(bestD2);
        if (preferDist - bestDist <= HIT_STICKY_MARGIN) return preferIdx;
      }
    }
    // A dense dot neighbourhood is wider than a single dot's hit radius, so a
    // click between dots falls through to the nearest member of that cluster.
    if (best < 0 && this.points.supported) {
      best = nearestInBlob(this._hitGrid, sx, sy);
    }
    return best;
  }

  /* ── Main draw ──────────────────────────────────────────── */

  /** Capture frame-constant size / camera values at the start of a draw. */
  private _beginDrawFrame(): void {
    this._inDrawFrame = true;
    this._frame3d = this.model.shows3d;
    const w = this.$canvas.clientWidth;
    const h = this.$canvas.clientHeight;
    this._frameW = w;
    this._frameH = h;
    this._frameS = Math.max(1e-6, Math.min(w, h) - 2 * PAD);
    const cam = this._camera();
    this._frameTrig = orbitTrig(cam);
    this._framePersp = cam.persp;
    this._billboardFrames = new Map();
    this._frameScopeCircle = undefined;
  }

  private _endDrawFrame(): void {
    this._inDrawFrame = false;
    this._frameW = 0;
    this._frameH = 0;
    this._frameS = 1;
    this._frameTrig = null;
    this._billboardFrames = null;
    this._frameScopeCircle = undefined;
  }

  draw(hoverOnly = false): void {
    if (this._glowRafId) {
      cancelAnimationFrame(this._glowRafId);
      this._glowRafId = 0;
    }
    const reuse = hoverOnly && this._retainedTracks === this.model.tracks &&
      this._retainedSelection === this.model.selectionVersion &&
      this._retainedPreviewPath === this.model.previewTrackPath &&
      !this.animPositions && this._motionSettled &&
      (!this.hoveredPath || this._projection(this.hoveredPath) !== undefined);
    this._hoverOnly = false;
    if (!reuse) this._retainedTracks = null;
    this._beginDrawFrame();
    try {
      this._paintFrame(reuse);
    } finally {
      this._drawnCrispKey = this._hoverCrispKey();
      this._positionProximityAnchor();
      this._endDrawFrame();
      this._syncPulseLoop();
    }
  }

  private _paintFrame(reuse: boolean): void {
    this._clampVP();
    const m = this.model;
    const tracks = m.tracks;
    const w = this._frameW,
      h = this._frameH;
    const ctx = this.ctx;
    ctx.clearRect(0, 0, w, h);
    if (!reuse) this.positions = [];
    this.scopeTabs = [];
    this.lensTabs = [];
    this.viewTabs = [];
    this.colorTabs = [];
    if (!reuse) this.moodAxisHits = [];

    const base = this._scatterCtx;
    if (!reuse) {
      base?.clearRect(0, 0, w, h);
      if (base && tracks !== this._indexedTracks) {
        this._indexedTracks = tracks;
        this._trackSlots.clear();
        tracks.forEach((track, i) => this._trackSlots.set(track.path, i));
        this._projected.length = tracks.length;
      }
      this._projected.fill(undefined);
      this._hitGrid.clear();
    }
    if (tracks.length === 0) {
      ctx.fillStyle = cssToken("--canvas-empty-text");
      ctx.font = "14px monospace";
      ctx.textAlign = "center";
      ctx.fillText("No tracks loaded", w / 2, h / 2);
      ctx.textAlign = "start";
      this._drawLasso();
      this._drawTopTabs(w);
      this._cancelMotionSettle();
      this._motion.reset();
      this._motionLast = 0;
      this._hideTooltipElements();
      this._frameAnchor = null;
      this._backgroundDots.length = 0;
      this._staticGlows = [];
      this._drawnBloom = null;
      this._bloomGroups.clear();
      this._bloomTracksRef = null;
      this.points.render([]);
      this.glow.render([]);
      this._beatPulsing = false;
      this._syncHoverHighlight();
      return;
    }

    if (reuse) {
      this._prepareHoverTarget();
      this._prepareHoverBloom();
      const path = this.hoveredPath ?? tracks[this.hoveredIdx]?.path;
      const p = this._projection(path);
      this._frameAnchor = p ? { path, sx: p.sx, sy: p.sy } : null;
    } else {
      // Draw the map once beneath the transparent interaction canvas.
      this.ctx = base ?? ctx;
      try {
        this._drawLensGuide();
        this._drawDragGhosts();
        this._drawScatter(tracks);
        this._renderDiscs(m.shows3d);
        if (base) this._drawCrispDots(tracks);
      } finally {
        this.ctx = ctx;
      }
      if (base) {
        this._retainedTracks = tracks;
        this._retainedSelection = m.selectionVersion;
        this._retainedPreviewPath = m.previewTrackPath;
      }
    }
    this._renderGlow(tracks, reuse);
    if (!base) this._drawCrispDots(tracks);
    if (base && m.selected.size) {
      const path = this.hoveredPath ?? (this.hoverTarget?.kind === "track"
        ? this.hoverTarget.path : tracks[this.hoveredIdx]?.path);
      const p = this._projection(path);
      if (p && p.fog === undefined && m.selected.has(path) && path !== this.focusedPath) {
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, DOT_R_SEL * p.scale + HOVER_SELECTED_RING_GAP, 0, Math.PI * 2);
        ctx.strokeStyle = TARGET_GLOW_COLOR;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    }
    if (base && this.hoveredIdx >= 0) {
      const t = tracks[this.hoveredIdx];
      const p = t && this._projection(t.path);
      if (
        p &&
        p.fog === undefined &&
        !m.selected.has(t.path) &&
        m.previewTrackPath !== t.path
      ) {
        this._dot(p.sx, p.sy, t, p.idx, p.scale);
      }
    }
    this._drawBoxSel();
    this._drawLasso();
    this._drawScope();
    this._drawTopTabs(w);
    // Docked status pills start below the tabbers, so a running analysis never
    // covers the persistent E/C feedback.
    this._drawModeBadge(w, h, this._topTabsBottom + 8);
    this._updateTooltip(tracks);
    this._syncHoverHighlight();
  }

  /** Lens background guide (Camelot rings, Mood axes, or the tempo spiral). */
  private _drawLensGuide(): void {
    const m = this.model;
    const lens = m.lens();
    // Eval maps are arbitrary precomputed layouts, so no lens guide fits.
    if (m.evalMode || !lens.guide) return;
    const ctx = this.ctx;
    ctx.save();
    ctx.strokeStyle = tokenAlpha("--canvas-guide-stroke", 0.16);
    ctx.fillStyle = tokenAlpha("--canvas-guide-label", 0.45);
    ctx.lineWidth = 1;
    ctx.font = "9px monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    if (lens.guide === "camelot") {
      const [cx, cy] = this.w2s(0.5, 0.5);
      const [ex] = this.w2s(0.5 + 0.5 * CAMELOT_MAJOR_RADIUS, 0.5);
      const majorR = Math.abs(ex - cx);
      const minorR = majorR * (CAMELOT_MINOR_RADIUS / CAMELOT_MAJOR_RADIUS);
      for (const r of [majorR, minorR]) {
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.stroke();
      }
      for (const p of camelotGuide()) {
        const [sx, sy] = this.w2s(p.x, p.y);
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(sx, sy);
        ctx.stroke();
        ctx.fillText(p.label, sx, sy);
      }
    } else if (lens.guide === "mood") {
      const [cx, cy] = this.w2s(0.5, 0.5);
      const [left, top] = this.w2s(0, 1);
      const [right, bottom] = this.w2s(1, 0);
      // Axes live along the outer rim, never through the dot cloud's centre.
      ctx.beginPath();
      ctx.rect(left, top, right - left, bottom - top);
      ctx.stroke();
      const ticks = m.moodSpreadTicks;
      if (ticks.x.length === 5 && ticks.y.length === 5) {
        const refs = [0, 0.25, 0.5, 0.75, 1];
        ctx.save();
        ctx.strokeStyle = tokenAlpha("--canvas-guide-stroke", 0.34);
        ctx.fillStyle = tokenAlpha("--canvas-guide-label", 0.6);
        ctx.font = "8px monospace";
        ctx.textBaseline = "middle";
        for (let i = 0; i < 5; i++) {
          const tx = left + (right - left) * ticks.x[i];
          ctx.beginPath();
          ctx.moveTo(tx, bottom - 3);
          ctx.lineTo(tx, bottom + 3);
          ctx.stroke();
          if (i === 0 || i === 2 || i === 4) {
            ctx.textAlign = i === 0 ? "left" : i === 4 ? "right" : "center";
            ctx.fillText(`${Math.round(refs[i] * 100)}%`, tx, bottom - 9);
          }
          const ty = bottom + (top - bottom) * ticks.y[i];
          ctx.beginPath();
          ctx.moveTo(left - 3, ty);
          ctx.lineTo(left + 3, ty);
          ctx.stroke();
          if (i === 0 || i === 2 || i === 4) {
            ctx.textAlign = "left";
            ctx.fillText(`${Math.round(refs[i] * 100)}%`, left + 7, ty);
          }
        }
        ctx.restore();
      }
      const xAxis = m.moodAxisOptions.find((a) => a.pos === m.moodXAxis);
      const yAxis = m.moodAxisOptions.find((a) => a.pos === m.moodYAxis);
      if (xAxis && yAxis) {
        const cap = (s: string) => s[0].toUpperCase() + s.slice(1);
        const canvasW = this._frameW || this.$canvas.clientWidth;
        const span = this._visibleCanvasSpan(canvasW);
        const caretW = ctx.measureText(MOOD_AXIS_CARET).width;
        const chromeW = MOOD_AXIS_PAD_X * 2 + MOOD_AXIS_CARET_GAP + caretW;
        const leftMax = Math.max(12, left - 2 - chromeW - (span.left + 4));
        const rightMax = Math.max(12, span.right - 4 - (right + 2) - chromeW);
        const labels: {
          which: "x" | "y";
          text: string;
          x: number;
          y: number;
          align: CanvasTextAlign;
          maxWidth?: number;
          title: string;
        }[] = [
          { which: "y", text: cap(yAxis.neg), x: cx, y: top - 10, align: "center", title: `Click to choose Y axis (${moodAxisLabel(yAxis)})` },
          { which: "y", text: cap(yAxis.pos), x: cx, y: bottom + 10, align: "center", title: `Click to choose Y axis (${moodAxisLabel(yAxis)})` },
          { which: "x", text: cap(xAxis.pos), x: left - 2, y: cy - 10, align: "right", maxWidth: leftMax, title: `Click to choose X axis (${moodAxisLabel(xAxis)})` },
          { which: "x", text: cap(xAxis.neg), x: right + 2, y: cy - 10, align: "left", maxWidth: rightMax, title: `Click to choose X axis (${moodAxisLabel(xAxis)})` },
        ];
        // Pole labels are chrome buttons, like the top tabbers: a bordered pill
        // with a caret, so it reads as clickable without a hover-only cue.
        ctx.textAlign = "left";
        for (const label of labels) {
          const measured = ctx.measureText(label.text).width;
          const textW = label.maxWidth ? Math.min(measured, label.maxWidth) : measured;
          const w = chromeW + textW;
          let x0 =
            label.align === "left"
              ? label.x
              : label.align === "right"
                ? label.x - w
                : label.x - w / 2;
          // Keep the clickable poles inside the visible canvas (clear of the
          // side panels), even when the map square extends underneath them.
          x0 = Math.max(span.left + 4, Math.min(x0, span.right - 4 - w));
          const y0 = label.y - MOOD_AXIS_H / 2;
          this._roundRect(x0, y0, w, MOOD_AXIS_H, 5);
          ctx.fillStyle = tokenAlpha("--canvas-tab-bg", 0.86);
          ctx.fill();
          ctx.lineWidth = 1;
          ctx.strokeStyle = tokenAlpha("--canvas-tab-border", 0.45);
          ctx.stroke();
          ctx.fillStyle = tokenAlpha("--canvas-tab-text", 0.95);
          ctx.fillText(label.text, x0 + MOOD_AXIS_PAD_X, label.y + 0.5, label.maxWidth);
          ctx.fillStyle = tokenAlpha("--canvas-tab-border", 0.85);
          ctx.fillText(
            MOOD_AXIS_CARET,
            x0 + MOOD_AXIS_PAD_X + textW + MOOD_AXIS_CARET_GAP,
            label.y + 0.5,
          );
          this.moodAxisHits.push({
            id: label.which,
            x0,
            y0,
            x1: x0 + w,
            y1: y0 + MOOD_AXIS_H,
            title: label.title,
          });
        }
      }
    } else {
      const pts = spiralGuide();
      ctx.beginPath();
      pts.forEach((p, i) => {
        const [sx, sy] = this.w2s(p.x, p.y);
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
    }
    ctx.restore();
  }

  /* ── Glow points (search field + hover halo) ────────────── */

  /**
   * Glow halos behind the active search's matched tracks, shown in every lens
   * because they are anchored to the result dots themselves — never to a
   * layout-independent sample — so they stay aligned through pan/zoom, scopes,
   * animation, and the 2-D↔3-D camera.
   */
  collectSearchGlowPoints(): GlowPoint[] {
    const m = this.model;
    if (!this.searchActive) return [];
    const field = this.searchField;
    if (!field || !field.length) return [];

    let lo = Infinity,
      hi = -Infinity;
    const placed: { x: number; y: number; score: number; depth: number }[] = [];
    // The same cleared disc the scatter draws: a non-member's glow follows its
    // wormholed position, so nothing bleeds under the glass.
    const circle =
      m.shows3d && m.scope?.shape === "sphere"
        ? this.scopeScreenCircle()
        : null;
    const fogBias = m.shows3d ? this._panBias() : 0;
    for (const p of field) {
      const t = m.trackByPath(p.path);
      // Only highlight dots the scatter actually drew: a hidden/filtered track
      // still has an embedding position, so without this guard its halo lands on
      // the map with no matching dot (looks misaligned).
      if (!t || !m.isVisible(t)) continue;
      const pos = this._resolveTrackWPos(t);
      if (!pos) continue;
      const { sx, sy, depth } = this._trackScreen(pos);
      const shift =
        circle && !m.scopePositions.has(p.path)
          ? wormhole({ sx, sy }, circle)
          : null;
      placed.push({
        x: shift ? shift.sx : sx,
        y: shift ? shift.sy : sy,
        score: p.score,
        depth,
      });
      if (p.score < lo) lo = p.score;
      if (p.score > hi) hi = p.score;
    }
    if (!placed.length) return [];
    const span = Math.max(hi - lo, 1e-6);

    return placed.map((p) => {
      // Keep every match visible even when a query returns a single track or a
      // flat score plateau (span 0): the weakest result still gets a clear halo.
      const raw = span > 1e-6 ? (p.score - lo) / span : 1;
      const w = 0.35 + 0.65 * raw;
      return {
        x: p.x,
        y: p.y,
        radius: FIELD_GLOW_R * (0.55 + 0.45 * w),
        core: 0,
        color: FIELD_GLOW_RGB,
        // A fogged match glows as faintly as its dot.
        alpha:
          (0.1 + 0.3 * w) * (1 - FOG_FADE * fogAmount(p.depth, fogBias)),
      };
    });
  }

  /** A slight SDF glow around every selected crisp dot. */
  collectSelectionGlowPoints(tracks: Track[]): GlowPoint[] {
    const selected = this.model.selected;
    if (!selected.size) return [];
    const rgb = parseColor(SELECTED_COLOR);
    let n = 0;
    const halo = (
      pos: { idx: number; sx: number; sy: number; depth: number },
      fade: number,
    ): void => {
      const track = tracks[pos.idx];
      if (
        !track ||
        !selected.has(track.path) ||
        track.path === this.focusedPath
      ) {
        return;
      }
      let point = this._selectionGlowPool[n];
      if (!point) {
        point = {
          x: 0,
          y: 0,
          radius: 0,
          core: 0,
          color: rgb,
          alpha: 0,
        };
        this._selectionGlowPool[n] = point;
      }
      point.x = pos.sx;
      point.y = pos.sy;
      point.radius = SELECTION_GLOW_R;
      point.core = SELECTION_GLOW_CORE;
      point.color = rgb;
      point.alpha = SELECTION_GLOW_ALPHA * fade;
      point.pulse = undefined;
      n++;
    };
    for (const pos of this.positions) halo(pos, 1);
    for (const pos of this._backgroundDots)
      halo(pos, 1 - FOG_FADE * pos.fog);
    return this._selectionGlowPool.slice(0, n);
  }

  /** Keep pulse timing aligned with the visible tempo. */
  private _trackBpm(track: Track): number | null {
    const bpm = trackBpm(track);
    if (bpm != null) return bpm;
    const tempo = track.audio_features?.tempo;
    if (typeof tempo === "number" && Number.isFinite(tempo)) {
      return Math.max(1, BPM_LO + tempo * (BPM_HI - BPM_LO));
    }
    return null;
  }

  /**
   * Focused and audible tracks' stronger halos, in each track's own colour. The
   * focused selected track keeps its halo; whichever track is currently heard
   * (normally the focused one, or a transient hover/playlist preview) carries the
   * BPM pulse at its own position. The pulse is evaluated by the glow shader
   * (static geometry + audio-time and bass-flux uniforms) and a lightweight
   * glow-only rAF loop, not a full-scene redraw. Reduced motion keeps a brighter
   * static halo instead.
   */
  collectFocusedGlowPoints(tracks: Track[]): GlowPoint[] {
    this._beatPulsing = false;
    const m = this.model;
    const focused =
      this.focusedPath && m.selected.has(this.focusedPath)
        ? m.trackByPath(this.focusedPath)
        : undefined;
    const playing =
      m.previewPlaying && m.previewTrackPath
        ? m.trackByPath(m.previewTrackPath)
        : undefined;
    const entries: Array<{ track: Track; pulsing: boolean }> = [];
    if (focused) {
      entries.push({ track: focused, pulsing: playing?.path === focused.path });
    }
    if (playing && playing.path !== focused?.path) {
      entries.push({ track: playing, pulsing: true });
    }
    if (!entries.length) return [];

    const points: GlowPoint[] = [];
    for (const { track, pulsing } of entries) {
      let radius = FOCUSED_GLOW_R;
      let alpha = FOCUSED_GLOW_ALPHA;
      let pulse: { radius: number; alpha: number; rate: number } | null = null;
      if (pulsing) {
        const bpm = this._trackBpm(track);
        if (reducedMotionPreferred()) {
          if (bpm != null) {
            radius += FOCUSED_PULSE_R * 0.5;
            alpha += FOCUSED_PULSE_ALPHA * 0.5;
          }
        } else {
          // A BPM-less track still gets the audio-reactive pulse: rate 0 means
          // no beat oscillation, leaving bass flux and ripples to drive it.
          pulse = {
            radius: FOCUSED_PULSE_R,
            alpha: FOCUSED_PULSE_ALPHA,
            rate: bpm != null ? (Math.PI * 2 * bpm) / 60 : 0,
          };
        }
      }
      const rgb = parseColor(this.trackColor(track));
      const add = (x: number, y: number, fade: number): void => {
        if (pulse) this._beatPulsing = true;
        points.push({
          x,
          y,
          radius,
          core: FOCUSED_GLOW_CORE,
          color: rgb,
          alpha: Math.min(1, alpha * fade),
          ...(pulse
            ? {
                pulse: {
                  radius: pulse.radius,
                  alpha: pulse.alpha * fade,
                  rate: pulse.rate,
                },
              }
            : {}),
        });
      };
      const captured = this._inDrawFrame
        ? this._frameGlowAnchors.get(track.path)
        : undefined;
      if (captured) {
        add(captured.x, captured.y, captured.fade);
        continue;
      }
      const projected = this._projection(track.path);
      if (projected) {
        add(projected.sx, projected.sy, 1 - FOG_FADE * (projected.fog ?? 0));
        continue;
      }
      const halo = (
        pos: { idx: number; sx: number; sy: number; fog?: number },
        fade: number,
      ): void => {
        const candidate = tracks[pos.idx];
        if (!candidate || candidate.path !== track.path) return;
        add(pos.sx, pos.sy, fade);
      };
      for (const pos of this.positions) halo(pos, 1);
      for (const pos of this._backgroundDots)
        halo(pos, 1 - FOG_FADE * pos.fog);
    }
    if (!points.length) this._beatPulsing = false;
    return points;
  }

  /** Glow points for the hovered navigation target / selection-bloom family.
   *
   * Covers the background (fogged) group too: a far dot that a navigator points
   * at keeps its halo, faded in step with its dot so it stays behind the fog.
   */
  collectHoverGlowPoints(tracks: Track[]): GlowPoint[] {
    if (this.hoverTarget === null && this.hoveredBloomTrack === null) {
      return [];
    }
    const fixedRGB = this._frameHoverRGB;
    let n = 0;
    const halo = (
      pos: { idx: number; sx: number; sy: number; depth: number },
      fade: number,
    ): void => {
      const track = tracks[pos.idx];
      if (!track || !this._inHoverGlow(track)) return;
      let point = this._hoverGlowPool[n];
      if (!point) {
        point = {
          x: 0,
          y: 0,
          radius: 0,
          core: 0,
          color: [0, 0, 0],
          alpha: 0,
        };
        this._hoverGlowPool[n] = point;
      }
      point.x = pos.sx;
      point.y = pos.sy;
      point.radius = HOVER_GLOW_R;
      point.core = HOVER_GLOW_CORE;
      point.color = fixedRGB ?? parseColor(this._hoverGlowColor(track));
      point.alpha = HOVER_GLOW_ALPHA * fade;
      point.pulse = undefined;
      n++;
    };
    const paths = this.hoverTarget ? this._frameHoverPaths : this._frameBloomPaths;
    if (this._inDrawFrame && paths && this._scatterCtx) {
      for (const path of paths) {
        const pos = this._projection(path);
        if (pos) halo(pos, 1 - FOG_FADE * (pos.fog ?? 0));
      }
    } else {
      for (const pos of this.positions) halo(pos, 1);
      for (const pos of this._backgroundDots) halo(pos, 1 - FOG_FADE * pos.fog);
    }
    return this._hoverGlowPool.slice(0, n);
  }

  /** Splat every glow for this frame in one pass on the under-canvas layer. */
  private _renderGlow(tracks: Track[], reuse = false): void {
    // Moving inside one bloom family changes the crisp dot and the card,
    // but even a library-wide bloom can stay resident on the GPU. The audible
    // track's position is part of the key so a hover preview moves the pulse.
    const playingPath = this.model.previewPlaying
      ? (this.model.previewTrackPath ?? "")
      : "";
    const playbackKey = `${this.focusedPath ?? ""}\u0000${playingPath}`;
    if (!playingPath || playbackKey !== this._drawnPlaybackKey) {
      this.glow.clearImpulses?.();
    }
    if (reuse && this._frameBloomPaths && this._frameBloomPaths === this._drawnBloom &&
        playbackKey === this._drawnPlaybackKey) {
      if (this._beatPulsing) {
        const nowMs = performance.now();
        const pulse = this._samplePulse(nowMs);
        if (pulse.impulse > 0) this.glow.pushImpulse?.(pulse.impulse, nowMs);
        this.glow.setBassFlux?.(pulse.flux);
        this.glow.advanceTime(this.previewClock?.() ?? this.model.previewTime);
      }
      return;
    }
    this._drawnPlaybackKey = playbackKey;
    this._drawnBloom = this._frameBloomPaths;
    if (!reuse) {
      this._staticGlows = [
        ...this.collectSelectionGlowPoints(tracks),
        ...this.collectSearchGlowPoints(),
      ];
    }
    const points = [
      ...this._staticGlows,
      ...this.collectFocusedGlowPoints(tracks),
      ...this.collectHoverGlowPoints(tracks),
    ];
    const nowMs = performance.now();
    const pulse = this._samplePulse(nowMs);
    if (pulse.impulse > 0) this.glow.pushImpulse?.(pulse.impulse, nowMs);
    this.glow.setBassFlux?.(pulse.flux);
    this.glow.setAudioTime?.(this.previewClock?.() ?? this.model.previewTime);
    this.glow.render(points);
  }

  /** Clamped realtime bass onset level + impulse value; reduced motion stills it. */
  private _samplePulse(nowMs: number): { flux: number; impulse: number } {
    if (reducedMotionPreferred()) return { flux: 0, impulse: 0 };
    const rawFlux = this.previewFlux?.(nowMs) ?? 0;
    const rawImpulse = this.previewImpulse?.(nowMs) ?? 0;
    return {
      flux: Number.isFinite(rawFlux) ? clamp01(rawFlux) : 0,
      impulse: Number.isFinite(rawImpulse) ? clamp01(rawImpulse) : 0,
    };
  }

  /** Run a glow-only animation frame while the audible halo is beat-pulsing. */
  private _syncPulseLoop(): void {
    const active = this._beatPulsing && this.glow.supported;
    if (!active) {
      if (this._pulseRafId) {
        cancelAnimationFrame(this._pulseRafId);
        this._pulseRafId = 0;
      }
      return;
    }
    if (!this._pulseRafId) {
      this._pulseRafId = requestAnimationFrame(this._pulseFrame);
    }
  }

  private _pulseFrame = (): void => {
    this._pulseRafId = 0;
    if (!this._beatPulsing) return;
    if (this._rafId || this._glowRafId) return; // the queued draw restarts the pulse
    const m = this.model;
    if (!m.previewPlaying) {
      this._beatPulsing = false;
      return;
    }
    const seconds = this.previewClock?.() ?? m.previewTime;
    const nowMs = performance.now();
    const pulse = this._samplePulse(nowMs);
    if (pulse.impulse > 0) this.glow.pushImpulse?.(pulse.impulse, nowMs);
    this.glow.setBassFlux?.(pulse.flux);
    this.glow.advanceTime(seconds);
    this._pulseRafId = requestAnimationFrame(this._pulseFrame);
  };

  /* ── Scatter plot (filter-aware) ────────────────────────── */

  /**
   * World (normalised) position for fit / tooling; not clamped. In 3-D the
   * returned position is the *rotated* view-frame position (perspective
   * included), so fit-to-paths / fit-to-folder frame exactly what is on screen.
   */
  worldPosForTrack(t: Track): { wx: number; wy: number; wz?: number } | null {
    const pos = this._resolveTrackWPos(t);
    if (!pos) return null;
    if (this.model.shows3d) {
      const { rx, ry } = this._viewFrame(pos);
      return { wx: rx, wy: ry };
    }
    // Drop the billboard anchor and cross-frame blend: they only matter to the
    // 3-D projection (and in 2-D a from/mix entry draws at its own x/y anyway).
    return { wx: pos.wx, wy: pos.wy, wz: pos.wz };
  }

  /** Outer (pre-scope) position, for scope membership and anchors. */
  outerPosForTrack(t: Track): { wx: number; wy: number; wz?: number } | null {
    return this._outerTrackWPos(t);
  }

  /** True when *t* currently draws at a point inside the canvas viewport. */
  isTrackInView(t: Track): boolean {
    const pos = this._resolveTrackWPos(t);
    if (!pos) return false;
    const { sx, sy } = this._trackScreen(pos);
    return (
      sx >= 0 &&
      sy >= 0 &&
      sx <= this.$canvas.clientWidth &&
      sy <= this.$canvas.clientHeight
    );
  }

  /**
   * Viewport-frame (rx, ry) coords a raw map position draws at. *blend* overrides
   * the current 3-D camera blend (a pending 2-D↔3-D toggle aligns to its target).
   */
  viewPosForMapPos(
    pos: MapPos,
    blend = this.model.view3dBlend,
  ): { wx: number; wy: number } {
    const m = this.model;
    const shows3d = m.evalMode
      ? m.evalDims === 3 || blend > 0
      : (m.view3d.on || blend > 0) && m.lens().kind === "projection";
    if (!shows3d) return { wx: pos.x, wy: pos.y };
    const cam = blendCamera(m.view3d, blend, this.persp);
    const [rx, ry] = orbitProject(cam, pos.x, pos.y, pos.z, cam.persp);
    return { wx: rx, wy: ry };
  }

  /** Lens id under *sx,sy* when a scope tab is there, else null. */
  scopeTabAt(sx: number, sy: number): string | null {
    return tabAt(this.scopeTabs, sx, sy);
  }

  /** Lens id under *sx,sy* in the top tabber, else null. */
  topLensTabAt(sx: number, sy: number): string | null {
    return tabAt(this.lensTabs, sx, sy);
  }

  /** View-toggle id under *sx,sy* in the top tabber, else null. */
  topViewTabAt(sx: number, sy: number): string | null {
    return tabAt(this.viewTabs, sx, sy);
  }

  /** Colour-mode id under *sx,sy* in the top tabber, else null. */
  topColorTabAt(sx: number, sy: number): string | null {
    return tabAt(this.colorTabs, sx, sy);
  }

  /** Preset id or the save-tab sentinel under *sx,sy* in the preset row, else null. */
  topPresetTabAt(sx: number, sy: number): string | null {
    return tabAt(this.presetTabs, sx, sy);
  }

  /** Mood axis ("x" horizontal / "y" vertical) label under *sx,sy*, else null. */
  moodAxisLabelAt(sx: number, sy: number): "x" | "y" | null {
    const id = tabAt(this.moodAxisHits, sx, sy);
    return id === "x" || id === "y" ? id : null;
  }

  /** Tooltip for the clickable tab under *sx,sy*, else null. */
  tabTitleAt(sx: number, sy: number): string | null {
    for (const tabs of [
      this.scopeTabs,
      this.lensTabs,
      this.colorTabs,
      this.presetTabs,
      this.viewTabs,
      this.moodAxisHits,
    ]) {
      const hit = tabs.find(
        (t) => sx >= t.x0 && sx <= t.x1 && sy >= t.y0 && sy <= t.y1,
      );
      if (hit) return hit.title ?? null;
    }
    return null;
  }

  private _resolveTrackWPos(t: Track): ResolvedTrackPos | null {
    const m = this.model;

    // During animation, interpolated positions always take priority
    if (this.animPositions) {
      const ap = this.animPositions.get(t.path);
      if (ap) {
        return {
          wx: ap.x,
          wy: ap.y,
          wz: ap.z,
          billboard: ap.billboard,
          from: ap.from
            ? {
                wx: ap.from.x,
                wy: ap.from.y,
                wz: ap.from.z,
                billboard: ap.from.billboard,
              }
            : undefined,
          mix: ap.mix,
        };
      }
    }

    const outer = this._outerTrackWPos(t);
    if (m.scope) {
      // A scope re-lays out its tracks; scopePositions holds only in-scope paths.
      // In 3-D with a sphere scope those flat {x, y} layouts are billboarded to
      // face the camera (see `_viewFrame`), the anchor carried by the position
      // itself; everywhere else the flag is ignored.
      const sp = m.scopePositions.get(t.path);
      if (sp) return { wx: sp.x, wy: sp.y, wz: sp.z, billboard: sp.billboard };
      // A track the scope lens could not place but whose outer position falls
      // inside the region would clutter the re-layout; hide it. Spheres are
      // tested in cube coordinates, so the outer wz rides along.
      if (outer && scopeContains(m.scope, outer.wx, outer.wy, outer.wz)) {
        return null;
      }
    }

    return outer;
  }

  /** Position ignoring any scope: the active lens layout. */
  private _outerTrackWPos(t: Track): ResolvedTrackPos | null {
    const m = this.model;
    const ep = m.embeddingPositions.get(t.path);
    if (!ep) return null;
    const spread = m.moodSpread
      ? m.moodSpreadPositions.get(t.path)
      : undefined;
    if (spread) return { wx: spread.x, wy: spread.y, wz: ep.z };
    return { wx: ep.x, wy: ep.y, wz: ep.z };
  }

  private _drawScatter(tracks: Track[]): void {
    const m = this.model;
    const supported = this.points.supported;
    const previewPath = m.previewTrackPath;
    // Reuse the per-frame buffers: allocating three fresh containers for ~14k
    // tracks on every animation frame is pure GC pressure.
    this._pointSpecs.length = 0;
    this._scopeSpecs.length = 0;
    this._fogSpecs.length = 0;
    this._backgroundDots.length = 0;
    this._crispDots.length = 0;
    this._frameAnchor = null;
    this._frameGlowAnchors.clear();
    this._prepareHoverTarget();
    this._prepareHoverBloom();
    const anchorPath = this.hoveredPath;
    const anchorIdx = !this.hoveredPath ? this.hoveredIdx : -1;
    const now = typeof performance !== "undefined" ? performance.now() : 0;
    const dt = this._motionLast > 0 ? (now - this._motionLast) / 1000 : 0;
    this._motionLast = now;
    this._motion.begin(dt, !reducedMotionPreferred());
    this._specPoolUsed = 0;
    const w = this._frameW;
    const h = this._frameH;
    let anyFiltered = false;
    // Sphere scope in 3-D: the disc is a frosted-glass backdrop for its members
    // only, so every non-member that projects inside it is wormholed radially
    // out past the rim, ghosting as it goes — the sphere reads as solid whatever
    // the orbit, and nothing foreign ever sits inside the outline. Members
    // (`scopePositions`) are never displaced.
    const wormholeCircle =
      m.shows3d && m.scope?.shape === "sphere"
        ? this.scopeScreenCircle()
        : null;
    const scopePositions = m.scopePositions;
    // Distance fog is a 3-D-only cue; the pan bias is one value for the frame.
    const fogBias = m.shows3d ? this._panBias() : 0;
    const deferredSelected: Array<{
      sx: number;
      sy: number;
      track: Track;
      idx: number;
      scale: number;
      fade: number;
      r: number;
    }> = [];
    tracks.forEach((t, i) => {
      // `m.tracks` already applied the view-union/hidden filters; only the
      // active view rules remain to check per frame.
      if (!m.passesViewRules(t)) {
        anyFiltered = true;
        return;
      }
      const pos = this._resolveTrackWPos(t);
      if (!pos) return;
      const inScope = scopePositions.has(t.path);
      const { sx: rawSx, sy: rawSy, depth, scale } = this._trackScreen(pos);
      let sx = rawSx;
      let sy = rawSy;
      let ghost = 0;
      if (wormholeCircle && !inScope) {
        const pushed = wormhole({ sx, sy }, wormholeCircle);
        sx = pushed.sx;
        sy = pushed.sy;
        ghost = pushed.ghost;
      }
      // Feed motion history before the offscreen cull: every visible track
      // updates its previous projection so a dot entering the viewport has a
      // fresh trail. The shader receives the pooled vector directly.
      const motion = this._motion.project(t.path, sx, sy, POINT_RADIUS * scale);
      // Anchor the hovered track's preview before fog/depth reachability decisions:
      // a dot fading into 3-D fog or a ghost must not make its card flash.
      if (
        i === anchorIdx ||
        (anchorPath !== null && t.path === anchorPath)
      ) {
        this._frameAnchor = { path: t.path, sx, sy };
      }
      // An off-screen dot cannot be seen or hit, so skip it entirely; while
      // zoomed in this is most of the library.
      if (
        sx < -CULL_MARGIN ||
        sx > w + CULL_MARGIN ||
        sy < -CULL_MARGIN ||
        sy > h + CULL_MARGIN
      )
        return;
      // The far cap of the cloud is fog: drawn faintly, but it is background, so
      // hover, click, lasso and the hover glow leave it to the near side. A
      // scope's members are the lens the user opened, so they never fog, and a
      // selection keeps most of its strength (`SELECTION_FOG_SCALE`) so the
      // active colouring never washes out.
      const selected = m.selected.has(t.path);
      const previewed = previewPath !== null && t.path === previewPath;
      // A previewed track reads like a selected one: bigger dot, lifted fill
      // and the same selection outline, even when it belongs to no selection.
      const emphasized = selected || previewed;
      const fog = inScope
        ? 0
        : fogAmount(depth, fogBias) * (emphasized ? SELECTION_FOG_SCALE : 1);
      const reachable = ghost < 0.5 && fog < FOG_BACKGROUND;
      if (reachable) {
        const projected = { idx: i, sx, sy, depth, scale };
        if (this._scatterCtx) this._projected[i] = projected;
        this.positions.push(projected);
      }
      // A background dot still carries its halo: the glow pass reads this list.
      else if (ghost < 0.5) {
        const projected = { idx: i, sx, sy, depth, scale, fog };
        this._backgroundDots.push(projected);
        if (this._scatterCtx) this._projected[i] = projected;
      }
      if (
        t.path === this.focusedPath ||
        (m.previewPlaying && t.path === m.previewTrackPath)
      ) {
        if (reachable) this._frameGlowAnchors.set(t.path, { x: sx, y: sy, fade: 1 });
        else if (ghost < 0.5) {
          this._frameGlowAnchors.set(t.path, {
            x: sx,
            y: sy,
            fade: 1 - FOG_FADE * fog,
          });
        }
      }
      if (!supported) {
        const fade = 1 - FOG_FADE * fog;
        if (emphasized) {
          const baseR =
            selected && t.path === this.focusedPath ? FOCUSED_DOT_R : DOT_R_SEL;
          deferredSelected.push({
            sx,
            sy,
            track: t,
            idx: i,
            scale,
            fade,
            r: baseR * scale,
          });
        } else {
          this._dot(sx, sy, t, i, scale, fade);
        }
        return;
      }
      const crisp =
        emphasized || (!this._scatterCtx && this.hoveredIdx === i);
      if (crisp && reachable) {
        this._crispDots.push({ sx, sy, idx: i, depth, scale });
      } else {
        // A ghosted or background-fogged crisp dot falls back to the normal
        // point pass as a dimmed silhouette.
        const spec = this._pointSpec(sx, sy, t, depth, scale, ghost, fog);
        spec.motion = motion?.linear;
        // A sphere scope's members render above its glass, so their points go
        // to the second pass (`_renderDiscs`); the fogged background is its own
        // blurred layer under everything sharp; everyone else draws with the
        // outer map.
        if (wormholeCircle && inScope) {
          this._scopeSpecs.push(spec);
        } else if (fog >= FOG_BACKGROUND) {
          this._fogSpecs.push(spec);
        } else {
          this._pointSpecs.push(spec);
        }
      }
    });
    if (deferredSelected.length) {
      this._drawSelectionOutline(deferredSelected);
      for (const d of deferredSelected)
        this._dot(d.sx, d.sy, d.track, d.idx, d.scale, d.fade);
    }
    this._motionSettled = !this._motion.end();
    if (this._motionSettled) this._cancelMotionSettle();
    else this._scheduleMotionSettle();
    if (anyFiltered) {
      const ctx = this.ctx;
      ctx.save();
      ctx.fillStyle = tokenAlpha("--canvas-filtered-label", 0.55);
      ctx.font = "10px monospace";
      ctx.textAlign = "right";
      ctx.fillText("filtered", w - 6, h - 6);
      ctx.restore();
    }
  }

  /**
   * One point for a track, with its colour, search/external fade, and (in 3-D)
   * the depth shade: nearer points draw brighter, scaled by the camera blend so
   * the cue fades in with the 2-D↔3-D transition instead of popping at toggle
   * start. Size comes from the perspective `scale` (1 in 2-D), so a nearer
   * point also draws larger. *fog* (0..1) fades the far cap of the cloud into
   * the background.
   */
  private _pointSpec(
    sx: number,
    sy: number,
    track: Track,
    depth: number,
    scale: number,
    ghost = 0,
    fog = 0,
  ): PointSpec {
    const faded =
      this.searchResults !== null && !this.searchResults.has(track.path);
    // A selected dot that is not drawn crisp (it is ghosted, i.e. pushed out of a
    // sphere scope) still reads as selected: it keeps the lifted track colour
    // rather than a solid selection fill.
    const emphasized =
      this.model.selected.has(track.path) ||
      this.model.previewTrackPath === track.path;
    const colour = emphasized
      ? this._selectionFill(track)
      : this.trackColor(track);
    const shows3d = this._frame3d;
    const external = !this.model.evalMode && this.model.isExternalTrack(track);
    const [r, g, b] = parseColor(colour);
    const shade = depthShade(depth, this.model.view3dBlend);
    const poolIndex = this._specPoolUsed++;
    let spec = this._specPool[poolIndex];
    if (!spec) {
      spec = {
        x: 0,
        y: 0,
        radius: 0,
        color: [0, 0, 0],
        alpha: 0,
      };
      this._specPool[poolIndex] = spec;
    }
    spec.x = sx;
    spec.y = sy;
    spec.radius = DOT_R * scale;
    spec.color[0] = shows3d ? r * shade : r;
    spec.color[1] = shows3d ? g * shade : g;
    spec.color[2] = shows3d ? b * shade : b;
    spec.alpha =
      (faded ? 0.15 : 1) *
      (1 - GHOST_FADE * ghost) *
      (1 - FOG_FADE * fog);
    // Grey (unplaceable) dots draw beneath the coloured points in 2-D so
    // they can never cover an informative hue.
    spec.under = colour === CONFIDENT_MISS_COLOR;
    // External tracks are painted opaquely into their own layer, composited
    // behind the library at externalOpacity with shared 3-D depth awareness.
    spec.external = external;
    // A ghost sinks to the back, so the front-depth pre-pass can never
    // occlude the scope contents drawn behind it.
    spec.depth = depth * (1 - ghost) + DEPTH_FLOOR * ghost;
    return spec;
  }

  /**
   * The map's background colour, read once from the canvas design token
   * (`--canvas-map-bg`). The scatter canvas is transparent over the page
   * background, so the sphere scope's glass tint must repaint the same colour;
   * computed-style reads are too slow to repeat every frame, hence the cache.
   */
  private mapBackground(): string {
    if (this._mapBg === null) {
      this._mapBg = cssToken("--canvas-map-bg");
    }
    return this._mapBg;
  }

  /**
   * Render the point layer and blit it; crisp dots come later.
   *
   * The fogged background (the cloud's far cap, see `fogAmount`) goes first as its
   * own depth-of-field layer: the points are rendered on their own, blitted
   * *blurred* (`_blitFog`), and only then do the sharp points go over them — so
   * near dots stay crisp while the far side reads as defocused. It needs no
   * depth pre-pass: it sits entirely under the sharp layer.
   *
   * With a sphere scope in 3-D the disc is frosted glass: the outer (non-member)
   * points are blitted first, a blurred + tinted circle covers them (`_drawGlass`),
   * then the scope's member points go over it — the glass softens what sits
   * behind the disc (the outer points and the pushed-out non-members) while the
   * members stay sharp on top.
   */
  private _renderDiscs(depthAware: boolean): void {
    if (!this.points.supported) return;
    const w = this._frameW,
      h = this._frameH;
    const ctx = this.ctx;
    // The cel light fades with the 2-D↔3-D blend exactly like the depth shade, so
    // the toggle never pops and 2-D keeps its flat colours.
    const shading = this._shading();
    const externalOpacity = this.model.externalOpacity;
    if (this._fogSpecs.length) {
      this.points.render(this._fogSpecs, false, shading, externalOpacity);
      this._blitFog(w, h);
    }
    const circle = this.model.shows3d ? this.scopeScreenCircle() : null;
    if (circle) {
      this.points.render(
        this._pointSpecs,
        depthAware,
        shading,
        externalOpacity,
      );
      ctx.drawImage(this.points.canvas, 0, 0, w, h);
      this._drawGlass(circle, w, h);
      this.points.render(
        this._scopeSpecs,
        depthAware,
        shading,
        externalOpacity,
      );
      ctx.drawImage(this.points.canvas, 0, 0, w, h);
      return;
    }
    this.points.render(this._pointSpecs, depthAware, shading, externalOpacity);
    ctx.drawImage(this.points.canvas, 0, 0, w, h);
  }

  /** This frame's cel-shading state, or null when the view is flat (2-D). */
  private _shading(): Shading | null {
    return this.model.shows3d
      ? { ...this.model.shading, strength: this.model.view3dBlend }
      : null;
  }

  /**
   * Blit the fogged points as the depth-of-field layer. The canvas `filter`
   * gives a real image-space blur on the GPU; where it is unavailable (Safari,
   * headless fakes) the layer is simply drawn — the alpha fade alone still sorts
   * it behind the sharp points.
   */
  private _blitFog(w: number, h: number): void {
    const ctx = this.ctx;
    const blurred = FOG_BLUR_PX > 0 && typeof ctx.filter === "string";
    if (!blurred) {
      ctx.drawImage(this.points.canvas, 0, 0, w, h);
      return;
    }
    // Blur only the fogged points' screen bounding box instead of the whole
    // viewport (the far cap is often a small portion of the canvas).
    const pad = FOG_BLUR_PX * 3;
    let minX = Infinity,
      minY = Infinity,
      maxX = -Infinity,
      maxY = -Infinity;
    for (const p of this._fogSpecs) {
      const m = p.motion;
      const reach =
        p.radius +
        (m ? Math.hypot(m[0], m[1]) + Math.abs(m[2]) : 0) +
        pad;
      minX = Math.min(minX, p.x - reach);
      minY = Math.min(minY, p.y - reach);
      maxX = Math.max(maxX, p.x + reach);
      maxY = Math.max(maxY, p.y + reach);
    }
    const bx = Math.max(0, Math.floor(minX));
    const by = Math.max(0, Math.floor(minY));
    const bw = Math.min(w, Math.ceil(maxX)) - bx;
    const bh = Math.min(h, Math.ceil(maxY)) - by;
    if (!(bw > 0 && bh > 0)) return;
    const source = this.points.canvas;
    const sx = source.width > 0 ? source.width / w : 1;
    const sy = source.height > 0 ? source.height / h : 1;
    ctx.save();
    // Device-pixel sized source drawn under the dpr transform (as `_drawGlass`).
    ctx.filter = `blur(${FOG_BLUR_PX * (devicePixelRatio || 1)}px)`;
    ctx.drawImage(
      source,
      bx * sx,
      by * sy,
      bw * sx,
      bh * sy,
      bx,
      by,
      bw,
      bh,
    );
    ctx.restore();
  }

  /**
   * How far the view is panned off the cube centre, 0 (centred) … 1 (the centre
   * half a viewport away). Distance fog recedes with it: a panned view is an
   * off-axis look at the horizon, so the far side there should stay legible.
   */
  private _panBias(): number {
    const w = this._frameW || this.$canvas.clientWidth;
    const h = this._frameH || this.$canvas.clientHeight;
    if (w < 2 || h < 2) return 0;
    const [sx, sy] = this.w2s(0.5, 0.5);
    return clamp01(
      Math.hypot((sx - w / 2) / (w / 2), (sy - h / 2) / (h / 2)),
    );
  }

  /**
   * The sphere scope's frosted-glass disc: clip to the projected circle, blur
   * the canvas bitmap under it (the outer points), then tint the disc with the
   * map background. The blur softens what the disc covers, so the tint alone —
   * at higher alpha — must do the hiding where the canvas `filter` is
   * unavailable (Safari, and headless fakes). The scope's member points render
   * after and stay sharp.
   *
   * The pane then gets its two curvature cues: a specular glint toward the cel
   * sun (the same light the points are shaded by) and a faint sky-over-ground
   * gradient standing in for a reflection of the environment.
   */
  private _drawGlass(
    circle: { cx: number; cy: number; r: number },
    w: number,
    h: number,
  ): void {
    const ctx = this.ctx;
    ctx.save();
    ctx.beginPath();
    ctx.arc(circle.cx, circle.cy, circle.r, 0, Math.PI * 2);
    ctx.clip();
    // While the user is actively resizing the sphere (X + scroll), the
    // full-canvas self-blur every frame is the dominant cost; fall back to the
    // flat tint for the duration of the gesture and restore the blur on settle.
    const blurred =
      this.glassBlur > 0 &&
      typeof ctx.filter === "string" &&
      !this.model.scopeResizing;
    if (blurred) {
      // Self-copy only the sphere's bounding box, scaled from the device-pixel
      // canvas into CSS space; the copy under the clip is what blurs.
      const scale = this.$canvas.width > 0 ? this.$canvas.width / w : 1;
      const bx = Math.max(0, Math.floor(circle.cx - circle.r));
      const by = Math.max(0, Math.floor(circle.cy - circle.r));
      const bw = Math.min(w, Math.ceil(circle.cx + circle.r)) - bx;
      const bh = Math.min(h, Math.ceil(circle.cy + circle.r)) - by;
      if (bw > 0 && bh > 0) {
        ctx.filter = `blur(${this.glassBlur * (devicePixelRatio || 1)}px)`;
        ctx.drawImage(
          this._scatterCtx?.canvas ?? this.$canvas,
          bx * scale,
          by * scale,
          bw * scale,
          bh * scale,
          bx,
          by,
          bw,
          bh,
        );
        ctx.filter = "none";
      }
    }
    ctx.globalAlpha = blurred ? GLASS_TINT : GLASS_TINT_FLAT;
    ctx.fillStyle = this.mapBackground();
    ctx.fill();
    // Fake reflection first, glint on top: sky brightens the upper half, the
    // ground darkens the lower, and the highlight lands where the dome's normal
    // faces the sun (view +y is up, canvas +y is down).
    ctx.globalAlpha = 1;
    const { cx, cy, r } = circle;
    const sky = ctx.createLinearGradient(0, cy - r, 0, cy + r);
    sky.addColorStop(0, tokenAlpha("--canvas-glass-sky", SKY_ALPHA));
    sky.addColorStop(0.5, tokenAlpha("--canvas-glass-sky", 0));
    sky.addColorStop(1, tokenAlpha("--canvas-glass-ground", GROUND_ALPHA));
    ctx.fillStyle = sky;
    ctx.fill();
    const [lx, ly] = sunDirection(
      this.model.shading.azimuth,
      this.model.shading.elevation,
    );
    const gx = cx + lx * r * 0.5;
    const gy = cy - ly * r * 0.5;
    const glint = ctx.createRadialGradient(gx, gy, 0, gx, gy, r * GLINT_R);
    glint.addColorStop(0, tokenAlpha("--canvas-glass-glint", GLINT_ALPHA));
    glint.addColorStop(1, tokenAlpha("--canvas-glass-glint", 0));
    ctx.fillStyle = glint;
    ctx.fill();
    ctx.restore();
  }

  /**
   * The outer contour of the whole selected set: expanded silhouettes painted
   * before the selected fills. The fills cut away every interior overlap, so
   * adjacent selected dots share one iso-outline instead of drawing a stroke
   * around each circle.
   */
  private _drawSelectionOutline(
    dots: ReadonlyArray<{ sx: number; sy: number; r: number }>,
  ): void {
    if (!dots.length) return;
    const ctx = this.ctx;
    ctx.beginPath();
    for (const d of dots) {
      const r = d.r + SELECTION_RING_WIDTH;
      ctx.moveTo(d.sx + r, d.sy);
      ctx.arc(d.sx, d.sy, r, 0, Math.PI * 2);
    }
    ctx.fillStyle = tokenAlpha("--canvas-selection", SELECTION_OUTLINE_ALPHA);
    ctx.fill();
  }

  /** The crisp hover/selected dots on top of the point layer. */
  private _drawCrispDots(tracks: Track[]): void {
    if (!this.points.supported) return;
    const selected = this.model.selected;
    const previewPath = this.model.previewTrackPath;
    if (!selected.size && previewPath === null) {
      for (const c of this._crispDots)
        this._dot(c.sx, c.sy, tracks[c.idx], c.idx, c.scale);
      return;
    }
    const ctx = this.ctx;
    // Batch selected dots: one fill path per colour, cut out of a single
    // expanded selection silhouette that forms the iso-outline of the set.
    // A previewed (auditioned) track joins the batch even when unselected so
    // it gets the same bigger dot and selection outline stroke.
    const fillGroups = new Map<
      string,
      Array<{ sx: number; sy: number; r: number }>
    >();
    const focused: Array<{ sx: number; sy: number; r: number }> = [];
    const hovered: Array<{ sx: number; sy: number; r: number }> = [];
    const selectedDots: Array<{ sx: number; sy: number; r: number }> = [];
    for (const c of this._crispDots) {
      const track = tracks[c.idx];
      const isSelected = selected.has(track.path);
      const isPreview = !isSelected && track.path === previewPath;
      if (!isSelected && !isPreview) {
        this._dot(c.sx, c.sy, track, c.idx, c.scale);
        continue;
      }
      const isFocused = isSelected && this.focusedPath === track.path;
      const isHovered =
        this.hoveredIdx === c.idx ||
        this.hoveredPath === track.path ||
        (this.hoverTarget?.kind === "track" &&
          this.hoverTarget.path === track.path);
      const baseR = isFocused ? FOCUSED_DOT_R : DOT_R_SEL;
      const r = baseR * c.scale;
      const entry = { sx: c.sx, sy: c.sy, r };
      selectedDots.push(entry);
      if (isFocused) focused.push(entry);
      else if (!this._scatterCtx && isHovered) hovered.push(entry);
      const color = this._selectionFill(track);
      const group = fillGroups.get(color);
      if (group) group.push(entry);
      else fillGroups.set(color, [entry]);
    }
    this._drawSelectionOutline(selectedDots);
    for (const [fill, group] of fillGroups) {
      ctx.beginPath();
      for (const d of group) {
        ctx.moveTo(d.sx + d.r, d.sy);
        ctx.arc(d.sx, d.sy, d.r, 0, Math.PI * 2);
      }
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (focused.length) {
      ctx.beginPath();
      for (const d of focused) {
        ctx.moveTo(d.sx + d.r + FOCUSED_RING_GAP, d.sy);
        ctx.arc(d.sx, d.sy, d.r + FOCUSED_RING_GAP, 0, Math.PI * 2);
      }
      ctx.strokeStyle = TARGET_GLOW_COLOR;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    if (hovered.length) {
      ctx.beginPath();
      for (const d of hovered) {
        ctx.moveTo(d.sx + d.r + HOVER_SELECTED_RING_GAP, d.sy);
        ctx.arc(d.sx, d.sy, d.r + HOVER_SELECTED_RING_GAP, 0, Math.PI * 2);
      }
      ctx.strokeStyle = TARGET_GLOW_COLOR;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }

  /* ── Hover glow pass (navigation targets + selection bloom) ── */

  /**
   * How strongly *track* belongs to the current map hover:
   * `"full"` for the specifically hovered track (dot or row), `"weak"` for a
   * category/bloom match, or `null` when not highlighted.
   */
  hoverHighlightLevel(track: Track): "full" | "weak" | null {
    if (
      (this.hoveredIdx >= 0 &&
        this.model.tracks[this.hoveredIdx]?.path === track.path) ||
      this.hoveredPath === track.path ||
      (this.hoverTarget?.kind === "track" &&
        this.hoverTarget.path === track.path)
    ) {
      return "full";
    }
    return this._inHoverGlow(track) ? "weak" : null;
  }

  /** True when *track* is part of the current map hover (dot, row or category target). */
  matchesHoverHighlight(track: Track): boolean {
    return this.hoverHighlightLevel(track) !== null;
  }

  /**
   * Bulk highlight sets for row lists: the single full-strength hovered path and
   * the weak category/bloom member paths. Lets a large list update only the rows
   * whose membership changed instead of calling `hoverHighlightLevel` per row.
   */
  hoverHighlightSets(): { fullPath: string | null; weakPaths: Set<string> | null } {
    const m = this.model;
    let fullPath: string | null = null;
    if (this.hoveredIdx >= 0) {
      fullPath = m.tracks[this.hoveredIdx]?.path ?? null;
    }
    if (!fullPath && this.hoveredPath) fullPath = this.hoveredPath;
    if (!fullPath && this.hoverTarget?.kind === "track") {
      fullPath = this.hoverTarget.path;
    }
    let weakPaths: Set<string> | null = null;
    if (this.hoverTarget !== null) {
      if (this.hoverTarget.kind !== "track") {
        weakPaths = this._hoverPathsForTarget(this.hoverTarget);
      }
    } else if (this.hoveredBloomTrack !== null) {
      if (this._inDrawFrame && this._frameBloomPaths !== null) {
        weakPaths = this._frameBloomPaths;
      } else {
        this._prepareHoverBloom();
        weakPaths = this._frameBloomPaths;
      }
    }
    return { fullPath, weakPaths };
  }

  /** Broadcast hover-highlight changes once per frame when the state actually changed. */
  private _syncHoverHighlight(): void {
    const target = this.hoverTarget;
    if (target !== this._lastHoverTarget) {
      this._lastHoverTarget = target;
      this._lastHoverTargetKey = !target
        ? ""
        : target.kind === "paths"
          ? `paths:${target.paths.length}:${target.paths[0] ?? ""}:${target.label ?? ""}:${target.color ?? ""}`
          : JSON.stringify(target);
    }
    const key = [
      this.hoveredIdx,
      this.hoveredPath ?? "",
      this._lastHoverTargetKey,
      this.hoveredBloomTrack?.path ?? "",
      this.model.colorMode,
      this.model.selectionBloom,
      this.model.bloomRange(),
      this.model.clusterBloomResolution(),
      this.model.folderPredictionsLoaded ? 1 : 0,
      this.model.headColorConfident ? 1 : 0,
      this.model.clusterAssignments.size,
    ].join("\u0000");
    if (key === this._hoverHighlightKey) return;
    this._hoverHighlightKey = key;
    this.onHoverHighlightChange?.();
  }

  /** Tracks that get the halo: sidebar/card hover, or the hovered dot's bloom family. */
  private _inHoverGlow(track: Track): boolean {
    if (this.hoverTarget !== null) {
      if (this._inDrawFrame && this._frameHoverPaths !== null) {
        return this._frameHoverPaths.has(track.path);
      }
      return this._hoverPathsForTarget(this.hoverTarget).has(track.path);
    }
    const hovered = this.hoveredBloomTrack;
    if (hovered === null) return false;
    if (this._inDrawFrame && this._frameBloomPaths !== null) {
      return this._frameBloomPaths.has(track.path);
    }
    return this.model.trackBloomsWith(track, hovered);
  }

  /** Cached target membership set, reused across frames and row-list syncing. */
  private _hoverPathsForTarget(t: HoverTarget): Set<string> {
    const m = this.model;
    let key: string;
    if (t.kind === "track") return new Set([t.path]);
    let mapRef: Map<string, number> | null = null;
    let tracksRef: Track[] | null = null;
    let listRef: string[] | null = null;
    if (t.kind === "cluster") {
      const res = t.resolution ?? m.clusterResolution;
      mapRef = m.clusterAssignmentsAt(res);
      key = `cluster|${res}|${t.id}`;
      if (
        this._hoverPathsRef === mapRef &&
        this._hoverPathsKey === key &&
        this._hoverPathsCache !== null
      ) {
        return this._hoverPathsCache;
      }
      const set = new Set<string>();
      for (const [path, cid] of mapRef) if (cid === t.id) set.add(path);
      this._hoverPathsRef = mapRef;
      this._hoverPathsTracksRef = null;
      this._hoverPathsListRef = null;
      this._hoverPathsKey = key;
      this._hoverPathsCache = set;
      return set;
    }
    if (t.kind === "paths") {
      listRef = t.paths;
      key = "paths";
      if (
        this._hoverPathsListRef === listRef &&
        this._hoverPathsKey === key &&
        this._hoverPathsCache !== null
      ) {
        return this._hoverPathsCache;
      }
      const set = new Set(listRef);
      this._hoverPathsRef = null;
      this._hoverPathsTracksRef = null;
      this._hoverPathsListRef = listRef;
      this._hoverPathsKey = key;
      this._hoverPathsCache = set;
      return set;
    }
    tracksRef = m.allTracks;
    key = `${t.kind}|${t.kind === "folder" ? t.prefix : t.value}`;
    if (
      this._hoverPathsTracksRef === tracksRef &&
      this._hoverPathsKey === key &&
      this._hoverPathsCache !== null
    ) {
      return this._hoverPathsCache;
    }
    const set = new Set<string>();
    for (const track of tracksRef) {
      if (m.trackMatchesHoverTarget(track, t)) set.add(track.path);
    }
    this._hoverPathsRef = null;
    this._hoverPathsTracksRef = tracksRef;
    this._hoverPathsListRef = null;
    this._hoverPathsKey = key;
    this._hoverPathsCache = set;
    return set;
  }

  /** Prepare frame-constant hover membership/colour once per draw. */
  private _prepareHoverTarget(): void {
    const t = this.hoverTarget;
    this._frameHoverPaths = null;
    this._frameHoverColor = null;
    this._frameHoverRGB = null;
    if (!t) {
      this._hoverPathsRef = null;
      this._hoverPathsTracksRef = null;
      this._hoverPathsListRef = null;
      this._hoverPathsKey = "";
      this._hoverPathsCache = null;
      return;
    }
    this._frameHoverPaths = this._hoverPathsForTarget(t);
    if (t.kind === "cluster") {
      this._frameHoverColor = clusterColor(
        t.id,
        t.resolution ?? this.model.clusterResolution,
      );
    } else if (t.kind === "paths") {
      this._frameHoverColor = t.color ?? TARGET_GLOW_COLOR;
    } else if (t.kind === "key" || t.kind === "bpm" || t.kind === "track") {
      this._frameHoverColor = TARGET_GLOW_COLOR;
    }
    if (this._frameHoverColor !== null) {
      this._frameHoverRGB = parseColor(this._frameHoverColor);
    }
  }

  /** Index only the active variable. Folder, prediction and cluster matches
   * are exact. Tempo and key ranges can overlap, so test one representative
   * per distinct BPM or Camelot position with the model's canonical rules. */
  private _prepareHoverBloom(): void {
    const hovered = this.hoveredBloomTrack;
    const m = this.model;
    if (this.hoverTarget || !hovered) {
      this._frameBloomPaths = null;
      this._bloomGroup = undefined;
      return;
    }
    const mode = m.selectionBloom;
    const levels = bloomFolderLevels(m.bloomRange());
    const clusterRes = m.clusterBloomResolution();
    const clusterAssignments = m.clusterAssignmentsAt(clusterRes);
    const groupOf = (t: Track): string | number | undefined => {
      switch (mode) {
        case "folder": return folderAncestor(t.folder ?? "", levels);
        case "head": {
          const folder = m.folderPredictions.get(t.path);
          return folder === undefined ? undefined : folderAncestor(folder, levels);
        }
        case "cluster": return clusterAssignments.get(t.path);
        case "tempo": {
          const bpm = trackBpm(t);
          return bpm == null ? undefined : Math.round(bpm);
        }
        case "key": return trackCamelotFifths(t) ?? undefined;
      }
    };
    const group = groupOf(hovered);
    if (group === undefined || (typeof group === "number" && !Number.isFinite(group))) {
      this._bloomGroup = undefined;
      this._frameBloomPaths = new Set([hovered.path]);
      return;
    }
    const key =
      mode +
      "|" +
      (mode === "folder" || mode === "head"
        ? levels
        : mode === "cluster"
          ? `cluster:${clusterRes}`
          : 0);
    const tracks = m.tracks;
    if (this._bloomIndexKey !== key || this._bloomTracksRef !== tracks ||
        this._bloomPredictionsRef !== m.folderPredictions ||
        this._bloomClustersRef !== clusterAssignments) {
      this._bloomIndexKey = key;
      this._bloomTracksRef = tracks;
      this._bloomPredictionsRef = m.folderPredictions;
      this._bloomClustersRef = clusterAssignments;
      this._bloomGroup = undefined;
      this._bloomGroups.clear();
      for (const t of tracks) {
        const id = groupOf(t);
        if (id === undefined) continue;
        let bucket = this._bloomGroups.get(id);
        if (!bucket) {
          bucket = { sample: t, paths: new Set() };
          this._bloomGroups.set(id, bucket);
        }
        bucket.paths.add(t.path);
      }
    }
    if (this._bloomGroup === group && this._bloomTolerance === m.bloomRange()) return;
    this._bloomTolerance = m.bloomRange();
    this._bloomGroup = group;
    if (mode !== "tempo" && mode !== "key") {
      this._frameBloomPaths = this._bloomGroups.get(group)?.paths ?? new Set();
      return;
    }
    const paths = new Set<string>();
    for (const bucket of this._bloomGroups.values()) {
      if (m.trackBloomsWith(bucket.sample, hovered)) {
        for (const path of bucket.paths) paths.add(path);
      }
    }
    this._frameBloomPaths = paths;
  }

  /** Halo colour: cluster swatch, folder colour, or the neutral accent for key/BPM. */
  private _hoverGlowColor(track: Track): string {
    if (this._inDrawFrame && this._frameHoverColor !== null) {
      return this._frameHoverColor;
    }
    const t = this.hoverTarget;
    if (t?.kind === "cluster")
      return clusterColor(t.id, t.resolution ?? this.model.clusterResolution);
    if (t?.kind === "paths") return t.color ?? TARGET_GLOW_COLOR;
    if (t?.kind === "key" || t?.kind === "bpm" || t?.kind === "track")
      return TARGET_GLOW_COLOR;
    // A navigation-target hover uses the active dot colour; the selection bloom
    // glows in its own variable's colour, so the family reads even when the map
    // is coloured by something else.
    if (!t && this.model.selectionBloom === "cluster") {
      const res = this.model.clusterBloomResolution();
      const id = this.model.clusterAssignmentsAt(res).get(track.path);
      if (id !== undefined) return clusterColor(id, res);
    }
    return this.trackColor(track, t ? this.model.colorMode : this.model.selectionBloom);
  }

  /* ── Drag ghosts (original positions while dragging) ────── */

  private _drawDragGhosts(): void {
    const ghosts = this.dragGhosts;
    if (!ghosts || !ghosts.size) return;
    const ctx = this.ctx;
    ctx.save();
    ctx.setLineDash([2, 3]);
    ctx.lineWidth = 1.5;
    for (const { wx, wy, wz, folder } of ghosts.values()) {
      const { sx, sy } = this._trackScreen({ wx, wy, wz });
      const color = dirColor(folder);
      ctx.beginPath();
      ctx.arc(sx, sy, DOT_R, 0, Math.PI * 2);
      ctx.globalAlpha = 0.2;
      ctx.fillStyle = color;
      ctx.fill();
      ctx.globalAlpha = 0.6;
      ctx.strokeStyle = color;
      ctx.stroke();
    }
    ctx.restore();
  }

  /** Base colour for a track, from the active colour mode.
   *
   * Feature modes (tempo, key) reuse the matching lens's polar geometry, so a
   * track's colour tracks its position on that map. Falls back to the folder
   * colour whenever the chosen mode has nothing to say about the track — no cluster
   * yet, or no cached features. The predicted-folder mode is the exception: it
   * greys only a track the head has no prediction for, so a track the head keeps
   * in its own folder still takes that folder's colour.
   */
  trackColor(track: Track, mode: ColorMode = this.model.colorMode): string {
    const m = this.model;
    switch (mode) {
      case "head": {
        const projected = m.folderPredictions.get(track.path);
        // No prediction at all — the head has nothing to say about this track — is
        // grey. A prediction equal to the track's current folder still takes that
        // folder's colour, so the map never hides a track the head places.
        if (projected === undefined) return CONFIDENT_MISS_COLOR;
        // "Confident only" greys a match too weak to count; "All nearest"
        // takes every track's nearest projected folder.
        const confident =
          !m.headColorConfident ||
          m.folderPredictionMatches.has(track.path);
        return confident ? dirColor(projected) : CONFIDENT_MISS_COLOR;
      }
      case "cluster": {
        const cid = m.clusterAssignments.get(track.path);
        if (cid !== undefined) return clusterColor(cid, m.clusterResolution);
        break;
      }
      case "tempo": {
        const tnorm = trackTempoNorm(track);
        if (tnorm != null) {
          const hit = this._tempoColorCache.get(track.path);
          if (hit && hit.tnorm === tnorm) return hit.color;
          const color = tempoColor(tnorm);
          this._tempoColorCache.set(track.path, { tnorm, color });
          return color;
        }
        break;
      }
      case "key": {
        const af = trackKey(track).geometry;
        if (af) {
          const hit = this._keyColorCache.get(track.path);
          if (hit && hit.key === af.key && hit.mode === af.mode) return hit.color;
          const color = keyColor(af.key, af.mode);
          this._keyColorCache.set(track.path, {
            key: af.key,
            mode: af.mode,
            color,
          });
          return color;
        }
        break;
      }
    }
    return dirColor(track.folder ?? "");
  }

  /* ── Single dot ─────────────────────────────────────────── */

  private _dot(
    sx: number,
    sy: number,
    track: Track,
    idx: number,
    scale = 1,
    fade = 1,
  ): void {
    const sel = this.model.selected.has(track.path);
    const preview = !sel && this.model.previewTrackPath === track.path;
    const selectedLike = sel || preview;
    const focused = sel && this.focusedPath === track.path;
    const hov =
      this.hoveredIdx === idx ||
      this.hoveredPath === track.path ||
      (this.hoverTarget?.kind === "track" &&
        this.hoverTarget.path === track.path);
    // Glow mode: a NON-selected dot carrying a halo — the hovered dot, or a bloom
    // family member drawn crisp. It grows in *screen* px so the small halo and the
    // dot stay one unit at any perspective scale. Selection and preview keep the
    // track's own (slightly lifted) colour and no growth, with a separate hover
    // ring so a hovered dot is still legible; its outline is drawn around the union.
    const glowing = !selectedLike && (hov || this._inHoverGlow(track));
    const baseR = selectedLike ? (focused ? FOCUSED_DOT_R : DOT_R_SEL) : DOT_R;
    const r = baseR * scale + (glowing ? GLOW_DOT_GROW : 0);
    const ctx = this.ctx;

    let color: string;
    if (selectedLike) color = this._selectionFill(track);
    else color = this.trackColor(track);

    // External-root tracks (shown via the sidebar toggle) read as secondary —
    // except in eval mode, where the artifact cohort is the whole comparison and
    // every drawn track must carry equal visual weight.
    const external =
      !selectedLike &&
      !hov &&
      !this.model.evalMode &&
      this.model.isExternalTrack(track);
    // While a search is active, tracks it did not match fade into the map so the
    // results stand out. The selected set *is* the result set, so `!selectedLike`
    // covers it.
    const faded =
      this.searchResults !== null &&
      !selectedLike &&
      !hov &&
      !this.searchResults.has(track.path);
    ctx.globalAlpha = (faded ? 0.15 : external ? this.model.externalOpacity : 1) * fade;

    ctx.beginPath();
    ctx.arc(sx, sy, r, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();

    ctx.globalAlpha = 1;

    // The focused track carries a persistent accent ring on top of its stronger
    // glow, so it reads apart from the rest of the selected set.
    if (focused) {
      ctx.beginPath();
      ctx.arc(sx, sy, r + FOCUSED_RING_GAP, 0, Math.PI * 2);
      ctx.strokeStyle = TARGET_GLOW_COLOR;
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    // A selected/previewed dot's fill/border don't change on hover, so give it a
    // separate outer target-glow ring — the same cue hover targets use.
    if (selectedLike && hov && !focused) {
      ctx.beginPath();
      ctx.arc(sx, sy, r + HOVER_SELECTED_RING_GAP, 0, Math.PI * 2);
      ctx.strokeStyle = TARGET_GLOW_COLOR;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    // A glowing (non-selected) dot rings itself in a milder version of its own
    // colour — half-way to black — so the halo reads as part of the dot without
    // a bright badge over it. The selected set's outline is drawn once as an
    // iso-contour around the whole union (see _drawSelectionOutline).
    if (glowing) {
      ctx.beginPath();
      ctx.arc(sx, sy, r, 0, Math.PI * 2);
      ctx.strokeStyle = this._glowRingColor(track);
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }

  /** A selected dot's fill: the track's colour with a slight OKLCH lift. */
  private _selectionFill(track: Track): string {
    return shiftOklchLightness(this.trackColor(track), SELECTION_FILL_LIFT);
  }

  /** A glowing dot's ring: its own colour mixed 50 % toward black. */
  private _glowRingColor(track: Track): string {
    const hex = (v: number): string =>
      Math.round(v * 127.5)
        .toString(16)
        .padStart(2, "0");
    const [r, g, b] = parseColor(this.trackColor(track));
    return `#${hex(r)}${hex(g)}${hex(b)}`;
  }

  /* ── Mode badge ─────────────────────────────────────────── */

  /** Centred pill while embedding space has nothing to plot yet or layout is in flight. */
  private _embeddingWait(m: Model): { label: string; fraction: number | null } | null {
    // The analysis pipeline owns its own progress pill (see _drawPipelinePill), so
    // these fallbacks only cover states the queue cannot describe.
    if (m.projectionPending) {
      // Name the lens being loaded: the map still shows the previous lens while the
      // new one fits, so "Computing layout…" alone reads as if the shown view is.
      const lens = m.lens().label;
      const p = m.layoutProgress;
      const phase = p ? ` · ${phaseLabel(p.phase)}` : "";
      const counts = p && p.total > 1 ? ` ${p.done} / ${p.total}` : "";
      const elapsed =
        m.projectionStartedAt != null
          ? ` · ${Math.max(0, Math.round((Date.now() - m.projectionStartedAt) / 1000))}s`
          : "";
      return {
        label: `Loading ${lens}${phase}${counts}${elapsed}`,
        // The base layout phases report no steps (no iteration callback), so the bar
        // is indeterminate; the elapsed readout is what shows it is still moving.
        fraction: p && p.total > 1 ? p.done / p.total : null,
      };
    }
    if (m.embeddingPositions.size > 0) return null;
    if (m.embeddingsReady) return null;
    if (m.embeddingModelsLoading) return { label: "loading models…", fraction: null };
    if (m.embeddingsGenerating) return { label: "generating embeddings…", fraction: null };
    return { label: "loading…", fraction: null };
  }

  /** Redraw once while a projection is in flight so its elapsed readout ticks. */
  private _scheduleWaitRedraw(): void {
    clearTimeout(this._waitTimer);
    this._waitTimer = setTimeout(
      () => this.scheduleHoverDraw(),
      500,
    ) as unknown as number;
  }

  /** Progress pill for the whole analysis pipeline, with a determinate bar.
   *
   * Big and centred while the map has nothing to plot and it is the only
   * indicator; otherwise docked at *top* so progress stays visible without
   * covering the map and leaves room for the layout pill below it. Returns the
   * pill's bottom edge, so a second indicator can stack under it.
   */
  private _drawPipelinePill(
    w: number,
    h: number,
    prog: PipelineProgress,
    top: number,
    docked: boolean,
  ): number {
    const ctx = this.ctx;
    const label = `${prog.label} · ${prog.detail}`;
    const fontSize = docked ? 12 : 16;
    const barW = docked ? 200 : 240;
    const barH = 4;

    ctx.font = `${docked ? "" : "bold "}${fontSize}px monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const pw = Math.max(barW, ctx.measureText(label).width) + 28;
    const ph = fontSize + 34;
    const span = this._visibleCanvasSpan(w);
    const cx = (span.left + span.right) / 2;
    const cy = docked ? top + ph / 2 : h / 2;
    const x = Math.max(span.left, Math.min(span.right - pw, cx - pw / 2));
    const y = cy - ph / 2;

    ctx.beginPath();
    ctx.roundRect(x, y, pw, ph, 8);
    ctx.fillStyle = tokenAlpha("--canvas-pill-bg", 0.82);
    ctx.fill();
    ctx.strokeStyle = tokenAlpha("--canvas-pill-border", 0.35);
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = tokenAlpha("--canvas-pill-text", 0.95);
    ctx.fillText(label, x + pw / 2, y + 10 + fontSize / 2);

    // Determinate bar: overall finished/total across every queued stage, except
    // for the tail stages, where the reducer substitutes the stage's own steps.
    const bx = x + (pw - barW) / 2;
    const by = y + ph - 12;
    ctx.fillStyle = tokenAlpha("--canvas-pill-track", 0.14);
    ctx.beginPath();
    ctx.roundRect(bx, by, barW, barH, barH / 2);
    ctx.fill();
    if (prog.indeterminate) {
      // Opaque phase (gather/mining): no measurable fraction, so fill the whole
      // track faintly instead of leaving it looking stalled at 0 %.
      ctx.fillStyle = tokenAlpha("--canvas-pill-fill", 0.35);
      ctx.beginPath();
      ctx.roundRect(bx, by, barW, barH, barH / 2);
      ctx.fill();
    } else {
      const fw = Math.max(barH, barW * clamp01(prog.fraction));
      ctx.fillStyle = tokenAlpha("--canvas-pill-fill", 0.9);
      ctx.beginPath();
      ctx.roundRect(bx, by, fw, barH, barH / 2);
      ctx.fill();
    }

    ctx.textAlign = "start";
    ctx.textBaseline = "alphabetic";
    return y + ph;
  }

  /** Docked status pill for a layout that is still computing.
   *
   * The map keeps rendering the previous lens while the new one fits, so a
   * **throbber** is what makes the wait legible instead of the map looking
   * idle. Drawn at *top* so it stacks under the analysis pill, and returns its
   * bottom edge for the next indicator.
   */
  private _drawCenterStatusPill(
    w: number,
    label: string,
    fraction: number | null,
    top: number,
  ): number {
    const ctx = this.ctx;
    const pad = 14;
    const spinnerR = 7;
    const gap = 10;
    ctx.font = "bold 13px monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    const pw = pad + spinnerR * 2 + gap + ctx.measureText(label).width + pad;
    const ph = 40;
    const span = this._visibleCanvasSpan(w);
    const cx = (span.left + span.right) / 2;
    const x = Math.max(span.left, Math.min(span.right - pw, cx - pw / 2));
    const rowY = top + 16;
    ctx.beginPath();
    ctx.roundRect(x, top, pw, ph, 8);
    ctx.fillStyle = tokenAlpha("--canvas-pill-bg", 0.82);
    ctx.fill();
    ctx.strokeStyle = tokenAlpha("--canvas-pill-border", 0.35);
    ctx.lineWidth = 1;
    ctx.stroke();

    this._drawSpinner(x + pad + spinnerR, rowY, spinnerR);
    ctx.fillStyle = tokenAlpha("--canvas-pill-text", 0.95);
    ctx.fillText(label, x + pad + spinnerR * 2 + gap, rowY);

    // A bar under the label: determinate when the phase reports steps, an
    // animated indeterminate track otherwise (the layout base phase is opaque).
    const barW = Math.max(120, pw - 2 * pad);
    const barH = 4;
    const bx = x + (pw - barW) / 2;
    const by = top + ph - 10;
    ctx.fillStyle = tokenAlpha("--canvas-pill-track", 0.14);
    ctx.beginPath();
    ctx.roundRect(bx, by, barW, barH, barH / 2);
    ctx.fill();
    if (fraction != null && Number.isFinite(fraction)) {
      const fw = Math.max(barH, barW * clamp01(fraction));
      ctx.fillStyle = tokenAlpha("--canvas-pill-fill", 0.9);
      ctx.beginPath();
      ctx.roundRect(bx, by, fw, barH, barH / 2);
      ctx.fill();
    } else {
      // Indeterminate: slide a short fill across the track so a phase with no
      // step count still reads as "working", not stalled.
      const slide = (performance.now() / 1100) % 1;
      const fw = barW * 0.4;
      const fx = bx - fw + slide * (barW + fw);
      ctx.save();
      ctx.beginPath();
      ctx.roundRect(bx, by, barW, barH, barH / 2);
      ctx.clip();
      ctx.fillStyle = tokenAlpha("--canvas-pill-fill", 0.55);
      ctx.beginPath();
      ctx.roundRect(fx, by, fw, barH, barH / 2);
      ctx.fill();
      ctx.restore();
      // Keep animating while the indeterminate phase is on screen.
      this.scheduleHoverDraw();
    }

    ctx.textAlign = "start";
    ctx.textBaseline = "alphabetic";
    return top + ph;
  }

  /** A rotating arc, so an indeterminate wait reads as "working". */
  private _drawSpinner(cx: number, cy: number, r: number): void {
    const ctx = this.ctx;
    const a0 = ((performance.now() / 900) % 1) * Math.PI * 2;
    ctx.save();
    ctx.lineWidth = 2;
    ctx.lineCap = "round";
    ctx.strokeStyle = tokenAlpha("--canvas-pill-fill", 0.25);
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.strokeStyle = tokenAlpha("--canvas-pill-fill", 0.95);
    ctx.beginPath();
    ctx.arc(cx, cy, r, a0, a0 + Math.PI * 0.55);
    ctx.stroke();
    ctx.restore();
  }

  /** Top-right badge and the docked status pills, starting at *top*. */
  private _drawModeBadge(w: number, h: number, top: number): void {
    const m = this.model;
    const ctx = this.ctx;
    ctx.save();

    const wait = this._embeddingWait(m);
    const prog = pipelineProgress(m.queueStatus);
    // The speculative per-lens prefetch is background work: the status bar reports
    // it, but the canvas must not make it look like the shown view is computing.
    const showProg = !!prog && !prog.background;
    // A lens still fitting keeps the previous lens on screen, so the layout wait
    // *stacks below* the analysis pill rather than being hidden by it — otherwise
    // a lens switch looks like the shown map is idle and interactive.
    const layoutWait = wait !== null && m.projectionPending;
    // Docked once the map is drawn, or whenever a second indicator shares the
    // top strip, so neither indicator covers the points.
    const docked = m.embeddingPositions.size > 0 || layoutWait;

    if (showProg && prog) {
      top = this._drawPipelinePill(w, h, prog, top, docked) + 8;
    }
    if (wait && (layoutWait || !showProg)) {
      this._drawCenterStatusPill(w, wait.label, wait.fraction, top);
    }
    if (m.projectionPending) this._scheduleWaitRedraw();

    ctx.restore();
  }

  /* ── Box selection overlay ──────────────────────────────── */

  private _drawBoxSel(): void {
    const bs = this.boxSel;
    if (!bs) return;
    const x = Math.min(bs.x0, bs.x1);
    const y = Math.min(bs.y0, bs.y1);
    const w = Math.abs(bs.x1 - bs.x0);
    const h = Math.abs(bs.y1 - bs.y0);
    if (w < 2 && h < 2) return;
    const ctx = this.ctx;
    const stroke = this.intersectMode ? tokenAlpha("--canvas-intersect", 0.75) : tokenAlpha("--canvas-selection", 0.7);
    const fill   = this.intersectMode ? tokenAlpha("--canvas-intersect", 0.07) : tokenAlpha("--canvas-selection", 0.06);
    ctx.save();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);
    ctx.fillStyle = fill;
    ctx.fillRect(x, y, w, h);
    if (this.intersectMode && (w >= 2 || h >= 2)) {
      ctx.font = "bold 11px monospace";
      ctx.fillStyle = tokenAlpha("--canvas-intersect", 0.7);
      ctx.textAlign = "left";
      ctx.textBaseline = "bottom";
      ctx.fillText("∩ AND", x + 4, y - 3);
    }
    ctx.restore();
  }

  /* ── Lasso overlay ──────────────────────────────────────── */

  private _drawLasso(): void {
    const pts = this.lassoPoints;
    if (pts.length < 2) return;
    const ctx = this.ctx;
    const stroke = this.intersectMode ? tokenAlpha("--canvas-intersect", 0.75) : tokenAlpha("--canvas-selection", 0.7);
    const fill   = this.intersectMode ? tokenAlpha("--canvas-intersect", 0.07) : tokenAlpha("--canvas-selection", 0.06);
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    ctx.closePath();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = fill;
    ctx.fill();
    if (this.intersectMode) {
      ctx.font = "bold 11px monospace";
      ctx.fillStyle = tokenAlpha("--canvas-intersect", 0.7);
      ctx.textAlign = "left";
      ctx.textBaseline = "bottom";
      ctx.fillText("∩ AND", pts[0][0] + 6, pts[0][1] - 4);
    }
  }

  /* ── Scope picking (3-D) ───────────────────────────────── */

  /**
   * Pick a cube position for a 3-D scope gesture at *sx,sy*: the nearest
   * on-screen dot within `SNAP_PX` (its own cube position, so membership is
   * orbit-invariant), preferring the front-most among dots within 2 px of each
   * other; otherwise the cursor unprojected onto the cube-centre depth plane.
   * Pure projection, so the tests exercise the geometry directly.
   */
  pickCursorWorld3D(
    sx: number,
    sy: number,
  ): { wx: number; wy: number; wz: number; snapped: boolean } {
    let bestD = Infinity;
    for (const p of this.positions) {
      const d = Math.hypot(p.sx - sx, p.sy - sy);
      if (d <= SNAP_PX && d < bestD) bestD = d;
    }
    if (isFinite(bestD)) {
      let bestIdx = -1;
      let bestDepth = -Infinity;
      let bestDist = Infinity;
      for (const p of this.positions) {
        const d = Math.hypot(p.sx - sx, p.sy - sy);
        // A dot within 2 px of the nearest is a tie: the front-most wins, and
        // distance breaks a remaining depth tie.
        if (d > bestD + 2) continue;
        if (p.depth > bestDepth || (p.depth === bestDepth && d < bestDist)) {
          bestIdx = p.idx;
          bestDepth = p.depth;
          bestDist = d;
        }
      }
      const track = this.model.tracks[bestIdx];
      const pos = track ? this._resolveTrackWPos(track) : null;
      if (pos) {
        return { wx: pos.wx, wy: pos.wy, wz: pos.wz ?? 0.5, snapped: true };
      }
    }
    const cam = this._camera();
    const [rx, ry] = this.s2w(sx, sy);
    const [wx, wy, wz] = orbitUnproject(cam, rx, ry, 0, cam.persp);
    return { wx, wy, wz, snapped: false };
  }

  /** Screen position of a cube coordinate through the current 3-D camera. */
  projectWorld3D(wx: number, wy: number, wz: number): [number, number] {
    const { sx, sy } = this._trackScreen({ wx, wy, wz });
    return [sx, sy];
  }

  /**
   * Screen position plus the perspective scale at a cube coordinate. Orbit
   * pivoting uses the scale to compensate ``vp.zoom`` so the pivot keeps its
   * on-screen size as its depth changes.
   */
  projectWorld3DWithScale(
    wx: number,
    wy: number,
    wz: number,
  ): [number, number, number] {
    const { rx, ry, scale } = this._viewFrame({ wx, wy, wz });
    const [sx, sy] = this.w2s(rx, ry);
    return [sx, sy, scale];
  }

  /**
   * World (cube) radius of a sphere centred at (cx,cy,cz) whose projected
   * screen radius is *px*: invert the perspective scale at the centre against
   * the viewport's pixels-per-world-unit. The exact inverse of the sphere
   * drawing in `_drawScope`, so the two stay consistent.
   */
  worldRadiusForPx(cx: number, cy: number, cz: number, px: number): number {
    const { rx, ry, scale } = this._viewFrame({ wx: cx, wy: cy, wz: cz });
    const [s0] = this.w2s(rx, ry);
    const [s1] = this.w2s(rx + 1, ry);
    const zoomPxPerWorld = Math.abs(s1 - s0);
    return px / (zoomPxPerWorld * scale);
  }

  /**
   * Screen rectangle of the open box scope, or null for a circle/sphere scope.
   * `_drawScope` and the edge/corner handle hit test share it.
   */
  scopeBoxScreenRect(): ScopeBoxRect | null {
    const scope = this.model.scope;
    if (!scope || scope.shape !== "box") return null;
    const { hw, hh } = scopeHalfExtents(scope);
    const [cx, cy] = this.w2s(scope.cx, scope.cy);
    const [ex] = this.w2s(scope.cx + hw, scope.cy);
    const [, ey] = this.w2s(scope.cx, scope.cy + hh);
    const rx = Math.abs(ex - cx);
    const ry = Math.abs(ey - cy);
    return {
      left: cx - rx,
      top: cy - ry,
      right: cx + rx,
      bottom: cy + ry,
      cx,
      cy,
      rx,
      ry,
    };
  }

  /** The box scope's edge/corner handle under *sx,sy*, else null. */
  scopeBoxHandleAt(sx: number, sy: number): ScopeBoxHandle | null {
    const rect = this.scopeBoxScreenRect();
    if (!rect) return null;
    for (const [handle, hx, hy] of scopeBoxHandlePoints(rect)) {
      if (
        Math.abs(sx - hx) <= SCOPE_HANDLE_HIT_PX &&
        Math.abs(sy - hy) <= SCOPE_HANDLE_HIT_PX
      ) {
        return handle;
      }
    }
    return null;
  }

  /**
   * The open sphere scope's screen circle (centre + radius px), or null for a
   * circle/box scope (whose screen image is not a circle). `_drawScope` and the
   * click / pointer-near tests share it, so the hit region always matches the
   * drawn outline.
   */
  scopeScreenCircle(): { cx: number; cy: number; r: number } | null {
    const inFrame = this._frameW > 0;
    if (inFrame && this._frameScopeCircle !== undefined) {
      return this._frameScopeCircle;
    }
    const scope = this.model.scope;
    if (!scope || scope.shape !== "sphere") {
      if (inFrame) this._frameScopeCircle = null;
      return null;
    }
    const cz = scope.cz ?? 0.5;
    const { sx, sy } = this._trackScreen({ wx: scope.cx, wy: scope.cy, wz: cz });
    const { rx, ry, scale } = this._viewFrame({
      wx: scope.cx,
      wy: scope.cy,
      wz: cz,
    });
    const [edgeX] = this.w2s(rx + scope.r * scale, ry);
    const circle = { cx: sx, cy: sy, r: Math.abs(edgeX - sx) };
    if (inFrame) this._frameScopeCircle = circle;
    return circle;
  }

  /* ── Scope overlay ─────────────────────────────────────── */

  /** The open scope region, its lens tab switcher, and the in-progress drag. */
  private _drawScope(): void {
    const ctx = this.ctx;
    const scope = this.model.scope;
    const drag = this.scopeDrag;
    if (!scope && !drag) return;
    ctx.save();
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = tokenAlpha("--canvas-scope", 0.85);
    ctx.fillStyle = tokenAlpha("--canvas-scope", 0.05);
    if (drag) {
      if (this.model.shows3d && drag.sphere) {
        // The 3-D drag preview is the sphere the release will open: centre at
        // the drag origin's snapped cursor, radius = the drag distance in px.
        const { sx, sy } = this._trackScreen({
          wx: drag.sphere.cx,
          wy: drag.sphere.cy,
          wz: drag.sphere.cz,
        });
        const r = Math.max(1, Math.hypot(drag.x1 - drag.x0, drag.y1 - drag.y0));
        ctx.beginPath();
        ctx.arc(sx, sy, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      } else {
        // The drag is a screen-space box; draw it as-is.
        const x = Math.min(drag.x0, drag.x1);
        const y = Math.min(drag.y0, drag.y1);
        ctx.beginPath();
        ctx.rect(x, y, Math.max(1, Math.abs(drag.x1 - drag.x0)), Math.max(1, Math.abs(drag.y1 - drag.y0)));
        ctx.fill();
        ctx.stroke();
      }
    }
    if (scope) {
      if (scope.shape === "sphere") {
        const circle = this.scopeScreenCircle();
        if (circle) {
          ctx.beginPath();
          ctx.arc(circle.cx, circle.cy, circle.r, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.setLineDash([]);
          // The lens tabs sit just outside the region, above unless it is near the top.
          const above = circle.cy - circle.r - 16 > 26;
          const tabCy = above ? circle.cy - circle.r - 16 : circle.cy + circle.r + 16;
          this.scopeTabs = this._drawTabs(
            scopeLenses(this.model.genreFullEnabled),
            scope.lensId,
            circle.cx,
            tabCy,
          );
          if (this.model.scopeRefining) {
            this._drawScopeRefiningPill(
              circle.cx,
              circle.cy,
              circle.r,
              circle.r,
              above,
            );
          }
        }
      } else {
        // The region is world-space and w2s is isotropic, so its screen image
        // keeps the region's aspect (a circle stays a circle, a box a
        // rectangle). Draw the exact membership region so an out-of-scope track
        // can never sit inside the outline.
        const rect = this.scopeBoxScreenRect();
        const { hw, hh } = scopeHalfExtents(scope);
        const [cx, cy] = this.w2s(scope.cx, scope.cy);
        const [ex] = this.w2s(scope.cx + hw, scope.cy);
        const [, ey] = this.w2s(scope.cx, scope.cy + hh);
        const rx = Math.abs(ex - cx);
        const ry = Math.abs(ey - cy);
        ctx.beginPath();
        if (scope.shape === "box") ctx.rect(cx - rx, cy - ry, rx * 2, ry * 2);
        else ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.setLineDash([]);
        if (rect) this._drawScopeBoxHandles(rect);
        // The lens tabs sit just outside the region, above unless it is near the top.
        const above = cy - ry - 16 > 26;
        const tabCy = above ? cy - ry - 16 : cy + ry + 16;
        this.scopeTabs = this._drawTabs(
          scopeLenses(this.model.genreFullEnabled),
          scope.lensId,
          cx,
          tabCy,
        );
        if (this.model.scopeRefining) {
          this._drawScopeRefiningPill(cx, cy, rx, ry, above);
        }
      }
    }
    ctx.setLineDash([]);
    ctx.restore();
  }

  /** Small square drag handles on a box scope's four edges and four corners. */
  private _drawScopeBoxHandles(rect: ScopeBoxRect): void {
    const ctx = this.ctx;
    const half = SCOPE_HANDLE_SIZE / 2;
    ctx.save();
    ctx.setLineDash([]);
    ctx.lineWidth = 1;
    ctx.fillStyle = tokenAlpha("--canvas-scope", 0.9);
    ctx.strokeStyle = tokenAlpha("--canvas-scope", 0.85);
    for (const [, hx, hy] of scopeBoxHandlePoints(rect)) {
      ctx.fillRect(hx - half, hy - half, SCOPE_HANDLE_SIZE, SCOPE_HANDLE_SIZE);
      ctx.strokeRect(hx - half, hy - half, SCOPE_HANDLE_SIZE, SCOPE_HANDLE_SIZE);
    }
    ctx.restore();
  }

  /**
   * Non-blocking refinement progress attached to the open scope outline.
   * Sits on the side opposite the lens tabs so the two never overlap, and keeps
   * the spinner animating while ``model.scopeRefining`` is true.
   */
  private _drawScopeRefiningPill(
    cx: number,
    cy: number,
    rx: number,
    ry: number,
    tabsAbove: boolean,
  ): void {
    const ctx = this.ctx;
    const label = "Refining scope…";
    const spinnerR = 5;
    const gap = 6;
    const padX = 9;
    ctx.save();
    ctx.font = "11px monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    const w = padX * 2 + spinnerR * 2 + gap + ctx.measureText(label).width;
    const h = 22;
    const canvasW = this._frameW > 0 ? this._frameW : this.$canvas.clientWidth;
    const canvasH = this._frameH > 0 ? this._frameH : this.$canvas.clientHeight;
    const span = this._visibleCanvasSpan(canvasW);
    const x = Math.max(
      span.left + 4,
      Math.min(span.right - w - 4, cx - w / 2),
    );
    const rawY = tabsAbove ? cy + ry + 16 : cy - ry - 16;
    const y = Math.max(h / 2 + 4, Math.min(canvasH - h / 2 - 4, rawY));
    this._roundRect(x, y - h / 2, w, h, 7);
    ctx.fillStyle = tokenAlpha("--canvas-pill-bg", 0.9);
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = tokenAlpha("--canvas-scope", 0.45);
    ctx.stroke();
    this._drawSpinner(x + padX + spinnerR, y, spinnerR);
    ctx.fillStyle = tokenAlpha("--canvas-pill-text", 0.95);
    ctx.fillText(label, x + padX + spinnerR * 2 + gap, y + 0.5);
    ctx.restore();
    // Keep the spinner animating while the refinement is visible.
    this.scheduleHoverDraw();
  }

  /**
   * The persistent top tabbers: a lens row and a colour-mode row, both centred
   * at the top of the canvas. Their active tab tracks the model, so they are the
   * always-visible feedback for **E** / **C** (and a click switches directly).
   */
  /** Re-measure chrome overlays after a DOM layout change (inspector open/close). */
  invalidateChromeLayout(): void {
    this._sidebarReserve = null;
  }

  /**
   * Leftmost x the top tab rows may use: clear of the library rail / sidebar
   * overlaying the left edge of the canvas.
   */
  private _topTabsLeftLimit(): number {
    if (this._sidebarReserve !== null) return this._sidebarReserve;
    const canvasRect = this.$canvas.getBoundingClientRect();
    const visible = visibleCanvasRect(this.$canvas);
    const edge = visible ? visible.left - canvasRect.left : 0;
    this._sidebarReserve =
      edge > 0 ? Math.max(TAB_EDGE_PAD, edge + TAB_EDGE_PAD) : TAB_EDGE_PAD;
    return this._sidebarReserve;
  }

  /**
   * Rightmost x the top tab rows may use: the visible canvas edge (clear of the
   * right inspector and selection dock).
   */
  private _topTabsRightLimit(w: number): number {
    const edgeLimit = Math.max(TAB_EDGE_PAD, w - TAB_EDGE_PAD);
    const canvasRect = this.$canvas.getBoundingClientRect();
    const visible = visibleCanvasRect(this.$canvas);
    const baseRight = visible ? visible.right - canvasRect.left : w;
    const reserve =
      visible && baseRight < w ? w - baseRight + TAB_EDGE_PAD : 0;
    return Math.max(TAB_EDGE_PAD, Math.min(edgeLimit, w - reserve));
  }

  /** Horizontal span of the visible canvas for overlays and status pills. */
  private _visibleCanvasSpan(w: number): { left: number; right: number } {
    const left = this._topTabsLeftLimit();
    const right = Math.max(left, this._topTabsRightLimit(w));
    return { left, right };
  }

  private _drawTopTabs(w: number): void {
    const m = this.model;
    // Eval maps have no lenses or colour modes; the toolbar owns the controls.
    if (m.evalMode) return;
    const left = this._topTabsLeftLimit();
    const right = this._topTabsRightLimit(w);
    const center = (left + right) / 2;
    const lenses = availableLenses(m.genreFullEnabled);
    // The 3-D toggle tab sits just right of the lens row. It highlights while
    // the client-side orbit is armed even on a lens that cannot show it (only a
    // projection lens is actually 3-D), so the toggle state is always visible.
    // Lens row + toggle are centred together as one group.
    const lensW = this._tabsRowWidth(lenses.map((t) => t.label));
    const viewTabW = this._tabsRowWidth(VIEW_TABS.map((t) => t.label));
    const gap = lenses.length ? TAB_VIEW_GAP : 0;
    const groupW = lensW + gap + viewTabW;
    const groupX = Math.max(left, Math.min(right - groupW, center - groupW / 2));
    this.lensTabs = this._drawTabs(
      lenses,
      m.activeBaseLensId(),
      groupX + lensW / 2,
      16,
      { minX: left, maxX: right, hotkey: hotkeyLabel("toggle-view") },
    );
    this.viewTabs = this._drawTabs(
      VIEW_TABS,
      m.view3d.on ? "3d" : "",
      groupX + lensW + gap + viewTabW / 2,
      16,
      { minX: left, maxX: right, hotkey: "3" },
    );
    this.colorTabs = this._drawTabs(
      colorModeTabs(),
      m.colorMode,
      center,
      40,
      { minX: left, maxX: right, hotkey: hotkeyLabel("toggle-clusters") },
    );
    const presets = [
      ...m.lensPresets.map((p) => ({
        id: p.id,
        label: p.name,
        description: `Saved view · ${getLens(p.baseLens).label}`,
      })),
      {
        id: LENS_PRESET_SAVE_TAB,
        label: "Save view…",
        description: "Save the current lens and display options",
      },
    ];
    this.presetTabs = this._drawTabs(
      presets,
      m.lensId,
      center,
      64,
      { minX: left, maxX: right },
    );
    // The selection-bloom cursor is a second marker on the colour row, separate
    // from the active-mode highlight: **D** moves it, a colour-tab click sets
    // both, so the map can be coloured by one variable and bloom by another. Its
    // ring borrows the hovered class's colour, so it reads as that class.
    const cursorTab = this.colorTabs.find((t) => t.id === m.selectionBloom);
    const hovered = this.hoveredBloomTrack;
    const cursorColor = hovered
      ? this.trackColor(hovered, m.selectionBloom)
      : CURSOR_COLOR;
    this._drawTabCursor(cursorTab, cursorColor);
    this._topTabsBottom = TOP_TABS_BOTTOM;
  }

  /** Draw the selection-bloom cursor ring around a colour tab, in *color*. */
  private _drawTabCursor(tab: TabHit | undefined, color: string): void {
    if (!tab) return;
    const ctx = this.ctx;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 3]);
    this._roundRect(
      tab.x0 - 3,
      tab.y0 - 3,
      tab.x1 - tab.x0 + 6,
      tab.y1 - tab.y0 + 6,
      7,
    );
    ctx.stroke();
    ctx.restore();
  }

  /** Total width of a tab row with *labels*, in the tab font. */
  private _tabsRowWidth(labels: readonly string[]): number {
    const ctx = this.ctx;
    ctx.save();
    ctx.font = "11px monospace";
    const total =
      labels.reduce(
        (sum, label) => sum + ctx.measureText(label).width + TAB_PAD_X * 2,
        0,
      ) + Math.max(0, TAB_GAP * (labels.length - 1));
    ctx.restore();
    return total;
  }

  /**
   * Draw a horizontal row of tabs centred at *(cx, cy)* (clamped inside the
   * optional horizontal bounds) and return their screen rects so a click can be
   * routed back to the coordinator.
   */
  private _drawTabs(
    tabs: readonly { id: string; label: string; description?: string }[],
    activeId: string,
    cx: number,
    cy: number,
    opts: { minX?: number; maxX?: number; hotkey?: string } = {},
  ): TabHit[] {
    const ctx = this.ctx;
    ctx.save();
    ctx.font = "11px monospace";
    const widths = tabs.map(
      (t) => ctx.measureText(t.label).width + TAB_PAD_X * 2,
    );
    const total =
      widths.reduce((a, b) => a + b, 0) + Math.max(0, TAB_GAP * (tabs.length - 1));
    const minX = opts.minX ?? -Infinity;
    const maxX = opts.maxX ?? Infinity;
    let x = Math.max(minX, Math.min(maxX - total, cx - total / 2));
    const y = cy - TAB_H / 2;
    const hits: TabHit[] = [];
    tabs.forEach((tab, i) => {
      const w = widths[i];
      const active = tab.id === activeId;
      this._roundRect(x, y, w, TAB_H, 5);
      ctx.fillStyle = active ? cssToken("--canvas-tab-bg-active") : tokenAlpha("--canvas-tab-bg", 0.86);
      ctx.fill();
      ctx.lineWidth = 1;
      ctx.strokeStyle = active
        ? cssToken("--canvas-tab-border-active")
        : tokenAlpha("--canvas-tab-border", 0.3);
      ctx.stroke();
      ctx.fillStyle = active ? cssToken("--canvas-tab-text-active") : tokenAlpha("--canvas-tab-text", 0.9);
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(tab.label, x + w / 2, y + TAB_H / 2 + 0.5);
      const label = opts.hotkey ? `${tab.label} (${opts.hotkey})` : tab.label;
      const title = tab.description ? `${label} — ${tab.description}` : label;
      hits.push({ id: tab.id, x0: x, y0: y, x1: x + w, y1: y + TAB_H, title });
      x += w + TAB_GAP;
    });
    ctx.restore();
    return hits;
  }

  /** Trace a rounded rectangle on the current path. */
  private _roundRect(x: number, y: number, w: number, h: number, r: number): void {
    const ctx = this.ctx;
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  /* ── Tooltip ────────────────────────────────────────────── */

  private _updateTooltip(tracks: Track[]): void {
    let track: Track | undefined;
    let anchor: { left: number; top: number } | null = null;
    const anchorFor = (path: string): { left: number; top: number } | null => {
      const rect =
        this._canvasRect ??
        (this._canvasRect = this.$canvas.getBoundingClientRect());
      const a = this._frameAnchor;
      if (a && a.path === path) {
        return { left: rect.left + a.sx, top: rect.top + a.sy };
      }
      // A track filtered out of the current scatter still has a projected dot
      // position; anchor its hover card there instead of dropping the card.
      const track = this.model.trackByPath(path);
      const pos = track ? this.worldPosForTrack(track) : null;
      if (!pos) return null;
      const [sx, sy] = this.w2s(pos.wx, pos.wy);
      return { left: rect.left + sx, top: rect.top + sy };
    };

    if (this.hoveredPath) {
      // A search hit / Properties row / playlist row hovered: show the same simple
      // preview a canvas hover would, anchored at the track's dot on the map.
      track = this.model.trackByPath(this.hoveredPath);
      if (track) anchor = anchorFor(track.path);
    } else if (this.hoveredIdx >= 0) {
      track = tracks[this.hoveredIdx];
      if (track) anchor = anchorFor(track.path);
    }

    if (!track || !anchor) {
      // A newly hovered track whose projection has not landed yet must cancel
      // any pending hide from the previous track before returning early.
      if (track) this._cancelTooltipHide();
      if (!this._inDrawFrame) {
        // Refresh from playback state must not repaint the whole map just to
        // hide an already-absent tooltip; only a pending anchor needs a frame.
        if (track) this.scheduleHoverDraw();
        else this._hideTooltipElements();
        return;
      }
      // Crossing the gap between two dots should not tear the hover card out of
      // the compositor for one frame; keep it briefly and cancel if a new dot
      // arrives, otherwise hide after the grace period.
      if (
        !this.$tip.classList.contains("hidden") &&
        !this._tipHideTimer
      ) {
        this._tipHideTimer = window.setTimeout(() => {
          this._tipHideTimer = 0;
          if (this.hoveredIdx < 0 && !this.hoveredPath) {
            this._hideTooltipElements();
          }
        }, 90);
        return;
      }
      if (this._tipHideTimer) return;
      this._hideTooltipElements();
      return;
    }
    this._cancelTooltipHide();

    const m = this.model;
    const structure = m.trackStructure.get(track.path);
    const bloomKey = JSON.stringify(m.bloomRanges);
    const c = this._tipCardCache;
    let card: HoverPreviewCard;
    if (
      c &&
      c.track === track &&
      c.revision === m.revision &&
      c.structure === structure &&
      c.previewTrackPath === m.previewTrackPath &&
      c.previewSection === m.previewSection &&
      c.previewDuration === m.previewDuration &&
      c.previewBuffering === m.previewBuffering &&
      c.bloomKey === bloomKey
    ) {
      card = c.card;
    } else {
      card = buildHoverPreview(track, m);
      this._tipCardCache = {
        track,
        revision: m.revision,
        structure,
        previewTrackPath: m.previewTrackPath,
        previewSection: m.previewSection,
        previewDuration: m.previewDuration,
        previewBuffering: m.previewBuffering,
        bloomKey,
        card,
      };
    }
    const cardChanged = card.key !== this._tipKey;
    if (cardChanged) {
      this._tipKey = card.key;
      this._seekKey = card.seekKey;
      this._tipW = 0;
      this._tipH = 0;
      renderHoverPreview(this.$tip, card);
    } else if (card.seekKey !== this._seekKey) {
      this._seekKey = card.seekKey;
      updateSeekbar(this.$tip, card.seek, card.activeSection);
    }
    // Playback advances far faster than the card key changes, so the seekbar fill,
    // playhead, and readout are moved directly each frame instead of rebuilding.
    if (card.seek.playing)
      updateSeekProgress(this.$tip, this.model.previewTime, card.seek.duration);
    const tipClass = this.$tip.classList;
    if (tipClass.contains("hidden")) tipClass.remove("hidden");
    // Children rendered while the tip was hidden measured 0px wide; fit the
    // folder paths now that the card has a layout box.
    refitFolderPaths(this.$tip);
    if (cardChanged || this._tipW === 0 || this._tipH === 0) {
      this._tipW = this.$tip.offsetWidth;
      this._tipH = this.$tip.offsetHeight;
    }

    const tipW = this._tipW;
    const tipH = this._tipH;
    // Prefer the card directly above its dot, centred horizontally. Clamping
    // inside the visible canvas sticks an off-screen dot's card to the edge in
    // that dot's direction; an on-screen dot without room above flips below.
    const gap = 12;
    const a = anchor;
    const visible = visibleCanvasRect(this.$canvas);
    const minX = visible ? visible.left + 4 : 4;
    const maxX = visible ? visible.right - 4 : window.innerWidth - 4;
    const minY = visible ? visible.top + 4 : 4;
    const maxY = visible ? visible.bottom - 4 : window.innerHeight - 4;
    const offscreenY = a.top < minY || a.top > maxY;
    let tx = a.left - tipW / 2;
    let ty = a.top - gap - tipH;
    if (!offscreenY && ty < minY) ty = a.top + gap;
    tx = Math.max(minX, Math.min(tx, maxX - tipW));
    ty = Math.max(minY, Math.min(ty, maxY - tipH));
    const dpr = devicePixelRatio || 1;
    const snap = (v: number): number => Math.round(v * dpr) / dpr;
    // Transform-only positioning keeps the moving card on the compositor
    // (no per-frame layout/paint of left/top while the canvas animates).
    const transform = `translate3d(${snap(tx)}px, ${snap(ty)}px, 0)`;
    if (this.$tip.style.transform !== transform) {
      this.$tip.style.transform = transform;
    }
  }

  private _cancelTooltipHide(): void {
    if (!this._tipHideTimer) return;
    window.clearTimeout(this._tipHideTimer);
    this._tipHideTimer = 0;
  }

  private _hideTooltipElements(): void {
    this._cancelTooltipHide();
    if (!this.$tip.classList.contains("hidden")) {
      this.$tip.classList.add("hidden");
    }
  }

  /**
   * Refresh the tooltip card from current model state without repainting the map.
   * Preview metadata / seek ticks only change the card, so avoid a full canvas
   * redraw (which flickers while streaming an uncached track).
   */
  refreshTooltip(): void {
    this._updateTooltip(this.model.tracks);
  }

  /**
   * Cursor-adjacent readout while a held key + scroll adjusts a meter (**M**
   * preview volume, **D** bloom range). A body-level fixed element, so it
   * follows the pointer without touching layout, and it fades after a short pause
   * so it never lingers.
   */
  private _meterHuds = new Map<string, HTMLElement>();
  private _meterTimers = new Map<string, number>();

  /** **M + scroll** readout: the preview-volume level. */
  showVolumeHud(clientX: number, clientY: number): void {
    const pct = Math.round(this.model.previewVolume * 100);
    this._showMeterHud("volume", "volume-hud", `Volume ${pct}%`, pct, clientX, clientY);
  }

  /** **D + scroll** readout: the selection-bloom range, named per variable. */
  showBloomHud(clientX: number, clientY: number): void {
    const m = this.model;
    if (m.selectionBloom === "cluster") {
      const label = bloomClusterLabel(
        m.clusterResolutions,
        m.clusterResolution,
        m.clusterBloomOffset,
      );
      const pos = bloomClusterPosition(
        m.clusterResolutions,
        m.clusterResolution,
        m.clusterBloomOffset,
      );
      this._showMeterHud(
        "bloom",
        "bloom-hud",
        `Bloom · ${label}`,
        pos === null ? null : Math.round(pos * 100),
        clientX,
        clientY,
      );
      return;
    }
    const label = bloomRangeLabel(m.selectionBloom, m.bloomRange()) ?? "no range";
    // A variable with no range has nothing to slide, so the panel shows the label
    // without a slider rather than a bar that cannot move.
    const pct = bloomRangeLabel(m.selectionBloom, m.bloomRange())
      ? Math.round(m.bloomRange() * 100)
      : null;
    this._showMeterHud("bloom", "bloom-hud", `Bloom · ${label}`, pct, clientX, clientY);
  }

  private _showMeterHud(
    key: string,
    cls: string,
    label: string,
    pct: number | null,
    clientX: number,
    clientY: number,
    bipolar = false,
  ): void {
    let hud = this._meterHuds.get(key);
    if (!hud) {
      hud = document.createElement("div");
      hud.id = cls;
      hud.className = `${cls} hidden`;
      const labelEl = document.createElement("div");
      labelEl.className = `${cls}-label`;
      hud.appendChild(labelEl);
      document.body.appendChild(hud);
      this._meterHuds.set(key, hud);
    }
    (hud.querySelector(`.${cls}-label`) as HTMLElement).textContent = label;
    // No pct → no slider: a variable with no range has nothing to slide.
    let track = hud.querySelector<HTMLElement>(`.${cls}-track`);
    if (pct === null) {
      track?.remove();
    } else {
      if (!track) {
        track = document.createElement("div");
        track.className = `${cls}-track`;
        track.appendChild(document.createElement("i"));
        hud.appendChild(track);
      }
      const bar = track.querySelector("i") as HTMLElement;
      if (bipolar) {
        // Bipolar fill grows out from the centre: left for nearest (scroll
        // down), right for anti-track (scroll up), matching the scroll
        // direction; the neutral centre reads as "everything shown".
        const level = clamp(pct, -100, 100);
        track.classList.add("bipolar");
        track.classList.toggle("bipolar-near", level > 0);
        track.classList.toggle("bipolar-far", level < 0);
        bar.style.left = level < 0 ? "50%" : "";
        bar.style.right = level > 0 ? "50%" : "";
        bar.style.width = `${Math.abs(level) / 2}%`;
      } else {
        track.classList.remove("bipolar", "bipolar-near", "bipolar-far");
        bar.style.left = "";
        bar.style.right = "";
        bar.style.width = `${pct}%`;
      }
    }
    hud.classList.remove("hidden");
    hud.style.left = `${clientX + 14}px`;
    hud.style.top = `${clientY + 14}px`;
    clearTimeout(this._meterTimers.get(key));
    this._meterTimers.set(
      key,
      setTimeout(() => hud!.classList.add("hidden"), 700) as unknown as number,
    );
  }

  /* ── Map-native proximity widget (A+scroll) ─────────────── */

  /**
   * Show/update the map-native proximity search: a bipolar meter beside the
   * cursor (same look as the volume/bloom HUDs) and a small pill anchored to
   * the reference track's dot.
   */
  showProximityWidget(state: ProximityWidgetState): void {
    this._proximityWidget = state;
    const level = clamp(state.level, -100, 100);
    const near = level >= 0;
    // Both poles start from everything at the centre and shrink to nothing at
    // the extremes: nearest keeps (100 − level)%, anti-track (100 + level)%.
    const keepPct = Math.round(
      level === 0 ? 100 : near ? 100 - level : 100 + level,
    );
    const modeLabel = near ? "Nearest" : "Anti-track";
    if (state.cursor) {
      this._showMeterHud(
        "proximity",
        "proximity-hud",
        `${modeLabel} ${keepPct}%`,
        level,
        state.cursor.x,
        state.cursor.y,
        true,
      );
    }
    if (!this._proximityAnchor) {
      const anchor = document.createElement("div");
      anchor.id = "proximity-anchor";
      anchor.className = "proximity-anchor hidden";
      document.body.appendChild(anchor);
      this._proximityAnchor = anchor;
    }
    const anchor = this._proximityAnchor;
    anchor.textContent = `${state.label} · ${modeLabel} ${keepPct}%`;
    anchor.classList.remove("hidden");
    this._positionProximityAnchor();
  }

  /** Hide the map-native proximity widget (filter cleared / library switched). */
  hideProximityWidget(): void {
    this._proximityWidget = null;
    clearTimeout(this._meterTimers.get("proximity"));
    this._meterHuds.get("proximity")?.classList.add("hidden");
    this._proximityAnchor?.classList.add("hidden");
  }

  /** Keep the anchored pill above its track dot as the map pans/zooms/animates. */
  private _positionProximityAnchor(): void {
    const anchor = this._proximityAnchor;
    const state = this._proximityWidget;
    if (!anchor || !state) return;
    const idx = this.model.tracks.findIndex((t) => t.path === state.path);
    if (idx < 0) {
      anchor.classList.add("hidden");
      return;
    }
    let p: { sx: number; sy: number } | undefined = this.positions.find(
      (dot) => dot.idx === idx,
    );
    if (!p) {
      const track = this.model.tracks[idx];
      const pos = this.worldPosForTrack(track);
      if (!pos) {
        anchor.classList.add("hidden");
        return;
      }
      const [sx, sy] = this.w2s(pos.wx, pos.wy);
      p = { sx, sy };
    }
    const rect = this.$canvas.getBoundingClientRect();
    anchor.classList.remove("hidden");
    anchor.style.left = `${rect.left + p.sx}px`;
    anchor.style.top = `${rect.top + p.sy}px`;
  }

  clearHover(): void {
    this.hoveredIdx = -1;
    this.hoveredPath = null;
    this.hoveredBloomTrack = null;
    this._hideTooltipElements();
  }
}
