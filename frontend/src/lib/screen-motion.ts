// ─── Analytic shutter motion blur ────────────────────────────
//
// A frame projects the population once. The tracker diffs each projected centre
// and radius against the same track's previous projection and scales that step
// to the fixed shutter exposure. The point shader receives one screen-space
// vec3 per point — trailing centre x/y plus radius change — and computes the
// exact fraction of the shutter interval the swept disc covers each pixel.
//
// Linear projected motion is the whole model: it needs no camera or layout
// history and no extra projections per node, so the per-frame cost is one
// subtraction per track. History restarts whenever a discontinuity makes the
// difference meaningless (an idle gap, a resize, or reduced motion). Fitted
// viewport tweens and position lerps keep their history so the shutter follows
// the move.

/** Fixed shutter exposure in milliseconds; 0 disables motion blur. */
export const MOTION_EXPOSURE_MS = 12;
/** Default cap on the total sweep in CSS pixels, centre plus radius motion. */
export const MOTION_MAX_PX = 128;
/** A frame gap longer than this is a stall, not motion; history restarts. */
export const MOTION_IDLE_RESET_MS = 100;
/** Sweeps below this many CSS pixels are invisible and take the crisp path. */
export const MOTION_EPSILON_PX = 0.005;

const MOTION_EXPOSURE_PARAM = "motionExposure";
const MOTION_MAX_PARAM = "motionMax";
const MOTION_EXPOSURE_LIMIT_MS = 100;
/** Upper bound for the `motionMax` tuning knob; at least the default cap. */
export const MOTION_MAX_LIMIT_PX = 256;

export interface MotionConfig {
  /** Shutter exposure in milliseconds; 0 disables motion blur entirely. */
  exposureMs: number;
  /** Cap on the swept centre-plus-radius extent in CSS pixels. */
  maxPx: number;
}

export const MOTION_CONFIG: MotionConfig = {
  exposureMs: MOTION_EXPOSURE_MS,
  maxPx: MOTION_MAX_PX,
};

/** Clamp a live exposure override to 0..100 ms; invalid values fall back. */
export function sanitizeMotionExposureMs(value?: number): number {
  if (value === undefined || !Number.isFinite(value)) return MOTION_EXPOSURE_MS;
  return Math.min(MOTION_EXPOSURE_LIMIT_MS, Math.max(0, value));
}

/** Clamp a live sweep cap to 0..256 px; invalid values fall back. */
export function sanitizeMotionMaxPx(value?: number): number {
  if (value === undefined || !Number.isFinite(value)) return MOTION_MAX_PX;
  return Math.min(MOTION_MAX_LIMIT_PX, Math.max(0, value));
}

function queryNumber(search: string, param: string): number | undefined {
  const raw = new URLSearchParams(search).get(param);
  if (raw === null || raw.trim() === "") return undefined;
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? parsed : undefined;
}

/**
 * Read `?motionExposure=` and `?motionMax=` once per renderer creation. Missing
 * or malformed values keep *fallback* (the persisted model settings by default);
 * `motionExposure=0` disables motion.
 */
export function motionConfigFromQuery(
  search: string,
  fallback: MotionConfig = MOTION_CONFIG,
): MotionConfig {
  return {
    exposureMs: sanitizeMotionExposureMs(
      queryNumber(search, MOTION_EXPOSURE_PARAM) ?? fallback.exposureMs,
    ),
    maxPx: sanitizeMotionMaxPx(
      queryNumber(search, MOTION_MAX_PARAM) ?? fallback.maxPx,
    ),
  };
}

/** True when the OS/browser asks for reduced motion. */
export function reducedMotionPreferred(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/**
 * Trailing screen motion in CSS pixels: the older centre relative to the
 * current one. The shader covers the swept segment `current - linear * t` for
 * shutter time `t` in 0..1, with the radius following `current - linear.z * t`.
 */
export interface MotionVector {
  linear: [number, number, number];
}

/** One projected point, in the same CSS-pixel space the renderer draws. */
export interface MotionSample<Key extends string | number = string> {
  id: Key;
  x: number;
  y: number;
  radius: number;
}

export interface MotionUpdate<Key extends string | number = string> {
  /** Per-id trajectory; only points that moved carry an entry. */
  vectors: Map<Key, MotionVector>;
  /** True while any point has a visible exposure vector. */
  active: boolean;
}

export interface MotionTracker<Key extends string | number = string> {
  readonly config: MotionConfig;
  /** Streaming form for the scatter loop. Feed every projected point, even
   * outside the viewport. Returned vectors remain valid until the next frame. */
  begin(dtSeconds: number, enabled?: boolean): void;
  project(id: Key, x: number, y: number, radius: number): MotionVector | undefined;
  end(): boolean;
  /**
   * Advance history by one completed draw with the already-projected samples.
   * Every visible population entry must be included, offscreen ones too, so a
   * point entering the viewport does not inherit a stale position. `dtSeconds`
   * is the wall time since the previous draw; `enabled` is false for reduced
   * motion or a 0 exposure. The returned map and its vectors are reused on the
   * next call.
   */
  update(
    samples: Iterable<MotionSample<Key>>,
    dtSeconds: number,
    enabled?: boolean,
  ): MotionUpdate<Key>;
  /** Replace the live exposure/cap settings and clear history. */
  setConfig(config: MotionConfig): void;
  /** Forget all history; the next update produces zero motion. */
  reset(): void;
}

interface TrackedSample {
  x: number;
  y: number;
  radius: number;
  seen: number;
}

export function createMotionTracker<Key extends string | number = string>(
  config: MotionConfig = MOTION_CONFIG,
): MotionTracker<Key> {
  let exposureMs = sanitizeMotionExposureMs(config.exposureMs);
  let maxPx = sanitizeMotionMaxPx(config.maxPx);
  const tracked = new Map<Key, TrackedSample>();
  const vectors = new Map<Key, MotionVector>();
  const vectorPool: MotionVector[] = [];
  let published = 0;
  let generation = 0;

  function clearPublished(): void {
    vectors.clear();
    published = 0;
  }

  function reset(): void {
    tracked.clear();
    clearPublished();
  }

  function setConfig(config: MotionConfig): void {
    exposureMs = sanitizeMotionExposureMs(config.exposureMs);
    maxPx = sanitizeMotionMaxPx(config.maxPx);
    reset();
  }

  let exposureScale = 0;
  let seen = 0;
  let tracking = false;

  function begin(dtSeconds: number, enabled = true): void {
    clearPublished();
    seen = 0;
    generation++;
    tracking = enabled && exposureMs > 0 && maxPx > 0;
    const dtMs = dtSeconds * 1000;
    if (!tracking || !(dtMs > 0 && dtMs <= MOTION_IDLE_RESET_MS)) {
      tracked.clear();
      exposureScale = 0;
    } else {
      exposureScale = exposureMs / dtMs;
    }
  }

  function project(id: Key, x: number, y: number, radius: number): MotionVector | undefined {
    if (!tracking) return;
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(radius)) {
      tracked.delete(id);
      return;
    }
    const prior = tracked.get(id);
    if (!prior) {
      tracked.set(id, { x, y, radius, seen: generation });
      seen++;
      return;
    }
    if (prior.seen !== generation) seen++;
    prior.seen = generation;
    let dx = (x - prior.x) * exposureScale;
    let dy = (y - prior.y) * exposureScale;
    let dr = (radius - prior.radius) * exposureScale;
    prior.x = x;
    prior.y = y;
    prior.radius = radius;
    const sweep = Math.sqrt(dx * dx + dy * dy) + Math.abs(dr);
    if (!Number.isFinite(sweep) || Math.min(sweep, maxPx) <= MOTION_EPSILON_PX) return;
    if (sweep > maxPx) {
      const scale = maxPx / sweep;
      dx *= scale;
      dy *= scale;
      dr *= scale;
    }
    const vector = vectorPool[published] ??= { linear: [0, 0, 0] };
    published++;
    vector.linear[0] = dx;
    vector.linear[1] = dy;
    vector.linear[2] = dr;
    return vector;
  }

  function end(): boolean {
    // Camera moves normally keep every track. Prune only on population changes.
    if (seen !== tracked.size) {
      for (const [id, entry] of tracked) {
        if (entry.seen !== generation) tracked.delete(id);
      }
    }
    return published > 0;
  }

  function update(
    samples: Iterable<MotionSample<Key>>,
    dtSeconds: number,
    enabled = true,
  ): MotionUpdate<Key> {
    begin(dtSeconds, enabled);
    for (const { id, x, y, radius } of samples) {
      const vector = project(id, x, y, radius);
      if (vector) vectors.set(id, vector);
    }
    return { vectors, active: end() };
  }

  return {
    get config() {
      return { exposureMs, maxPx };
    },
    begin,
    project,
    end,
    update,
    setConfig,
    reset,
  };
}
