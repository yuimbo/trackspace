// ─── Lenses ──────────────────────────────────────────────────
//
// A lens is *what the canvas is showing*:
//
// - **projection** — a t-SNE layout over a set of source blocks. The combined
//   lens projects every frozen source; a per-source lens projects one block (or the
//   MAEST pair) so each embedding space can be inspected on its own.
// - **deterministic** — a pure function of the cached audio features, computed
//   locally (Camelot wheel, Tempo) or by a batched server read (Mood). Harmony
//   combines MERT L4 similarity with musical key.
//
// This module is the built-in registry and the deterministic geometry.

import type { Track } from "../model";
import { clamp } from "./util";
import { spreadRanks } from "./mood-spread";
import featureGeometry from "./feature-geometry.json";
import lensRegistryJson from "./lens-registry.json";

// Feature geometry constants live in ``feature-geometry.json`` (shared with the
// server) so the deterministic lenses cannot silently drift from the backend.
export const BPM_LO = featureGeometry.bpm_lo;
export const BPM_HI = featureGeometry.bpm_hi;

export const CAMELOT_MAJOR_RADIUS = featureGeometry.camelot_major_radius;
export const CAMELOT_MINOR_RADIUS = featureGeometry.camelot_minor_radius;
const MINOR_FIFTHS_OFFSET = featureGeometry.minor_fifths_offset;
export const SPIRAL_R_MIN = featureGeometry.spiral_r_min;
export const SPIRAL_R_MAX = featureGeometry.spiral_r_max;
const BPM_OCTAVES = Math.log2(BPM_HI / BPM_LO);

/** A lens position in polar form: angle (radians) and radius from the centre. */
export interface Polar {
  angle: number;
  radius: number;
}

export type LensKind = "projection" | "deterministic";

/** How dots are coloured; mirrors the folder/cluster palettes and the two feature
 *  lenses (`camelot`, `tempo`), whose polar geometry drives the hue/brightness.
 *  `head` colours by the folder head's nearest learned folder, not the track's own. */
export type ColorMode = "folder" | "head" | "cluster" | "tempo" | "key";

/** Colour modes in **C** cycle order. `head` remains supported by the renderer
 *  but is hidden from the cycle and tabber. */
export const COLOR_MODES: readonly ColorMode[] = [
  "folder",
  "cluster",
  "tempo",
  "key",
];

/** Tab labels for the colour-mode tabber, keyed by mode. */
export const COLOR_MODE_LABELS: Record<ColorMode, string> = {
  folder: "Folder",
  head: "Predicted folder",
  cluster: "Cluster",
  tempo: "Tempo",
  key: "Key",
};

/** Colour-mode tabs (id + label) for the top tabber and the View-tab select. */
export function colorModeTabs(): { id: string; label: string }[] {
  return COLOR_MODES.map((id) => ({ id, label: COLOR_MODE_LABELS[id] }));
}

/** Step a colour mode through the **C** / **D** order; wraps at either end. */
export function stepColorMode(mode: ColorMode, dir: 1 | -1 = 1): ColorMode {
  const idx = COLOR_MODES.indexOf(mode);
  const n = COLOR_MODES.length;
  return COLOR_MODES[(idx + dir + n) % n];
}

/** Radial spread offset in [0,1]² map coordinates. */
export interface SpreadOffset {
  dx: number;
  dy: number;
}

export type SpreadOffsets = ReadonlyMap<string, SpreadOffset>;

/** Class anchor used to project an embedding residual onto a radial direction. */
export interface SpreadAnchor {
  /** Canonical class key (Camelot key or rounded BPM). */
  cls: string;
  /** Polar angle of the class's fixed key/tempo position. */
  angle: number;
  /** Fixed polar position of the track's key/tempo marker. */
  polar?: Polar;
  /** Ordered class coordinate (Camelot spoke or rounded BPM). */
  axis?: number;
  /** Wrap period for a cyclic axis (12 keys); omitted for linear BPM. */
  axisPeriod?: number;
  /** Fixed polar position ±*steps* classes along the key/tempo axis. */
  polarAtStep?: (steps: number) => Polar;
}

export interface Lens {
  id: string;
  label: string;
  kind: LensKind;
  /** Extra guidance in the canvas tab's hover text. */
  description?: string;
  /** Backend owns the sources and weights of a named musical projection. */
  musical?: boolean;
  /** Explicit blocks for legacy projections and Genre. */
  sources?: readonly string[];
  /** Deterministic lenses: [0,1]² position, or null when the track lacks features. */
  compute?: (t: Track, spread?: SpreadOffsets) => { x: number; y: number } | null;
  /** Projection lens whose map positions spread same-class deterministic points. */
  spreadSource?: "rhythm" | "harmony";
  /** Maximum radial displacement, in [0,1]² map coordinates. */
  spreadRadius?: number;
  /** Maximum fraction of a neighbour step used for contrastive interpolation. */
  spreadInterpolation?: number;
  /** Canonical key/tempo class and radial angle for one track. */
  spreadAnchor?: (t: Track) => SpreadAnchor | null;
  /** Canvas guide drawn under the dots. */
  guide?: "camelot" | "spiral" | "mood";
  /** Fixed coordinates from cached audio features on the server. */
  positionsUrl?: string;
}

/** One calibrated semantic contrast exposed by `/api/lenses/mood`. */
export interface MoodAxisOption {
  pos: string;
  neg: string;
  reliability: number;
  category: string;
}

/** Display label for a mood axis contrast, matching the describe readout. */
export function moodAxisLabel(axis: MoodAxisOption): string {
  const cap = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);
  return `${cap(axis.pos)} ↔ ${cap(axis.neg)}`;
}

/** Old jitter disc radii; the embedding spread keeps the same map-space size. */
export const CAMELOT_SPREAD_RADIUS = 0.05;
export const TEMPO_SPREAD_RADIUS = 0.04;
/** Max fraction of a neighbour half-gap filled by lateral spread (0.5 = Voronoi width). */
export const NEIGHBOR_SPREAD_INTERPOLATION = 0.5;

/** Canonical key class, Camelot angle and ordered wheel coordinate. */
export function camelotSpreadAnchor(t: Track): SpreadAnchor | null {
  const af = trackKey(t).geometry;
  if (!af) return null;
  const polar = camelotPolar(af.key, af.mode);
  const cls = camelotCode(af.key, af.mode);
  const spoke = Number(cls.slice(0, -1)) - 1;
  const minor = cls.endsWith("A");
  return {
    cls,
    angle: polar.angle,
    polar,
    axis: (minor ? 12 : 0) + spoke,
    axisPeriod: 12,
    polarAtStep: (steps) => camelotPolar(af.key + steps / 12, af.mode),
  };
}

/** Canonical rounded-BPM class, spiral angle and ordered tempo coordinate. */
export function tempoSpreadAnchor(t: Track): SpreadAnchor | null {
  const tnorm = trackTempoNorm(t);
  if (tnorm == null) return null;
  const bpm = Math.max(tnorm * (BPM_HI - BPM_LO) + BPM_LO, 1e-6);
  const polar = bpmSpiralPolar(tnorm);
  const rounded = Math.round(bpm);
  return {
    cls: String(rounded),
    angle: polar.angle,
    polar,
    axis: rounded,
    polarAtStep: (steps) =>
      bpmSpiralPolar((rounded + steps - BPM_LO) / (BPM_HI - BPM_LO)),
  };
}

interface SpreadSample {
  path: string;
  angle: number;
  x: number;
  y: number;
  polar?: Polar;
  axis?: number;
  axisPeriod?: number;
  polarAtStep?: (steps: number) => Polar;
}

interface SpreadClass {
  axis: number;
  axisPeriod?: number;
  samples: SpreadSample[];
}

function _centroid(samples: readonly SpreadSample[]): { x: number; y: number } {
  let x = 0;
  let y = 0;
  for (const s of samples) {
    x += s.x;
    y += s.y;
  }
  return { x: x / samples.length, y: y / samples.length };
}

function _polarXY(p: Polar): { x: number; y: number } {
  return {
    x: 0.5 + 0.5 * p.radius * Math.cos(p.angle),
    y: 0.5 + 0.5 * p.radius * Math.sin(p.angle),
  };
}

/**
 * Contrastive axis between two neighbouring classes in the embedding map.
 *
 * Fisher discriminant direction ``Sw⁻¹ (mu_b - mu_a)``: the eigenvector that
 * maximises mean separation relative to pooled within-class scatter, with a
 * small ridge so a sparse/collinear class pair falls back gracefully to the
 * centroid-difference direction.
 */
function _contrastAxis(
  a: readonly SpreadSample[],
  b: readonly SpreadSample[],
): { ux: number; uy: number; separation: number } | null {
  const ma = _centroid(a);
  const mb = _centroid(b);
  const dx = mb.x - ma.x;
  const dy = mb.y - ma.y;
  const dist = Math.hypot(dx, dy);
  if (!(dist > 1e-12)) return null;

  let sxx = 0;
  let sxy = 0;
  let syy = 0;
  for (const [group, mean] of [
    [a, ma],
    [b, mb],
  ] as const) {
    for (const s of group) {
      const rx = s.x - mean.x;
      const ry = s.y - mean.y;
      sxx += rx * rx;
      sxy += rx * ry;
      syy += ry * ry;
    }
  }
  const ridge = 1e-6 * (sxx + syy + 1e-12);
  sxx += ridge;
  syy += ridge;
  const det = sxx * syy - sxy * sxy;

  let ux = dx / dist;
  let uy = dy / dist;
  if (det > 1e-18) {
    const ix = (syy * dx - sxy * dy) / det;
    const iy = (-sxy * dx + sxx * dy) / det;
    const norm = Math.hypot(ix, iy);
    if (norm > 1e-12) {
      ux = ix / norm;
      uy = iy / norm;
    }
  }
  if (dx * ux + dy * uy < 0) {
    ux = -ux;
    uy = -uy;
  }
  const separation = dx * ux + dy * uy;
  if (!(separation > 1e-12)) return null;
  return { ux, uy, separation };
}

interface SpreadPlan {
  latUx: number;
  latUy: number;
  radUx: number;
  radUy: number;
  hasPrev: boolean;
  hasNext: boolean;
  prevSteps: number;
  nextSteps: number;
}

/** Uniform mid-ranks → signed [-1, 1] with the endpoints reaching ±1. */
function _signedRanks(ranks: readonly number[]): number[] {
  const n = ranks.length;
  if (n <= 1) return ranks.map(() => 0);
  const span = 0.5 - 0.5 / n;
  return ranks.map((r) => (Math.abs(r - 0.5) < 1e-12 ? 0 : (r - 0.5) / span));
}

/** Nearest neighbours of each ordered class along a linear or cyclic axis. */
function _axisNeighbors<T extends { axis: number }>(
  family: readonly T[],
  cyclic: number | null,
): Array<{
  item: T;
  prev: T | null;
  next: T | null;
  prevSteps: number;
  nextSteps: number;
}> {
  const out: Array<{
    item: T;
    prev: T | null;
    next: T | null;
    prevSteps: number;
    nextSteps: number;
  }> = [];
  for (let i = 0; i < family.length; i++) {
    const current = family[i];
    let prev: T | null = null;
    let next: T | null = null;
    let prevSteps = 0;
    let nextSteps = 0;
    if (cyclic) {
      let minPrev = Infinity;
      let minNext = Infinity;
      for (let j = 0; j < family.length; j++) {
        if (j === i) continue;
        const other = family[j];
        const dNext = (((other.axis - current.axis) % cyclic) + cyclic) % cyclic;
        const dPrev = (((current.axis - other.axis) % cyclic) + cyclic) % cyclic;
        if (dNext > 0 && dNext < minNext) {
          minNext = dNext;
          next = other;
        }
        if (dPrev > 0 && dPrev < minPrev) {
          minPrev = dPrev;
          prev = other;
        }
      }
      nextSteps = minNext;
      prevSteps = minPrev;
    } else {
      if (i > 0) {
        prev = family[i - 1];
        prevSteps = current.axis - prev.axis;
      }
      if (i + 1 < family.length) {
        next = family[i + 1];
        nextSteps = next.axis - current.axis;
      }
    }
    out.push({ item: current, prev, next, prevSteps, nextSteps });
  }
  return out;
}

/**
 * Embedding-derived spread for same-class deterministic points.
 *
 * Two orthogonal embedding-space axes per class — the contrastive lateral axis
 * toward neighbouring key/BPM sets and its orthogonal subjective axis — are each
 * rank-normalised to an even signed distribution (the same empirical mid-rank
 * spread as the Mood axes). This fills the local class cell in 2D instead of
 * projecting everything onto one thin tendril:
 *
 * - lateral rank maps onto the angular key/tempo interval, up to *neighborGain*
 *   of the distance to the nearest neighbour marker on each side (default 0.5
 *   fills the Voronoi half-gap between adjacent classes);
 * - orthogonal rank maps onto the radial subjective offset, ±*maxOffset*.
 *
 * When a class has no populated neighbours, its local tangent/radial frame is
 * used, and lateral spread still fills one class step if the anchor can place
 * it. Tracks whose map position is missing (or a class whose whole map is
 * empty, e.g. MERT disabled) use a deterministic per-class orbit over the same
 * local axes; singleton classes keep the fixed marker.
 */
export function embeddingSpreadOffsets(
  anchors: readonly ({ path: string } & SpreadAnchor)[],
  embedding: ReadonlyMap<string, { x: number; y: number }>,
  maxOffset: number,
  neighborGain = 0,
): Map<string, SpreadOffset> {
  const out = new Map<string, SpreadOffset>();
  if (!(maxOffset > 0) && !(neighborGain > 0)) return out;

  const groups = new Map<string, SpreadSample[]>();
  const missing = new Map<string, ({ path: string } & SpreadAnchor)[]>();
  for (const anchor of anchors) {
    out.set(anchor.path, { dx: 0, dy: 0 });
    const p = embedding.get(anchor.path);
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) {
      let group = missing.get(anchor.cls);
      if (!group) {
        group = [];
        missing.set(anchor.cls, group);
      }
      group.push(anchor);
      continue;
    }
    let group = groups.get(anchor.cls);
    if (!group) {
      group = [];
      groups.set(anchor.cls, group);
    }
    group.push({
      path: anchor.path,
      angle: anchor.angle,
      x: p.x,
      y: p.y,
      polar: anchor.polar,
      axis: anchor.axis,
      axisPeriod: anchor.axisPeriod,
      polarAtStep: anchor.polarAtStep,
    });
  }

  const plans = new Map<SpreadSample[], SpreadPlan>();
  const fallbackPlan = (samples: SpreadSample[]): SpreadPlan => {
    const angle = samples[0].angle;
    return {
      latUx: -Math.sin(angle),
      latUy: Math.cos(angle),
      radUx: Math.cos(angle),
      radUy: Math.sin(angle),
      hasPrev: false,
      hasNext: false,
      prevSteps: 0,
      nextSteps: 0,
    };
  };
  for (const samples of groups.values()) {
    plans.set(samples, fallbackPlan(samples));
  }

  // Ordered neighbour sets along the key/tempo axis.
  const families = new Map<string, SpreadClass[]>();
  for (const samples of groups.values()) {
    const first = samples[0];
    if (
      first.axis == null ||
      !Number.isFinite(first.axis) ||
      !first.polar ||
      !first.polarAtStep
    ) {
      continue;
    }
    const period = first.axisPeriod;
    const familyKey =
      period && period > 0
        ? `${period}:${Math.floor(first.axis / period)}`
        : "linear";
    let family = families.get(familyKey);
    if (!family) {
      family = [];
      families.set(familyKey, family);
    }
    family.push({ axis: first.axis, axisPeriod: period, samples });
  }

  for (const family of families.values()) {
    family.sort((a, b) => a.axis - b.axis);
    const period = family[0].axisPeriod;
    const cyclic = period && period > 0 ? period : null;
    for (const { item: current, prev, next, prevSteps, nextSteps } of _axisNeighbors(family, cyclic)) {
      const samples = current.samples;
      const hasPrev = prev !== null && prevSteps > 0;
      const hasNext =
        next !== null && nextSteps > 0 && (next !== prev || !hasPrev);
      if (!hasPrev && !hasNext) continue;

      const axis =
        hasPrev && hasNext
          ? _contrastAxis(prev!.samples, next!.samples)
          : hasNext
            ? _contrastAxis(samples, next!.samples)
            : _contrastAxis(samples, prev!.samples);
      const plan = plans.get(samples)!;
      plan.hasPrev = hasPrev;
      plan.hasNext = hasNext;
      plan.prevSteps = hasPrev ? prevSteps : 0;
      plan.nextSteps = hasNext ? nextSteps : 0;
      if (axis) {
        plan.latUx = axis.ux;
        plan.latUy = axis.uy;
        plan.radUx = -axis.uy;
        plan.radUy = axis.ux;
      }
    }
  }

  for (const samples of groups.values()) {
    const plan = plans.get(samples)!;
    const mean = _centroid(samples);
    const latProj = samples.map(
      (s) => (s.x - mean.x) * plan.latUx + (s.y - mean.y) * plan.latUy,
    );
    const radProj = samples.map(
      (s) => (s.x - mean.x) * plan.radUx + (s.y - mean.y) * plan.radUy,
    );
    const latU = _signedRanks(spreadRanks(latProj));
    const radU = _signedRanks(spreadRanks(radProj));
    for (let idx = 0; idx < samples.length; idx++) {
      const s = samples[idx];
      let dx = 0;
      let dy = 0;
      if (maxOffset > 0) {
        const u = radU[idx];
        if (Math.abs(u) > 1e-9) {
          dx += u * maxOffset * Math.cos(s.angle);
          dy += u * maxOffset * Math.sin(s.angle);
        }
      }
      if (neighborGain > 0 && s.polar && s.polarAtStep) {
        const u = latU[idx];
        if (Math.abs(u) > 1e-9) {
          let step: number;
          if (plan.hasPrev && plan.hasNext) {
            step = u >= 0 ? plan.nextSteps : -plan.prevSteps;
          } else if (plan.hasNext) {
            step = u >= 0 ? plan.nextSteps : -plan.nextSteps;
          } else if (plan.hasPrev) {
            step = u >= 0 ? -plan.prevSteps : plan.prevSteps;
          } else {
            step = u >= 0 ? 1 : -1;
          }
          const base = _polarXY(s.polar);
          const target = _polarXY(s.polarAtStep(step));
          const w = Math.abs(u) * neighborGain;
          dx += w * (target.x - base.x);
          dy += w * (target.y - base.y);
        }
      }
      if (dx === 0 && dy === 0) continue;
      const prevOffset = out.get(s.path)!;
      out.set(s.path, {
        dx: prevOffset.dx + dx,
        dy: prevOffset.dy + dy,
      });
    }
  }

  // Classes without map positions (e.g. Harmony/Rhythm unavailable with MERT
  // disabled) spread on a deterministic per-class orbit instead of stacking on
  // the marker. Track order is the path sort, so adding/reordering tracks never
  // shuffles unrelated points and no randomness is involved.
  if (missing.size > 0) {
    const classAnchor = new Map<string, SpreadAnchor>();
    for (const anchor of anchors) {
      if (!classAnchor.has(anchor.cls)) classAnchor.set(anchor.cls, anchor);
    }
    const fallbackFamilies = new Map<
      string,
      { axis: number; cls: string; axisPeriod?: number }[]
    >();
    for (const [cls, anchor] of classAnchor) {
      if (
        anchor.axis == null ||
        !Number.isFinite(anchor.axis) ||
        !anchor.polar ||
        !anchor.polarAtStep
      ) {
        continue;
      }
      const period = anchor.axisPeriod;
      const familyKey =
        period && period > 0
          ? `${period}:${Math.floor(anchor.axis / period)}`
          : "linear";
      let family = fallbackFamilies.get(familyKey);
      if (!family) {
        family = [];
        fallbackFamilies.set(familyKey, family);
      }
      family.push({ axis: anchor.axis, cls, axisPeriod: period });
    }
    const fallbackNeighbors = new Map<
      string,
      { hasPrev: boolean; hasNext: boolean; prevSteps: number; nextSteps: number }
    >();
    for (const family of fallbackFamilies.values()) {
      family.sort((a, b) => a.axis - b.axis);
      const period = family[0].axisPeriod;
      const cyclic = period && period > 0 ? period : null;
      for (const { item, prev, next, prevSteps, nextSteps } of _axisNeighbors(family, cyclic)) {
        const hasPrev = prev !== null && prevSteps > 0;
        const hasNext =
          next !== null && nextSteps > 0 && (next !== prev || !hasPrev);
        fallbackNeighbors.set(item.cls, {
          hasPrev,
          hasNext,
          prevSteps: hasPrev ? prevSteps : 0,
          nextSteps: hasNext ? nextSteps : 0,
        });
      }
    }

    for (const group of missing.values()) {
      if (group.length < 2) continue;
      group.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
      const n = group.length;
      const first = group[0];
      const orbit =
        maxOffset > 0 &&
        neighborGain > 0 &&
        first.polar !== undefined &&
        first.polarAtStep !== undefined;
      const neighbor = fallbackNeighbors.get(first.cls);
      for (let i = 0; i < n; i++) {
        const anchor = group[i];
        let uRad: number;
        let uLat: number;
        if (orbit) {
          const theta = (2 * Math.PI * i) / n + Math.PI / 4;
          uRad = Math.cos(theta);
          uLat = Math.sin(theta);
        } else {
          // Only one axis is usable: rank evenly across its full range.
          const u = (i / (n - 1)) * 2 - 1;
          uRad = u;
          uLat = u;
        }
        let dx = 0;
        let dy = 0;
        if (maxOffset > 0 && Math.abs(uRad) > 1e-9) {
          dx += uRad * maxOffset * Math.cos(anchor.angle);
          dy += uRad * maxOffset * Math.sin(anchor.angle);
        }
        if (
          neighborGain > 0 &&
          anchor.polar &&
          anchor.polarAtStep &&
          Math.abs(uLat) > 1e-9
        ) {
          let step: number;
          if (neighbor?.hasPrev && neighbor?.hasNext) {
            step = uLat >= 0 ? neighbor.nextSteps : -neighbor.prevSteps;
          } else if (neighbor?.hasNext) {
            step = uLat >= 0 ? neighbor.nextSteps : -neighbor.nextSteps;
          } else if (neighbor?.hasPrev) {
            step = uLat >= 0 ? -neighbor.prevSteps : neighbor.prevSteps;
          } else {
            step = uLat >= 0 ? 1 : -1;
          }
          const base = _polarXY(anchor.polar);
          const target = _polarXY(anchor.polarAtStep(step));
          const w = Math.abs(uLat) * neighborGain;
          dx += w * (target.x - base.x);
          dy += w * (target.y - base.y);
        }
        out.set(anchor.path, { dx, dy });
      }
    }
  }
  return out;
}

/** Camelot wheel: major outer ring, minor inner ring rotated 3 fifths (90°). */
export function camelotPolar(keyTurns: number, mode: number): Polar {
  const angle = 2 * Math.PI * (keyTurns - 0.5);
  const minor = mode < 0.5;
  const a = minor ? angle - MINOR_FIFTHS_OFFSET * ((2 * Math.PI) / 12) : angle;
  const r = minor ? CAMELOT_MINOR_RADIUS : CAMELOT_MAJOR_RADIUS;
  return { angle: a, radius: r };
}

/** C major is 8B. Its relative minor, A minor, shares that spoke as 8A. */
export function camelotCode(keyTurns: number, mode: number): string {
  const fifth = Math.round((keyTurns - 0.5) * 12);
  const minor = mode < 0.5;
  const spoke = (fifth - (minor ? MINOR_FIFTHS_OFFSET : 0) + 7 + 12) % 12;
  return `${spoke + 1}${minor ? "A" : "B"}`;
}

export function camelotXY(keyTurns: number, mode: number): { x: number; y: number } {
  const { angle, radius } = camelotPolar(keyTurns, mode);
  return { x: 0.5 + 0.5 * radius * Math.cos(angle), y: 0.5 + 0.5 * radius * Math.sin(angle) };
}

/** Tempo spiral: one turn per octave, radius grows with log-BPM. */
export function bpmSpiralPolar(tempoNorm: number): Polar {
  const bpm = Math.max(tempoNorm * (BPM_HI - BPM_LO) + BPM_LO, 1e-6);
  const octave = Math.log2(bpm / BPM_LO);
  const angle = 2 * Math.PI * (octave % 1);
  const tt = clamp(octave / BPM_OCTAVES);
  const radius = SPIRAL_R_MIN + tt * (SPIRAL_R_MAX - SPIRAL_R_MIN);
  return { angle, radius };
}

export function bpmSpiralXY(tempoNorm: number): { x: number; y: number } {
  const { angle, radius } = bpmSpiralPolar(tempoNorm);
  return { x: 0.5 + 0.5 * radius * Math.cos(angle), y: 0.5 + 0.5 * radius * Math.sin(angle) };
}

/** Keep the estimate at full precision for map placement, colour and playback. */
export function resolvedBpm(t: Track): number | null {
  const bpm = t.resolved_bpm;
  return bpm != null && bpm >= BPM_LO && bpm <= BPM_HI ? bpm : null;
}

/** BPM shown in chips and used by selection. Older rows still carry the DSP chip. */
export function trackBpm(t: Track): number | null {
  return resolvedBpm(t) ?? (t.bpm != null && Number.isFinite(t.bpm) && t.bpm > 0 ? t.bpm : null);
}

/** Legacy payloads retain the finer precision of their normalised feature. */
export function trackTempoNorm(t: Track): number | null {
  const resolved = resolvedBpm(t);
  if (resolved != null) return (resolved - BPM_LO) / (BPM_HI - BPM_LO);
  const af = t.audio_features;
  const tnorm = af
    ? af.tempo
    : t.bpm != null
      ? (t.bpm - BPM_LO) / (BPM_HI - BPM_LO)
      : null;
  return tnorm != null && Number.isFinite(tnorm) ? tnorm : null;
}

/** Keep the displayed name, wheel geometry and source together. Raw analysis
 * remains available for comparison even when a file tag overrides it. */
export function trackKey(t: Track) {
  if (t.embedded_key && t.embedded_key_turns != null && Number.isFinite(t.embedded_key_turns)) {
    return {
      name: t.embedded_key, source: "File tag",
      geometry: { key: t.embedded_key_turns, mode: t.embedded_key.endsWith("m") ? 0 : 1 },
    };
  }
  if (t.predicted_key && t.predicted_key_turns != null && Number.isFinite(t.predicted_key_turns)) {
    return {
      name: t.predicted_key, source: t.key_fused ? "Multi-excerpt model" : "Library model",
      geometry: { key: t.predicted_key_turns, mode: t.predicted_key.endsWith("m") ? 0 : 1 },
    };
  }
  return { name: t.musical_key, source: "Audio estimate", geometry: t.audio_features };
}

/** Camelot position also works before audio analysis when the file has a key. */
export function camelotPosition(
  t: Track,
  spread?: SpreadOffsets,
): { x: number; y: number } | null {
  const af = trackKey(t).geometry;
  if (!af) return null;
  const p = camelotXY(af.key, af.mode);
  const offset = spread?.get(t.path);
  return offset ? { x: p.x + offset.dx, y: p.y + offset.dy } : p;
}

/** Tempo-spiral position for a track, or null when it has no tempo. */
export function tempoSpiralPosition(
  t: Track,
  spread?: SpreadOffsets,
): { x: number; y: number } | null {
  const tnorm = trackTempoNorm(t);
  if (tnorm == null) return null;
  const p = bpmSpiralXY(tnorm);
  const offset = spread?.get(t.path);
  return offset ? { x: p.x + offset.dx, y: p.y + offset.dy } : p;
}

/** Camelot major key names by circle-of-fifths position (mirrors the backend). */
export const CAMELOT_KEY_NAMES = [
  "C", "G", "D", "A", "E", "B", "F#", "Db", "Ab", "Eb", "Bb", "F",
] as const;

/** Outer-ring key labels for the Camelot guide, in world coordinates. */
export function camelotGuide(): { label: string; x: number; y: number }[] {
  return CAMELOT_KEY_NAMES.map((label, p) => {
    const a = (2 * Math.PI * p) / 12;
    return {
      label,
      x: 0.5 + 0.5 * CAMELOT_MAJOR_RADIUS * Math.cos(a),
      y: 0.5 + 0.5 * CAMELOT_MAJOR_RADIUS * Math.sin(a),
    };
  });
}

/** Sampled spiral arm points for the tempo guide, in world coordinates. */
export function spiralGuide(steps = 180): { x: number; y: number }[] {
  const out: { x: number; y: number }[] = [];
  for (let i = 0; i <= steps; i++) out.push(bpmSpiralXY(i / steps));
  return out;
}

interface RegistryLens {
  id: string;
  kind: LensKind;
  sources?: readonly string[];
  musical?: boolean;
  job_id?: string;
}

interface LensRegistry {
  required_sources: readonly string[];
  lenses: readonly RegistryLens[];
  genre_full: {
    lens_sources: readonly string[];
    recipe_sources: readonly string[];
    weights: Record<string, number>;
  };
}

// Shared with the backend (``backend/embeddings/projection_config.py``), so the
// lens ids/order, projection sources and genre recipe cannot drift apart.
const lensRegistry = lensRegistryJson as LensRegistry;

/** Frontend-only presentation and deterministic geometry for each registry id. */
const LENS_DETAILS: Record<string, Partial<Lens>> = {
  combined: { label: "Combined map" },
  maest: { label: "MAEST genre" },
  supervised: { label: "Folder head" },
  timbre: { label: "Timbre" },
  rhythm: {
    label: "Rhythm",
    description: "Blends beat similarity with rhythmic patterns learned from your library. Use Tempo to explore BPM.",
  },
  mood: { label: "Mood" },
  mood_axes: { label: "Character", positionsUrl: "/api/lenses/mood", guide: "mood" },
  harmony: {
    label: "Harmony",
    description: "Groups tracks by sound and compatible keys. Choose Key for fixed key positions.",
  },
  camelot: {
    label: "Key", compute: camelotPosition, guide: "camelot",
    spreadSource: "harmony", spreadRadius: CAMELOT_SPREAD_RADIUS,
    spreadInterpolation: NEIGHBOR_SPREAD_INTERPOLATION,
    spreadAnchor: camelotSpreadAnchor,
    description: "Major keys on the outer ring, relative minors on the inner ring. Neighbouring keys are a fifth apart.",
  },
  tagging: { label: "Tagging" },
  tempo: {
    label: "Tempo", compute: tempoSpiralPosition, guide: "spiral",
    spreadSource: "rhythm", spreadRadius: TEMPO_SPREAD_RADIUS,
    spreadInterpolation: NEIGHBOR_SPREAD_INTERPOLATION,
    spreadAnchor: tempoSpreadAnchor,
    description: "One turn per doubling of tempo. Select a track to see which BPM estimate places it on the spiral.",
  },
};

/** Built-ins, in **E**-cycle order from the shared registry. */
export const BUILTIN_LENSES: readonly Lens[] = lensRegistry.lenses.map((entry) => {
  const lens: Lens = {
    id: entry.id,
    label: entry.id,
    kind: entry.kind,
    ...(entry.musical ? { musical: true } : {}),
  };
  // Musical lens sources are backend-owned (resolved from the same registry).
  if (!entry.musical && entry.sources) lens.sources = entry.sources;
  return { ...lens, ...LENS_DETAILS[entry.id] };
});

/**
 * The unified ``genre_full`` lens (logits .40 / maest .20 / layer-7 .25 /
 * MERT L19 .075 + L23 .075). Its ``sources`` are the genre analysis blocks the
 * map consumes — the tunable non-genre contributors (rhythm/clap/supervised) are
 * a separate list (``GENRE_FULL_SOURCES``) used for the weight preview and the
 * recipe ``w=`` override. Placement only requires the MAEST pair (mirrors the
 * backend's ``required_sources_for``); layer-7/MERT are optional zero-fill blocks
 * that can arrive after the map is already shown.
 */
export const GENRE_FULL_LENS: Lens = {
  id: "genre_full",
  label: "Genre",
  kind: "projection",
  sources: lensRegistry.genre_full.lens_sources,
};

/**
 * The genre_full recipe's *tunable* sources, in canonical weight order (shared
 * with ``backend/embeddings/projection_config.py`` ``GENRE_FULL_SOURCES``). These
 * are the sliders and the ``w=`` override keys; ``features`` stays excluded — it
 * is the audio-feature block, never a genre recipe override key.
 */
export const GENRE_FULL_SOURCES: readonly string[] =
  lensRegistry.genre_full.recipe_sources;

/**
 * The canonical genre_full default weights (shared with
 * ``backend/embeddings/projection_config.py`` ``GENRE_FULL_RECIPE_WEIGHTS``): the
 * genre blocks, the tunable rhythm/clap/supervised at 0, ``features`` absent.
 * The query omits ``w=`` when the applied vector equals these defaults, so the
 * default recipe key stays stable.
 */
export const GENRE_FULL_WEIGHTS: Record<string, number> = Object.fromEntries(
  GENRE_FULL_SOURCES.map((k) => [k, lensRegistry.genre_full.weights[k]]),
);

/** Lenses made redundant by the genre map: hidden from the E-cycle / tabber. */
const GENRE_HIDDEN_IDS = new Set(["maest", "supervised"]);

/** Old view IDs keep working independently of genre availability. */
export function musicalLensId(id: string): string {
  if (id === "clap") return "timbre";
  if (id === "genre_l23") return "genre_full";
  if (id === "tags") return GENRE_FULL_LENS.id;
  return id;
}

/** Map a legacy lens id to its genre replacement, or pass it through.
 *
 *  ``combined`` (the old combined map), the single-source MAEST / Folder-head
 *  probes (``maest``/``supervised``) and the removed tag-axis view (``tags``) all
 *  resolve to the genre map when it is enabled. Used by saved-lens migration and
 *  the E-cycle so a legacy id never wraps to an invalid (or surprising) target.
 */
export function legacyToGenreLensId(id: string): string {
  if (
    id === "combined" ||
    id === "maest" ||
    id === "supervised" ||
    id === "tags"
  ) {
    return GENRE_FULL_LENS.id;
  }
  return musicalLensId(id);
}

/** The effective lens set for the current server.
 *
 *  The single-source MAEST / Folder-head probes are gone from the cycle. With
 *  genre enabled the ``combined`` map slot is taken by ``genre_full`` (the genre
 *  map is the default); with genre disabled ``combined`` remains as the fallback
 *  default map. The feature lenses are always present.
 */
export function availableLenses(genreFullEnabled: boolean): readonly Lens[] {
  // BUILTIN minus the redundant single-source probes, keeping ``combined`` in
  // the map slot so the E-cycle order (map → features) stays stable.
  const base = BUILTIN_LENSES.filter((l) => !GENRE_HIDDEN_IDS.has(l.id));
  if (!genreFullEnabled) return base;
  // Replace the combined-map slot with the genre map.
  return base.map((l) => (l.id === "combined" ? GENRE_FULL_LENS : l));
}

/** The default map lens: the genre recipe when enabled, else legacy ``combined``. */
export function defaultMapLensId(genreFullEnabled: boolean): string {
  return genreFullEnabled ? GENRE_FULL_LENS.id : "combined";
}

export function getLens(id: string): Lens {
  id = musicalLensId(id);
  return (
    BUILTIN_LENSES.find((l) => l.id === id) ??
    (id === GENRE_FULL_LENS.id ? GENRE_FULL_LENS : undefined) ??
    BUILTIN_LENSES[0]
  );
}

/** Lenses a scope can use. ``genreFullEnabled`` selects which map lens is on
 *  the list (the genre recipe or the legacy ``combined`` fallback). */
export function scopeLenses(genreFullEnabled = false): Lens[] {
  return [...availableLenses(genreFullEnabled)];
}

/** Next built-in lens id for the **E** cycle. */
export function nextLensId(
  id: string,
  available: readonly Lens[] = BUILTIN_LENSES,
): string {
  return stepLensId(id, 1, available);
}

/** Previous built-in lens id for the **Shift+E** cycle. */
export function prevLensId(
  id: string,
  available: readonly Lens[] = BUILTIN_LENSES,
): string {
  return stepLensId(id, -1, available);
}

function stepLensId(
  id: string,
  dir: 1 | -1,
  available: readonly Lens[],
): string {
  let from = musicalLensId(id);
  // A legacy map id that the genre map replaced resolves to the genre map when it
  // is present, so E from a saved legacy lens lands on a valid map target
  // instead of an unknown id.
  if (available.some((l) => l.id === GENRE_FULL_LENS.id)) {
    from = legacyToGenreLensId(from);
  }
  const idx = available.findIndex((l) => l.id === from);
  const n = available.length;
  if (idx === -1) return available[0].id;
  return available[(idx + dir + n) % n].id;
}

/** Multi-source lenses require the MAEST pair (shared backend ``REQUIRED_SOURCES``). */
const MAEST_REQUIRED: readonly string[] = lensRegistry.required_sources;

/**
 * Lens source names for the "wait for analysis" gate.
 *
 * Mirrors the backend's ``required_sources_for``: a single-source lens requires
 * exactly its own source, and any multi-source lens (combined, maest, genre_full)
 * requires only the MAEST pair — its other blocks are optional zero-fill rows.
 * Waiting on optional blocks would hold the map on the PCA preview until the
 * slowest optional stage (MERT/layer-7) finishes.
 */
export function lensWaitSources(lens: Lens): readonly string[] {
  if (lens.positionsUrl || lens.musical) return [];
  if (lens.kind === "deterministic") return ["features"];
  const sources = lens.sources;
  if (!sources) return MAEST_REQUIRED;
  if (sources.length === 1) return [sources[0]];
  if (
    sources.includes("maest_logits") &&
    sources.includes("maest")
  ) {
    return MAEST_REQUIRED;
  }
  return sources;
}

/** Per-source weights for the projection query: only the lens's blocks are on. */
export function lensWeights(
  lens: Lens,
  clusterWeights: Record<string, number>,
): Record<string, number> {
  if (!lens.sources) return clusterWeights;
  const out: Record<string, number> = {};
  for (const k of Object.keys(clusterWeights)) out[k] = 0;
  for (const s of lens.sources) out[s] = 1;
  return out;
}
