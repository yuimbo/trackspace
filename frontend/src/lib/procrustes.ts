// ─── 2-D rigid Procrustes alignment ──────────────────────────
//
// A refined scope layout is a fresh t-SNE fit, so its axes are an arbitrary
// rotation/reflection and translation of the previous (preview) layout. Fitting
// the best orthogonal transform + translation from the new positions onto the
// previous positions (allowing reflection, ignoring scale) lets the refined
// layout land close to what was on screen instead of scrambling the dots.

import type { MapPos, Scope } from "../model";

/** Fraction of the scope half-extent kept clear as a visual margin. */
export const SCOPE_VIEW_MARGIN = 0.1;

export interface Point2 {
  x: number;
  y: number;
}

/** Affine map ``x' = a*x + b*y + tx``, ``y' = c*x + d*y + ty``. */
export interface Rigid2D {
  a: number;
  b: number;
  c: number;
  d: number;
  tx: number;
  ty: number;
}

/**
 * Best orthogonal transform + translation mapping *src* onto *dst* (reflection
 * allowed, scale fixed at 1). Returns ``null`` when neither cloud has enough
 * spread for a meaningful orientation.
 */
export function fitRigid2D(
  src: readonly Point2[],
  dst: readonly Point2[],
): Rigid2D | null {
  const n = Math.min(src.length, dst.length);
  if (n < 2) return null;
  let sx = 0,
    sy = 0,
    dx = 0,
    dy = 0;
  for (let i = 0; i < n; i++) {
    sx += src[i].x;
    sy += src[i].y;
    dx += dst[i].x;
    dy += dst[i].y;
  }
  const smx = sx / n,
    smy = sy / n,
    dmx = dx / n,
    dmy = dy / n;
  // Rotation-only optimal direction: c*C + s*S.
  let C = 0,
    S = 0;
  // Reflection-allowed candidate: c*C' + s*S'.
  let Cr = 0,
    Sr = 0;
  let spread = 0;
  for (let i = 0; i < n; i++) {
    const ax = src[i].x - smx,
      ay = src[i].y - smy;
    const bx = dst[i].x - dmx,
      by = dst[i].y - dmy;
    C += ax * bx + ay * by;
    S += ax * by - ay * bx;
    Cr += ax * bx - ay * by;
    Sr += ay * bx + ax * by;
    spread += ax * ax + ay * ay;
  }
  if (!(spread > 1e-12)) return null;
  const rotLen = Math.hypot(C, S);
  const refLen = Math.hypot(Cr, Sr);
  if (!(rotLen > 1e-9) && !(refLen > 1e-9)) return null;
  let a: number, b: number, c: number, d: number;
  if (refLen > rotLen) {
    const cos = Cr / refLen,
      sin = Sr / refLen;
    // Reflection: [[cos, sin], [sin, -cos]].
    a = cos;
    b = sin;
    c = sin;
    d = -cos;
  } else {
    const cos = C / rotLen,
      sin = S / rotLen;
    // Rotation: [[cos, -sin], [sin, cos]].
    a = cos;
    b = -sin;
    c = sin;
    d = cos;
  }
  return {
    a,
    b,
    c,
    d,
    tx: dmx - a * smx - b * smy,
    ty: dmy - c * smx - d * smy,
  };
}

export function applyRigid2D(p: Point2, t: Rigid2D): Point2 {
  return {
    x: t.a * p.x + t.b * p.y + t.tx,
    y: t.c * p.x + t.d * p.y + t.ty,
  };
}

/**
 * Uniformly rescale *positions* around the scope centre only as much as needed
 * to fit every point inside the margin-inset region. This never clamps
 * individual points, so no positional information is collapsed onto a boundary.
 */
export function fitInsideScope(
  positions: ReadonlyMap<string, MapPos>,
  scope: Scope,
  margin = SCOPE_VIEW_MARGIN,
): Map<string, MapPos> {
  if (!positions.size) return new Map();
  const inset = Math.max(0, Math.min(0.45, margin));
  if (scope.shape === "box") {
    const hw = (scope.rx ?? scope.r) * (1 - inset);
    const hh = (scope.ry ?? scope.r) * (1 - inset);
    let maxX = 0;
    let maxY = 0;
    for (const p of positions.values()) {
      maxX = Math.max(maxX, Math.abs(p.x - scope.cx));
      maxY = Math.max(maxY, Math.abs(p.y - scope.cy));
    }
    const scale = Math.min(
      1,
      maxX > hw && maxX > 0 ? hw / maxX : 1,
      maxY > hh && maxY > 0 ? hh / maxY : 1,
    );
    if (scale >= 1) return new Map(positions);
    const out = new Map<string, MapPos>();
    for (const [path, p] of positions) {
      out.set(path, {
        ...p,
        x: scope.cx + (p.x - scope.cx) * scale,
        y: scope.cy + (p.y - scope.cy) * scale,
      });
    }
    return out;
  }
  const r = scope.r * (1 - inset);
  let maxDist = 0;
  for (const p of positions.values()) {
    maxDist = Math.max(maxDist, Math.hypot(p.x - scope.cx, p.y - scope.cy));
  }
  if (!(maxDist > r) || !(maxDist > 1e-12)) return new Map(positions);
  const scale = r / maxDist;
  const out = new Map<string, MapPos>();
  for (const [path, p] of positions) {
    out.set(path, {
      ...p,
      x: scope.cx + (p.x - scope.cx) * scale,
      y: scope.cy + (p.y - scope.cy) * scale,
    });
  }
  return out;
}

/**
 * Align refined *targets* onto *previous* positions using shared 2-D tracks,
 * then uniformly rescale them to stay inside the scope's margin-inset region
 * (never clamping individual points). Positions from a 3-D cube preview (no
 * billboard anchor, carrying ``z``) are ignored as alignment correspondences
 * because they live in a different frame.
 */
export function alignScopeLayout(
  targets: ReadonlyMap<string, MapPos>,
  previous: ReadonlyMap<string, MapPos>,
  scope: Scope,
  margin = SCOPE_VIEW_MARGIN,
): Map<string, MapPos> {
  const src: Point2[] = [];
  const dst: Point2[] = [];
  for (const [path, p] of targets) {
    const prev = previous.get(path);
    if (!prev) continue;
    if (prev.z !== undefined && !prev.billboard) continue;
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) continue;
    if (!Number.isFinite(prev.x) || !Number.isFinite(prev.y)) continue;
    src.push({ x: p.x, y: p.y });
    dst.push({ x: prev.x, y: prev.y });
  }
  const transform = fitRigid2D(src, dst);
  const out = new Map<string, MapPos>();
  for (const [path, p] of targets) {
    if (!transform) {
      out.set(path, p);
      continue;
    }
    const moved = applyRigid2D(p, transform);
    out.set(path, { ...p, x: moved.x, y: moved.y });
  }
  return fitInsideScope(out, scope, margin);
}
