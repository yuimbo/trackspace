// Rank-based re-spacing for the Mood axes view.
//
// The detached Mood axes coordinates are calibrated percentiles in [0, 1]. A
// subset (e.g. an isolation) can sit in one corner and hide local differences;
// spreading maps each visible track to its rank within the visible subset on
// each axis independently, giving a uniform spread across [0, 1]. The inverse
// CDF functions map reference percentiles back to the spread axis so the guide
// can draw a scale showing how far the reference scale was distorted.

export interface SpreadPoint {
  path: string;
  x: number;
  y: number;
}

export interface SpreadResult {
  positions: Map<string, { x: number; y: number }>;
  xCdf(percentile: number): number;
  yCdf(percentile: number): number;
}

function lowerBound(values: readonly number[], target: number): number {
  let lo = 0;
  let hi = values.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (values[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function upperBound(values: readonly number[], target: number): number {
  let lo = 0;
  let hi = values.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (values[mid] <= target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Empirical CDF of *sorted* values at *p*, using the same mid-rank convention. */
function makeCdf(sorted: readonly number[]): (p: number) => number {
  const n = sorted.length;
  return (p: number) => {
    if (!n || p <= 0) return 0;
    if (p >= 1) return 1;
    const lo = lowerBound(sorted, p);
    const hi = upperBound(sorted, p);
    if (hi === 0) return 0;
    if (lo === n) return 1;
    return (lo + (hi - lo) / 2) / n;
  };
}

function assignRanks(
  points: readonly SpreadPoint[],
  key: "x" | "y",
  positions: Map<string, { x: number; y: number }>,
): number[] {
  const n = points.length;
  const sorted = points
    .map((p, i) => ({ path: p.path, value: p[key], i }))
    .sort((a, b) => a.value - b.value || a.i - b.i);
  let start = 0;
  while (start < n) {
    let end = start + 1;
    while (end < n && sorted[end].value === sorted[start].value) end++;
    const coord = ((start + end - 1) / 2 + 0.5) / n;
    for (let k = start; k < end; k++) {
      positions.get(sorted[k].path)![key] = coord;
    }
    start = end;
  }
  return sorted.map((s) => s.value);
}

/** Spread *points* uniformly by rank on each axis; null when there is no spread. */
export function spreadPoints(points: readonly SpreadPoint[]): SpreadResult | null {
  if (points.length < 2) return null;
  const positions = new Map<string, { x: number; y: number }>();
  for (const p of points) positions.set(p.path, { x: 0.5, y: 0.5 });
  const xValues = assignRanks(points, "x", positions);
  const yValues = assignRanks(points, "y", positions);
  return {
    positions,
    xCdf: makeCdf(xValues),
    yCdf: makeCdf(yValues),
  };
}
