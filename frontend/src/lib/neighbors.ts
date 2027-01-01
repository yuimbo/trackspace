import type { MapPos } from "../model";

/**
 * Closest tracks to *originPath* in the current map positions, nearest first.
 * Ties break by path so the order is stable; paths without a position are
 * skipped, and *limit* bounds the top-k scan for large libraries.
 */
export function nearestNeighborPaths(
  paths: Iterable<string>,
  originPath: string,
  positionOf: (path: string) => MapPos | undefined,
  limit: number,
): string[] {
  if (limit <= 0) return [];
  const origin = positionOf(originPath);
  if (!origin) return [];
  const oz = origin.z ?? 0;
  const best: { path: string; d2: number }[] = [];
  for (const path of paths) {
    if (path === originPath) continue;
    const pos = positionOf(path);
    if (!pos) continue;
    const dx = pos.x - origin.x;
    const dy = pos.y - origin.y;
    const dz = (pos.z ?? 0) - oz;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (!Number.isFinite(d2)) continue;
    const last = best[best.length - 1];
    if (
      best.length === limit &&
      last &&
      (d2 > last.d2 || (d2 === last.d2 && path >= last.path))
    ) {
      continue;
    }
    let i = best.length;
    while (
      i > 0 &&
      (best[i - 1].d2 > d2 ||
        (best[i - 1].d2 === d2 && best[i - 1].path > path))
    ) {
      i--;
    }
    best.splice(i, 0, { path, d2 });
    if (best.length > limit) best.pop();
  }
  return best.map((entry) => entry.path);
}
