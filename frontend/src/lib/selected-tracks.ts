import type { Model, Track } from "../model";

/** Stable fallback order: artist, then title (missing last). */
function sortKey(t: Track): string {
  const artist = (t.artist || "").toLowerCase().trim();
  const title = (t.title || t.filename || "").toLowerCase().trim();
  return artist ? `${artist}\x00${title}` : `\x7f${title}`;
}

function positionOf(model: Model, path: string): [number, number, number] | null {
  const p = model.scopePositions.get(path) ?? model.embeddingPositions.get(path);
  return p ? [p.x, p.y, p.z ?? 0] : null;
}

/**
 * Selected tracks resolved against the loaded library, ordered by centrality
 * in the current embedding space: distance to the selection centroid, nearest
 * first. Tracks without a position sort last in artist/title order.
 */
export function sortedSelectedTracks(model: Model): Track[] {
  const entries = [...model.selected]
    .map((path) => model.trackByPath(path))
    .filter((track): track is Track => Boolean(track))
    .map((track) => ({ track, pos: positionOf(model, track.path) }));

  const positioned = entries.filter(
    (e): e is { track: Track; pos: [number, number, number] } =>
      e.pos !== null,
  );

  let centroid: [number, number, number] | null = null;
  if (positioned.length) {
    centroid = [0, 0, 0];
    for (const { pos } of positioned) {
      centroid[0] += pos[0];
      centroid[1] += pos[1];
      centroid[2] += pos[2];
    }
    centroid[0] /= positioned.length;
    centroid[1] /= positioned.length;
    centroid[2] /= positioned.length;
  }

  const distance = (pos: [number, number, number]): number => {
    const dx = pos[0] - centroid![0];
    const dy = pos[1] - centroid![1];
    const dz = pos[2] - centroid![2];
    return dx * dx + dy * dy + dz * dz;
  };

  return entries
    .sort((a, b) => {
      if (a.pos && b.pos) {
        const diff = distance(a.pos) - distance(b.pos);
        if (Math.abs(diff) > 1e-12) return diff;
      } else if (a.pos) {
        return -1;
      } else if (b.pos) {
        return 1;
      }
      const ka = sortKey(a.track);
      const kb = sortKey(b.track);
      return ka < kb ? -1 : ka > kb ? 1 : 0;
    })
    .map((e) => e.track);
}
