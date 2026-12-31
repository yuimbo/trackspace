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
 * The selected track nearest the selection centroid, without sorting the whole
 * selection (the inspector's automatic primary track). Ties fall back to the
 * same artist/title order `sortedSelectedTracks` uses.
 */
export function mostCentralSelectedTrack(model: Model): Track | null {
  const entries: Array<{
    track: Track;
    pos: [number, number, number] | null;
  }> = [];
  let sx = 0,
    sy = 0,
    sz = 0,
    positioned = 0;
  for (const path of model.selected) {
    const track = model.trackByPath(path);
    if (!track) continue;
    const pos = positionOf(model, path);
    if (pos) {
      sx += pos[0];
      sy += pos[1];
      sz += pos[2];
      positioned++;
    }
    entries.push({ track, pos });
  }
  if (!entries.length) return null;
  const cx = positioned ? sx / positioned : 0;
  const cy = positioned ? sy / positioned : 0;
  const cz = positioned ? sz / positioned : 0;
  let best = entries[0];
  let bestD = Infinity;
  let bestKey = "";
  for (const entry of entries) {
    if (!entry.pos) continue;
    const dx = entry.pos[0] - cx;
    const dy = entry.pos[1] - cy;
    const dz = entry.pos[2] - cz;
    const d = dx * dx + dy * dy + dz * dz;
    if (d > bestD + 1e-12) continue;
    const key = sortKey(entry.track);
    if (d < bestD - 1e-12 || (Math.abs(d - bestD) <= 1e-12 && key < bestKey)) {
      best = entry;
      bestD = d;
      bestKey = key;
    }
  }
  if (bestD === Infinity) {
    // No positions at all: fall back to artist/title order.
    for (const entry of entries) {
      const key = sortKey(entry.track);
      if (!bestKey || key < bestKey) {
        best = entry;
        bestKey = key;
      }
    }
  }
  return best.track;
}

/**
 * Selected tracks resolved against the loaded library, ordered by distance to
 * the selection centroid. *rankedPaths* carries the deep-embedding order from
 * `/api/tracks/centroid`; without it, or for tracks missing from it, order by
 * the projected map centroid and sort unpositioned tracks last by artist/title.
 */
export function sortedSelectedTracks(
  model: Model,
  rankedPaths: readonly string[] | null = null,
): Track[] {
  const entries = [...model.selected]
    .map((path) => model.trackByPath(path))
    .filter((track): track is Track => Boolean(track))
    .map((track) => ({ track, pos: positionOf(model, track.path) }));

  if (rankedPaths) {
    const rank = new Map(rankedPaths.map((path, i) => [path, i]));
    return entries
      .sort((a, b) => {
        const ra = rank.get(a.track.path);
        const rb = rank.get(b.track.path);
        if (ra !== undefined && rb !== undefined) return ra - rb;
        if (ra !== undefined) return -1;
        if (rb !== undefined) return 1;
        const ka = sortKey(a.track);
        const kb = sortKey(b.track);
        return ka < kb ? -1 : ka > kb ? 1 : 0;
      })
      .map((e) => e.track);
  }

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

  const ranked = entries.map(({ track, pos }) => ({
    track, distance: pos ? distance(pos) : Infinity, key: undefined as string | undefined,
  }));
  return ranked
    .sort((a, b) => {
      const diff = a.distance - b.distance;
      // Infinity - Infinity is NaN, so unpositioned tracks use the fallback.
      if (Math.abs(diff) > 1e-12) return diff;
      const ka = a.key ??= sortKey(a.track);
      const kb = b.key ??= sortKey(b.track);
      return ka < kb ? -1 : ka > kb ? 1 : 0;
    })
    .map((e) => e.track);
}
