import type { Model, Track } from "../model";

/** Stable playlist / selection-panel order: artist, then title (missing last). */
function sortKey(t: Track | undefined): string {
  if (!t) return "\x7f";
  const artist = (t.artist || "").toLowerCase().trim();
  const title = (t.title || t.filename || "").toLowerCase().trim();
  return artist ? `${artist}\x00${title}` : `\x7f${title}`;
}

/** Selected tracks resolved against the loaded library, in display order. */
export function sortedSelectedTracks(model: Model): Track[] {
  return [...model.selected]
    .map((path) => model.trackByPath(path))
    .filter((track): track is Track => Boolean(track))
    .sort((a, b) => (sortKey(a) < sortKey(b) ? -1 : 1));
}
