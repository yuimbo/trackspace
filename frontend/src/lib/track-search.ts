// ─── Metadata text search ────────────────────────────────────
//
// Cmd+F is hybrid: semantic AllMusicCaps ranking from `/api/search` plus local text
// matching over the library's metadata (title, artist, filename, folder, and
// custom tag names). The metadata is already loaded in the model, so matching
// is instant, covers tracks without AllMusicCaps embeddings, and needs no server work.
//
// Matching is forgiving but predictable: diacritics are folded, common
// lookalike/ligature characters transliterated, punctuation and separators
// treated as word breaks (apostrophes disappear so `dont` matches `don't`), and
// `&` reads as `and`. Every query token must match somewhere — as a whole word
// (best), a word prefix, or a substring — across the track's fields, so a
// multi-word query like `solomun cornflake` combines title and artist matches
// without turning into an OR pile.

import type { Track } from "../model";

export type MetadataField = "title" | "artist" | "filename" | "folder" | "tag";

export interface MetadataHit {
  path: string;
  /** 0–1 relevance, weighted by matched field and match quality. */
  score: number;
  field: MetadataField;
  /** Original field text, for showing the user why the track matched. */
  value: string;
}

/** Characters that do not decompose under NFKD but should read as ASCII. */
const FOLD_CHARS: Record<string, string> = {
  ø: "o",
  æ: "ae",
  œ: "oe",
  ß: "ss",
  ł: "l",
  ŀ: "l",
  đ: "d",
  ð: "d",
  þ: "th",
  ı: "i",
  ħ: "h",
  ŋ: "n",
  ŧ: "t",
  ĸ: "k",
  ſ: "s",
};

const LETTER_OR_DIGIT = /[\p{L}\p{N}]/u;
const APOSTROPHES = new Set(["'", "’", "`", "´"]);

interface NormalizedWithMap {
  text: string;
  /** Original UTF-16 [start, end) span for each normalised character. */
  starts: number[];
  ends: number[];
}

/**
 * Normalise text while remembering where every normalised character came from,
 * so matched substrings can be highlighted correctly in the original text even
 * after diacritic stripping, ligature expansion, and punctuation collapsing.
 */
function normalizeWithMap(input: string): NormalizedWithMap {
  let text = "";
  const starts: number[] = [];
  const ends: number[] = [];

  const push = (chars: string, start: number, end: number): void => {
    for (const ch of chars) {
      text += ch;
      starts.push(start);
      ends.push(end);
    }
  };
  const pushSpace = (start: number, end: number): void => {
    if (text.length && !text.endsWith(" ")) push(" ", start, end);
  };

  let i = 0;
  while (i < input.length) {
    const cp = input.codePointAt(i)!;
    const ch = String.fromCodePoint(cp);
    const start = i;
    const end = i + ch.length;
    i = end;

    // NFKD decomposes diacritics/ligatures/fullwidth; strip marks after lowering
    // so e.g. Turkish İ lowers cleanly to i.
    const decomposed = ch
      .normalize("NFKD")
      .toLowerCase()
      .replace(/\p{M}+/gu, "");
    for (const part of decomposed) {
      if (part === "&") {
        pushSpace(start, end);
        push("and", start, end);
        pushSpace(start, end);
        continue;
      }
      // Apostrophes are elisions, not word breaks: "don't" → "dont".
      if (APOSTROPHES.has(part)) continue;
      const folded = FOLD_CHARS[part] ?? part;
      for (const f of folded) {
        if (LETTER_OR_DIGIT.test(f)) push(f, start, end);
        else pushSpace(start, end);
      }
    }
  }
  while (text.endsWith(" ")) {
    text = text.slice(0, -1);
    starts.pop();
    ends.pop();
  }
  return { text, starts, ends };
}

/**
 * Normalise text for matching: Unicode compatibility decomposition, strip
 * combining marks, lowercase, transliterate common non-decomposing characters,
 * turn `&` into `and`, drop apostrophes, and collapse all other punctuation /
 * separators to single spaces.
 */
export function normalizeSearchText(input: string): string {
  return normalizeWithMap(input).text;
}

/**
 * Original-text spans matching any normalised query token, merged and sorted.
 * Used by the search palette to `<mark>` the substring(s) that matched.
 */
export function findMatchSpans(input: string, query: string): [number, number][] {
  const tokens = queryTokens(query);
  if (!tokens.length || !input) return [];
  const norm = normalizeWithMap(input);
  if (!norm.text) return [];
  const spans: [number, number][] = [];
  for (const token of tokens) {
    let pos = 0;
    while ((pos = norm.text.indexOf(token, pos)) !== -1) {
      const start = norm.starts[pos];
      const end = norm.ends[pos + token.length - 1];
      if (end > start) spans.push([start, end]);
      pos += token.length;
    }
  }
  spans.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const merged: [number, number][] = [];
  for (const span of spans) {
    const prev = merged[merged.length - 1];
    if (prev && span[0] <= prev[1]) {
      if (span[1] > prev[1]) prev[1] = span[1];
    } else {
      merged.push([span[0], span[1]]);
    }
  }
  return merged;
}

/** Split a query into unique normalised substring tokens. */
export function queryTokens(query: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const token of normalizeSearchText(query).split(" ")) {
    if (token && !seen.has(token)) {
      seen.add(token);
      out.push(token);
    }
  }
  return out;
}

interface NormalizedField {
  field: MetadataField;
  weight: number;
  raw: string;
  text: string;
  words: string[];
}

interface CachedFields {
  key: string;
  fields: NormalizedField[];
}

const FIELD_WEIGHTS: Record<MetadataField, number> = {
  title: 1,
  artist: 0.95,
  filename: 0.85,
  folder: 0.65,
  tag: 0.55,
};

const fieldCache = new WeakMap<Track, CachedFields>();

function makeField(
  field: MetadataField,
  raw: string,
  text: string,
): NormalizedField {
  return {
    field,
    weight: FIELD_WEIGHTS[field],
    raw,
    text,
    words: text ? text.split(" ") : [],
  };
}

function trackFields(track: Track): NormalizedField[] {
  const title = track.title ?? "";
  const artist = track.artist ?? "";
  const filename = track.filename ?? "";
  const folder = track.folder ?? "";
  const tagNames = Object.keys(track.tags ?? {});
  const key = [title, artist, filename, folder, tagNames.join("\u001f")].join(
    "\u0000",
  );
  const cached = fieldCache.get(track);
  if (cached && cached.key === key) return cached.fields;

  const stem = filename.replace(/\.[^.]+$/, "");
  const fields: NormalizedField[] = [
    makeField("title", title, normalizeSearchText(title)),
    makeField("artist", artist, normalizeSearchText(artist)),
    makeField("filename", filename, normalizeSearchText(stem)),
    makeField("folder", folder, normalizeSearchText(folder)),
    makeField("tag", tagNames.join(" "), normalizeSearchText(tagNames.join(" "))),
  ].filter((f) => f.text.length > 0);
  fieldCache.set(track, { key, fields });
  return fields;
}

/** Match quality of one normalised token against one field, 0 when absent. */
function tokenMatch(text: string, words: string[], token: string): number {
  if (words.includes(token)) return 1;
  if (words.some((w) => w.startsWith(token))) return 0.9;
  if (text.includes(token)) return 0.75;
  return 0;
}

/**
 * Rank *tracks* by metadata text match to *query*.
 *
 * All query tokens must match somewhere in the track; the score averages each
 * token's best weighted field match and adds a small full-phrase bonus when
 * the whole normalised query appears contiguously in one field. Ties keep path
 * order, so results stay deterministic.
 */
export function searchTracksByMetadata(
  tracks: readonly Track[],
  query: string,
  limit: number,
): MetadataHit[] {
  const tokens = queryTokens(query);
  if (!tokens.length || limit <= 0) return [];
  const phrase = normalizeSearchText(query);

  const hits: MetadataHit[] = [];
  for (const track of tracks) {
    const fields = trackFields(track);
    if (!fields.length) continue;
    let total = 0;
    let bestField: NormalizedField | null = null;
    let bestScore = 0;
    let matchedAll = true;

    for (const token of tokens) {
      let tokenBest = 0;
      let tokenField: NormalizedField | null = null;
      for (const field of fields) {
        const score = tokenMatch(field.text, field.words, token) * field.weight;
        if (score > tokenBest) {
          tokenBest = score;
          tokenField = field;
        }
      }
      if (tokenBest <= 0 || !tokenField) {
        matchedAll = false;
        break;
      }
      total += tokenBest;
      if (tokenBest > bestScore) {
        bestScore = tokenBest;
        bestField = tokenField;
      }
    }
    if (!matchedAll || !bestField) continue;

    let score = total / tokens.length;
    // Whole phrase contiguous in a field: prefer it over scattered token hits.
    if (phrase) {
      const phraseField = fields.find((f) => f.text.includes(phrase));
      if (phraseField) {
        score = Math.min(1, score + 0.06 * phraseField.weight);
        if (phraseField.weight * 0.9 > bestScore) {
          bestField = phraseField;
          bestScore = phraseField.weight * 0.9;
        }
      }
    }
    hits.push({
      path: track.path,
      score: Math.min(1, score),
      field: bestField.field,
      value: bestField.raw,
    });
  }

  hits.sort((a, b) => b.score - a.score || (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  return hits.slice(0, limit);
}
