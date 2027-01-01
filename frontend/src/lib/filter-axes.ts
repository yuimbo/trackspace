// ─── Filter axes ─────────────────────────────────────────────
//
// Single source of truth for the audio-feature axes that can be filtered in the
// view-modifier stack: their domain, control affordance, defaults, and the
// effective-value readouts rendered on chips and sliders.
//
// The stored range is always a normalised [0, 1] pair. Linear axes use the
// domain endpoints directly; Key is a circular topology (12 keys around the
// circle of fifths) where [lo, hi] is the clockwise arc from lo to hi (lo > hi
// wraps through 0); Mode is categorical (Minor = 0, Major = 1).

import { BPM_HI, BPM_LO, CAMELOT_KEY_NAMES } from "./lenses";

export const FILTER_AXIS_IDS = [
  "tempo",
  "key",
  "mode",
  "energy",
  "danceability",
] as const;

export type FilterAxisId = (typeof FILTER_AXIS_IDS)[number];

/** Delay (and fade duration) before a filter adjusted to its full/null range is dropped. */
export const NULL_FILTER_GRACE_MS = 1500;

export type FilterAxisKind = "range" | "circular" | "categorical";

/** Visual "all keys" range for the combined Key widget (12 key positions). */
export const ALL_KEYS_RANGE: readonly [number, number] = [0, 11 / 12];

export interface FilterAxisOption {
  value: number;
  label: string;
}

export interface FilterAxisDef {
  id: FilterAxisId;
  label: string;
  /** One-line explanation used in the add-filter picker. */
  hint: string;
  kind: FilterAxisKind;
  /** Initial range when the axis is added from the add-filter control. */
  defaultRange: readonly [number, number];
  /** Categorical options (Mode: Minor / Major). */
  options?: readonly FilterAxisOption[];
  /** Effective-value readout for a scalar value on this axis. */
  formatValue(value: number): string;
  /** Effective-value readout for the active filter range. */
  formatRange(range: [number, number]): string;
}

const MINOR = 0;
const MAJOR = 1;

/** Convert a normalised tempo value to BPM (BPM_LO–BPM_HI scale). */
export function bpmAt(norm: number): number {
  return Math.round(BPM_LO + clamp01(norm) * (BPM_HI - BPM_LO));
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

/** Key wheel index 0–11 for a normalised circle-of-fifths turn; C sits at 6. */
export function keyIndexAt(turns: number): number {
  const i = Math.round(turns * 12);
  return ((i % 12) + 12) % 12;
}

/** Major key name at a normalised turn around the circle of fifths. */
export function keyNameAt(turns: number): string {
  return CAMELOT_KEY_NAMES[(keyIndexAt(turns) - 6 + 12) % 12];
}

/** Selected key-wheel indices, clockwise from lo to hi (wrapping when lo > hi). */
export function keyIndicesInRange(range: [number, number]): number[] {
  const lo = keyIndexAt(range[0]);
  const hi = keyIndexAt(range[1]);
  const out: number[] = [];
  if (lo <= hi) {
    for (let i = lo; i <= hi; i++) out.push(i);
  } else {
    for (let i = lo; i < 12; i++) out.push(i);
    for (let i = 0; i <= hi; i++) out.push(i);
  }
  return out;
}

/** Selected key names in circle-of-fifths order. */
export function keyNamesInRange(range: [number, number]): string[] {
  return keyIndicesInRange(range).map(
    (i) => CAMELOT_KEY_NAMES[(i - 6 + 12) % 12],
  );
}

const KNOWN_IDS = new Set<string>(FILTER_AXIS_IDS);

export function isFilterAxisId(id: string): id is FilterAxisId {
  return KNOWN_IDS.has(id);
}

function percentRange(range: [number, number]): string {
  const lo = Math.round(clamp01(range[0]) * 100);
  const hi = Math.round(clamp01(range[1]) * 100);
  return `${lo}–${hi}%`;
}

function formatKeyRange(range: [number, number]): string {
  if (isFullFilterRange(range, "key")) return "All keys";
  const names = keyNamesInRange(range);
  if (names.length === 0) return "No keys";
  if (names.length === 1) return names[0];
  return `${names[0]}–${names[names.length - 1]}`;
}

const AXIS_DEFS: Record<FilterAxisId, FilterAxisDef> = {
  tempo: {
    id: "tempo",
    label: "Tempo",
    hint: `Tempo in BPM (${Math.round(BPM_LO)}–${Math.round(BPM_HI)})`,
    kind: "range",
    defaultRange: [0.2, 0.8],
    formatValue: (v) => `${bpmAt(v)} BPM`,
    formatRange: (r) => {
      const lo = bpmAt(r[0]);
      const hi = bpmAt(r[1]);
      return lo === hi ? `${lo} BPM` : `${lo}–${hi} BPM`;
    },
  },
  key: {
    id: "key",
    label: "Key",
    hint: "Key range + major/minor mode on the circle of fifths",
    kind: "circular",
    defaultRange: [0.5, 0.75],
    formatValue: (v) => keyNameAt(v),
    formatRange: formatKeyRange,
  },
  mode: {
    id: "mode",
    label: "Mode",
    hint: "Major or minor mode",
    kind: "categorical",
    defaultRange: [MAJOR, MAJOR],
    options: [
      { value: MINOR, label: "Minor" },
      { value: MAJOR, label: "Major" },
    ],
    formatValue: (v) => (v >= 0.5 ? "Major" : "Minor"),
    formatRange: (r) => {
      const opts = AXIS_DEFS.mode.options!;
      const selected = opts.filter((o) => r[0] <= o.value && o.value <= r[1]);
      if (selected.length === opts.length) return "Major + Minor";
      if (selected.length === 0) return "No mode";
      return selected.map((o) => o.label).join(" + ");
    },
  },
  energy: {
    id: "energy",
    label: "Energy",
    hint: "Energy (0–1)",
    kind: "range",
    defaultRange: [0.2, 0.8],
    formatValue: (v) => clamp01(v).toFixed(2),
    formatRange: (r) => {
      const lo = clamp01(r[0]).toFixed(2);
      const hi = clamp01(r[1]).toFixed(2);
      return lo === hi ? lo : `${lo}–${hi}`;
    },
  },
  danceability: {
    id: "danceability",
    label: "Dance",
    hint: "Danceability (0–1)",
    kind: "range",
    defaultRange: [0.2, 0.8],
    formatValue: (v) => clamp01(v).toFixed(2),
    formatRange: (r) => {
      const lo = clamp01(r[0]).toFixed(2);
      const hi = clamp01(r[1]).toFixed(2);
      return lo === hi ? lo : `${lo}–${hi}`;
    },
  },
};

export function filterAxisDef(id: string | undefined): FilterAxisDef | undefined {
  if (!id || !isFilterAxisId(id)) return undefined;
  return AXIS_DEFS[id];
}

/** Picker entries for every addable filter type (Mode is folded into Key). */
export function filterAxisOptions(): { id: string; label: string; hint: string }[] {
  return FILTER_AXIS_IDS.filter((id) => id !== "mode").map((id) => {
    const def = AXIS_DEFS[id];
    return { id, label: def.label, hint: def.hint };
  });
}

/** Initial range when *id* is added from the add-filter control. */
export function defaultFilterRange(id: string): [number, number] {
  const def = filterAxisDef(id);
  if (!def) return [0.2, 0.8];
  return [def.defaultRange[0], def.defaultRange[1]];
}

/**
 * True when *range* keeps every value of *axis*. Linear axes keep everything
 * over [0, 1]; Key is full when all 12 key positions are selected (including
 * the exact [0, 1] identity range).
 */
export function isFullFilterRange(
  range: [number, number],
  axis?: string,
): boolean {
  if (range[0] <= 0 && range[1] >= 1) return true;
  const def = filterAxisDef(axis);
  if (def?.kind === "circular") return keyIndicesInRange(range).length >= 12;
  return false;
}

/** True when a track's *value* falls inside *axis*'s active *range*. */
export function passesFilterRange(
  axis: string,
  range: [number, number],
  value: number,
): boolean {
  const def = filterAxisDef(axis);
  if (!def) return true;
  if (def.kind === "circular") {
    const selected = new Set(keyIndicesInRange(range));
    return selected.has(keyIndexAt(value));
  }
  return value >= range[0] && value <= range[1];
}

/** Effective readout for *axis* and its normalised *range*. */
export function formatFilterRange(
  axis: string,
  range: [number, number],
): string {
  return filterAxisDef(axis)?.formatRange(range) ?? percentRange(range);
}

/** Effective readout for a single scalar value on *axis*. */
export function formatFilterValue(axis: string, value: number): string {
  const def = filterAxisDef(axis);
  if (!def) return `${Math.round(clamp01(value) * 100)}%`;
  return def.formatValue(value);
}
