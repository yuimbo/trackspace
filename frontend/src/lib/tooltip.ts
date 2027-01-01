// ─── Hover preview + Inspector card ──────────────────────────
//
// The hover card is only a lightweight preview: title/artist plus the audition
// seekbar. Everything richer — placement, features, nearest / anti-track
// exploration and AllMusicCaps descriptions — belongs to the right-panel
// inspector for the selected track.
//
// `buildTooltip` (kept as the rich model builder) and `renderTooltip` render the
// inspector; `buildHoverPreview`/`renderHoverPreview` render the simple hover
// preview. Pure builders keep both unit-testable; the canvas/inspector views stay
// free of layout logic.

import {
  type HoverTarget,
  type Model,
  type PreviewSection,
  type Track,
  type TrackAudioFeatures,
  type TrackStructure,
  LIBROSA_FEATURE_AXIS_IDS,
} from "../model";
import { clusterColor, dirTagColors, keyColor, tempoColor } from "./colors";
import {
  chip as buildChip,
  chipIcon,
  type ChipIcon,
  type ChipParts,
} from "./chip";
import {
  COLOR_MODES,
  COLOR_MODE_LABELS,
  trackKey,
  trackBpm,
  trackTempoNorm,
  type ColorMode,
} from "./lenses";
import {
  bloomFolderLevels,
  bloomKeySteps,
  bloomRangeLabel,
  bloomTempoPct,
  folderAncestor,
} from "./bloom";
import { clamp, clamp01 } from "./util";
import { displayFolderPath } from "./path-presenter";
import { el } from "./dom";
import { hotkeyLabel } from "../hotkeys";
import {
  formatTimestamp,
  nearestStructureSection,
  structureMarkers,
  type StructureMarker,
} from "./structure";

/** Height of one similar-track row in the virtual list (matches CSS). */
export const SIMILAR_RESULT_ROW_HEIGHT = 38;
/** Rows rendered around the similar-results viewport. */
const SIMILAR_RESULT_OVERSCAN = 4;
/** Similar-results viewport height in rows (matches the CSS max-height). */
export const SIMILAR_RESULT_VIEWPORT_ROWS = 8;

/** One stat row: a 0–1 bar (or a chip for categorical stats) plus its readout. */
export interface TooltipBar {
  label: string;
  value: number;
  readout: string;
  /** Categorical stat (key): render a chip, not a magnitude bar. */
  chip?: boolean;
  /** Fill for a categorical chip (the feature-lens colour); omitted = neutral. */
  color?: string;
  /** Navigation target when the row is a key/BPM stat (hover glows + S/H act on it). */
  target?: HoverTarget;
  /** Provenance for competing estimates, shown on hover (newline-separated). */
  info?: string;
}

export interface TooltipGenre {
  /** Cluster label, or ``null`` when the track has no cluster assignment. */
  name: string | null;
  /** Swatch colour, or ``null`` when there is no cluster. */
  color: string | null;
  /** Hover target for the cluster name (``null`` when unassigned). */
  target: HoverTarget | null;
}

/** One ranked neighbour: the raw path plus the similarity score. */
export interface TooltipResult {
  path: string;
  score: number;
}

/**
 * The preview seekbar: the auditioned track's timeline. ``time``/``duration`` are
 * seconds, so the fill and playhead show how far playback has run and the readout
 * pairs the current position with the total; ``markers`` place the cached structure
 * sections along the same timeline. ``playing`` is false when the track is not the one
 * currently auditioning, which renders the inactive state.
 */
export interface TooltipSeek {
  time: number;
  duration: number;
  playing: boolean;
  /** True while the audition is still loading/buffering audio. */
  buffering: boolean;
  markers: StructureMarker[];
  /** Normalised RMS amplitudes across the track (empty when unavailable). */
  waveform: number[];
}

/** One zero-shot phrase AllMusicCaps ranked for the track (a phrase bank candidate). */
export interface DescribeResult {
  text: string;
  /** Facet the phrase belongs to (Genre / Mood / … / Library / Custom). */
  facet: string;
  score: number;
  /** Best-matching segment centre as a fraction of track duration, or null when pooled. */
  section?: number | null;
  /** Cosine excess over the track's nearest neighbours, when neighbour data exists. */
  contrast?: number | null;
}

/** One semantic coordinate: where the track sits on a contrastive axis. */
export interface CoordinateResult {
  /** Axis label, e.g. ``dark <-> bright``. */
  axis: string;
  pos: string;
  neg: string;
  /** Pole the track leans to (percentile ≥ 50 % → ``pos``). */
  pole: string;
  z: number;
  /** Reference-distribution percentile, 0–1. */
  percentile: number;
  /** Axis reliability (|Cohen's d| of the best genre contrast), used to weight it. */
  reliability: number;
  /** Best-matching segment centre as a fraction, or null when pooled/structural. */
  section?: number | null;
}

/** Describe state, loaded when a track is selected. */
export interface DescribeState {
  /** Track the results belong to, so a stale fetch never shows on another card. */
  path: string;
  busy: boolean;
  message: string | null;
  results: DescribeResult[];
  coordinates: CoordinateResult[];
}

/** An empty describe state for *path* (busy while the fetch is in flight). */
export function emptyDescribe(path: string, busy = false): DescribeState {
  return { path, busy, message: null, results: [], coordinates: [] };
}

/** One track-specific suggested steer direction. */
export interface SteerSuggestion {
  id: string;
  label: string;
  toward: string;
  away: string | null;
}

/** One ranked result of a steered query. */
export interface SteerResult {
  path: string;
  score: number;
  section?: number | null;
}

/** Directional-search state for the selected track. */
export interface SteerState {
  path: string;
  toward: string;
  away: string | null;
  alpha: number;
  busy: boolean;
  message: string | null;
  suggestions: SteerSuggestion[];
  results: SteerResult[];
}

export const DEFAULT_STEER_ALPHA = 0.5;

export function emptySteer(path: string): SteerState {
  return {
    path,
    toward: "",
    away: null,
    alpha: DEFAULT_STEER_ALPHA,
    busy: false,
    message: null,
    suggestions: [],
    results: [],
  };
}

/** Identity of the describe payload, so the panel rebuilds only when it changes. */
export function describeKey(describe: DescribeState): string {
  return [
    describe.path,
    describe.busy ? "busy" : "",
    describe.message ?? "",
    describe.results
      .map(
        (r) =>
          `${r.facet}:${r.text}:${r.score}:${r.section ?? ""}:${r.contrast ?? ""}`,
      )
      .join("|"),
    describe.coordinates
      .map((c) => `${c.axis}:${c.pole}:${c.percentile}:${c.section ?? ""}`)
      .join("|"),
  ].join("\u0001");
}

/** Interactive inspector state, present for the selected track. */
export interface InspectState {
  /** The inspected track. */
  path: string;
  busy: boolean;
  message: string | null;
  /** Which ranking produced ``results`` (``far`` = anti-track). */
  mode: "near" | "far" | null;
  results: TooltipResult[];
  /**
   * Neighbourhood slider, 0–100 %. 100 = the whole library is visible; lowering
   * it hides everything but the closest *proximity*% of the ranked library and
   * re-homes the view as it narrows. Excluded from the re-render key so a drag
   * does not rebuild the slider under the pointer.
   */
  proximity: number;
  /** Zero-shot descriptions + semantic coordinates, loaded on selection. */
  describe: DescribeState;
  /** True while the next page of similar results is loading. */
  loadingMore?: boolean;
  /** True while more pages of similar results remain on the server. */
  hasMore?: boolean;
  /** Directional semantic steering state + track-specific suggestions. */
  steer?: SteerState;
}


export interface TooltipCard {
  /** Identity of every rendered input; the canvas re-renders only when it changes. */
  key: string;
  /** Identity of just the seekbar (metadata / preview state), updated in place. */
  seekKey: string;
  path: string;
  folder: string;
  /** Icon colour stops: one solid colour, or a parent→own gradient when nested. */
  folderColors: string[];
  /** Hover target for the folder tag (the track's folder). */
  folderTarget: HoverTarget;
  /** Bold primary line: the title, falling back to the filename. */
  title: string;
  /** Secondary artist line, or ``null`` when the track has no artist metadata. */
  artist: string | null;
  /** The preview seekbar: always rendered, active only while auditioning. */
  seek: TooltipSeek;
  /** Cached structure bookmarks, used to name description segment locations. */
  structure: TrackStructure | null;
  /** True while the selected track's preview is actually playing. */
  previewPlaying: boolean;
  genre: TooltipGenre | null;
  features: TooltipBar[];
  /** Section currently auditioned by the hover preview (highlighted chip). */
  activeSection: PreviewSection | null;
  /** Pinned inspect card; ``null`` for the plain hover card. */
  inspect: InspectState | null;
  /** ``inspect.results`` resolved against the loaded library for display. */
  results: ResultRow[];
  /** ``inspect.steer.results`` resolved against the loaded library. */
  steerResults: ResultRow[];
}

/** A ranked neighbour resolved against the loaded library for display. */
export interface ResultRow {
  path: string;
  title: string;
  folder: string;
  /** Raw folder path (for the "same folder" jump target). */
  folderPath: string;
  score: number;
  /** Current cluster assignment, when the track has one. */
  clusterId?: number;
  clusterName?: string;
  clusterColor?: string;
}

/** One colour-mode category readout on the hover card. */
export interface HoverCategory {
  /** Stable colour-mode id. */
  mode: ColorMode;
  /** Short category caption. */
  label: string;
  /** Class value at the mode's own bloom range. */
  value: string;
  /** Dot colour stops (empty = neutral). */
  colors: string[];
  splitValue?: boolean;
  /** Range meaning when the range widens the class; null at exact. */
  range: string | null;
}

/**
 * Folder bloom value: a climbed ancestor keeps a trailing ellipsis instead of a
 * separate "+N parent directories" range label, so the swallowed subfolders read
 * as part of the path.
 */
function folderBloomValue(prefix: string, levels: number): string {
  const shown = displayFolderPath(prefix);
  return levels > 0 ? `${shown}/…` : shown;
}

/** Every colour-mode category for *track*, each at its own bloom range. */
function hoverCategories(track: Track, m: Model): HoverCategory[] {
  return COLOR_MODES.map((mode) => {
    const label = COLOR_MODE_LABELS[mode];
    const range = m.bloomRange(mode);
    switch (mode) {
      case "folder": {
        const levels = bloomFolderLevels(range);
        const prefix = folderAncestor(track.folder ?? "", levels);
        return {
          mode,
          label,
          value: folderBloomValue(prefix, levels),
          colors: dirTagColors(prefix),
          range: null,
        };
      }
      case "head": {
        const levels = bloomFolderLevels(range);
        const predicted = m.folderPredictions.get(track.path);
        if (predicted === undefined) {
          return { mode, label, value: "—", colors: [], range: null };
        }
        const prefix = folderAncestor(predicted, levels);
        return {
          mode,
          label,
          value: folderBloomValue(prefix, levels),
          colors: dirTagColors(prefix),
          range: null,
        };
      }
      case "cluster": {
        const cid = m.clusterAssignments.get(track.path);
        if (cid === undefined) {
          return { mode, label, value: "Unclustered", colors: [], range: null };
        }
        return {
          mode,
          label,
          value: m.clusterNames.get(cid) ?? `Cluster ${cid}`,
          colors: [clusterColor(cid, m.clusterResolution)],
          splitValue: true,
          range: null,
        };
      }
      case "tempo": {
        const bpm = trackBpm(track);
        const tnorm = trackTempoNorm(track);
        const hasBpm = bpm != null && Number.isFinite(bpm);
        return {
          mode,
          label,
          value: hasBpm ? `${Math.round(bpm)} BPM` : "—",
          colors: tnorm != null ? [tempoColor(tnorm)] : [],
          range:
            hasBpm && bloomTempoPct(range) > 0
              ? bloomRangeLabel(mode, range)
              : null,
        };
      }
      case "key": {
        const { name, geometry } = trackKey(track);
        return {
          mode,
          label,
          value: name || "—",
          colors: geometry ? [keyColor(geometry.key, geometry.mode)] : [],
          range: name && bloomKeySteps(range) > 0 ? bloomRangeLabel(mode, range) : null,
        };
      }
    }
  });
}

/** The lightweight hover preview: identity, all colour-mode categories, and the audition timeline. */
export interface HoverPreviewCard {
  /** Identity of every rendered input; the canvas re-renders only when it changes. */
  key: string;
  /** Identity of just the seekbar (structure / preview state), updated in place. */
  seekKey: string;
  path: string;
  title: string;
  artist: string | null;
  /** The hovered track's class in every colour mode. */
  categories: HoverCategory[];
  seek: TooltipSeek;
  activeSection: PreviewSection | null;
}

/** Build the simple hover preview for a track. */
export function buildHoverPreview(track: Track, m: Model): HoverPreviewCard {
  const structure = m.trackStructure.get(track.path);
  const auditioning = m.previewTrackPath === track.path;
  const activeSection = auditioning ? m.previewSection : null;
  const structureDuration = structure?.duration ?? 0;
  const timeline =
    structureDuration > 0 ? structureDuration : auditioning ? m.previewDuration : 0;
  const playing = auditioning && timeline > 0;
  const buffering = auditioning && m.previewBuffering;
  const seek: TooltipSeek = {
    time: playing ? m.previewTime : 0,
    duration: timeline,
    playing,
    buffering,
    markers: structureMarkers(structure, timeline),
    waveform: structure?.waveform ?? [],
  };
  const artist = (track.artist || "").trim() || null;
  const title = (track.title || "").trim() || track.filename;
  const categories = hoverCategories(track, m);
  return {
    key: [
      track.path,
      track.filename,
      track.artist,
      track.title,
      categories
        .map((c) => `${c.mode}:${c.value}:${c.range ?? ""}:${c.colors.join(",")}`)
        .join("|"),
    ].join("\u0001"),
    seekKey: [
      structure ? JSON.stringify(structure) : "",
      activeSection ?? "",
      `${seek.duration}:${seek.playing ? "play" : ""}:${seek.buffering ? "buffer" : ""}`,
    ].join("\u0001"),
    path: track.path,
    title,
    artist,
    categories,
    seek,
    activeSection,
  };
}

/** Competing key estimates (label · source), excluding the canonical value. */
function alternateKeys(track: Track, canonical: string): string[] {
  const lines: string[] = [];
  const add = (name: string | null | undefined, source: string) => {
    if (!name || name === canonical) return;
    const line = `${name} · ${source}`;
    if (!lines.includes(line)) lines.push(line);
  };
  add(track.embedded_key, "File tag");
  add(
    track.predicted_key,
    track.key_fused ? "Multi-excerpt model" : "Library model",
  );
  add(track.musical_key, "Audio estimate");
  add(track.catalogue_key, "ReccoBeats");
  return lines;
}

/** Competing tempo estimates, excluding the canonical value. */
function alternateTempos(track: Track, canonical: number): string[] {
  const lines: string[] = [];
  const add = (bpm: number | null | undefined, source: string) => {
    if (bpm == null || !Number.isFinite(bpm)) return;
    if (Math.round(bpm) === Math.round(canonical)) return;
    lines.push(`${Number(bpm.toFixed(2))} BPM · ${source}`);
  };
  add(track.bpm, "Audio estimate");
  add(track.embedded_bpm, "File tag");
  add(track.fused_bpm, "Multi-excerpt estimate");
  add(track.catalogue_bpm, "ReccoBeats");
  return lines;
}

function audioFeatureRows(track: Track, m: Model): TooltipBar[] {
  const row = track.audio_features;
  const rows: TooltipBar[] = [];
  for (const k of LIBROSA_FEATURE_AXIS_IDS) {
    // Mode is folded into the Key chip: ``musical_key`` already carries the
    // major/minor suffix ("Am" = minor, "A" = major), so a 0/1 bar would only
    // repeat it. It stays a canvas axis / filter, just not a tooltip row.
    if (k === "mode") continue;
    // Key and BPM are labels, not 0–1 magnitudes, so they render as chips.
    // The chip's ``value`` is unused.
    if (k === "key") {
      const { name, geometry } = trackKey(track);
      if (!name) continue;
      const others = alternateKeys(track, name);
      rows.push({
        label: m.axisDisplayName(k),
        value: 0,
        readout: name,
        chip: true,
        color: geometry ? keyColor(geometry.key, geometry.mode) : undefined,
        target: { kind: "key", value: name },
        ...(others.length
          ? { info: `Other key estimates:\n${others.join("\n")}` }
          : {}),
      });
      continue;
    }
    // Tempo is a BPM chip or nothing: the normalised 0–1 value is not a useful
    // standalone bar, so there is no bar fallback when BPM is unknown.
    if (k === "tempo") {
      const bpm = trackBpm(track);
      if (bpm == null) continue;
      const tnorm = trackTempoNorm(track);
      const others = alternateTempos(track, bpm);
      const source = track.tempo_source && {
        audio: "Audio estimate", catalogue: "ReccoBeats",
        sections: "Multi-excerpt estimate", tag: "File tag", ranked: "Tempo ranking model",
      }[track.tempo_source];
      const details = source ? [`${Number(bpm.toFixed(2))} BPM · ${source}`] : [];
      if (others.length) details.push("Other tempo estimates:", ...others);
      rows.push({
        label: m.axisDisplayName(k),
        value: 0,
        readout: `${Math.round(bpm)} BPM`,
        chip: true,
        color: tnorm != null ? tempoColor(tnorm) : undefined,
        target: { kind: "bpm", value: bpm },
        ...(details.length ? { info: details.join("\n") } : {}),
      });
      continue;
    }
    const fromAudio = row ? row[k as keyof TrackAudioFeatures] : undefined;
    if (typeof fromAudio !== "number" || !Number.isFinite(fromAudio)) continue;
    rows.push({
      label: m.axisDisplayName(k),
      value: clamp01(fromAudio),
      readout: fromAudio.toFixed(2),
    });
  }
  return rows;
}

/**
 * Build the tooltip card for a track. Pure over the model so it can be asserted
 * in tests; the canvas only renders the result. *inspect* is passed while the card
 * is set and turns the navigate/results sections on.
 */
export function buildTooltip(
  track: Track,
  m: Model,
  inspect: InspectState | null = null,
): TooltipCard {
  const folderPath = track.folder || "";
  const folder = displayFolderPath(folderPath);
  // Metadata is optional: with no artist and no title the card collapses to a
  // single filename line instead of an empty header.
  const artist = (track.artist || "").trim() || null;
  const title = (track.title || "").trim() || track.filename;

  const structure = m.trackStructure.get(track.path);
  const auditioning = m.previewTrackPath === track.path;
  const activeSection = auditioning ? m.previewSection : null;
  // The timeline is always rendered: its length is the probed structure duration,
  // falling back to the audio element's own duration while the fetch is in flight — but
  // only for the track being auditioned, since a non-auditioned track has no length of
  // its own. Without a duration the seekbar renders as an empty, inactive track.
  const structureDuration = structure?.duration ?? 0;
  const timeline =
    structureDuration > 0 ? structureDuration : auditioning ? m.previewDuration : 0;
  const playing = auditioning && timeline > 0;
  const buffering = auditioning && m.previewBuffering;
  const previewPlaying = auditioning && m.previewPlaying;
  const seek: TooltipSeek = {
    time: playing ? m.previewTime : 0,
    duration: timeline,
    playing,
    buffering,
    markers: structureMarkers(structure, timeline),
    waveform: structure?.waveform ?? [],
  };

  const cid = m.clusterAssignments.get(track.path);
  const genre: TooltipGenre | null =
    cid === undefined
      ? null
      : {
          name: m.clusterNames.get(cid) || `Cluster ${cid}`,
          color: clusterColor(cid, m.clusterResolution),
          target: { kind: "cluster", id: cid },
        };

  const features = audioFeatureRows(track, m);
  // Descriptions are fetched per track: if a response for another track lands
  // after another track was selected, drop it rather than label this track with it.
  const effectiveInspect: InspectState | null =
    inspect && inspect.describe.path !== track.path
      ? { ...inspect, describe: emptyDescribe(track.path) }
      : inspect;
  const results = effectiveInspect
    ? effectiveInspect.results.map((r) => resolveResult(r, m))
    : [];
  const steerResults = effectiveInspect?.steer
    ? effectiveInspect.steer.results.map((r) => resolveResult(r, m))
    : [];

  const structureKey = structure
    ? [
        structure.intro_start ?? "",
        structure.intro_end ?? "",
        structure.peak_start ?? "",
        structure.peak_end ?? "",
        structure.break_start ?? "",
        structure.break_end ?? "",
        structure.duration ?? "",
      ].join(",")
    : "";
  const key = [
    track.path,
    track.filename,
    track.artist,
    track.title,
    track.folder ?? "",
    structureKey,
    features
      .map((f) => `${f.label}:${f.readout}:${f.value}:${f.info ?? ""}`)
      .join("|"),
    cid ?? "",
    m.clusterResolution,
    m.clusterRevision ?? "",
    effectiveInspect ? inspectKey(effectiveInspect) : "",
    effectiveInspect?.steer ? steerKey(effectiveInspect.steer) : "",
    previewPlaying ? "playing" : "paused",
  ].join("\u0001");
  // Preview metadata and structure land after the card first appears; keep them
  // out of the whole-card key so only the seekbar updates in place (no flicker).
  const seekKey = [
    structure ? JSON.stringify(structure) : "",
    activeSection ?? "",
    `${seek.duration}:${seek.playing ? "play" : ""}:${seek.buffering ? "buffer" : ""}`,
  ].join("\u0001");

  return {
    key,
    seekKey,
    path: track.path,
    folder,
    folderColors: dirTagColors(folderPath),
    folderTarget: { kind: "folder", prefix: track.folder ?? "" },
    title,
    artist,
    seek,
    structure: structure ?? null,
    genre,
    features,
    activeSection,
    previewPlaying,
    inspect: effectiveInspect,
    results,
    steerResults,
  };
}

/** Resolve one ranked neighbour against the loaded library for display. */
function resolveResult(result: TooltipResult, m: Model): ResultRow {
  const t = m.trackByPath(result.path);
  const ar = (t?.artist || "").trim();
  const ti = (t?.title || "").trim();
  const cid = m.clusterAssignments.get(result.path);
  return {
    path: result.path,
    title: ar && ti ? `${ar} — ${ti}` : ti || ar || t?.filename || result.path,
    folder: displayFolderPath(t?.folder ?? ""),
    folderPath: t?.folder ?? "",
    score: result.score,
    ...(cid !== undefined
      ? {
          clusterId: cid,
          clusterName: m.clusterNames.get(cid) || `Cluster ${cid}`,
          clusterColor: clusterColor(cid, m.clusterResolution),
        }
      : {}),
  };
}

/** Identity of the inspect state, so the card re-renders when a ranking lands.
 *
 * ``proximity`` is deliberately absent: the slider updates it live, and rebuilding
 * the card mid-drag would replace the input under the pointer.
 */
function inspectKey(inspect: InspectState): string {
  return [
    inspect.path,
    inspect.busy ? "busy" : "",
    inspect.message ?? "",
    inspect.mode ?? "",
    inspect.results.map((r) => `${r.path}:${r.score}`).join("|"),
    describeKey(inspect.describe),
    inspect.steer ? steerKey(inspect.steer) : "",
  ].join("\u0001");
}

/** Identity of the steering interaction state.
 *
 * ``toward`` / ``away`` / ``alpha`` are deliberately excluded so typing in the
 * direction input or dragging the strength slider does not rebuild the card
 * under the pointer; busy/results/suggestions changes do.
 */
function steerKey(steer: SteerState): string {
  return [
    steer.busy ? "busy" : "",
    steer.message ?? "",
    steer.suggestions
      .map((s) => `${s.id}:${s.label}:${s.toward}:${s.away ?? ""}`)
      .join("|"),
    steer.results.map((r) => `${r.path}:${r.score}`).join("|"),
  ].join("\u0001");
}

/* ── DOM rendering ─────────────────────────────────────────── */

/**
 * Mark an element as a navigation target: the canvas reads `data-hover-target` to
 * glow matching dots, and S/H act on it exactly as they do for a sidebar row.
 */
function markTarget(el: HTMLElement, target: HoverTarget): HTMLElement {
  el.classList.add("tt-target");
  el.dataset.hoverTarget = JSON.stringify(target);
  return el;
}

/** A chip that is also a navigation target (hover glows + S/H act on it). */
interface TooltipChipParts extends ChipParts {
  target?: HoverTarget | null;
}

/**
 * The one chip in the card, built on the shared `chip`. Every pill — the
 * folder/cluster location tags, the tempo/key stats, and the structure sections —
 * shares its geometry, fill, and contrast rule.
 */
function chip(parts: TooltipChipParts): HTMLElement {
  const node = buildChip(parts);
  if (parts.target) markTarget(node, parts.target);
  return node;
}

/**
 * Split a folder path into whole parent folder segments and an emphasised leaf
 * name. A direct block's trailing "/…" bloom suffix is kept outside the leaf, so
 * the leaf folder name stays the primary, always-visible part of the path.
 */
function renderFolderValue(node: HTMLElement, label: string): void {
  const value = node.querySelector<HTMLElement>(".chip-value");
  if (!value) return;
  const bloom = label.endsWith("/…");
  const path = bloom ? label.slice(0, -2) : label;
  const parts = path.split("/");
  const leaf = parts.pop() ?? "";
  value.classList.add("folder-path");
  value.replaceChildren();
  if (parts.length) {
    const prefix = el("span", "folder-path-prefix");
    const ellipsis = el("span", "folder-path-ellipsis");
    ellipsis.hidden = true;
    prefix.appendChild(ellipsis);
    for (const part of parts) {
      prefix.appendChild(el("span", "folder-path-segment", `${part}/`));
    }
    value.appendChild(prefix);
  }
  value.appendChild(el("span", "folder-path-leaf", leaf));
  if (bloom) value.appendChild(el("span", "folder-path-bloom", "/…"));
}

const folderPathObservers = new WeakMap<HTMLElement, ResizeObserver>();

/**
 * Shed whole leading parent folders (never part of a folder name) until the
 * path fits its field, prepending one ellipsis when anything was hidden.
 */
function fitFolderPath(value: HTMLElement): void {
  const segments = [
    ...value.querySelectorAll<HTMLElement>(".folder-path-segment"),
  ];
  const ellipsis = value.querySelector<HTMLElement>(".folder-path-ellipsis");
  const container = value.closest<HTMLElement>(
    ".tt-cat-col, .tt-cats, .tt-head-meta, .tt-stat-chips",
  );
  if (!segments.length || !ellipsis || !container) return;
  const reset = (): void => {
    for (const seg of segments) seg.hidden = false;
    ellipsis.hidden = true;
    ellipsis.textContent = "";
  };
  const available = container.clientWidth;
  if (available <= 0) {
    reset();
    return;
  }
  const chip = value.closest<HTMLElement>(".chip");
  const badge = chip?.querySelector<HTMLElement>(".chip-icon-badge");
  let overhead = 0;
  if (chip && badge) {
    const style = getComputedStyle(chip);
    const gap = parseFloat(style.columnGap || style.gap || "0") || 0;
    overhead = badge.getBoundingClientRect().width + gap;
  }
  const maxWidth = Math.max(1, available - overhead - 1);
  reset();
  value.classList.remove("folder-path-overflow");
  if (value.getBoundingClientRect().width <= maxWidth) return;
  ellipsis.hidden = false;
  ellipsis.textContent = "…/";
  for (const seg of segments) {
    seg.hidden = true;
    if (value.getBoundingClientRect().width <= maxWidth) break;
  }
  // Even the leaf alone is wider than the field: let it wrap so the full leaf
  // folder name stays readable instead of being clipped at the edge.
  if (value.getBoundingClientRect().width > maxWidth) {
    value.classList.add("folder-path-overflow");
  }
}

/** Refit folder paths in *root* after a layout/visibility/font change. */
export function refitFolderPaths(root: HTMLElement): void {
  const values = root.querySelectorAll<HTMLElement>(".chip-value.folder-path");
  for (const value of values) fitFolderPath(value);
}

/** Fit rendered folder paths once mounted and whenever their field resizes. */
function observeFolderPaths(root: HTMLElement): void {
  refitFolderPaths(root);
  const values = root.querySelectorAll<HTMLElement>(".chip-value.folder-path");
  for (const value of values) {
    const fit = (): void => fitFolderPath(value);
    const container = value.closest<HTMLElement>(
      ".tt-cat-col, .tt-cats, .tt-head-meta, .tt-stat-chips",
    );
    if (!container || typeof ResizeObserver === "undefined") continue;
    folderPathObservers.get(container)?.disconnect();
    const observer = new ResizeObserver(() => {
      if (!value.isConnected) {
        observer.disconnect();
        return;
      }
      fit();
    });
    observer.observe(container);
    folderPathObservers.set(container, observer);
    // Web-font swaps change text widths without resizing the container.
    document.fonts?.ready?.then(() => {
      if (value.isConnected) fit();
    });
  }
}

/** Folder location chip: a folder glyph plus its path, leaf name emphasised. */
function locationTag(
  kind: "folder" | "tag",
  label: string,
  colors: string[],
  target: HoverTarget,
): HTMLElement {
  const node = chip({ icon: kind, value: label, colors, target });
  if (kind === "folder") renderFolderValue(node, label);
  return node;
}

/** Cluster chip on the plain card: a tag glyph, its colour, and its name. */
function clusterTag(genre: TooltipGenre): HTMLElement {
  return chip({
    icon: "tag",
    value: genre.name ?? "",
    colors: genre.color ? [genre.color] : [],
    target: genre.target,
    splitValue: true,
  });
}

/**
 * A categorical stat chip, with its competing estimates in a hover tip. Its
 * icon names the stat, so the visible caption is dropped for the glyph.
 */
function statChip(r: TooltipBar): HTMLElement {
  const icon = featureIcon(r);
  const node = chip({
    icon,
    label: icon ? undefined : r.label,
    ariaLabel: `${r.label}: ${r.readout}`,
    value: r.readout,
    colors: r.color ? [r.color] : [],
    target: r.target,
  });
  if (!r.info) return node;
  const wrap = el("span", "tt-info-wrap");
  wrap.appendChild(node);
  const tip = el("span", "tt-info-tip");
  for (const line of r.info.split("\n"))
    tip.appendChild(el("span", "tt-info-line", line));
  wrap.appendChild(tip);
  return wrap;
}

function statSection(
  title: string,
  rows: TooltipBar[],
  extra?: string,
): HTMLElement {
  const section = el("div", `tt-block tt-section${extra ? " " + extra : ""}`);
  section.appendChild(el("div", "tt-section-title", title));
  let chipBox: HTMLElement | null = null;
  for (const r of rows) {
    if (r.chip) {
      // Categorical stat (key/BPM): the value has no magnitude to bar, so show a
      // chip in the same row style as the other stats. A feature-lens colour fills
      // it, so the card reads with the same palette as the map.
      chipBox ??= section.appendChild(el("div", "tt-stat-chips"));
      chipBox.appendChild(statChip(r));
      continue;
    }
    const row = el("div", "tt-stat");
    row.appendChild(el("span", "tt-stat-label", r.label));
    const bar = el("span", "tt-stat-bar");
    const fill = el("i");
    fill.style.width = `${Math.round(r.value * 100)}%`;
    bar.appendChild(fill);
    row.appendChild(bar);
    row.appendChild(el("span", "tt-stat-value", r.readout));
    if (r.target) markTarget(row, r.target);
    section.appendChild(row);
  }
  return section;
}

/** Icon for a feature chip: a key signature for a key, a metronome for BPM. */
function featureIcon(r: TooltipBar): ChipIcon | undefined {
  if (r.target?.kind === "key") return { kind: "key", key: String(r.target.value) };
  if (r.target?.kind === "bpm") return "tempo";
  return undefined;
}

/** Icon for a hover-preview category, matching the inspector's chip glyphs. */
function categoryIcon(cat: HoverCategory): ChipIcon {
  switch (cat.mode) {
    case "folder":
    case "head":
      return "folder";
    case "cluster":
      return "tag";
    case "tempo":
      return "tempo";
    case "key":
      return { kind: "key", key: cat.value === "—" ? "" : cat.value };
  }
}

/** One entry placed into the shared two-column category grid. */
interface CategoryEntry {
  column: "meta" | "folders";
  node: HTMLElement;
}

/**
 * Shared two-column category layout (hover card + inspector header): plain grid,
 * no borders — Key/BPM in the narrow left column, folder/cluster in the wider right.
 */
function categoryGrid(entries: readonly CategoryEntry[], extraClass = ""): HTMLElement {
  const grid = el("div", `tt-cats${extraClass ? ` ${extraClass}` : ""}`);
  const meta = el("div", "tt-cat-col tt-cat-col-meta");
  const folders = el("div", "tt-cat-col tt-cat-col-folders");
  for (const { column, node } of entries) {
    (column === "meta" ? meta : folders).appendChild(node);
  }
  if (meta.childElementCount) grid.appendChild(meta);
  if (folders.childElementCount) grid.appendChild(folders);
  return grid;
}

/** Inspector header meta: folder + cluster tags and the canonical Key/BPM chips. */
function headerMeta(card: TooltipCard): HTMLElement {
  const entries: CategoryEntry[] = [
    {
      column: "folders",
      node: locationTag("folder", card.folder, card.folderColors, card.folderTarget),
    },
  ];
  if (card.genre) {
    entries.push({ column: "folders", node: clusterTag(card.genre) });
  }
  for (const r of card.features) {
    if (r.chip) entries.push({ column: "meta", node: statChip(r) });
  }
  return categoryGrid(entries, "tt-head-meta");
}

/** Render a built card into *host*, replacing any previous content. */
export function renderTooltip(host: HTMLElement, card: TooltipCard): void {
  const root = el("div", card.inspect ? "tt-card tt-inspector" : "tt-card");
  const head = el("div", "tt-head");
  const headText = el("div", "tt-head-text");
  headText.appendChild(el("div", "tt-title", card.title));
  if (card.artist) headText.appendChild(el("div", "tt-artist", card.artist));
  if (card.inspect) headText.appendChild(headerMeta(card));
  head.appendChild(headText);

  if (card.inspect) {
    const close = el("button", "tt-close", "×");
    close.dataset.inspectClose = "";
    close.setAttribute("aria-label", "Deselect track");
    head.appendChild(close);
    root.appendChild(head);
    root.appendChild(
      seekbar(card.seek, card.activeSection, { playing: card.previewPlaying }),
    );
    root.appendChild(
      describeBlock(card.inspect.describe, card.structure, card.seek.duration),
    );
    const featureBars = card.features.filter((f) => !f.chip);
    const coords = coordinatesBlock(card.inspect.describe, featureBars);
    if (coords) root.appendChild(coords);
    root.appendChild(inspectorBody(card, card.inspect));
    host.replaceChildren(root);
    observeFolderPaths(root);
    return;
  }

  root.appendChild(head);
  const location = el("div", "tt-loc");
  location.appendChild(
    locationTag("folder", card.folder, card.folderColors, card.folderTarget),
  );
  if (card.genre) location.appendChild(clusterTag(card.genre));
  root.appendChild(location);
  root.appendChild(seekbar(card.seek, card.activeSection));
  if (card.features.length)
    root.appendChild(statSection("Features", card.features, "tt-features"));
  host.replaceChildren(root);
  observeFolderPaths(root);
}

/** Inspector body: related-tracks work and steering. */
function inspectorBody(card: TooltipCard, inspect: InspectState): HTMLElement {
  const grid = el("div", "tt-inspector-grid");
  const explore = el("div", "tt-col tt-col-explore");
  explore.appendChild(similarTracksBlock(inspect, card.results));
  grid.appendChild(explore);
  if (inspect.steer) grid.appendChild(steeringBlock(inspect.steer, card.steerResults));
  return grid;
}

/** Similar tracks: ranked neighbours (scrolling loads further pages) + distance filter. */
function similarTracksBlock(
  inspect: InspectState,
  results: ResultRow[],
): HTMLElement {
  const block = el("div", "tt-block tt-inspect");
  const head = el("div", "tt-inspect-head");
  head.appendChild(el("div", "tt-section-title", "Similar tracks"));
  block.appendChild(head);

  // Ranking direction as an explicit two-option control.
  const mode = inspect.mode === "far" ? "far" : "near";
  const rank = el("div", "tt-rank-toggle");
  rank.setAttribute("role", "group");
  rank.setAttribute("aria-label", "Ranking direction");
  for (const [id, label] of [
    ["near", "Nearest"],
    ["far", "Farthest"],
  ] as const) {
    const btn = el(
      "button",
      `tt-rank-btn${mode === id ? " active" : ""}`,
      label,
    ) as HTMLButtonElement;
    btn.type = "button";
    btn.dataset.inspectAction = id === "far" ? "set-rank-far" : "set-rank-near";
    btn.setAttribute("aria-pressed", String(mode === id));
    btn.disabled = inspect.busy;
    rank.appendChild(btn);
  }
  block.appendChild(rank);

  // Distance filter: 100 % = whole library, narrower = closer/farther.
  const proximity = el("div", "tt-proximity");
  const proxHead = el("div", "tt-proximity-head");
  const proxKey = hotkeyLabel("adjust-proximity");
  if (proxKey) proxHead.dataset.tip = `${proxKey} to adjust`;
  proxHead.appendChild(
    el(
      "span",
      "tt-proximity-label",
      mode === "far" ? "Show farthest" : "Show nearest",
    ),
  );
  const proxValue = el(
    "span",
    "tt-proximity-value",
    `${Math.round(inspect.proximity)}%`,
  );
  proxValue.dataset.inspectProximityValue = "";
  proxHead.appendChild(proxValue);
  proximity.appendChild(proxHead);
  const range = document.createElement("input");
  range.type = "range";
  range.className = "tt-proximity-range";
  range.min = "0";
  range.max = "100";
  range.step = "1";
  range.value = String(Math.round(inspect.proximity));
  range.dataset.inspectProximity = "";
  range.setAttribute("aria-label", "Show nearest share");
  range.disabled = inspect.busy;
  proximity.appendChild(range);
  block.appendChild(proximity);

  if (inspect.busy) {
    block.appendChild(el("div", "tt-note", "Searching the embedding space…"));
  } else if (inspect.message) {
    block.appendChild(el("div", "tt-note tt-note-error", inspect.message));
  } else if (results.length) {
    const listHead = el("div", "tt-results-head");
    listHead.appendChild(
      el("div", "tt-results-title", mode === "far" ? "Farthest" : "Nearest"),
    );
    listHead.appendChild(el("div", "tt-results-col", "similarity"));
    block.appendChild(listHead);
    const list = el("div", "tt-results tt-results-scroll");
    list.dataset.resultsScroll = "";
    list.style.maxHeight = `${SIMILAR_RESULT_VIEWPORT_ROWS * SIMILAR_RESULT_ROW_HEIGHT}px`;
    const virtual = el("div", "tt-results-virtual");
    virtual.dataset.resultsVirtual = "";
    virtual.style.height = `${results.length * SIMILAR_RESULT_ROW_HEIGHT}px`;
    list.appendChild(virtual);
    block.appendChild(list);
    renderSimilarWindow(list, results);
  }
  if (inspect.loadingMore) {
    block.appendChild(el("div", "tt-note tt-results-more", "Loading more…"));
  }
  return block;
}

/**
 * Render the similar-result rows intersecting the scroll viewport. The spacer
 * keeps the full scroll height so rows outside the window cost no DOM.
 */
export function renderSimilarWindow(
  scroll: HTMLElement,
  results: ResultRow[],
): void {
  const virtual = scroll.querySelector<HTMLElement>("[data-results-virtual]");
  if (!virtual) return;
  virtual.style.height = `${results.length * SIMILAR_RESULT_ROW_HEIGHT}px`;
  const n = results.length;
  if (!n) {
    virtual.replaceChildren();
    return;
  }
  const scrollTop = scroll.scrollTop || 0;
  const viewport =
    scroll.clientHeight ||
    SIMILAR_RESULT_VIEWPORT_ROWS * SIMILAR_RESULT_ROW_HEIGHT;
  const first = Math.max(
    0,
    Math.floor(scrollTop / SIMILAR_RESULT_ROW_HEIGHT) - SIMILAR_RESULT_OVERSCAN,
  );
  const last = Math.min(
    n,
    Math.ceil((scrollTop + viewport) / SIMILAR_RESULT_ROW_HEIGHT) +
      SIMILAR_RESULT_OVERSCAN,
  );
  const range = `${first}:${last}`;
  if (virtual.dataset.range === range && virtual.childElementCount > 0) return;
  virtual.dataset.range = range;
  virtual.replaceChildren();
  for (let i = first; i < last; i++) {
    const row = resultRow(results[i]);
    row.style.position = "absolute";
    row.style.left = "0";
    row.style.right = "0";
    row.style.top = `${i * SIMILAR_RESULT_ROW_HEIGHT}px`;
    row.style.height = `${SIMILAR_RESULT_ROW_HEIGHT}px`;
    virtual.appendChild(row);
  }
}

/** Strip caption wrappers ("a techno track", "a track with saxophone") to a keyword. */
export function describeKeyword(text: string): string {
  const trimmed = text.trim();
  const withMatch = trimmed.match(
    /^(?:a|an)\s+track\s+with\s+(?:(?:a|an)\s+)?(.+)$/i,
  );
  if (withMatch) return withMatch[1].trim() || trimmed;
  const thatMatch = trimmed.match(/^(?:a|an)\s+track\s+that\s+(.+)$/i);
  if (thatMatch) return thatMatch[1].trim() || trimmed;
  const keyword = trimmed
    .replace(/^(?:a|an)\s+/i, "")
    .replace(/\s+track$/i, "")
    .trim();
  return keyword || trimmed;
}

/** Describe block: clickable AllMusicCaps keywords. */
function describeBlock(
  describe: DescribeState,
  structure: TrackStructure | null,
  duration: number,
): HTMLElement {
  const block = el("div", "tt-block tt-describe");
  const head = el("div", "tt-block-head");
  head.appendChild(el("div", "tt-section-title", "Describe"));
  head.appendChild(el("span", "tt-section-hint", "click a phrase to search"));
  block.appendChild(head);
  const terms = el("div", "tt-desc-col");
  if (describe.busy) {
    terms.appendChild(el("div", "tt-note", "Asking AllMusicCaps…"));
  } else if (describe.message) {
    terms.appendChild(el("div", "tt-note tt-note-error", describe.message));
  } else if (!describe.results.length) {
    terms.appendChild(
      el("div", "tt-note", "No AllMusicCaps match for this track yet."),
    );
  } else {
    for (const r of describe.results) {
      const keyword = describeKeyword(r.text);
      const item = el("span", "tt-describe-item");
      const row = el("div", "tt-describe-row", keyword);
      row.dataset.searchTerm = r.text;
      const bookmark = nearestStructureSection(
        structure ?? undefined,
        duration,
        r.section,
      );
      const tipParts = [`strength ${r.score.toFixed(2)}`];
      if (bookmark) tipParts.push(`best segment near ${bookmark}`);
      if (typeof r.contrast === "number" && r.contrast > 0) {
        tipParts.push("more specific than neighbours");
      }
      item.dataset.tip = tipParts.join("\n");
      item.appendChild(row);
      terms.appendChild(item);
    }
  }
  block.appendChild(terms);
  return block;
}

/**
 * Coordinates block: the audio-feature sliders alongside the bipolar semantic
 * axes. Audio features arrive with the track; semantic axes append once the
 * AllMusicCaps fetch lands.
 */
function coordinatesBlock(
  describe: DescribeState,
  features: TooltipBar[],
): HTMLElement | null {
  if (!describe.coordinates.length && !features.length) return null;
  const block = el("div", "tt-block tt-coordinates");
  block.appendChild(el("div", "tt-section-title", "Coordinates"));
  const coords = el("div", "tt-coord-col");
  for (const f of features) coords.appendChild(featureRow(f));
  for (const c of describe.coordinates) coords.appendChild(coordinateRow(c));
  block.appendChild(coords);
  return block;
}

/** Bipolar captions for the unipolar audio features (high pole first). */
const AUDIO_FEATURE_POLES: Record<string, [string, string]> = {
  Energy: ["high energy", "low energy"],
  Dance: ["danceable", "not danceable"],
};

/**
 * One audio-feature row, rendered like a semantic coordinate axis but running
 * low → high left → right, so the positive wording is the rightward pole.
 */
function featureRow(f: TooltipBar): HTMLElement {
  const value = clamp01(f.value);
  const [high, low] = AUDIO_FEATURE_POLES[f.label] ?? [
    f.label.toLowerCase(),
    "low",
  ];
  return axisRow(low, high, 1 - value, value < 0.5, f.readout);
}

/** Directional semantic search: suggestions, free-text direction, strength, results. */
function steeringBlock(steer: SteerState, results: ResultRow[]): HTMLElement {
  const block = el("div", "tt-block tt-steer");
  const head = el("div", "tt-block-head");
  head.appendChild(el("div", "tt-section-title", "Steer"));
  head.appendChild(el("span", "tt-section-hint", "like this track, but…"));
  block.appendChild(head);

  if (steer.suggestions.length) {
    const row = el("div", "tt-steer-suggestions");
    for (const s of steer.suggestions) {
      const active =
        s.toward === steer.toward && (s.away ?? null) === (steer.away ?? null);
      const chip = el(
        "button",
        `tt-steer-chip${active ? " active" : ""}`,
        s.label,
      ) as HTMLButtonElement;
      chip.type = "button";
      chip.dataset.steerSuggestion = "";
      chip.dataset.steerSuggestionToward = s.toward;
      chip.dataset.steerSuggestionAway = s.away ?? "";
      chip.setAttribute("aria-label", `Steer ${s.label.toLowerCase()}`);
      row.appendChild(chip);
    }
    block.appendChild(row);
  }

  const row = el("div", "tt-steer-row");
  const input = document.createElement("input");
  input.type = "text";
  input.className = "tt-steer-input";
  input.dataset.steerToward = "";
  input.placeholder = "more guitary";
  input.value = steer.toward;
  input.setAttribute("aria-label", "Steer direction");
  row.appendChild(input);
  const run = el("button", "tt-steer-btn", "Steer") as HTMLButtonElement;
  run.type = "button";
  run.dataset.steerRun = "";
  run.setAttribute("aria-label", "Rank tracks steered by this direction");
  row.appendChild(run);
  block.appendChild(row);

  const strength = el("label", "tt-steer-strength");
  strength.appendChild(el("span", "tt-steer-strength-label", "Strength"));
  const range = document.createElement("input");
  range.type = "range";
  range.className = "tt-steer-range";
  range.min = "0";
  range.max = "1";
  range.step = "0.05";
  range.value = String(steer.alpha);
  range.dataset.steerAlpha = "";
  range.setAttribute("aria-label", "Steering strength");
  strength.appendChild(range);
  const value = el(
    "span",
    "tt-steer-strength-value",
    steer.alpha.toFixed(2),
  );
  value.dataset.steerAlphaValue = "";
  strength.appendChild(value);
  block.appendChild(strength);

  if (steer.busy) {
    block.appendChild(el("div", "tt-note", "Steering the library…"));
  } else if (steer.message) {
    block.appendChild(el("div", "tt-note tt-note-error", steer.message));
  } else if (results.length) {
    const listHead = el("div", "tt-results-head");
    listHead.appendChild(
      el("span", "tt-results-title", `Steered · top ${results.length}`),
    );
    listHead.appendChild(el("span", "tt-results-col", "similarity"));
    block.appendChild(listHead);
    const list = el("div", "tt-results");
    for (const r of results) list.appendChild(resultRow(r));
    block.appendChild(list);
  } else if (steer.toward.trim()) {
    block.appendChild(el("div", "tt-note", "No steered matches yet."));
  } else {
    block.appendChild(
      el(
        "div",
        "tt-steer-note",
        "Take this track as the starting point and nudge the ranking toward a sound.",
      ),
    );
  }
  return block;
}

/** Render the lightweight hover preview into *host*. */
export function renderHoverPreview(host: HTMLElement, card: HoverPreviewCard): void {
  const root = el("div", "tt-card tt-simple");
  const head = el("div", "tt-head");
  head.appendChild(el("div", "tt-title", card.title));
  if (card.artist) head.appendChild(el("div", "tt-artist", card.artist));
  root.appendChild(head);
  if (card.categories.length) {
    const entries: CategoryEntry[] = [];
    for (const cat of card.categories) {
      const node = chip({
        icon: categoryIcon(cat),
        ariaLabel: `${cat.label}: ${cat.value}`,
        value: cat.value,
        splitValue: cat.splitValue,
        colors: cat.colors,
      });
      if (cat.mode === "folder" || cat.mode === "head") {
        renderFolderValue(node, cat.value);
      }
      if (cat.range) node.appendChild(el("span", "chip-range", cat.range));
      entries.push({
        column: cat.mode === "tempo" || cat.mode === "key" ? "meta" : "folders",
        node,
      });
    }
    root.appendChild(categoryGrid(entries));
  }
  root.appendChild(seekbar(card.seek, card.activeSection));
  host.replaceChildren(root);
  observeFolderPaths(root);
  seekNodesCache.delete(host);
}

/** 0–100 % of *time* through *duration*, clamped and finite-safe. */
function progressPct(time: number, duration: number): number {
  if (!(duration > 0) || !Number.isFinite(time)) return 0;
  return clamp((time / duration) * 100, 0, 100);
}

/**
 * The preview seekbar: a track filled to the current playback position, with a
 * playhead at the leading edge, a ``pos / total`` readout, the hotkey hint, and the
 * cached structure sections as markers along it. Only the auditioned section's marker
 * carries a label, so the timeline stays legible. When the track is not auditioning
 * the seekbar is rendered inactive — dimmed, with an empty fill and the playhead at
 * the start. Playback advances far faster than the card is rebuilt, so
 * `updateSeekProgress` moves the fill, playhead, and readout.
 */
function seekbar(
  seek: TooltipSeek,
  active: PreviewSection | null,
  transport?: { playing: boolean },
): HTMLElement {
  const box = el(
    "div",
    `tt-seek${seek.playing ? "" : " tt-seek-inactive"}${seek.buffering ? " tt-seek-buffering" : ""}${seek.waveform.length ? "" : " tt-seek-no-wave"}${transport ? " has-transport" : ""}`,
  );
  box.setAttribute("aria-busy", String(seek.buffering));
  if (transport) {
    const btn = el(
      "button",
      "tt-transport-btn",
      transport.playing ? "❚❚" : "▶",
    ) as HTMLButtonElement;
    btn.type = "button";
    btn.dataset.inspectAction = "toggle-playback";
    btn.setAttribute(
      "aria-label",
      transport.playing ? "Pause preview" : "Play preview",
    );
    box.appendChild(btn);
  }
  const track = el("div", "tt-seek-track");
  // The track is the seek surface: the card's delegated mousedown/drag reads
  // `data-seek` to seek the audition to the clicked/dragged fraction.
  track.dataset.seek = "";
  const pct = progressPct(seek.time, seek.duration);
  const fill = el("i", "tt-seek-fill");
  fill.style.width = `${pct}%`;
  track.appendChild(fill);
  const wave = waveformEl(seek.waveform);
  if (wave) {
    track.appendChild(wave);
    const playedWave = waveformEl(seek.waveform, true)!;
    playedWave.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    track.appendChild(playedWave);
  }
  track.dataset.waveKey = waveformKey(seek.waveform);
  for (const marker of seek.markers) {
    const node = el("span", "tt-seek-marker");
    node.dataset.section = marker.section;
    node.style.left = `${marker.fraction * 100}%`;
    if (marker.section === active) node.classList.add("active");
    track.appendChild(node);
    // The label is a track child, not a marker child, so its `%` is the track
    // width. Anchoring it on the marker's side keeps it inside the card at either
    // end without measuring it.
    if (marker.section === active) {
      const label = el("span", "tt-seek-label", marker.text);
      if (marker.fraction <= 0.5) {
        label.style.left = `${marker.fraction * 100}%`;
        label.dataset.side = "left";
      } else {
        label.style.right = `${(1 - marker.fraction) * 100}%`;
        label.dataset.side = "right";
      }
      track.appendChild(label);
    }
  }
  // The playhead is added last so it sits above the fill and the section markers.
  const head = el("i", "tt-seek-head");
  head.style.left = `${pct}%`;
  track.appendChild(head);
  box.appendChild(track);
  // The hotkey hint floats in the readout row's empty left space, so it never
  // reflows the card.
  box.appendChild(el("div", "tt-seek-hint", SEEK_HINT));
  box.appendChild(
    el("div", "tt-seek-time", seekReadout(seek.time, seek.duration)),
  );
  return box;
}

/** Compact seekbar hotkey hint. */
const SEEK_W = hotkeyLabel("cycle-preview-section");
const SEEK_M = hotkeyLabel("toggle-preview");
const SEEK_HINT = `${SEEK_W} section · ${SEEK_M} mute`;

const SVG_NS = "http://www.w3.org/2000/svg";

/** Upper bound on rendered waveform samples, so the SVG path stays bounded. */
const WAVEFORM_MAX_SAMPLES = 512;

/** Mean-downsample *samples* only when above *max*. */
function waveformSamples(
  samples: readonly number[],
  max = WAVEFORM_MAX_SAMPLES,
): number[] {
  if (samples.length <= max) return [...samples];
  const out: number[] = [];
  for (let i = 0; i < max; i++) {
    const lo = Math.floor((i * samples.length) / max);
    const hi = Math.max(lo + 1, Math.floor(((i + 1) * samples.length) / max));
    let sum = 0;
    for (let j = lo; j < hi; j++) {
      const v = samples[j];
      sum += Number.isFinite(v) ? Math.max(0, v) : 0;
    }
    out.push(sum / (hi - lo));
  }
  return out;
}

/**
 * Continuous mirrored RMS waveform for the seekbar; null with no samples.
 * One closed polygon traces the top envelope left→right and the bottom envelope
 * back, so the samples read as a smooth waveform rather than separate bars.
 */
function waveformEl(
  samples: readonly number[],
  played = false,
): SVGSVGElement | null {
  if (!samples.length) return null;
  const values = waveformSamples(samples);
  const n = values.length;
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute(
    "class",
    played ? "tt-seek-wave tt-seek-wave-played" : "tt-seek-wave",
  );
  svg.setAttribute("viewBox", `0 0 ${n} 1`);
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  const amps = values.map((value) =>
    Math.max(0.02, Math.min(1, Number.isFinite(value) ? value : 0)),
  );
  const xAt = (i: number): number =>
    n === 1 ? 0.5 : (i / (n - 1)) * n;
  const top: string[] = [];
  const bottom: string[] = [];
  for (let i = 0; i < n; i++) {
    const x = xAt(i);
    top.push(`${top.length ? "L" : "M"}${x} ${0.5 - amps[i] / 2}`);
    bottom.push(`L${x} ${0.5 + amps[i] / 2}`);
  }
  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", `${top.join("")}${bottom.reverse().join("")}Z`);
  svg.appendChild(path);
  return svg;
}

/** Stable key for the rendered waveform, so updates redraw only on change. */
function waveformKey(samples: readonly number[]): string {
  return samples.length
    ? samples.map((v) => Math.round(clamp01(v) * 1000)).join(",")
    : "";
}

/** ``m:ss / m:ss`` for the seekbar; an unknown total renders as an em dash. */
function seekReadout(time: number, duration: number): string {
  return `${formatTimestamp(time)} / ${duration > 0 ? formatTimestamp(duration) : "—"}`;
}

/** Update the existing seekbar in place when metadata / preview state changes. */
export function updateSeekbar(
  host: HTMLElement,
  seek: TooltipSeek,
  active: PreviewSection | null,
): void {
  const box = host.querySelector<HTMLElement>(".tt-seek");
  const track = box?.querySelector<HTMLElement>(".tt-seek-track");
  if (!box || !track) return;
  if (box.classList.contains("tt-seek-inactive") === seek.playing) {
    box.classList.toggle("tt-seek-inactive", !seek.playing);
  }
  if (box.classList.contains("tt-seek-buffering") !== seek.buffering) {
    box.classList.toggle("tt-seek-buffering", seek.buffering);
  }
  box.setAttribute("aria-busy", String(seek.buffering));
  const hasWave = seek.waveform.length > 0;
  if (box.classList.contains("tt-seek-no-wave") === hasWave) {
    box.classList.toggle("tt-seek-no-wave", !hasWave);
  }
  const waveKey = waveformKey(seek.waveform);
  if (track.dataset.waveKey !== waveKey) {
    track.dataset.waveKey = waveKey;
    for (const old of track.querySelectorAll(".tt-seek-wave")) old.remove();
    const wave = waveformEl(seek.waveform);
    const fill = track.querySelector<HTMLElement>(".tt-seek-fill");
    if (wave && fill) {
      fill.after(wave);
      wave.after(waveformEl(seek.waveform, true)!);
    }
    seekNodesCache.delete(host);
  }
  const markerKey =
    seek.markers
      .map((m) => `${m.section}:${m.fraction}:${m.text}`)
      .join("|") +
    "|" +
    (active ?? "");
  if (track.dataset.markersKey !== markerKey) {
    track.dataset.markersKey = markerKey;
    for (const old of track.querySelectorAll(".tt-seek-marker, .tt-seek-label"))
      old.remove();
    const head = track.querySelector<HTMLElement>(".tt-seek-head");
    for (const marker of seek.markers) {
      const node = el("span", "tt-seek-marker");
      node.dataset.section = marker.section;
      node.style.left = `${marker.fraction * 100}%`;
      if (marker.section === active) node.classList.add("active");
      track.insertBefore(node, head);
      if (marker.section === active) {
        const label = el("span", "tt-seek-label", marker.text);
        if (marker.fraction <= 0.5) {
          label.style.left = `${marker.fraction * 100}%`;
          label.dataset.side = "left";
        } else {
          label.style.right = `${(1 - marker.fraction) * 100}%`;
          label.dataset.side = "right";
        }
        track.insertBefore(label, head);
      }
    }
  }
  updateSeekProgress(host, seek.time, seek.duration);
}

/** Cached seekbar child nodes per card host, refreshed if the card is replaced. */
const seekNodesCache = new WeakMap<
  HTMLElement,
  {
    fill: HTMLElement | null;
    playedWave: HTMLElement | null;
    head: HTMLElement | null;
    readout: HTMLElement | null;
  }
>();

/** Advance the rendered seekbar fill, playhead, and readout without rebuilding. */
export function updateSeekProgress(
  host: HTMLElement,
  time: number,
  duration: number,
): void {
  const pct = progressPct(time, duration);
  const width = `${pct}%`;
  let nodes = seekNodesCache.get(host);
  if (!nodes || (nodes.fill && !host.contains(nodes.fill))) {
    nodes = {
      fill: host.querySelector<HTMLElement>(".tt-seek-fill"),
      playedWave: host.querySelector<HTMLElement>(".tt-seek-wave-played"),
      head: host.querySelector<HTMLElement>(".tt-seek-head"),
      readout: host.querySelector<HTMLElement>(".tt-seek-time"),
    };
    seekNodesCache.set(host, nodes);
  }
  const { fill, playedWave, head, readout } = nodes;
  if (fill && fill.style.width !== width) fill.style.width = width;
  if (playedWave) {
    const clip = `inset(0 ${100 - pct}% 0 0)`;
    if (playedWave.style.clipPath !== clip) playedWave.style.clipPath = clip;
  }
  if (head && head.style.left !== width) head.style.left = width;
  const text = seekReadout(time, duration);
  if (readout && readout.textContent !== text) readout.textContent = text;
}

/** A section fraction as a compact percentage, or null when absent/invalid. */
function sectionLabel(section: number | null | undefined): string | null {
  if (typeof section !== "number" || !Number.isFinite(section)) return null;
  return `${Math.round(clamp01(section) * 100)}%`;
}

/** One coordinate row: poles over a bipolar track with a marker. */
function coordinateRow(c: CoordinateResult): HTMLElement {
  const pct = Math.round(clamp01(c.percentile) * 100);
  const ordinal =
    pct % 100 >= 11 && pct % 100 <= 13
      ? "th"
      : pct % 10 === 1
        ? "st"
        : pct % 10 === 2
          ? "nd"
          : pct % 10 === 3
            ? "rd"
            : "th";
  return axisRow(
    c.pos,
    c.neg,
    c.percentile,
    c.pole === c.pos,
    `${pct}${ordinal} percentile`,
  );
}

/** One coordinate row: poles over a bipolar track with a marker. */
function axisRow(
  pos: string,
  neg: string,
  percentile: number,
  leansPos: boolean,
  tip: string,
): HTMLElement {
  const pct = Math.round(clamp01(percentile) * 100);
  const row = el("div", "tt-coord");
  const poles = el("div", "tt-coord-poles");
  const posLabel = el("span", `tt-coord-pole${leansPos ? " lean" : ""}`, pos);
  const negLabel = el("span", `tt-coord-pole${leansPos ? "" : " lean"}`, neg);
  poles.append(posLabel, negLabel);
  const track = el("span", "tt-coord-track");
  track.dataset.tip = tip;
  const marker = el("i", "tt-coord-marker");
  // Percentile increases toward the positive pole, which sits on the left.
  marker.style.left = `${100 - pct}%`;
  track.appendChild(marker);
  row.append(poles, track);
  return row;
}

/** Compact icon button that jumps to the result's folder or cluster set. */
function resultJump(
  result: ResultRow,
  kind: "folder" | "cluster",
): HTMLButtonElement | null {
  if (kind === "cluster" && result.clusterId === undefined) return null;
  const btn = el(
    "button",
    `tt-result-jump tt-result-jump-${kind}`,
  ) as HTMLButtonElement;
  btn.type = "button";
  btn.appendChild(chipIcon(kind === "folder" ? "folder" : "tag"));
  btn.dataset.inspectJump =
    kind === "folder" ? "select-folder" : "select-cluster";
  btn.dataset.inspectJumpPath = result.path;
  btn.setAttribute(
    "aria-label",
    kind === "folder"
      ? `Show all tracks in the same folder as ${result.title}`
      : `Show all tracks in the same cluster as ${result.title}`,
  );
  markTarget(
    btn,
    kind === "folder"
      ? { kind: "folder", prefix: result.folderPath }
      : { kind: "cluster", id: result.clusterId! },
  );
  return btn;
}

function resultRow(result: ResultRow): HTMLElement {
  const row = el("div", "tt-result");
  row.dataset.inspectFocus = result.path;
  // Hovering a row glows it in the map and auditions it immediately, like
  // hovering a canvas dot.
  row.dataset.preview = result.path;
  markTarget(row, { kind: "track", path: result.path });

  const text = el("div", "tt-result-text");
  text.appendChild(el("div", "tt-result-title", result.title));
  text.appendChild(el("div", "tt-result-folder", result.folder));
  row.appendChild(text);

  const actions = el("div", "tt-result-actions");
  const folderBtn = resultJump(result, "folder");
  const clusterBtn = resultJump(result, "cluster");
  if (folderBtn) actions.appendChild(folderBtn);
  if (clusterBtn) actions.appendChild(clusterBtn);
  if (actions.childElementCount) row.appendChild(actions);

  const score = el("span", "tt-result-score", result.score.toFixed(2));
  score.title = "Cosine similarity";
  row.appendChild(score);
  return row;
}
