// ─── InspectCoordinator ─────────────────────────────────────
//
// Owns the selected-track inspector's navigation actions: the "anti-track" (furthest
// neighbour in the embedding space), nearest neighbours, and the neighbourhood
// proximity filter. The card itself is rendered by the right-panel inspector
// (`lib/tooltip.ts`); this coordinator turns an interaction into one fetch plus model
// mutations, so the view stays free of API calls — same seam as `SearchCoordinator`.

import { type HoverTarget, type Model } from "../model";
import {
  type CoordinateResult,
  type DescribeResult,
  type InspectState,
  type SteerResult,
  type SteerState,
  type SteerSuggestion,
  type TooltipResult,
  emptyDescribe,
} from "../lib/tooltip";
import type { ViewModifierSink } from "./view-modifier-coordinator";
import { mostCentralSelectedTrack } from "../lib/selected-tracks";
import { clamp } from "../lib/util";
import { keyedInFlight, latestSeq, throttle } from "../lib/async";

/** ``k`` sentinel for "the whole near ranking" (the server's ``all=1`` mode). */
export const PROXIMITY_ALL = 0;
/** Similar-result page size: scrolling near the end fetches the next page. */
export const SIMILAR_PAGE_SIZE = 20;
/** Server-side cap on selected paths in a centroid query. */
export const SIMILAR_MAX_SELECTION_PATHS = 2000;
/** URL length above which multi-selection centroid queries switch to POST. */
export const SIMILAR_GET_MAX_URL_CHARS = 4000;
/** Fixed phrase count requested from AllMusicCaps for the Describe block. */
export const DESCRIBE_LIMIT = 5;
/**
 * Proximity-slider throttle window. A drag fires an input event per pointer
 * move, and every one of them re-hides the library, re-homes the camera and runs
 * the model "change" cascade (status, panels, tree). Applying at most one step per
 * window — the first immediately, the last on the trailing edge — keeps the
 * neighbourhood live without the drag fighting the main thread.
 */
export const PROXIMITY_THROTTLE_MS = 100;
/** Percentage points added per unit of A+scroll factor (scroll up widens). */
export const PROXIMITY_SCROLL_STEP = 25;

/** Shape of ``GET``/``POST /api/tracks/similar``. */
export interface SimilarResponse {
  ok: boolean;
  error?: string;
  results?: TooltipResult[];
  /** Number of ranked candidates across all pages. */
  total?: number;
  /** Full near ranking (paths only), present in ``all`` mode. */
  ranking?: string[];
}

/** Shape of ``GET /api/tracks/describe``. */
export interface DescribeResponse {
  ok: boolean;
  error?: string;
  results?: DescribeResult[];
  coordinates?: CoordinateResult[];
}

/** Shape of ``GET /api/tracks/steer``. */
export interface SteerResponse {
  ok: boolean;
  error?: string;
  suggestions?: SteerSuggestion[];
  results?: SteerResult[];
}

/** The parts of `InspectorView` this coordinator drives (structural for tests). */
export interface InspectViewLike {
  startInspect(path: string): void;
  setInspect(patch: Partial<InspectState>): void;
  patchSteer(path: string, patch: Partial<SteerState>): void;
  clearInspect(): void;
}

/** State of the map-native proximity search widget (anchored pill + cursor meter). */
export interface ProximityMapWidgetState {
  path: string;
  label: string;
  /** Bipolar level: >0 keeps the nearest level%, <0 filters that much away. */
  level: number;
  cursor?: { x: number; y: number };
}

/** The map surface the proximity search renders on (structural for tests). */
export interface ProximityMapViewLike {
  showProximityWidget(state: ProximityMapWidgetState): void;
  hideProximityWidget(): void;
}

export interface InspectCoordinatorDeps {
  model: Model;
  view: InspectViewLike;
  /** The active-view-modifier stack: the proximity filter is one chip. */
  viewMods: ViewModifierSink;
  /** Optional map surface for the A+scroll proximity widget. */
  mapView?: ProximityMapViewLike;
  /**
   * Fetch a ranking (injectable so tests avoid `fetch`). *paths* is present for
   * a multi-selection centroid query; *path* remains the reference track.
   */
  fetchSimilar(
    path: string,
    mode: "near" | "far",
    k: number,
    paths?: string[],
    offset?: number,
  ): Promise<SimilarResponse>;
  /** Fetch the zero-shot AllMusicCaps descriptions (injectable so tests avoid `fetch`). */
  fetchDescribe(path: string, limit: number): Promise<DescribeResponse>;
  /** Fetch a steered ranking + track-specific suggestions. */
  fetchSteer(
    path: string,
    toward: string,
    away: string | null,
    alpha: number,
  ): Promise<SteerResponse>;
  /** Warm the server's whole-library similarity index (optional in tests). */
  warmRanking?(): Promise<unknown>;
  /** Fit the canvas viewport to the given paths. */
  fitToPaths(paths: Iterable<string>): void;
  /** Start the hover preview for a path (no-op when hover preview is off). */
  preview(path: string): void;
  /** Stop the hover preview (the pointer left the previewing element). */
  stopPreview(path: string): void;
  /** Warm structure rows (waveforms) for visible result tracks. */
  warmStructures?(paths: readonly string[]): void;
}

/** The proximity filter's ranking query: one track, or a selection centroid. */
interface ProximityQuery {
  /** Reference track (chip label and single-track fallback). */
  path: string;
  /** Selected paths for a centroid query, or null for a single track. */
  paths: string[] | null;
}

function proximityKey(query: ProximityQuery): string {
  if (!query.paths || query.paths.length < 2) return query.path;
  // Centroid is order-independent, so key on the sorted set.
  return `sel:${[...query.paths].sort().join("\u0000")}`;
}

/**
 * Convert a keep-percent in a direction into the bipolar proximity level.
 * Both poles start at 100 % kept (level 0) and end at 0 % kept (|level| 100):
 * near shrinks inward to the closest tracks (level 0 → 100), anti-track shrinks
 * inward to the furthest tracks (level 0 → −100).
 */
function levelForKeep(percent: number, mode: "near" | "far"): number {
  const p = clamp(percent, 0, 100);
  if (p >= 100) return 0;
  return mode === "far" ? p - 100 : 100 - p;
}

/** Keep-percent for a bipolar level. */
function keepPercentForLevel(level: number): number {
  if (level === 0) return 100;
  return level > 0 ? 100 - level : 100 + level;
}

export class InspectCoordinator {
  /** Paths the proximity slider hid on its last step (revealed on the next). */
  private _proximityHidden = new Set<string>();
  /** Cached full near ranking for the active query (one fetch per anchor). */
  private _rankingKey: string | null = null;
  private _ranking: string[] = [];
  /** One shared ranking fetch per query, so a drag burst shares one request. */
  private _rankingFlight = keyedInFlight<string, string[] | null>();
  /** Leading+trailing throttle for the distance-filter slider. */
  private _proximity = throttle(
    (query: ProximityQuery, level: number) =>
      this._runProximity(query, level),
    PROXIMITY_THROTTLE_MS,
  );
  /** Monotonic step id: a stale async apply must not overwrite a newer one. */
  private _proximitySeq = latestSeq();
  /** Path whose descriptions loaded successfully (avoids repeated fetches). */
  private _describePath: string | null = null;
  /** One shared describe fetch per path + result count. */
  private _describeFlight = keyedInFlight<string, DescribeResponse>();
  /** Monotonic describe id: a stale response never overwrites a newer request. */
  private _describeSeq = latestSeq();
  /** Slider direction: keep the closest (near) or the furthest (anti-track). */
  private _rankMode: "near" | "far" = "near";
  /** Error from the last full-ranking fetch, shown when the slider has no data. */
  private _rankingError: string | null = null;
  /** Id of the active `proximity` modifier chip, or null when not filtering. */
  private _proximityModifierId: string | null = null;
  /** Selection reference track the proximity modifier filters around. */
  private _proximityPath: string | null = null;
  /** Selected paths when the proximity ranking is a selection centroid. */
  private _proximityPaths: string[] | null = null;
  /** Bipolar proximity level (0 = no filter); drives the chip and A+scroll meter. */
  private _proximityLevel = 0;
  /** Query shown by the map-native proximity widget, or null when hidden. */
  private _widgetQuery: ProximityQuery | null = null;
  /** Last pointer position the cursor-adjacent proximity slider followed. */
  private _widgetCursor: { x: number; y: number } | null = null;
  /** Monotonic steering request id: stale responses never overwrite newer ones. */
  private _steerSeq = latestSeq();
  /** Monotonic similar-results id: stale pages never append to another track. */
  private _similarSeq = latestSeq();
  /** Active similar-results query (track + direction) and loaded page state. */
  private _similarPath: string | null = null;
  private _similarMode: "near" | "far" = "near";
  private _similarOffset = 0;
  private _similarResults: TooltipResult[] = [];
  private _similarHasMore = false;
  /** Last selection version seen by the proximity re-homing listener. */
  private _selectionVersion: number;

  constructor(private deps: InspectCoordinatorDeps) {
    this._selectionVersion = deps.model.selectionVersion;
    // The proximity filter belongs to the current selection, not the inspection
    // card: re-home (or drop) it whenever the selected set changes.
    deps.model.on("change", this._onModelChange);
  }

  private _onModelChange = (): void => {
    const version = this.deps.model.selectionVersion;
    if (version === this._selectionVersion) return;
    this._selectionVersion = version;
    this._syncProximityToSelection();
  };

  /** Run one inspect-card action (`data-inspect-action` or a result focus). */
  async action(
    action: string,
    path: string,
    value?: number,
    hoverTarget?: HoverTarget,
  ): Promise<void> {
    // Any other action supersedes a pending slider step, so a trailing apply
    // cannot re-hide the library after e.g. a focus or close.
    if (action !== "proximity") this._cancelProximity();
    if (action === "close") {
      // Deselecting/closing the inspector ends any audition it owned.
      this.deps.stopPreview(path);
      this._describePath = null;
      this._describeSeq.next();
      this._steerSeq.next();
      this._similarSeq.next();
      this._similarPath = null;
      this._similarResults = [];
      this._similarHasMore = false;
      // Never leave the proximity filter anchored to a stale inspection: drop it
      // when the selection is empty, otherwise keep it homed to the selection.
      this._syncProximityToSelection();
      // A proximity filter outlives the inspector as a view modifier, so its
      // direction must survive; only an unfiltered inspector resets to nearest.
      if (!this._proximityModifierId) this._rankMode = "near";
      this._rankingError = null;
      this.deps.view.clearInspect();
      return;
    }
    if (action === "open") {
      // A track was selected: load descriptions so the coordinates sit next to
      // the audio features, list the nearest tracks, and pre-load the full ranking
      // so the slider filters locally at once. An active proximity filter keeps its
      // direction and percent across inspection changes; without one, reset to
      // nearest. Proximity is re-homed by the selection listener, not by focus.
      if (!this._proximityModifierId) this._rankMode = "near";
      const mode = this._rankMode;
      this.deps.view.startInspect(path);
      this.deps.view.setInspect({ mode });
      void this.ensureDescribe(path);
      void this.rankedFor(this._queryForSelection(path));
      void this.rank(path, mode);
      void this.loadSteerSuggestions(path);
      return;
    }
    if (
      action === "toggle-rank-mode" ||
      action === "set-rank-near" ||
      action === "set-rank-far"
    ) {
      // Nearest keeps the closest tracks, anti-track the furthest.
      const next =
        action === "toggle-rank-mode"
          ? this._rankMode === "near"
            ? "far"
            : "near"
          : action === "set-rank-far"
            ? "far"
            : "near";
      if (next === this._rankMode && action !== "toggle-rank-mode") return;
      const keep = this._proximityKeepPercent();
      this._rankMode = next;
      if (this._proximityLevel !== 0) {
        this._proximityLevel = levelForKeep(keep, next);
      }
      await this.rank(path, this._rankMode);
      const query = this._activeQuery();
      if (this._proximityModifierId && query) {
        await this._reapplyProximity(query);
      }
      return;
    }
    if (action === "focus") {
      this.focus(path);
      return;
    }
    if (
      action === "select-folder" ||
      action === "select-cluster" ||
      action === "select-target"
    ) {
      let target: HoverTarget | null = hoverTarget ?? null;
      if (action !== "select-target") {
        const track = this.deps.model.trackByPath(path);
        if (!track) return;
        if (action === "select-folder") {
          target = { kind: "folder", prefix: track.folder ?? "" };
        } else {
          const cid = this.deps.model.clusterAssignments.get(path);
          if (cid === undefined) return;
          target = { kind: "cluster", id: cid };
        }
      }
      if (!target) return;
      this.deps.model.selectOnlyHoverTarget(target);
      if (this.deps.model.selected.size) {
        this.deps.fitToPaths(this.deps.model.selected);
      }
      return;
    }
    if (action === "load-more") {
      await this.loadMoreSimilar(path);
      return;
    }
    if (action === "hover") {
      // Hovering a result row auditions it straight away, like a canvas hover.
      // It deliberately does *not* stop on leaving the row: the audition lasts
      // while the pointer is over the track *or* the card.
      this.deps.preview(path);
      return;
    }
    if (action === "leave") {
      // The pointer left the open card, so nothing is hovered any more.
      this.deps.stopPreview(path);
      return;
    }
    if (action === "proximity") {
      await this._scheduleProximity(
        this._queryForSelection(path),
        levelForKeep(value ?? 100, this._rankMode),
      );
    }
  }

  /** Warm the whole-library similarity matrix without blocking the UI. */
  warmUp(): void {
    if (!this.deps.warmRanking) return;
    void Promise.resolve()
      .then(() => this.deps.warmRanking?.())
      .catch(() => {});
  }

  /** Load the initial track-specific steering suggestions for *path*. */
  private async loadSteerSuggestions(path: string): Promise<void> {
    const seq = this._steerSeq.next();
    let res: SteerResponse;
    try {
      res = await this.deps.fetchSteer(path, "", null, 0.5);
    } catch (err) {
      res = {
        ok: false,
        error: err instanceof Error ? err.message : "Steering lookup failed",
      };
    }
    if (!this._steerSeq.isCurrent(seq)) return;
    if (res.ok) {
      this.deps.view.patchSteer(path, {
        suggestions: res.suggestions ?? [],
      });
    } else {
      this.deps.view.patchSteer(path, {
        suggestions: [],
        message: res.error ?? "Steering lookup failed",
      });
    }
  }

  /** Rank the library along a free-text direction from the selected track. */
  async steer(
    path: string,
    toward: string,
    away: string | null,
    alpha: number,
  ): Promise<void> {
    const trimmed = toward.trim();
    const awayValue = away?.trim() || null;
    if (!trimmed) {
      this._steerSeq.next();
      this.deps.view.patchSteer(path, {
        toward: "",
        away: null,
        alpha,
        busy: false,
        message: null,
        results: [],
      });
      return;
    }
    const seq = this._steerSeq.next();
    this.deps.view.patchSteer(path, {
      toward: trimmed,
      away: awayValue,
      alpha,
      busy: true,
      message: null,
      results: [],
    });
    let res: SteerResponse;
    try {
      res = await this.deps.fetchSteer(path, trimmed, awayValue, alpha);
    } catch (err) {
      res = {
        ok: false,
        error: err instanceof Error ? err.message : "Steering lookup failed",
      };
    }
    if (!this._steerSeq.isCurrent(seq)) return;
    if (!res.ok) {
      this.deps.view.patchSteer(path, {
        busy: false,
        message: res.error ?? "Steering lookup failed",
        results: [],
      });
      return;
    }
    const results = res.results ?? [];
    const patch: Partial<SteerState> = {
      busy: false,
      message: null,
      results,
    };
    if (res.suggestions) patch.suggestions = res.suggestions;
    this.deps.view.patchSteer(path, patch);
    this.deps.warmStructures?.(results.map((r) => r.path));
  }

  /** Select one result alone, fit the view to it, and audition it. */
  private focus(path: string): void {
    if (!this.deps.model.trackByPath(path)) return;
    this.deps.model.replaceSelection([path]);
    this.deps.fitToPaths([path]);
    this.deps.preview(path);
  }

  /**
   * Load the zero-shot descriptions + coordinates for *path* once, lazily.
   *
   * Called when a track is selected, so the coordinates and phrases render
   * alongside the stats. The result is cached per path. The state carries the path
   * it belongs to, so a response that lands after the user selected another track
   * is never shown on the wrong inspector.
   */
  private async ensureDescribe(path: string): Promise<void> {
    if (this._describePath === path) return;
    const flightKey = `${path}\u0000${DESCRIBE_LIMIT}`;
    if (this._describeFlight.has(flightKey)) return;
    const seq = this._describeSeq.next();
    this.deps.view.setInspect({ describe: emptyDescribe(path, true) });
    let res: DescribeResponse;
    try {
      res = await this._describeFlight.run(flightKey, () =>
        this.deps.fetchDescribe(path, DESCRIBE_LIMIT),
      );
    } catch (err) {
      res = {
        ok: false,
        error: err instanceof Error ? err.message : "Describe lookup failed",
      };
    }
    if (!this._describeSeq.isCurrent(seq)) return;
    if (!res.ok) {
      this.deps.view.setInspect({
        describe: {
          ...emptyDescribe(path, false),
          message: res.error ?? "Describe lookup failed",
        },
      });
      return;
    }
    this._describePath = path;
    this.deps.view.setInspect({
      describe: {
        path,
        busy: false,
        message: null,
        results: res.results ?? [],
        coordinates: res.coordinates ?? [],
      },
    });
  }

  private async rank(path: string, mode: "near" | "far"): Promise<void> {
    const seq = this._similarSeq.next();
    this._similarPath = path;
    this._similarMode = mode;
    this._similarOffset = 0;
    this._similarResults = [];
    this._similarHasMore = false;
    this.deps.view.setInspect({
      busy: true,
      message: null,
      mode,
      results: [],
      hasMore: false,
      loadingMore: false,
    });
    const res = await this.fetch(path, mode, SIMILAR_PAGE_SIZE);
    if (!this._similarSeq.isCurrent(seq)) return;
    if (!res.ok) {
      this.deps.view.setInspect({
        busy: false,
        message: res.error ?? "Similarity lookup failed",
        results: [],
        hasMore: false,
      });
      return;
    }
    const results = res.results ?? [];
    this._similarResults = results;
    this._similarOffset = results.length;
    const total = res.total ?? results.length;
    this._similarHasMore = results.length < total;
    this.deps.view.setInspect({
      busy: false,
      message: null,
      mode,
      results,
      hasMore: this._similarHasMore,
      loadingMore: false,
    });
    this.deps.warmStructures?.(results.map((r) => r.path));
  }

  /** Append the next page of similar results (called when the list nears its end). */
  private async loadMoreSimilar(path: string): Promise<void> {
    if (this._similarPath !== path || !this._similarHasMore) {
      this.deps.view.setInspect({ loadingMore: false });
      return;
    }
    const seq = this._similarSeq.next();
    const offset = this._similarOffset;
    this.deps.view.setInspect({ loadingMore: true });
    const res = await this.fetch(
      path,
      this._similarMode,
      SIMILAR_PAGE_SIZE,
      undefined,
      offset,
    );
    if (!this._similarSeq.isCurrent(seq)) return;
    if (!res.ok) {
      this._similarHasMore = false;
      this.deps.view.setInspect({ loadingMore: false, hasMore: false });
      return;
    }
    const page = res.results ?? [];
    const results = [...this._similarResults, ...page];
    this._similarResults = results;
    this._similarOffset = offset + page.length;
    const total = res.total ?? results.length;
    this._similarHasMore = page.length > 0 && this._similarOffset < total;
    this.deps.view.setInspect({
      loadingMore: false,
      results,
      hasMore: this._similarHasMore,
    });
    this.deps.warmStructures?.(page.map((r) => r.path));
  }

  /**
   * Coalesce a slider drag into at most one step per `PROXIMITY_THROTTLE_MS`
   * window: the first step runs immediately (so the map tracks the drag), the last
   * runs on the trailing edge (so the final value always lands). The returned
   * promise resolves once the applied step has finished, which keeps the tests
   * deterministic without exposing the timer.
   */
  private _scheduleProximity(
    query: ProximityQuery,
    level: number,
  ): Promise<void> {
    return this._proximity.call(query, level);
  }

  /** Apply the pending slider step with a fresh sequence token. */
  private _runProximity(query: ProximityQuery, level: number): Promise<void> {
    return this.setProximity(query, level, this._proximitySeq.next()).catch(
      () => {},
    );
  }

  /** Drop a pending slider step and release its waiters (superseded action). */
  private _cancelProximity(): void {
    this._proximity.cancel();
  }

  /**
   * Distance-filter slider: *level* is bipolar. Positive shrinks to the nearest
   * (100 − level)%; negative shrinks to the furthest (100 + level)%; 0 in the
   * centre reveals everything. The filter deliberately does *not* re-home the
   * view: the camera stays put while the visible set changes, so adjusting the
   * filter never yanks the map. *seq* guards the async ranking fetch: a
   * superseded step must not apply its stale result.
   */
  private async setProximity(
    query: ProximityQuery,
    level: number,
    seq: number,
  ): Promise<void> {
    const m = this.deps.model;
    const l = clamp(level, -100, 100);
    if (l === 0) {
      const all = new Set(m.allTracks.map((t) => t.path));
      this._proximityHidden = m.setProximityKeep(all, this._proximityHidden);
      this._syncProximityModifier(query, l);
      return;
    }
    const ranked = await this.rankedFor(query);
    if (ranked === null) {
      if (this._proximitySeq.isCurrent(seq)) {
        this.deps.view.setInspect({
          busy: false,
          message: this._rankingError ?? "No ranking available",
        });
        if (!this._proximityModifierId) this._hideWidget();
      }
      return;
    }
    if (!this._proximitySeq.isCurrent(seq)) return;
    this._applyProximityKeep(query, l, ranked);
  }

  /** Keep-percent shown in the inspector/chip for the active level. */
  private _proximityKeepPercent(): number {
    return keepPercentForLevel(this._proximityLevel);
  }

  /**
   * Resolve the ranking query: a multi-selection ranks from its centroid, a
   * single/missing selection falls back to the reference track. Selections past
   * the server's path cap also fall back to the reference track.
   */
  private _queryForSelection(fallbackPath: string): ProximityQuery {
    const m = this.deps.model;
    const selected = [...m.selected];
    if (selected.length > 1) {
      const ref = mostCentralSelectedTrack(m)?.path ?? fallbackPath;
      if (selected.length > SIMILAR_MAX_SELECTION_PATHS) {
        return { path: ref, paths: null };
      }
      return { path: ref, paths: selected };
    }
    if (selected.length === 1) return { path: selected[0], paths: null };
    return { path: fallbackPath, paths: null };
  }

  /** The query behind the active proximity modifier, if any. */
  private _activeQuery(): ProximityQuery | null {
    if (!this._proximityPath) return null;
    return { path: this._proximityPath, paths: this._proximityPaths };
  }

  /**
   * Re-home the active proximity filter to the current selection. An empty
   * selection keeps the filter anchored to its last query, so closing the
   * inspector or clearing selection does not drop the view modifier.
   */
  private _syncProximityToSelection(): void {
    if (!this._proximityModifierId || !this._proximityPath) return;
    const m = this.deps.model;
    if (m.selected.size === 0) return;
    const anchor = mostCentralSelectedTrack(m)?.path ?? null;
    if (!anchor) return;
    const next = this._queryForSelection(anchor);
    const current = this._activeQuery();
    if (current && proximityKey(current) === proximityKey(next)) return;
    this._cancelProximity();
    void this._reapplyProximity(next);
  }

  /**
   * Apply the current proximity percent/mode around *query*. Used when the
   * selection anchor or ranking direction changes; the ranking is cached per
   * query, so an unchanged anchor never refetches. If the new query has no
   * ranking, the stale old-anchor filter is cleared instead of kept.
   */
  private async _reapplyProximity(query: ProximityQuery): Promise<void> {
    const l = this._proximityLevel;
    if (l === 0) return;
    const seq = this._proximitySeq.next();
    const ranked = await this.rankedFor(query);
    if (!this._proximitySeq.isCurrent(seq)) return;
    if (ranked === null) return;
    this._applyProximityKeep(query, l, ranked);
  }

  private _applyProximityKeep(
    query: ProximityQuery,
    level: number,
    ranked: string[],
  ): void {
    const near = level > 0;
    const pct = keepPercentForLevel(level);
    const keepCount = Math.ceil((pct / 100) * ranked.length);
    const slice = near
      ? ranked.slice(0, keepCount)
      : ranked.slice(Math.max(0, ranked.length - keepCount));
    // The selection (or the single reference track) is always kept alongside
    // the centroid's nearest slice, mirroring the single-track anchor.
    const keep = new Set<string>([
      query.path,
      ...(query.paths ?? []),
      ...slice,
    ]);
    this._proximityHidden = this.deps.model.setProximityKeep(
      keep,
      this._proximityHidden,
    );
    this._syncProximityModifier(query, level);
  }

  /**
   * **A + scroll** changes the nearest/farthest filter percent. Anchors to the
   * hovered track when one is supplied, otherwise to the active filter or the
   * current selection; starts a filter from 100 % when none exists yet. When a
   * hovered track or cursor is supplied it also opens the map-native proximity
   * widget, with the slider following *cursor* and the pill anchored on the track.
   */
  adjustProximity(
    factor: number,
    hoveredPath?: string | null,
    cursor?: { x: number; y: number } | null,
  ): boolean {
    const m = this.deps.model;
    let query: ProximityQuery | null = null;
    if (hoveredPath && m.trackByPath(hoveredPath)) {
      query = { path: hoveredPath, paths: null };
    } else {
      query = this._activeQuery();
    }
    if (!query) {
      const anchor = mostCentralSelectedTrack(m)?.path ?? null;
      if (!anchor) return false;
      query = this._queryForSelection(anchor);
    }
    return this._nudgeProximity(query, factor, cursor);
  }

  private _nudgeProximity(
    query: ProximityQuery,
    factor: number,
    cursor?: { x: number; y: number } | null,
  ): boolean {
    const prev = this._proximityLevel;
    // Bipolar scroll: down shrinks to the nearest tracks, up shrinks to the
    // furthest (anti-track); both start from everything at the centre.
    const next = clamp(
      prev - (factor - 1) * PROXIMITY_SCROLL_STEP,
      -100,
      100,
    );
    const changed = Math.abs(next - prev) >= 0.01;
    if (!changed && !this._proximityModifierId && !this._widgetQuery) {
      return true;
    }
    this._proximityLevel = next;
    if (next !== 0) {
      this._rankMode = next < 0 ? "far" : "near";
      this._showWidget(query, next, cursor);
    }
    void this._scheduleProximity(query, next);
    return true;
  }

  /**
   * The proximity chip's slider moved. Applies the filter around the query the
   * modifier belongs to, so it works after the inspect card has closed.
   */
  async setProximityFromChip(percent: number): Promise<void> {
    const query = this._activeQuery();
    if (!query) return;
    await this._scheduleProximity(
      query,
      levelForKeep(percent, this._rankMode),
    );
  }

  /** Paint/update the map-native proximity widget around *query*. */
  private _showWidget(
    query: ProximityQuery,
    level: number,
    cursor?: { x: number; y: number } | null,
  ): void {
    this._widgetQuery = query;
    if (cursor) this._widgetCursor = cursor;
    if (!this.deps.mapView) return;
    const label =
      this.deps.model.trackByPath(query.path)?.filename ?? query.path;
    this.deps.mapView.showProximityWidget({
      path: query.path,
      label,
      level: clamp(level, -100, 100),
      cursor: this._widgetCursor ?? undefined,
    });
  }

  /** Remove the map-native proximity widget and forget its anchor/cursor. */
  private _hideWidget(): void {
    this._widgetQuery = null;
    this._widgetCursor = null;
    this.deps.mapView?.hideProximityWidget();
  }

  /**
   * Mirror the proximity filter as one chip: pushed on the first narrowing,
   * refreshed in place on each step, removed at 100 %. The chip's clear reveals
   * every track the slider hid.
   */
  private _syncProximityModifier(query: ProximityQuery, level: number): void {
    const l = clamp(level, -100, 100);
    this._proximityLevel = l;
    if (l === 0) {
      this._removeProximityModifier();
      return;
    }
    const near = l > 0;
    this._rankMode = near ? "near" : "far";
    const p = keepPercentForLevel(l);
    const label = this.deps.model.trackByPath(query.path)?.filename ?? query.path;
    const detail = `${near ? "nearest" : "anti-track"} ${Math.round(p)}%`;
    this._proximityPath = query.path;
    this._proximityPaths = query.paths;
    if (this._proximityModifierId) {
      this.deps.viewMods.update(this._proximityModifierId, {
        label,
        detail,
        value: p,
      });
    } else {
      this._proximityModifierId = this.deps.viewMods.push(
        {
          kind: "proximity",
          label,
          detail,
          value: p,
          matches: (t) =>
            !this.deps.model.proximityHiddenPaths.has(t.path),
        },
        () => this._clearProximity(),
      );
    }
    // Keep an already-open map widget in sync with the applied filter.
    if (this._widgetQuery) this._showWidget(query, l);
  }

  /** Drop the proximity chip without re-applying the filter. */
  private _removeProximityModifier(): void {
    const id = this._proximityModifierId;
    this._proximityModifierId = null;
    this._proximityPath = null;
    this._proximityPaths = null;
    this._proximityLevel = 0;
    if (id) this.deps.viewMods.remove(id);
    this._hideWidget();
  }

  /** Reveal every track the proximity slider hid and drop its chip. */
  private _clearProximity(): void {
    this._cancelProximity();
    this._proximitySeq.next();
    this._removeProximityModifier();
    const all = new Set(this.deps.model.allTracks.map((t) => t.path));
    this._proximityHidden = this.deps.model.setProximityKeep(
      all,
      this._proximityHidden,
    );
  }

  /** Drop library-scoped proximity state when switching libraries in place. */
  resetForLibrary(): void {
    this._cancelProximity();
    this._proximitySeq.next();
    this._similarSeq.next();
    this._removeProximityModifier();
    this._proximityLevel = 0;
    this._proximityHidden = new Set();
    this._rankingKey = null;
    this._ranking = [];
    this._rankMode = "near";
  }

  /**
   * The full near ranking for *path*, fetched once (paths only) and cached, so the
   * slider filters locally instead of paying a request per drag step. A drag burst
   * before the first fetch resolves shares that one in-flight request.
   */
  private rankedFor(query: ProximityQuery): Promise<string[] | null> {
    const key = proximityKey(query);
    if (this._rankingKey === key && this._ranking.length) {
      return Promise.resolve(this._ranking);
    }
    return this._rankingFlight.run(key, () => this.fetchRanking(query, key));
  }

  private async fetchRanking(
    query: ProximityQuery,
    key: string,
  ): Promise<string[] | null> {
    const res = await this.fetch(
      query.path,
      "near",
      PROXIMITY_ALL,
      query.paths ?? undefined,
    );
    // The pre-load is silent: the error is only surfaced when the slider
    // actually needs the ranking (see `setProximity`).
    if (!res.ok || !res.ranking?.length) {
      this._rankingError = res.error ?? "No ranking available";
      return null;
    }
    this._rankingError = null;
    this._rankingKey = key;
    this._ranking = res.ranking;
    return res.ranking;
  }

  /** Fetch, turning a thrown transport error into a failed response. */
  private async fetch(
    path: string,
    mode: "near" | "far",
    k: number,
    paths?: string[],
    offset = 0,
  ): Promise<SimilarResponse> {
    try {
      if (paths && paths.length)
        return offset
          ? await this.deps.fetchSimilar(path, mode, k, paths, offset)
          : await this.deps.fetchSimilar(path, mode, k, paths);
      if (offset)
        return await this.deps.fetchSimilar(
          path,
          mode,
          k,
          undefined,
          offset,
        );
      return await this.deps.fetchSimilar(path, mode, k);
    } catch (err) {
      return {
        ok: false,
        error: err instanceof Error ? err.message : "Similarity lookup failed",
      };
    }
  }
}
