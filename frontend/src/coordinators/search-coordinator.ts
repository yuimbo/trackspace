// ─── SearchCoordinator ───────────────────────────────────────
//
// Owns hybrid search: local metadata text matching over the loaded library plus
// semantic ranking against `/api/search`. It turns the merged hits into the
// canvas selection, feeds the result list, and publishes the matched paths for
// the map highlight. Extracted from `Controller` — the fetch/select/rank flow is
// independent of the DOM-heavy views, so the deps are structural and the
// coordinator is unit-testable.
//
// Search is whole-library: metadata is already loaded on the model, and the
// backend ranks every track with a cached AllMusicCaps embedding. The result
// list pages through that ranking on demand; the map only highlights the
// strongest similarity band (see `MAP_SIMILARITY_CUTOFF_RATIO`).

import { type Model } from "../model";
import {
  DEFAULT_SEARCH_MIN_SCORE_PCT,
  type SearchResult,
  type SearchMeta,
} from "../components/search-view";
import type { SearchFieldPoint } from "../components/canvas-view";
import { searchTracksByMetadata, type MetadataHit } from "../lib/track-search";
import type { ViewModifierSink } from "./view-modifier-coordinator";

/** Paged result-list size requested from the backend (per page). */
export const SEARCH_PAGE_SIZE = 100;

/** Default minimum score ratio (fraction of the best match) for the result band. */
export const MAP_SIMILARITY_CUTOFF_RATIO = DEFAULT_SEARCH_MIN_SCORE_PCT / 100;

/** Hard upper bound on the number of tracks highlighted in the map. */
export const MAP_MAX_RESULTS = 300;

/** Shape of ``GET /api/search``. */
export interface SearchResponse {
  ok: boolean;
  query?: string;
  /** Backend-normalised folder prefix the search was scoped to ("" = whole library). */
  folder?: string;
  results?: SearchResult[];
  offset?: number;
  limit?: number;
  /** Total number of ranked tracks (all pages). */
  total?: number;
  searched?: number;
  total_tracks?: number;
  /** Optional semantic field sample (kept for API compatibility). */
  field?: SearchFieldPoint[];
  error?: string;
}

/**
 * Merge metadata text hits with semantic hits: dedupe by path, keep the better
 * score, mark the source, and sort by descending score (path breaks ties).
 */
export function mergeSearchResults(
  semantic: readonly SearchResult[],
  text: readonly MetadataHit[],
  limit: number,
): SearchResult[] {
  const byPath = new Map<string, SearchResult>();
  for (const r of semantic) {
    byPath.set(r.path, { ...r });
  }
  for (const h of text) {
    const prev = byPath.get(h.path);
    const match = { field: h.field, value: h.value };
    if (prev) {
      byPath.set(h.path, {
        ...prev,
        score: Math.max(prev.score, h.score),
        source: "both",
        match,
      });
    } else {
      byPath.set(h.path, {
        path: h.path,
        score: h.score,
        section: null,
        source: "text",
        match,
      });
    }
  }
  return [...byPath.values()]
    .sort(
      (a, b) =>
        b.score - a.score || (a.path < b.path ? -1 : a.path > b.path ? 1 : 0),
    )
    .slice(0, limit);
}

/** The parts of `SearchView` this coordinator drives (structural for tests). */
export interface SearchViewLike {
  setBusy(busy: boolean): void;
  clear(): void;
  showError(message: string): void;
  renderResults(
    results: SearchResult[],
    meta: SearchMeta,
    append?: boolean,
  ): void;
  onLoadMore: (() => void) | null;
}

export interface SearchCoordinatorDeps {
  model: Model;
  view: SearchViewLike;
  /** The active-view-modifier stack: a live search is one chip. */
  viewMods: ViewModifierSink;
  /**
   * Fetch one page of ranked matches (injectable so tests avoid `fetch`).
   * ``folder`` is the normalised folder prefix ("" = whole library).
   */
  fetchResults(
    query: string,
    offset: number,
    limit: number,
    folder: string,
  ): Promise<SearchResponse>;
  /** Fit the canvas viewport to the given paths (result-row focus). */
  fitToPaths(paths: string[]): void;
  /** Publish the landmark field to the canvas (``null`` clears it). */
  setField(field: SearchFieldPoint[] | null): void;
  /** Publish the matched paths to the canvas (``null`` clears the fade). */
  setResults(paths: string[] | null): void;
}

/** Keep results within *ratio* of *top* (a lower-bound band for negative tops). */
function scoreCutoff(top: number, ratio: number): number {
  if (!Number.isFinite(top)) return -Infinity;
  return top > 0 ? top * ratio : top - 0.05;
}

/** Max of *values* without spreading a potentially large array into `Math.max`. */
function maxOf(values: Iterable<number>): number {
  let top = -Infinity;
  for (const v of values) if (v > top) top = v;
  return top;
}

export class SearchCoordinator {
  private _lastQuery = "";
  /** Id of the active `search` modifier, or null when no search is live. */
  private _modifierId: string | null = null;
  /** Invalidates in-flight responses when the query changes or is cleared. */
  private _generation = 0;
  /** Semantic hits loaded so far, in rank order (all pages fetched). */
  private _semantic: SearchResult[] = [];
  /** Raw semantic similarity by path, for the map cutoff. */
  private _semanticScores = new Map<string, number>();
  /** Local metadata text hits for the current query. */
  private _textHits: MetadataHit[] = [];
  /** Total ranked results reported by the backend (all pages). */
  private _total = 0;
  /** Next semantic offset to request. */
  private _nextOffset = 0;
  private _hasMore = false;
  private _loading = false;
  private _note: string | null = null;
  /** Restrict search to the model's active folder. */
  private _folderScoped = false;
  /** Folder prefix the active query was run against. */
  private _activeFolder = "";
  /** Minimum score band as a fraction of the best match (0 = everything). */
  private _minScoreRatio = MAP_SIMILARITY_CUTOFF_RATIO;
  /** Paths currently listed/highlighted by the last publish (visible results). */
  private _visiblePaths: string[] = [];

  constructor(private deps: SearchCoordinatorDeps) {
    deps.view.onLoadMore = () => {
      void this.loadMore();
    };
  }

  /** Clear the result list (the box clears itself) and drop the modifier. */
  clear(): void {
    if (this._modifierId) {
      const id = this._modifierId;
      this._modifierId = null;
      this.deps.viewMods.remove(id);
    }
    this._clearState();
  }

  /** Revert the canvas + panel state without touching the modifier stack. */
  private _clearState(): void {
    this._generation++;
    this._lastQuery = "";
    this._semantic = [];
    this._semanticScores.clear();
    this._textHits = [];
    this._total = 0;
    this._nextOffset = 0;
    this._hasMore = false;
    this._loading = false;
    this._note = null;
    this._activeFolder = "";
    this._visiblePaths = [];
    this.deps.model.searchSections = new Map();
    this.deps.setField(null);
    this.deps.setResults(null);
    this.deps.view.clear();
  }

  /** Folder prefix for the active scope ("" when unscoped or at the root). */
  private _scopeFolder(): string {
    if (!this._folderScoped) return "";
    return this.deps.model.folder ?? "";
  }

  /**
   * Toggle folder-scoped search and re-run the live query against the new scope.
   * Scope applies to both hybrid branches: metadata hits are filtered locally
   * with the same folder-prefix rule, and the backend filters semantic candidates.
   */
  async setFolderScope(enabled: boolean): Promise<void> {
    if (this._folderScoped === enabled) return;
    this._folderScoped = enabled;
    if (this._lastQuery) await this.search(this._lastQuery);
  }

  /**
   * Re-run an active scoped search when the active folder changed. Called on
   * model changes; the folder comparison keeps selection-only changes free.
   */
  async refreshFolderScope(): Promise<void> {
    if (!this._folderScoped || !this._lastQuery) return;
    if (this._scopeFolder() === this._activeFolder) return;
    await this.search(this._lastQuery);
  }

  /** Set the minimum-score band (ratio of the best match, 0–1). */
  setMinScore(ratio: number): void {
    const next = Number.isFinite(ratio) ? Math.min(1, Math.max(0, ratio)) : 0;
    if (next === this._minScoreRatio) return;
    this._minScoreRatio = next;
    if (!this._lastQuery) return;
    if (!this._semantic.length && !this._textHits.length) return;
    this._publish(false, false, false);
  }

  /** Select every track currently visible in the result list. */
  selectAllResults(): void {
    if (!this._visiblePaths.length) return;
    this.deps.model.replaceSelection(this._visiblePaths);
  }

  /**
   * Encode *rawQuery* server-side and make the top similarity band the
   * selection/map highlight. Later pages are loaded lazily by the virtual list.
   *
   * A later query always wins: a response that arrives after a newer query was
   * submitted is dropped rather than overwriting the newer results.
   */
  async search(rawQuery: string): Promise<void> {
    const query = rawQuery.trim();
    this._lastQuery = query;
    const gen = ++this._generation;
    if (!query) {
      this.clear();
      return;
    }

    const m = this.deps.model;
    const folder = this._scopeFolder();
    this._activeFolder = folder;
    // Metadata matching is local and instant; it still covers tracks without a
    // AllMusicCaps embedding, and becomes the fallback when semantic ranking is down.
    // Folder scope narrows the local branch through the shared HoverTarget matcher.
    const candidates = folder
      ? m.allTracks.filter((t) =>
          m.trackMatchesHoverTarget(t, { kind: "folder", prefix: folder }),
        )
      : m.allTracks;
    this._textHits = searchTracksByMetadata(
      candidates,
      query,
      Number.MAX_SAFE_INTEGER,
    );
    this._semantic = [];
    this._semanticScores.clear();
    this._total = 0;
    this._nextOffset = 0;
    this._hasMore = false;
    this._loading = false;
    this._note = null;

    this.deps.view.setBusy(true);
    await this._fetchPage(query, gen, 0, true, folder);
    if (gen !== this._generation) return;
    this.deps.view.setBusy(false);
  }

  /** Load the next semantic page (called by the virtual list near its end). */
  async loadMore(): Promise<void> {
    if (this._loading || !this._hasMore || !this._lastQuery) return;
    await this._fetchPage(
      this._lastQuery,
      this._generation,
      this._nextOffset,
      false,
      this._activeFolder,
    );
  }

  private async _fetchPage(
    query: string,
    gen: number,
    offset: number,
    initial: boolean,
    folder: string,
  ): Promise<void> {
    this._loading = true;
    let body: SearchResponse | null = null;
    let fetchError: string | null = null;
    try {
      body = await this.deps.fetchResults(query, offset, SEARCH_PAGE_SIZE, folder);
    } catch (err) {
      fetchError = err instanceof Error ? err.message : String(err);
    }
    if (gen !== this._generation) return;
    this._loading = false;

    // A failed semantic fetch with no text fallback behaves as before: surface
    // the error and drop the chip. With text matches, keep the usable result set
    // and note that similarity is unavailable.
    if (!body) {
      if (initial) {
        if (this._textHits.length === 0) {
          this.deps.setField(null);
          this.deps.view.showError(fetchError ?? "Search failed");
          this._dropModifier();
          return;
        }
        this._note = `similarity unavailable: ${fetchError ?? "Search failed"}`;
        this._total = this._textHits.length;
        this._hasMore = false;
        this._syncModifier(query);
        this._publish(true);
        return;
      }
      this._hasMore = false;
      return;
    }

    const m = this.deps.model;
    const raw = body.results ?? [];
    // Drop hits for files added since the last library load: the model cannot
    // resolve them, so they must not enter the selection. The raw page size
    // still advances the offset so later backend pages stay aligned.
    const page = raw.filter((r) => m.trackByPath(r.path));
    for (const r of page) {
      this._semantic.push(r);
      this._semanticScores.set(r.path, r.score);
    }
    this._nextOffset = offset + raw.length;
    const total =
      typeof body.total === "number"
        ? body.total
        : (body.searched ?? offset + raw.length);
    this._total = Math.max(total, this._semantic.length);
    this._hasMore = raw.length > 0 && this._nextOffset < total;
    if (fetchError) {
      this._note = `similarity unavailable: ${fetchError}`;
    } else if (initial) {
      this._note = null;
    }

    this._syncModifier(query);
    this._publish(initial);
  }

  private _dropModifier(): void {
    if (!this._modifierId) return;
    const id = this._modifierId;
    this._modifierId = null;
    this.deps.viewMods.remove(id);
  }

  /** One live search is an active view modifier: refresh its chip in place. */
  private _syncModifier(query: string): void {
    if (this._modifierId) {
      this.deps.viewMods.update(this._modifierId, { label: query });
    } else {
      this._modifierId = this.deps.viewMods.push(
        { kind: "search", label: query },
        () => {
          this._modifierId = null;
          this._clearState();
        },
      );
    }
  }

  /** Results whose score is within the active minimum-score band. */
  private _mapResults(merged: readonly SearchResult[]): SearchResult[] {
    if (!merged.length) return [];
    const semTop = maxOf(this._semanticScores.values());
    const semCutoff = scoreCutoff(semTop, this._minScoreRatio);
    const textTop = maxOf(this._textHits.map((h) => h.score));
    const textCutoff = scoreCutoff(textTop, this._minScoreRatio);

    const out: SearchResult[] = [];
    for (const r of merged) {
      const sem = this._semanticScores.get(r.path);
      const keep = sem !== undefined ? sem >= semCutoff : r.score >= textCutoff;
      if (!keep) continue;
      out.push(r);
      if (out.length >= MAP_MAX_RESULTS) break;
    }
    return out;
  }

  private _publish(
    initial: boolean,
    append = !initial,
    replaceSelection = initial,
  ): void {
    const m = this.deps.model;
    const merged = mergeSearchResults(
      this._semantic,
      this._textHits,
      Number.MAX_SAFE_INTEGER,
    );
    const mapHits = this._mapResults(merged);
    const visiblePaths = mapHits.map((r) => r.path);
    this._visiblePaths = visiblePaths;
    // The list and the map show the same threshold band. Once the ranked tail
    // drops below the threshold (or the hard cap is reached) there is nothing
    // further to page through.
    const semTop = maxOf(this._semanticScores.values());
    const semCutoff = scoreCutoff(semTop, this._minScoreRatio);
    const tail = this._semantic[this._semantic.length - 1];
    this._hasMore =
      this._nextOffset < this._total &&
      this._semantic.length > 0 &&
      !(tail && tail.score < semCutoff) &&
      mapHits.length < MAP_MAX_RESULTS;
    m.searchSections = new Map(
      merged
        .filter(
          (r): r is SearchResult & { section: number } =>
            typeof r.section === "number" && Number.isFinite(r.section),
        )
        .map((r) => [r.path, r.section]),
    );
    if (replaceSelection) {
      m.replaceSelection(visiblePaths);
    }
    // Highlight and fade in the map: matched paths glow, the rest recede.
    this.deps.setResults(visiblePaths);
    this.deps.setField(mapHits.map((r) => ({ path: r.path, score: r.score })));
    const meta: SearchMeta = {
      total: mapHits.length,
      ...(this._note ? { note: this._note } : {}),
    };
    this.deps.view.renderResults(mapHits, meta, append);
  }

  /** Focus one hit: select it alone and fit the viewport to it. */
  focusResult(path: string): void {
    this.deps.model.replaceSelection([path]);
    this.deps.fitToPaths([path]);
  }
}
