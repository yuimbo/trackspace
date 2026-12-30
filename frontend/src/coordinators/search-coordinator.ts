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
// backend ranks every track with a cached AllMusicCaps embedding.

import { type Model } from "../model";
import type { SearchResult, SearchMeta } from "../components/search-view";
import type { SearchFieldPoint } from "../components/canvas-view";
import { searchTracksByMetadata } from "../lib/track-search";
import type { ViewModifierSink } from "./view-modifier-coordinator";

/** Ranked result list size requested from the backend (1–200). */
export const SEARCH_LIMIT = 50;

/** Shape of ``GET /api/search``. */
export interface SearchResponse {
  ok: boolean;
  query?: string;
  results?: SearchResult[];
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
  text: ReturnType<typeof searchTracksByMetadata>,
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
  renderResults(results: SearchResult[], meta: SearchMeta): void;
}

export interface SearchCoordinatorDeps {
  model: Model;
  view: SearchViewLike;
  /** The active-view-modifier stack: a live search is one chip. */
  viewMods: ViewModifierSink;
  /** Fetch ranked matches for a query (injectable so tests avoid `fetch`). */
  fetchResults(query: string, limit: number): Promise<SearchResponse>;
  /** Fit the canvas viewport to the given paths (result-row focus). */
  fitToPaths(paths: string[]): void;
  /** Publish the landmark field to the canvas (``null`` clears it). */
  setField(field: SearchFieldPoint[] | null): void;
  /** Publish the matched paths to the canvas (``null`` clears the fade). */
  setResults(paths: string[] | null): void;
}

export class SearchCoordinator {
  private _lastQuery = "";
  /** Id of the active `search` modifier, or null when no search is live. */
  private _modifierId: string | null = null;

  constructor(private deps: SearchCoordinatorDeps) {}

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
    this._lastQuery = "";
    this.deps.model.searchSections = new Map();
    this.deps.setField(null);
    this.deps.setResults(null);
    this.deps.view.clear();
  }

  /**
   * Encode *rawQuery* server-side and make the ranked hits the selection.
   *
   * A later query always wins: a response that arrives after a newer query was
   * submitted is dropped rather than overwriting the newer results.
   */
  async search(rawQuery: string): Promise<void> {
    const query = rawQuery.trim();
    this._lastQuery = query;
    if (!query) {
      this.clear();
      return;
    }

    const m = this.deps.model;
    // Metadata matching is local and instant; it still covers tracks without a
    // AllMusicCaps embedding, and becomes the fallback when semantic ranking is down.
    const textHits = searchTracksByMetadata(m.allTracks, query, SEARCH_LIMIT);

    this.deps.view.setBusy(true);
    let body: SearchResponse | null = null;
    let fetchError: string | null = null;
    try {
      body = await this.deps.fetchResults(query, SEARCH_LIMIT);
    } catch (err) {
      fetchError = err instanceof Error ? err.message : String(err);
    }
    if (this._lastQuery !== query) return;
    this.deps.view.setBusy(false);

    // A failed semantic fetch with no text fallback behaves as before: surface
    // the error and drop the chip. With text matches, keep the usable result set
    // and note that similarity is unavailable.
    if (!body && textHits.length === 0) {
      this.deps.setField(null);
      this.deps.view.showError(fetchError ?? "Search failed");
      if (this._modifierId) {
        const id = this._modifierId;
        this._modifierId = null;
        this.deps.viewMods.remove(id);
      }
      return;
    }

    const semantic = (body?.results ?? []).filter((r) => m.trackByPath(r.path));
    // Drop hits for files added since the last library load: the model cannot
    // resolve them, so they must not enter the selection.
    const results = body
      ? mergeSearchResults(semantic, textHits, SEARCH_LIMIT)
      : mergeSearchResults([], textHits, SEARCH_LIMIT);
    m.replaceSelection(results.map((r) => r.path));
    // Highlight and fade in the map: matched paths glow, the rest recede.
    this.deps.setResults(results.map((r) => r.path));
    this.deps.setField(
      results.map((r) => ({ path: r.path, score: r.score })),
    );
    // Remember where each hit matched so the preview auditions that section.
    m.searchSections = new Map(
      results
        .filter(
          (r): r is SearchResult & { section: number } =>
            typeof r.section === "number" && Number.isFinite(r.section),
        )
        .map((r) => [r.path, r.section]),
    );
    // A live search is an active view modifier: one chip, refreshed in place so a
    // keystroke burst does not stack chips.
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
    this.deps.view.renderResults(results, {
      searched: body?.searched ?? 0,
      totalTracks: body?.total_tracks ?? m.allTracks.length,
      ...(fetchError ? { note: `similarity unavailable: ${fetchError}` } : {}),
    });
  }

  /** Focus one hit: select it alone and fit the viewport to it. */
  focusResult(path: string): void {
    this.deps.model.replaceSelection([path]);
    this.deps.fitToPaths([path]);
  }
}
