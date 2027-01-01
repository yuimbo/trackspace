import { describe, expect, it, vi } from "vitest";
import { Model, type Track, type ViewModifier } from "../model";
import {
  SearchCoordinator,
  SEARCH_PAGE_SIZE,
  type SearchResponse,
} from "./search-coordinator";
import type { ViewModifierSink } from "./view-modifier-coordinator";
import type { SearchResult } from "../components/search-view";

// ─── Fakes ───────────────────────────────────────────────────

/** In-memory stand-in for the active-view-modifier stack. */
function makeViewMods() {
  let seq = 0;
  const stack: ViewModifier[] = [];
  const clearers = new Map<string, () => void>();
  const sink: ViewModifierSink = {
    push: (mod, clear) => {
      const id = `vm-${++seq}`;
      stack.push({ ...mod, id });
      clearers.set(id, clear);
      return id;
    },
    update: (id, patch) => {
      const i = stack.findIndex((m) => m.id === id);
      if (i >= 0) stack[i] = { ...stack[i], ...patch };
    },
    dismiss: (id) => {
      const clear = clearers.get(id);
      if (!clear) return;
      clearers.delete(id);
      const i = stack.findIndex((m) => m.id === id);
      if (i >= 0) stack.splice(i, 1);
      clear();
    },
    remove: (id) => {
      if (!id) return;
      clearers.delete(id);
      const i = stack.findIndex((m) => m.id === id);
      if (i >= 0) stack.splice(i, 1);
    },
    find: (kind) => stack.find((m) => m.kind === kind),
  };
  return { sink, stack };
}

function makeTrack(over: Partial<Track> = {}): Track {
  return {
    path: "a.mp3",
    filename: "a.mp3",
    folder: "",
    artist: "",
    title: "",
    ...over,
  };
}

function makeHarness(fetchImpl: (q: string, limit: number) => Promise<SearchResponse>) {
  const model = new Model();
  model.setAllTracks([
    makeTrack({ path: "a.mp3" }),
    makeTrack({ path: "b.mp3" }),
  ]);
  const view = {
    setBusy: vi.fn(),
    clear: vi.fn(),
    showError: vi.fn(),
    renderResults: vi.fn(),
    onLoadMore: null as null | (() => void),
  };
  const viewMods = makeViewMods();
  const fitToPaths = vi.fn();
  const setField = vi.fn();
  const setResults = vi.fn();
  const fetchResults = vi.fn(fetchImpl);
  const coord = new SearchCoordinator({
    model,
    view,
    viewMods: viewMods.sink,
    fetchResults,
    fitToPaths,
    setField,
    setResults,
  });
  return { model, view, viewMods, fetchResults, fitToPaths, setField, setResults, coord };
}

const HITS: SearchResponse = {
  ok: true,
  results: [
    { path: "b.mp3", score: 0.9 },
    { path: "a.mp3", score: 0.85 },
  ],
  total: 2,
  searched: 2,
  total_tracks: 2,
};

// ─── Tests ───────────────────────────────────────────────────

describe("SearchCoordinator", () => {
  it("clears the results and skips the fetch for a blank query", async () => {
    const { coord, view, fetchResults } = makeHarness(async () => HITS);
    await coord.search("   ");
    expect(fetchResults).not.toHaveBeenCalled();
    expect(view.clear).toHaveBeenCalledTimes(1);
  });

  it("clears the canvas field for a blank query", async () => {
    const { coord, setField } = makeHarness(async () => HITS);
    await coord.search("   ");
    expect(setField).toHaveBeenCalledWith(null);
  });

  it("publishes the matched result paths + scores as map highlights", async () => {
    const { coord, setField } = makeHarness(async () => HITS);
    await coord.search("x");
    expect(setField).toHaveBeenCalledWith([
      { path: "b.mp3", score: 0.9 },
      { path: "a.mp3", score: 0.85 },
    ]);
  });

  it("clears the canvas field when the fetch fails", async () => {
    const { coord, setField } = makeHarness(async () => {
      throw new Error("boom");
    });
    await coord.search("x");
    expect(setField).toHaveBeenCalledWith(null);
  });

  it("publishes the matched paths so the canvas can fade the rest", async () => {
    const { coord, setResults } = makeHarness(async () => HITS);
    await coord.search("x");
    expect(setResults).toHaveBeenCalledWith(["b.mp3", "a.mp3"]);
  });

  it("trims the query and passes it with the result limit", async () => {
    const { coord, fetchResults } = makeHarness(async () => HITS);
    await coord.search("  dark techno  ");
    expect(fetchResults).toHaveBeenCalledWith(
      "dark techno",
      0,
      SEARCH_PAGE_SIZE,
      "",
    );
  });

  it("makes the ranked hits the selection and renders them", async () => {
    const { coord, model, view } = makeHarness(async () => HITS);
    await coord.search("x");
    expect([...model.selected]).toEqual(["b.mp3", "a.mp3"]);
    expect(view.renderResults).toHaveBeenCalledWith(
      HITS.results,
      { total: 2 },
      false,
    );
  });

  it("toggles the busy state around the fetch", async () => {
    const { coord, view } = makeHarness(async () => HITS);
    await coord.search("x");
    expect(view.setBusy.mock.calls).toEqual([[true], [false]]);
  });

  it("drops hits the model does not know", async () => {
    const response: SearchResponse = {
      ok: true,
      results: [
        { path: "ghost.mp3", score: 0.8 },
        { path: "a.mp3", score: 0.4 },
      ],
      searched: 3,
      total_tracks: 3,
    };
    const { coord, model, view } = makeHarness(async () => response);
    await coord.search("x");
    expect([...model.selected]).toEqual(["a.mp3"]);
    expect(view.renderResults).toHaveBeenCalledWith(
      [{ path: "a.mp3", score: 0.4 }],
      { total: 1 },
      false,
    );
  });

  it("ignores a response superseded by a newer query", async () => {
    let resolveFirst!: (body: SearchResponse) => void;
    const first = new Promise<SearchResponse>((res) => {
      resolveFirst = res;
    });
    const second: SearchResponse = {
      ok: true,
      results: [{ path: "a.mp3", score: 0.1 }],
      searched: 2,
      total_tracks: 2,
    };
    const { coord, model, view, fetchResults } = makeHarness(async () => HITS);
    fetchResults
      .mockReturnValueOnce(first)
      .mockReturnValueOnce(Promise.resolve(second));

    const stale = coord.search("old");
    const fresh = coord.search("new");
    resolveFirst(HITS);
    await Promise.all([stale, fresh]);

    expect([...model.selected]).toEqual(["a.mp3"]);
    expect(view.renderResults).toHaveBeenCalledTimes(1);
  });

  it("surfaces a fetch failure without touching the selection", async () => {
    const { coord, model, view } = makeHarness(async () => {
      throw new Error("AllMusicCaps model is still loading");
    });
    model.selected.add("a.mp3");
    await coord.search("x");
    expect(view.setBusy.mock.calls).toEqual([[true], [false]]);
    expect(view.showError).toHaveBeenCalledWith("AllMusicCaps model is still loading");
    expect(view.renderResults).not.toHaveBeenCalled();
    expect([...model.selected]).toEqual(["a.mp3"]);
  });

  it("focuses one hit by selecting it alone and fitting the view", () => {
    const { coord, model, fitToPaths } = makeHarness(async () => HITS);
    model.selected.add("a.mp3");
    coord.focusResult("b.mp3");
    expect([...model.selected]).toEqual(["b.mp3"]);
    expect(fitToPaths).toHaveBeenCalledWith(["b.mp3"]);
  });

  it("clears the panel, the canvas field, and the fade", () => {
    const { coord, view, setField, setResults } = makeHarness(async () => HITS);
    coord.clear();
    expect(view.clear).toHaveBeenCalledTimes(1);
    expect(setField).toHaveBeenCalledWith(null);
    expect(setResults).toHaveBeenCalledWith(null);
  });

  it("pushes one search chip once the search is active", async () => {
    const { coord, viewMods } = makeHarness(async () => HITS);
    await coord.search("dark techno");
    expect(viewMods.stack).toEqual([
      { id: "vm-1", kind: "search", label: "dark techno" },
    ]);
  });

  it("refreshes the same chip on a later query instead of stacking", async () => {
    const { coord, viewMods } = makeHarness(async () => HITS);
    await coord.search("dark techno");
    await coord.search("dark ambient");
    expect(viewMods.stack).toHaveLength(1);
    expect(viewMods.stack[0].label).toBe("dark ambient");
  });

  it("drops the chip when the search is cleared", async () => {
    const { coord, viewMods } = makeHarness(async () => HITS);
    await coord.search("x");
    coord.clear();
    expect(viewMods.stack).toEqual([]);
  });

  it("drops the chip for a blank query", async () => {
    const { coord, viewMods } = makeHarness(async () => HITS);
    await coord.search("x");
    await coord.search("   ");
    expect(viewMods.stack).toEqual([]);
  });

  it("drops the chip when the fetch fails", async () => {
    const { coord, viewMods } = makeHarness(async () => {
      throw new Error("boom");
    });
    await coord.search("x");
    expect(viewMods.stack).toEqual([]);
  });

  it("clears the canvas state when the chip is dismissed", async () => {
    const { coord, viewMods, setField, setResults, view } = makeHarness(
      async () => HITS,
    );
    await coord.search("x");
    viewMods.sink.dismiss("vm-1");
    expect(setField).toHaveBeenCalledWith(null);
    expect(setResults).toHaveBeenCalledWith(null);
    expect(view.clear).toHaveBeenCalled();
  });

  it("merges metadata text hits with semantic hits", async () => {
    const { coord, model, view, setResults } = makeHarness(async () => ({
      ok: true,
      results: [{ path: "b.mp3", score: 0.4 }],
      searched: 2,
      total_tracks: 2,
    }));
    model.setAllTracks([
      makeTrack({
        path: "a.mp3",
        title: "Café Cabaret",
        artist: "Solomun",
      }),
      makeTrack({ path: "b.mp3", title: "Other" }),
    ]);
    await coord.search("cafe solomun");
    const results = view.renderResults.mock.calls[0][0] as SearchResult[];
    expect(results.map((r) => r.path)).toEqual(["a.mp3", "b.mp3"]);
    expect(results[0]).toMatchObject({
      path: "a.mp3",
      source: "text",
      match: { field: "title" },
    });
    expect(results[1]).toMatchObject({ path: "b.mp3", score: 0.4 });
    expect(setResults).toHaveBeenCalledWith(["a.mp3", "b.mp3"]);
  });

  it("marks a hit found by both text and semantics", async () => {
    const { coord, model, view } = makeHarness(async () => HITS);
    model.setAllTracks([
      makeTrack({ path: "a.mp3", title: "Ambient Light" }),
      makeTrack({ path: "b.mp3", title: "Other" }),
    ]);
    await coord.search("ambient");
    const results = view.renderResults.mock.calls[0][0] as SearchResult[];
    expect(results.find((r) => r.path === "a.mp3")).toMatchObject({
      source: "both",
      match: { field: "title" },
    });
  });

  it("loads the next page on demand and appends it", async () => {
    const page1: SearchResponse = {
      ok: true,
      results: [
        { path: "b.mp3", score: 0.9 },
        { path: "a.mp3", score: 0.85 },
      ],
      total: 3,
    };
    const page2: SearchResponse = {
      ok: true,
      results: [{ path: "c.mp3", score: 0.84 }],
      total: 3,
    };
    const { coord, model, view, fetchResults } = makeHarness(async (_q, offset) =>
      offset === 0 ? page1 : page2,
    );
    model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    await coord.search("x");
    expect(fetchResults).toHaveBeenCalledWith("x", 0, SEARCH_PAGE_SIZE, "");
    expect(view.renderResults).toHaveBeenCalledTimes(1);
    expect(view.renderResults.mock.calls[0][2]).toBe(false);

    view.onLoadMore?.();
    await Promise.resolve();
    await Promise.resolve();

    expect(fetchResults).toHaveBeenLastCalledWith(
      "x",
      2,
      SEARCH_PAGE_SIZE,
      "",
    );
    expect(view.renderResults).toHaveBeenCalledTimes(2);
    expect(view.renderResults.mock.calls[1][2]).toBe(true);
    const appended = view.renderResults.mock.calls[1][0] as SearchResult[];
    expect(appended.map((r) => r.path)).toEqual(["b.mp3", "a.mp3", "c.mp3"]);
  });

  it("caps both the map highlight and the list with the same similarity cutoff", async () => {
    const { coord, model, view, setField, setResults } = makeHarness(async () => ({
      ok: true,
      results: [
        { path: "b.mp3", score: 0.9 },
        { path: "a.mp3", score: 0.2 },
      ],
      total: 2,
    }));
    await coord.search("x");
    expect([...model.selected]).toEqual(["b.mp3"]);
    expect(setResults).toHaveBeenCalledWith(["b.mp3"]);
    expect(setField).toHaveBeenCalledWith([{ path: "b.mp3", score: 0.9 }]);
    const listed = view.renderResults.mock.calls[0][0] as SearchResult[];
    expect(listed.map((r) => r.path)).toEqual(["b.mp3"]);
    expect(view.renderResults.mock.calls[0][1]).toEqual({ total: 1 });
  });

  it("keeps metadata matches when semantic ranking fails", async () => {
    const { coord, model, view, viewMods, setField } = makeHarness(async () => {
      throw new Error("AllMusicCaps model is still loading");
    });
    model.setAllTracks([
      makeTrack({ path: "a.mp3", title: "Ambient Light" }),
      makeTrack({ path: "b.mp3", title: "Other" }),
    ]);
    await coord.search("ambient");
    expect([...model.selected]).toEqual(["a.mp3"]);
    expect(setField).toHaveBeenCalledWith([{ path: "a.mp3", score: expect.any(Number) }]);
    expect(viewMods.stack[0]).toMatchObject({ kind: "search", label: "ambient" });
    const [results, meta] = view.renderResults.mock.calls[0];
    expect(results[0].path).toBe("a.mp3");
    expect(meta.note).toContain("AllMusicCaps model is still loading");
  });

  it("scopes semantic and metadata search to the active folder", async () => {
    const { coord, model, view, fetchResults } = makeHarness(async () => ({
      ok: true,
      results: [],
      total: 0,
      searched: 0,
      total_tracks: 3,
    }));
    model.folder = "rock";
    model.setAllTracks([
      makeTrack({ path: "rock/a.mp3", folder: "rock", title: "Ambient Dawn" }),
      makeTrack({ path: "jazz/b.mp3", folder: "jazz", title: "Ambient Night" }),
      makeTrack({ path: "rock/sub/c.mp3", folder: "rock/sub", title: "Other" }),
    ]);
    await coord.setFolderScope(true);
    await coord.search("ambient");
    expect(fetchResults).toHaveBeenCalledWith(
      "ambient",
      0,
      SEARCH_PAGE_SIZE,
      "rock",
    );
    // Local metadata hits use the same folder-prefix rule: rock + subfolder only.
    const results = view.renderResults.mock.calls[0][0] as SearchResult[];
    expect(results.map((r) => r.path)).toEqual(["rock/a.mp3"]);
    expect([...model.selected]).toEqual(["rock/a.mp3"]);
  });

  it("re-runs a live scoped search when the scope or active folder changes", async () => {
    const { coord, model, fetchResults } = makeHarness(async () => ({
      ok: true,
      results: [{ path: "a.mp3", score: 0.9 }],
      total: 1,
    }));
    await coord.search("x");
    expect(fetchResults).toHaveBeenLastCalledWith(
      "x",
      0,
      SEARCH_PAGE_SIZE,
      "",
    );

    model.folder = "rock";
    await coord.setFolderScope(true);
    expect(fetchResults).toHaveBeenLastCalledWith(
      "x",
      0,
      SEARCH_PAGE_SIZE,
      "rock",
    );

    model.folder = "jazz";
    await coord.refreshFolderScope();
    expect(fetchResults).toHaveBeenLastCalledWith(
      "x",
      0,
      SEARCH_PAGE_SIZE,
      "jazz",
    );

    // Selection/folder-neutral model changes do not refetch.
    const calls = fetchResults.mock.calls.length;
    await coord.refreshFolderScope();
    expect(fetchResults).toHaveBeenCalledTimes(calls);
  });

  it("filters visible results by the minimum-score band without changing selection", async () => {
    const { coord, model, view } = makeHarness(async () => ({
      ok: true,
      results: [
        { path: "b.mp3", score: 0.9 },
        { path: "a.mp3", score: 0.85 },
      ],
      total: 2,
    }));
    await coord.search("x");
    expect([...model.selected]).toEqual(["b.mp3", "a.mp3"]);

    model.replaceSelection(["b.mp3"]);
    coord.setMinScore(0.96);
    const lastCall = () =>
      view.renderResults.mock.calls[view.renderResults.mock.calls.length - 1];
    const results = lastCall()[0] as SearchResult[];
    expect(results.map((r) => r.path)).toEqual(["b.mp3"]);
    expect([...model.selected]).toEqual(["b.mp3"]);

    coord.setMinScore(0.5);
    const widened = lastCall()[0] as SearchResult[];
    expect(widened.map((r) => r.path)).toEqual(["b.mp3", "a.mp3"]);
  });

  it("selects all visible result tracks through the model selection API", async () => {
    const { coord, model } = makeHarness(async () => HITS);
    await coord.search("x");
    coord.focusResult("b.mp3");
    expect([...model.selected]).toEqual(["b.mp3"]);
    coord.selectAllResults();
    expect([...model.selected]).toEqual(["b.mp3", "a.mp3"]);
  });
});
