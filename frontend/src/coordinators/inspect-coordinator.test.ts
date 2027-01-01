import { describe, expect, it, vi } from "vitest";
import { Model, type Track, type ViewModifier } from "../model";
import { emptySteer, type InspectState } from "../lib/tooltip";
import {
  DESCRIBE_LIMIT,
  InspectCoordinator,
  PROXIMITY_ALL,
  SIMILAR_MAX_SELECTION_PATHS,
  SIMILAR_PAGE_SIZE,
  type DescribeResponse,
  type InspectViewLike,
  type SimilarResponse,
  type SteerResponse,
} from "./inspect-coordinator";
import type { ViewModifierSink } from "./view-modifier-coordinator";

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

interface FakeView {
  startInspect: ReturnType<typeof vi.fn>;
  setInspect: ReturnType<typeof vi.fn>;
  patchSteer: ReturnType<typeof vi.fn>;
  clearInspect: ReturnType<typeof vi.fn>;
  /** The merged inspect state, as the real view merges every patch. */
  state: Partial<InspectState>;
}

interface Harness {
  model: Model;
  view: FakeView;
  fitToPaths: ReturnType<typeof vi.fn>;
  preview: ReturnType<typeof vi.fn>;
  stopPreview: ReturnType<typeof vi.fn>;
  fetchSimilar: ReturnType<typeof vi.fn>;
  fetchDescribe: ReturnType<typeof vi.fn>;
  fetchSteer: ReturnType<typeof vi.fn>;
  warmRanking: ReturnType<typeof vi.fn>;
  viewMods: ReturnType<typeof makeViewMods>;
  mapView: {
    showProximityWidget: ReturnType<typeof vi.fn>;
    hideProximityWidget: ReturnType<typeof vi.fn>;
  };
  coord: InspectCoordinator;
}

function makeHarness(
  response: SimilarResponse = { ok: true, results: [] },
  describe: DescribeResponse = { ok: true, results: [], coordinates: [] },
  steer: SteerResponse = { ok: true, suggestions: [], results: [] },
): Harness {
  const model = new Model();
  // The real `CanvasView.setInspect` merges each patch into the pinned card's
  // state, so the fake does too; the last-call patch alone would be racy.
  const state: Partial<InspectState> = {};
  const view: FakeView = {
    startInspect: vi.fn((path: string) => {
      Object.assign(state, { path, steer: emptySteer(path) });
    }),
    setInspect: vi.fn((patch: Partial<InspectState>) => {
      Object.assign(state, patch);
    }),
    patchSteer: vi.fn((path: string, patch: Partial<InspectState["steer"]>) => {
      if (state.path !== path || !state.steer) return;
      state.steer = { ...state.steer, ...patch };
    }),
    clearInspect: vi.fn(),
    state,
  };
  const fitToPaths = vi.fn();
  const preview = vi.fn();
  const stopPreview = vi.fn();
  const fetchSimilar = vi.fn(async () => response);
  const fetchDescribe = vi.fn(async () => describe);
  const fetchSteer = vi.fn(async () => steer);
  const warmRanking = vi.fn(async () => ({ ok: true }));
  const viewMods = makeViewMods();
  const mapView = {
    showProximityWidget: vi.fn(),
    hideProximityWidget: vi.fn(),
  };
  const coord = new InspectCoordinator({
    model,
    view: view as unknown as InspectViewLike,
    viewMods: viewMods.sink,
    mapView,
    fetchSimilar,
    fetchDescribe,
    fetchSteer,
    warmRanking,
    fitToPaths,
    preview,
    stopPreview,
  });
  return {
    model,
    view,
    fitToPaths,
    preview,
    stopPreview,
    fetchSimilar,
    fetchDescribe,
    fetchSteer,
    warmRanking,
    viewMods,
    mapView,
    coord,
  };
}

/** The merged inspect state (busy/results/…). */
function lastInspect(view: Harness["view"]): Partial<InspectState> {
  return view.state;
}

/** Let selection-triggered async re-homing finish. */
const flush = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

/** Four tracks with distinct paths/filenames for proximity tests. */
function setTracks(h: Harness): void {
  h.model.setAllTracks(
    ["a.mp3", "b.mp3", "c.mp3", "d.mp3"].map((path) =>
      makeTrack({ path, filename: path }),
    ),
  );
}

describe("InspectCoordinator", () => {
  it("toggles the ranking between nearest and anti-track", async () => {
    const h = makeHarness({
      ok: true,
      results: [{ path: "far.mp3", score: -0.42 }],
    });
    // Pinned defaults to nearest; the toggle inverts it to anti-track.
    await h.coord.action("toggle-rank-mode", "a.mp3");
    expect(h.fetchSimilar).toHaveBeenCalledWith("a.mp3", "far", SIMILAR_PAGE_SIZE);
    expect(lastInspect(h.view)).toMatchObject({
      busy: false,
      mode: "far",
      results: [{ path: "far.mp3", score: -0.42 }],
    });
    // Toggling again goes back to nearest.
    await h.coord.action("toggle-rank-mode", "a.mp3");
    expect(h.fetchSimilar).toHaveBeenLastCalledWith("a.mp3", "near", SIMILAR_PAGE_SIZE);
    expect(lastInspect(h.view)).toMatchObject({ mode: "near" });
  });

  it("sets the ranking direction explicitly and ignores the active one", async () => {
    const h = makeHarness({
      ok: true,
      results: [{ path: "far.mp3", score: -0.42 }],
    });
    await h.coord.action("set-rank-far", "a.mp3");
    expect(h.fetchSimilar).toHaveBeenCalledWith("a.mp3", "far", SIMILAR_PAGE_SIZE);
    expect(lastInspect(h.view)).toMatchObject({ mode: "far" });
    // Clicking the already-active direction does not refetch.
    await h.coord.action("set-rank-far", "a.mp3");
    expect(h.fetchSimilar).toHaveBeenCalledTimes(1);
    await h.coord.action("set-rank-near", "a.mp3");
    expect(h.fetchSimilar).toHaveBeenLastCalledWith("a.mp3", "near", SIMILAR_PAGE_SIZE);
  });

  it("shows the backend error and clears the results", async () => {
    const h = makeHarness({ ok: false, error: "No analysed tracks yet" });
    await h.coord.action("toggle-rank-mode", "a.mp3");
    expect(lastInspect(h.view)).toMatchObject({
      busy: false,
      message: "No analysed tracks yet",
      results: [],
    });
  });

  it("recovers when the fetch itself rejects", async () => {
    const h = makeHarness();
    h.fetchSimilar.mockRejectedValue(new Error("Failed to fetch"));
    await h.coord.action("toggle-rank-mode", "a.mp3");
    expect(lastInspect(h.view)).toMatchObject({
      busy: false,
      message: "Failed to fetch",
      results: [],
    });
  });

  it("narrows the distance filter without re-homing the view", async () => {
    const h = makeHarness({
      ok: true,
      ranking: ["b.mp3", "c.mp3", "d.mp3"],
    });
    h.model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
      makeTrack({ path: "d.mp3" }),
    ]);

    await h.coord.action("proximity", "a.mp3", 50);
    // One fetch of the full ranking, then local filtering.
    expect(h.fetchSimilar).toHaveBeenCalledWith("a.mp3", "near", PROXIMITY_ALL);
    // 50 % of 3 ranked → the closest 2 (b, c); d is hidden, a stays.
    expect(h.model.isTrackHidden(h.model.trackByPath("d.mp3")!)).toBe(true);
    expect(h.model.isTrackHidden(h.model.trackByPath("a.mp3")!)).toBe(false);
    expect(h.model.isTrackHidden(h.model.trackByPath("b.mp3")!)).toBe(false);
    // Adjusting the filter never re-homes the camera.
    expect(h.fitToPaths).not.toHaveBeenCalled();
  });

  it("keeps the furthest tracks in anti-track mode", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3", "d.mp3"] });
    h.model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
      makeTrack({ path: "d.mp3" }),
    ]);
    await h.coord.action("toggle-rank-mode", "a.mp3"); // nearest → anti-track
    await h.coord.action("proximity", "a.mp3", 40);
    // 40 % of 3 → keep the furthest 2 (c, d); b is hidden.
    expect(h.model.isTrackHidden(h.model.trackByPath("b.mp3")!)).toBe(true);
    expect(h.model.isTrackHidden(h.model.trackByPath("c.mp3")!)).toBe(false);
    expect(h.model.isTrackHidden(h.model.trackByPath("d.mp3")!)).toBe(false);
  });

  it("reveals everything again at 100 %", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3", "d.mp3"] });
    h.model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
      makeTrack({ path: "d.mp3" }),
    ]);
    await h.coord.action("proximity", "a.mp3", 10);
    expect(h.model.isTrackHidden(h.model.trackByPath("d.mp3")!)).toBe(true);

    await h.coord.action("proximity", "a.mp3", 100);
    expect(h.model.isTrackHidden(h.model.trackByPath("d.mp3")!)).toBe(false);
    expect(h.fitToPaths).not.toHaveBeenCalled();
  });

  it("pre-loads the full ranking when the inspector opens", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3"] });
    h.model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    await h.coord.action("open", "a.mp3");
    // The pin pre-loads the full ranking so the slider filters at once.
    const allFetches = h.fetchSimilar.mock.calls.filter(
      (c) => c[2] === PROXIMITY_ALL,
    );
    expect(allFetches).toHaveLength(1);
    await h.coord.action("proximity", "a.mp3", 50);
    // The slider reuses the pre-loaded ranking; no second full fetch.
    expect(
      h.fetchSimilar.mock.calls.filter((c) => c[2] === PROXIMITY_ALL),
    ).toHaveLength(1);
  });

  it("fetches the full ranking once across slider steps", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3"] });
    h.model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    await h.coord.action("proximity", "a.mp3", 60);
    await h.coord.action("proximity", "a.mp3", 30);
    expect(h.fetchSimilar).toHaveBeenCalledTimes(1);
  });

  it("shows a message when no ranking is available", async () => {
    const h = makeHarness({ ok: false, error: "No analysed tracks yet" });
    await h.coord.action("proximity", "a.mp3", 50);
    expect(lastInspect(h.view)).toMatchObject({
      busy: false,
      message: "No analysed tracks yet",
    });
  });

  it("pushes a proximity chip on the first narrowing", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3"] });
    h.model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    await h.coord.action("proximity", "a.mp3", 50);
    expect(h.viewMods.stack).toHaveLength(1);
    expect(h.viewMods.stack[0]).toMatchObject({
      kind: "proximity",
      value: 50,
    });
  });

  it("refreshes the same proximity chip on each step", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3"] });
    h.model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    await h.coord.action("proximity", "a.mp3", 60);
    await h.coord.action("proximity", "a.mp3", 30);
    expect(h.viewMods.stack).toHaveLength(1);
    expect(h.viewMods.stack[0].value).toBe(30);
  });

  it("drops the proximity chip at 100 %", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3"] });
    h.model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    await h.coord.action("proximity", "a.mp3", 50);
    await h.coord.action("proximity", "a.mp3", 100);
    expect(h.viewMods.stack).toEqual([]);
  });

  it("clears the canvas filter when the proximity chip is dismissed", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3"] });
    h.model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    await h.coord.action("proximity", "a.mp3", 50);
    const keep = vi.spyOn(h.model, "setProximityKeep");
    h.viewMods.sink.dismiss(h.viewMods.stack[0].id);
    expect(h.viewMods.stack).toEqual([]);
    expect(keep).toHaveBeenLastCalledWith(
      new Set(["a.mp3", "b.mp3", "c.mp3"]),
      expect.anything(),
    );
  });

  it("keeps the proximity filter when the inspector closes with no selection", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3"] });
    setTracks(h);
    await h.coord.action("proximity", "a.mp3", 50);
    const hidden = new Set(h.model.proximityHiddenPaths);
    await h.coord.action("close", "a.mp3");
    expect(h.viewMods.stack).toHaveLength(1);
    expect(h.model.proximityHiddenPaths).toEqual(hidden);
  });

  it("restores the active proximity filter when reopening the inspector", async () => {
    const h = makeHarness({
      ok: true,
      results: [{ path: "b.mp3", score: 0.9 }],
      ranking: ["b.mp3", "c.mp3", "d.mp3"],
      total: 3,
    });
    setTracks(h);
    h.model.replaceSelection(["a.mp3"]);
    await h.coord.action("proximity", "a.mp3", 10);
    await h.coord.action("close", "a.mp3");
    h.model.clearSelection();
    await flush();
    expect(h.viewMods.stack).toHaveLength(1);
    expect(h.model.proximityHiddenPaths.size).toBeGreaterThan(0);

    await h.coord.action("open", "b.mp3");
    await flush();
    expect(lastInspect(h.view)).toMatchObject({ mode: "near" });
  });

  it("keeps the proximity chip when the inspector closes with a selection", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3"] });
    setTracks(h);
    h.model.replaceSelection(["a.mp3"]);
    await h.coord.action("proximity", "a.mp3", 50);
    await h.coord.action("close", "a.mp3");
    expect(h.viewMods.stack).toHaveLength(1);
  });

  it("re-homes the proximity ranking when the selection changes", async () => {
    const h = makeHarness();
    h.fetchSimilar.mockImplementation(async (path, _mode, k) => {
      if (k !== PROXIMITY_ALL) return { ok: true, results: [] };
      const rankings: Record<string, string[]> = {
        "a.mp3": ["b.mp3", "c.mp3", "d.mp3"],
        "b.mp3": ["d.mp3", "c.mp3", "a.mp3"],
      };
      return { ok: true, ranking: rankings[path] ?? [] };
    });
    setTracks(h);
    h.model.replaceSelection(["a.mp3"]);
    await h.coord.action("proximity", "a.mp3", 10);
    // Around a: keep a + b; c and d are hidden.
    expect(h.model.isTrackHidden(h.model.trackByPath("c.mp3")!)).toBe(true);
    expect(h.model.isTrackHidden(h.model.trackByPath("d.mp3")!)).toBe(true);

    h.model.replaceSelection(["b.mp3"]);
    await flush();
    // Around b: keep b + d; a and c are hidden, and the same chip is refreshed.
    expect(h.model.isTrackHidden(h.model.trackByPath("a.mp3")!)).toBe(true);
    expect(h.model.isTrackHidden(h.model.trackByPath("c.mp3")!)).toBe(true);
    expect(h.model.isTrackHidden(h.model.trackByPath("b.mp3")!)).toBe(false);
    expect(h.model.isTrackHidden(h.model.trackByPath("d.mp3")!)).toBe(false);
    expect(h.viewMods.stack).toHaveLength(1);
    expect(h.viewMods.stack[0]).toMatchObject({
      kind: "proximity",
      label: "b.mp3",
      value: 10,
    });
    expect(h.fitToPaths).not.toHaveBeenCalled();
  });

  it("re-homes to the selection's centroid reference when the selection grows", async () => {
    const h = makeHarness();
    h.fetchSimilar.mockImplementation(async (path, _mode, k) => {
      if (k !== PROXIMITY_ALL) return { ok: true, results: [] };
      const rankings: Record<string, string[]> = {
        "a.mp3": ["b.mp3", "c.mp3", "d.mp3"],
        "c.mp3": ["d.mp3", "a.mp3", "b.mp3"],
      };
      return { ok: true, ranking: rankings[path] ?? [] };
    });
    setTracks(h);
    h.model.embeddingPositions = new Map([
      ["a.mp3", { x: 0, y: 0.5 }],
      ["c.mp3", { x: 0.2, y: 0.5 }],
      ["d.mp3", { x: 0.21, y: 0.5 }],
    ]);
    h.model.replaceSelection(["a.mp3"]);
    await h.coord.action("proximity", "a.mp3", 10);

    // The map centroid of a/c/d is nearest c, so the selection reference is c,
    // and the ranking request asks for the whole selection's centroid.
    h.model.replaceSelection(["a.mp3", "c.mp3", "d.mp3"]);
    await flush();
    expect(h.fetchSimilar).toHaveBeenCalledWith(
      "c.mp3",
      "near",
      PROXIMITY_ALL,
      ["a.mp3", "c.mp3", "d.mp3"],
    );
    expect(h.viewMods.stack[0]).toMatchObject({ label: "c.mp3" });
    expect(h.model.isTrackHidden(h.model.trackByPath("c.mp3")!)).toBe(false);
    expect(h.model.isTrackHidden(h.model.trackByPath("d.mp3")!)).toBe(false);
    // Every selected track stays visible under a multi-selection centroid filter.
    expect(h.model.isTrackHidden(h.model.trackByPath("a.mp3")!)).toBe(false);
    expect(h.model.isTrackHidden(h.model.trackByPath("b.mp3")!)).toBe(true);
  });

  it("ranks a multi-selection from its centroid and keeps every selected track", async () => {
    const h = makeHarness();
    h.fetchSimilar.mockImplementation(async (_path, _mode, k, paths) => {
      if (k !== PROXIMITY_ALL) return { ok: true, results: [] };
      if (paths) return { ok: true, ranking: ["b.mp3", "c.mp3"] };
      return { ok: true, ranking: ["b.mp3", "c.mp3", "d.mp3"] };
    });
    setTracks(h);
    h.model.embeddingPositions = new Map([
      ["a.mp3", { x: 0.2, y: 0.5 }],
      ["d.mp3", { x: 0.8, y: 0.5 }],
      ["b.mp3", { x: 0.5, y: 0.5 }],
    ]);
    h.model.replaceSelection(["a.mp3", "d.mp3"]);
    await h.coord.action("proximity", "a.mp3", 50);
    // 50 % of 2 → b, plus both selected tracks a and d; c is hidden.
    expect(h.model.isTrackHidden(h.model.trackByPath("c.mp3")!)).toBe(true);
    expect(h.model.isTrackHidden(h.model.trackByPath("a.mp3")!)).toBe(false);
    expect(h.model.isTrackHidden(h.model.trackByPath("d.mp3")!)).toBe(false);
    expect(h.model.isTrackHidden(h.model.trackByPath("b.mp3")!)).toBe(false);
  });

  it("falls back to the reference track past the centroid path cap", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3"] });
    const tracks = Array.from(
      { length: SIMILAR_MAX_SELECTION_PATHS + 1 },
      (_, i) => makeTrack({ path: `t${i}.mp3`, filename: `t${i}.mp3` }),
    );
    h.model.setAllTracks(tracks);
    h.model.replaceSelection(tracks.map((t) => t.path));
    await h.coord.action("proximity", "t0.mp3", 50);
    expect(h.fetchSimilar).toHaveBeenCalledWith("t0.mp3", "near", PROXIMITY_ALL);
    expect(h.fetchSimilar.mock.calls[0]).toHaveLength(3);
  });

  it("does not send paths for a single-track selection", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3"] });
    setTracks(h);
    h.model.replaceSelection(["a.mp3"]);
    await h.coord.action("proximity", "a.mp3", 50);
    expect(h.fetchSimilar).toHaveBeenCalledWith("a.mp3", "near", PROXIMITY_ALL);
    expect(h.fetchSimilar.mock.calls[0]).toHaveLength(3);
  });

  it("re-homes when the selection set grows even if its reference track does not change", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3", "d.mp3"] });
    setTracks(h);
    h.model.embeddingPositions = new Map([
      ["a.mp3", { x: 0.15, y: 0.5 }],
      ["b.mp3", { x: 0.9, y: 0.5 }],
      ["c.mp3", { x: 0.15, y: 0.5 }],
    ]);
    h.model.replaceSelection(["a.mp3", "b.mp3"]);
    await h.coord.action("proximity", "a.mp3", 50);
    h.fetchSimilar.mockClear();

    // Adding c keeps a as the reference track but changes the centroid query,
    // so the ranking refetches for the new selection set.
    h.model.replaceSelection(["a.mp3", "b.mp3", "c.mp3"]);
    await flush();
    expect(h.fetchSimilar).toHaveBeenCalledWith(
      "a.mp3",
      "near",
      PROXIMITY_ALL,
      ["a.mp3", "b.mp3", "c.mp3"],
    );
    expect(h.viewMods.stack).toHaveLength(1);
    expect(h.viewMods.stack[0]).toMatchObject({ label: "a.mp3", value: 50 });
  });

  it("keeps the proximity filter when the selection empties", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3", "d.mp3"] });
    setTracks(h);
    h.model.replaceSelection(["a.mp3"]);
    await h.coord.action("proximity", "a.mp3", 10);
    const hidden = new Set(h.model.proximityHiddenPaths);
    expect(hidden.size).toBeGreaterThan(0);

    h.model.replaceSelection([]);
    await flush();
    expect(h.viewMods.stack).toHaveLength(1);
    expect(h.model.proximityHiddenPaths).toEqual(hidden);
    expect(h.fitToPaths).not.toHaveBeenCalled();
  });

  it("keeps the previous filter when the re-home ranking is unavailable", async () => {
    const h = makeHarness();
    h.fetchSimilar.mockImplementation(async (path, _mode, k) => {
      if (k !== PROXIMITY_ALL) return { ok: true, results: [] };
      if (path === "a.mp3") return { ok: true, ranking: ["b.mp3", "c.mp3", "d.mp3"] };
      return { ok: false, error: "This track has no cached embedding" };
    });
    setTracks(h);
    h.model.replaceSelection(["a.mp3"]);
    await h.coord.action("proximity", "a.mp3", 10);
    const hidden = new Set(h.model.proximityHiddenPaths);

    h.model.replaceSelection(["b.mp3"]);
    await flush();
    expect(h.viewMods.stack).toHaveLength(1);
    expect(h.viewMods.stack[0]).toMatchObject({ label: "a.mp3", value: 10 });
    expect(h.model.proximityHiddenPaths).toEqual(hidden);
  });

  it("does nothing on selection changes without an active proximity filter", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3"] });
    setTracks(h);
    h.model.replaceSelection(["a.mp3"]);
    h.fetchSimilar.mockClear();
    h.model.replaceSelection(["b.mp3"]);
    h.model.replaceSelection([]);
    await flush();
    expect(h.fetchSimilar).not.toHaveBeenCalled();
    expect(h.viewMods.stack).toEqual([]);
  });

  it("coalesces a slider drag into a leading and a trailing step", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3", "d.mp3"] });
    h.model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
      makeTrack({ path: "d.mp3" }),
    ]);
    const keep = vi.spyOn(h.model, "setProximityKeep");

    // A burst of input events: the first step applies at once, the rest
    // coalesce into a single trailing step with the final value.
    void h.coord.action("proximity", "a.mp3", 100);
    void h.coord.action("proximity", "a.mp3", 50);
    await h.coord.action("proximity", "a.mp3", 10);

    expect(keep).toHaveBeenCalledTimes(2);
    expect(keep).toHaveBeenLastCalledWith(new Set(["a.mp3", "b.mp3"]), expect.anything());
  });

  it("drops a pending slider step when another action supersedes it", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3"] });
    h.model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    const keep = vi.spyOn(h.model, "setProximityKeep");

    void h.coord.action("proximity", "a.mp3", 100); // leading, applies now
    void h.coord.action("proximity", "a.mp3", 30); // pending trailing step
    await h.coord.action("close", "a.mp3"); // supersedes the pending step

    expect(h.view.clearInspect).toHaveBeenCalled();
    // Only the leading step applied; the trailing one was cancelled.
    expect(keep).toHaveBeenCalledTimes(1);
  });

  it("focuses a result: select it alone, fit the view, audition it", async () => {
    const h = makeHarness();
    h.model.setAllTracks([makeTrack({ path: "a.mp3" }), makeTrack({ path: "b.mp3" })]);
    await h.coord.action("focus", "b.mp3");
    expect([...h.model.selected]).toEqual(["b.mp3"]);
    expect(h.fitToPaths).toHaveBeenCalledWith(["b.mp3"]);
    expect(h.preview).toHaveBeenCalledWith("b.mp3");
  });

  it("ignores a focus for a path the model does not know", async () => {
    const h = makeHarness();
    await h.coord.action("focus", "ghost.mp3");
    expect(h.model.selected.size).toBe(0);
    expect(h.fitToPaths).not.toHaveBeenCalled();
  });

  it("closes the card and ends the audition it owned", async () => {
    const h = makeHarness();
    await h.coord.action("close", "a.mp3");
    expect(h.stopPreview).toHaveBeenCalled();
    expect(h.view.clearInspect).toHaveBeenCalled();
  });

  it("auditions a result row on hover and keeps playing off the row", async () => {
    const h = makeHarness();
    await h.coord.action("hover", "b.mp3");
    expect(h.preview).toHaveBeenCalledWith("b.mp3");
    // Leaving the row does not stop it; leaving the *card* does.
    await h.coord.action("hover", "c.mp3");
    expect(h.stopPreview).not.toHaveBeenCalled();
    await h.coord.action("leave", "c.mp3");
    expect(h.stopPreview).toHaveBeenCalled();
  });

  it("surfaces the Describe error and clears the results", async () => {
    const h = makeHarness({ ok: true, results: [] }, { ok: false, error: "No cached AllMusicCaps embedding" });
    await h.coord.action("open", "a.mp3");
    await Promise.resolve();
    expect(lastInspect(h.view)).toMatchObject({
      describe: {
        path: "a.mp3",
        busy: false,
        message: "No cached AllMusicCaps embedding",
        results: [],
      },
    });
  });

  it("recovers when the Describe fetch itself rejects", async () => {
    const h = makeHarness();
    h.fetchDescribe.mockRejectedValue(new Error("Failed to fetch"));
    await h.coord.action("open", "a.mp3");
    await Promise.resolve();
    expect(lastInspect(h.view)).toMatchObject({
      describe: { path: "a.mp3", busy: false, message: "Failed to fetch", results: [] },
    });
  });

  it("loads track-specific steering suggestions when a track is selected", async () => {
    const h = makeHarness(
      { ok: true, results: [] },
      { ok: true, results: [], coordinates: [] },
      {
        ok: true,
        suggestions: [
          {
            id: "dark <-> bright",
            label: "More bright",
            toward: "bright music",
            away: "dark music",
          },
        ],
        results: [],
      },
    );
    await h.coord.action("open", "a.mp3");
    await Promise.resolve();
    expect(h.fetchSteer).toHaveBeenCalledWith("a.mp3", "", null, 0.5);
    expect(lastInspect(h.view).steer?.suggestions).toEqual([
      {
        id: "dark <-> bright",
        label: "More bright",
        toward: "bright music",
        away: "dark music",
      },
    ]);
  });

  it("steers the library and patches busy/results state", async () => {
    const h = makeHarness(
      { ok: true, results: [] },
      { ok: true, results: [], coordinates: [] },
      {
        ok: true,
        results: [{ path: "b.mp3", score: 0.91 }],
        suggestions: [],
      },
    );
    (
      h.view as unknown as { startInspect(path: string): void }
    ).startInspect("a.mp3");
    await h.coord.steer("a.mp3", " more guitary ", null, 0.75);
    expect(h.fetchSteer).toHaveBeenCalledWith(
      "a.mp3",
      "more guitary",
      null,
      0.75,
    );
    expect(lastInspect(h.view).steer).toMatchObject({
      busy: false,
      message: null,
      results: [{ path: "b.mp3", score: 0.91 }],
    });
    // An empty direction clears results without another request.
    h.fetchSteer.mockClear();
    await h.coord.steer("a.mp3", "   ", null, 0.75);
    expect(h.fetchSteer).not.toHaveBeenCalled();
    expect(lastInspect(h.view).steer?.results).toEqual([]);
  });

  it("loads descriptions and coordinates when a track is selected", async () => {
    const h = makeHarness(
      { ok: true, results: [] },
      {
        ok: true,
        results: [{ text: "a techno track", facet: "Genre", score: 0.31, section: 0.2 }],
        coordinates: [
          {
            axis: "dark <-> bright",
            pos: "dark",
            neg: "bright",
            pole: "dark",
            z: 2.1,
            percentile: 0.98,
            reliability: 2.58,
            section: 0.8,
          },
        ],
      },
    );
    await h.coord.action("open", "a.mp3");
    expect(h.fetchDescribe).toHaveBeenCalledWith("a.mp3", DESCRIBE_LIMIT);
    expect(lastInspect(h.view)).toMatchObject({
      describe: {
        path: "a.mp3",
        busy: false,
        results: [{ text: "a techno track", facet: "Genre", score: 0.31, section: 0.2 }],
        coordinates: [{ pole: "dark", percentile: 0.98, section: 0.8 }],
      },
    });
  });

  it("pages further similar results as the list scrolls", async () => {
    const first = Array.from({ length: SIMILAR_PAGE_SIZE }, (_, i) => ({
      path: `r${i}.mp3`,
      score: 1 - i / 100,
    }));
    const second = [{ path: "last.mp3", score: 0.1 }];
    const h = makeHarness({
      ok: true,
      results: first,
      total: SIMILAR_PAGE_SIZE + 1,
    });
    h.model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    await h.coord.action("open", "a.mp3");
    await flush();
    expect(lastInspect(h.view)).toMatchObject({
      results: first,
      hasMore: true,
    });
    h.fetchSimilar.mockClear();
    h.fetchSimilar.mockResolvedValueOnce({
      ok: true,
      results: second,
      total: SIMILAR_PAGE_SIZE + 1,
    });
    await h.coord.action("load-more", "a.mp3");
    expect(h.fetchSimilar).toHaveBeenLastCalledWith(
      "a.mp3",
      "near",
      SIMILAR_PAGE_SIZE,
      undefined,
      SIMILAR_PAGE_SIZE,
    );
    expect(lastInspect(h.view)).toMatchObject({
      results: [...first, ...second],
      hasMore: false,
      loadingMore: false,
    });
    // No further fetch once the last page has landed.
    await h.coord.action("load-more", "a.mp3");
    expect(h.fetchSimilar).toHaveBeenCalledTimes(1);
  });

  it("selects and fits all tracks in a result's folder", async () => {
    const h = makeHarness();
    h.model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "House/sub/b.mp3", folder: "House/sub" }),
      makeTrack({ path: "House/sub/d.mp3", folder: "House/sub" }),
      makeTrack({ path: "Techno/c.mp3", folder: "Techno" }),
    ]);
    await h.coord.action("select-folder", "House/sub/b.mp3");
    expect([...h.model.selected].sort()).toEqual([
      "House/sub/b.mp3",
      "House/sub/d.mp3",
    ]);
    expect(h.fitToPaths).toHaveBeenCalledWith(h.model.selected);
  });

  it("selects and fits a clicked header target", async () => {
    const h = makeHarness();
    h.model.setAllTracks([
      makeTrack({ path: "a.mp3", folder: "House", bpm: 128 }),
      makeTrack({ path: "b.mp3", folder: "House", bpm: 90 }),
      makeTrack({ path: "c.mp3", folder: "Techno", bpm: 128 }),
    ]);
    await h.coord.action("select-target", "a.mp3", undefined, {
      kind: "bpm",
      value: 128,
    });
    expect([...h.model.selected].sort()).toEqual(["a.mp3", "c.mp3"]);
    expect(h.fitToPaths).toHaveBeenCalledWith(h.model.selected);
  });

  it("selects and fits all tracks in a result's cluster", async () => {
    const h = makeHarness();
    h.model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    h.model.clusterAssignments = new Map([
      ["a.mp3", 1],
      ["b.mp3", 2],
      ["c.mp3", 1],
    ]);
    await h.coord.action("select-cluster", "a.mp3");
    expect([...h.model.selected].sort()).toEqual(["a.mp3", "c.mp3"]);
    expect(h.fitToPaths).toHaveBeenCalledWith(h.model.selected);
  });

  it("warm-up calls the warm dep and swallows failures", async () => {
    const h = makeHarness();
    h.coord.warmUp();
    await Promise.resolve();
    await Promise.resolve();
    expect(h.warmRanking).toHaveBeenCalledTimes(1);
    h.warmRanking.mockRejectedValue(new Error("offline"));
    h.coord.warmUp();
    await Promise.resolve();
    await Promise.resolve();
    expect(h.warmRanking).toHaveBeenCalledTimes(2);
  });

  it("A+scroll opens the map proximity widget at the hovered track and cursor", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3", "d.mp3"] });
    setTracks(h);
    // factor 0.6 → scroll down: bipolar level +10 (keep the nearest 90 %).
    expect(h.coord.adjustProximity(0.6, "a.mp3", { x: 12, y: 34 })).toBe(true);
    expect(h.mapView.showProximityWidget).toHaveBeenCalledWith({
      path: "a.mp3",
      label: "a.mp3",
      level: 10,
      cursor: { x: 12, y: 34 },
    });
    await flush();
    expect(h.fetchSimilar).toHaveBeenCalledWith("a.mp3", "near", PROXIMITY_ALL);
    expect(h.viewMods.stack).toHaveLength(1);
    expect(h.viewMods.stack[0]).toMatchObject({
      kind: "proximity",
      label: "a.mp3",
      value: 90,
      detail: "nearest 90%",
    });
  });

  it("A+scroll down shrinks to the nearest tracks", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3", "d.mp3"] });
    setTracks(h);
    // Four down steps → level +40 → keep the nearest 60 % (b, c); d hidden.
    for (let i = 0; i < 4; i++) {
      h.coord.adjustProximity(0.6, "a.mp3", { x: 5, y: 6 });
    }
    await new Promise((resolve) => setTimeout(resolve, 130));
    expect(h.mapView.showProximityWidget).toHaveBeenLastCalledWith(
      expect.objectContaining({ level: 40 }),
    );
    expect(h.model.isTrackHidden(h.model.trackByPath("b.mp3")!)).toBe(false);
    expect(h.model.isTrackHidden(h.model.trackByPath("c.mp3")!)).toBe(false);
    expect(h.model.isTrackHidden(h.model.trackByPath("d.mp3")!)).toBe(true);
    expect(h.viewMods.stack[0]).toMatchObject({ detail: "nearest 60%" });
  });

  it("A+scroll up shrinks to the anti-track (furthest) tracks", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3", "d.mp3"] });
    setTracks(h);
    // One up step → level −50 → keep the furthest 50 % (c, d); b hidden.
    h.coord.adjustProximity(3, "a.mp3", { x: 5, y: 6 });
    await new Promise((resolve) => setTimeout(resolve, 130));
    expect(h.mapView.showProximityWidget).toHaveBeenLastCalledWith(
      expect.objectContaining({ level: -50 }),
    );
    expect(h.model.isTrackHidden(h.model.trackByPath("b.mp3")!)).toBe(true);
    expect(h.model.isTrackHidden(h.model.trackByPath("c.mp3")!)).toBe(false);
    expect(h.model.isTrackHidden(h.model.trackByPath("d.mp3")!)).toBe(false);
    expect(h.viewMods.stack[0]).toMatchObject({ detail: "anti-track 50%" });
  });

  it("hides the map proximity widget when the chip is dismissed or reaches neutral", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3", "d.mp3"] });
    setTracks(h);
    for (let i = 0; i < 4; i++) {
      h.coord.adjustProximity(0.6, "a.mp3", { x: 5, y: 6 });
    }
    await new Promise((resolve) => setTimeout(resolve, 130));
    h.mapView.hideProximityWidget.mockClear();

    // Scrolling back to the neutral centre (level 0) reveals everything.
    h.coord.adjustProximity(2.6, "a.mp3", { x: 5, y: 6 });
    await new Promise((resolve) => setTimeout(resolve, 130));
    expect(h.mapView.hideProximityWidget).toHaveBeenCalledTimes(1);
    expect(h.viewMods.stack).toEqual([]);

    // Reopen a filter (after the throttle window), then dismiss its chip:
    // cleanup reaches the map widget.
    h.coord.adjustProximity(0.6, "a.mp3", { x: 5, y: 6 });
    await new Promise((resolve) => setTimeout(resolve, 130));
    h.mapView.hideProximityWidget.mockClear();
    h.viewMods.sink.dismiss(h.viewMods.stack[0].id);
    expect(h.mapView.hideProximityWidget).toHaveBeenCalledTimes(1);
    expect(h.viewMods.stack).toEqual([]);
  });

  it("hides the map proximity widget on library reset", async () => {
    const h = makeHarness({ ok: true, ranking: ["b.mp3", "c.mp3", "d.mp3"] });
    setTracks(h);
    h.coord.adjustProximity(0.6, "a.mp3", { x: 5, y: 6 });
    await flush();
    h.mapView.hideProximityWidget.mockClear();
    h.coord.resetForLibrary();
    expect(h.mapView.hideProximityWidget).toHaveBeenCalledTimes(1);
  });
});
