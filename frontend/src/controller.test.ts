import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Model, type Track } from "./model";
import {
  Controller,
  NULL_FILTER_GRACE_MS,
  parseLibraryProgressEvent,
} from "./controller";
import { HOVER_PREVIEW_DEBOUNCE_MS } from "./coordinators/audio-preview-context";
import { setEvalReadOnly } from "./lib/eval-readonly";
import type {
  CanvasView,
  InspectorView,
  SearchView,
  StatusView,
  ViewModifierView,
} from "./components";

// FolderTreeCoordinator refreshes the tree through htmx; keep it inert in tests.
vi.mock("htmx.org", () => ({ default: { ajax: vi.fn() } }));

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

const SHELL_HTML = `
  <div id="toast-container"></div>
  <div id="eval-toolbar"></div>
  <audio id="preview-audio"></audio>
  <div id="folder-section"><div id="folder-tree"></div></div>
  <div id="root-drop-zone" class="hidden"></div>
  <div id="selected-folders-overlay" class="hidden"></div>
  <section id="selection-playlist" class="hidden">
    <button id="playlist-play"></button>
    <div id="playlist-list"></div>
  </section>
  <div id="root-add-modal" class="hidden">
    <input id="root-add-input" />
    <input type="checkbox" id="root-add-external" />
    <button id="root-add-ok"></button>
    <button id="root-add-cancel"></button>
  </div>
  <button id="btn-add-root"></button>
  <div id="library-load-error" class="hidden">
    <p id="library-load-error-text"></p>
    <button id="library-load-retry" type="button"></button>
  </div>
  <div id="loading-overlay" class="hidden">
    <p id="loading-progress"></p>
    <div id="loading-bar" class="hidden"><div id="loading-bar-fill"></div></div>
  </div>
`;

/**
 * The canvas surface the coordinators drive. A Proxy vends a fresh `vi.fn` for
 * any member not explicitly set, so the harness stays small while every
 * call-site member works; data members and the members the tests assert on are
 * set explicitly.
 */
interface FakeCanvas {
  $canvas: HTMLCanvasElement;
  $tip: HTMLElement;
  positions: { sx: number; sy: number; idx: number }[];
  animPositions: Map<string, { x: number; y: number }> | null;
  hoveredIdx: number;
  hoveredBloomTrack: Track | null;
  hoverTarget: { kind: string; path?: string; prefix?: string } | null;
  focusedPath: string | null;
  inspect: unknown;
  boxSel: unknown;
  lassoPoints: unknown[];
  intersectMode: boolean;
  dragGhosts: unknown;
  hoveredPath: string | null;
  searchField: unknown;
  searchActive: boolean;
  hitTest: ReturnType<typeof vi.fn>;
  s2w: ReturnType<typeof vi.fn>;
  minZoom: ReturnType<typeof vi.fn>;
  viewportAspect: ReturnType<typeof vi.fn>;
  worldPosForTrack: ReturnType<typeof vi.fn>;
  outerPosForTrack: ReturnType<typeof vi.fn>;
  scopeTabAt: ReturnType<typeof vi.fn>;
  topLensTabAt: ReturnType<typeof vi.fn>;
  topColorTabAt: ReturnType<typeof vi.fn>;
  scheduleDraw: ReturnType<typeof vi.fn>;
  scheduleHoverDraw: ReturnType<typeof vi.fn>;
  refreshTooltip: ReturnType<typeof vi.fn>;
  resize: ReturnType<typeof vi.fn>;
  unpinInspect: ReturnType<typeof vi.fn>;
  toggleInspect: ReturnType<typeof vi.fn>;
  showVolumeHud: ReturnType<typeof vi.fn>;
  showBloomHud: ReturnType<typeof vi.fn>;
  setInspect: ReturnType<typeof vi.fn>;
  clearHover: ReturnType<typeof vi.fn>;
}

function makeCanvas(): FakeCanvas {
  const base: Record<PropertyKey, unknown> = {
    $canvas: document.createElement("canvas"),
    $tip: document.createElement("div"),
    positions: [],
    animPositions: null,
    hoveredIdx: -1,
    hoveredBloomTrack: null,
    hoverTarget: null,
    focusedPath: null,
    inspect: null,
    boxSel: null,
    lassoPoints: [],
    intersectMode: false,
    dragGhosts: null,
    hoveredPath: null,
    searchField: null,
    searchActive: false,
    hitTest: vi.fn(() => -1),
    s2w: vi.fn((sx: number, sy: number) => [sx / 1000, sy / 1000]),
    minZoom: vi.fn(() => 0.1),
    viewportAspect: vi.fn(() => 1),
    worldPosForTrack: vi.fn(() => ({ wx: 0.5, wy: 0.5 })),
    outerPosForTrack: vi.fn(() => ({ wx: 0.5, wy: 0.5 })),
    scopeTabAt: vi.fn(() => null),
    topLensTabAt: vi.fn(() => null),
    topColorTabAt: vi.fn(() => null),
    scheduleDraw: vi.fn(),
    scheduleHoverDraw: vi.fn(),
    resize: vi.fn(),
    unpinInspect: vi.fn(() => false),
    toggleInspect: vi.fn(),
    showVolumeHud: vi.fn(),
    showBloomHud: vi.fn(),
    setInspect: vi.fn(),
    clearHover: vi.fn(),
    refreshTooltip: vi.fn(),
    trackColor: vi.fn(() => "#ffdd8b"),
    matchesHoverHighlight: vi.fn(() => false),
  };
  return new Proxy(base, {
    get(t, prop) {
      if (prop in t) return t[prop];
      return vi.fn();
    },
    set(t, prop, value) {
      t[prop] = value;
      return true;
    },
  }) as unknown as FakeCanvas;
}

function makeViews() {
  const canvas = makeCanvas();
  const inspector = {
    render: vi.fn(),
    startInspect: vi.fn(),
    setInspect: vi.fn(),
    patchSteer: vi.fn(),
    clearInspect: vi.fn(),
    onInspectAction: null,
    onHoverTarget: null,
    onSeek: null,
    onSearchTerm: null,
    onSteer: null,
  };
  const status = { update: vi.fn() };
  const search = {
    setQuery: vi.fn(),
    focusInput: vi.fn(),
    isOpen: vi.fn(() => false),
    close: vi.fn(),
    onSearch: null,
    onFocusResult: null,
    onCommit: null,
    onActiveChange: null,
    onHoverTrack: null,
    onHoverEnd: null,
  };
  const viewModifiers = {
    render: vi.fn(),
    onDismiss: null,
    onDismissEntry: null,
    onProximityInput: null,
    onFilterRange: null,
    onFilterModes: null,
    onAddFilter: null,
    onExternalToggle: null,
    onChipHover: null,
  };
  return { canvas, inspector, status, search, viewModifiers };
}

interface Harness {
  model: Model;
  ctrl: Controller;
  canvas: FakeCanvas;
  inspector: {
    render: ReturnType<typeof vi.fn>;
    startInspect: ReturnType<typeof vi.fn>;
    setInspect: ReturnType<typeof vi.fn>;
    clearInspect: ReturnType<typeof vi.fn>;
  };
  viewModifiers: {
    render: ReturnType<typeof vi.fn>;
    onDismiss: null;
    onDismissEntry: ((id: string, key: string) => void) | null;
    onProximityInput: null;
    onFilterRange: ((id: string, range: [number, number]) => void) | null;
    onFilterModes: ((id: string, range: [number, number]) => void) | null;
    onAddFilter: ((axis: string) => void) | null;
    onExternalToggle: null;
    onChipHover: ((id: string, hovered: boolean) => void) | null;
  };
}

const controllers: Controller[] = [];

function makeHarness(): Harness {
  const model = new Model();
  model.setAllTracks([makeTrack({ path: "a.mp3" }), makeTrack({ path: "b.mp3" })]);
  const views = makeViews();
  const ctrl = new Controller(
    model,
    views.canvas as unknown as CanvasView,
    views.inspector as unknown as InspectorView,
    views.status as unknown as StatusView,
    views.search as unknown as SearchView,
    views.viewModifiers as unknown as ViewModifierView,
  );
  controllers.push(ctrl);
  return {
    model,
    ctrl,
    canvas: views.canvas,
    inspector: views.inspector,
    viewModifiers: views.viewModifiers,
  };
}

const flush = () => new Promise<void>((r) => setTimeout(r, 0));

// ─── Event helpers (same recipe as the interaction tests) ────

type XY = { x?: number; y?: number };

function mouseEvent(type: string, opts: MouseEventInit & XY = {}): MouseEvent {
  const { x, y, ...init } = opts;
  const ev = new MouseEvent(type, { bubbles: true, cancelable: true, ...init });
  if (x !== undefined) Object.defineProperty(ev, "offsetX", { value: x });
  if (y !== undefined) Object.defineProperty(ev, "offsetY", { value: y });
  return ev;
}

function down(canvas: FakeCanvas, x: number, y: number) {
  canvas.$canvas.dispatchEvent(mouseEvent("mousedown", { x, y }));
}
function move(canvas: FakeCanvas, x: number, y: number) {
  canvas.$canvas.dispatchEvent(mouseEvent("mousemove", { x, y }));
}

/** Drag a dot with Mod and release it over a folder label — the folder-drop gesture. */
function dragToFolder(canvas: FakeCanvas, folder: string) {
  canvas.$canvas.dispatchEvent(mouseEvent("mousedown", { x: 10, y: 10, ctrlKey: true }));
  canvas.$canvas.dispatchEvent(mouseEvent("mousemove", { x: 30, y: 30, ctrlKey: true }));
  canvas.$canvas.dispatchEvent(mouseEvent("mousemove", { x: 40, y: 40, ctrlKey: true }));
  const folderLabel = document.createElement("span");
  folderLabel.className = "folder-label";
  folderLabel.dataset.path = folder;
  vi.spyOn(document, "elementFromPoint").mockReturnValue(folderLabel);
  document.dispatchEvent(mouseEvent("mouseup", { x: 900, y: 900 }));
}

beforeEach(() => {
  document.body.innerHTML = SHELL_HTML;
  localStorage.clear();
  setEvalReadOnly(false);
  vi.stubGlobal("requestAnimationFrame", vi.fn());
});

afterEach(() => {
  // A real preview timer must not issue a request against the next test's fetch stub.
  for (const ctrl of controllers.splice(0)) {
    const { structureFlushTimer } = ctrl as unknown as { structureFlushTimer: number | null };
    if (structureFlushTimer !== null) clearTimeout(structureFlushTimer);
  }
  setEvalReadOnly(false);
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  localStorage.clear();
});

describe("Controller playlist hover", () => {
  it("keeps background structure responses out of the inspector", () => {
    const h = makeHarness();
    h.canvas.hoveredIdx = 1;
    const ctrl = h.ctrl as unknown as { _applyStructureEffect(path: string): void };
    h.inspector.render.mockClear();
    ctrl._applyStructureEffect("b.mp3");
    expect(h.canvas.refreshTooltip).toHaveBeenCalledOnce();
    expect(h.inspector.render).not.toHaveBeenCalled();
  });

  it("auditions the hovered playlist track with the card over its map dot", () => {
    const h = makeHarness();
    h.model.hoverPreview = true;
    h.model.selected.add("a.mp3");
    h.model.emit("change");
    const start = vi
      .spyOn(h.ctrl as unknown as { _startPreview(t: unknown): void }, "_startPreview")
      .mockImplementation(() => {});
    const row = document.querySelector<HTMLElement>(
      '#playlist-list [data-playlist-path="a.mp3"]',
    )!;
    expect(row).toBeTruthy();
    row.dispatchEvent(new MouseEvent("mouseenter"));
    expect(h.canvas.hoveredPath).toBe("a.mp3");
    expect(h.canvas.hoverTarget).toEqual({ kind: "track", path: "a.mp3" });
    expect(start).toHaveBeenCalledWith(h.model.trackByPath("a.mp3"));
  });

  it("continues a hovered playlist track in the inspector after clicking it", () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    const h = makeHarness();
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) => {
        const body = url.includes("/api/tracks/describe")
          ? { ok: true, results: [], coordinates: [] }
          : url.includes("/api/tracks/similar")
            ? { ok: true, results: [], ranking: [] }
            : { ok: true };
        return Promise.resolve({
          ok: true,
          status: 200,
          statusText: "OK",
          json: () => Promise.resolve(body),
        });
      }),
    );
    vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue();
    vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => {});
    h.model.hoverPreview = true;
    h.model.selected.add("a.mp3");
    h.model.selected.add("b.mp3");
    h.model.emit("change");
    const internals = h.ctrl as unknown as {
      audio: {
        state: {
          path: string | null;
          owner: string | null;
          playing: boolean;
        };
      };
    };
    const rowB = document.querySelector<HTMLElement>(
      '#playlist-list [data-playlist-path="b.mp3"]',
    )!;
    rowB.dispatchEvent(new MouseEvent("mouseenter"));
    vi.advanceTimersByTime(HOVER_PREVIEW_DEBOUNCE_MS);
    expect(internals.audio.state).toMatchObject({
      path: "b.mp3",
      owner: "hover",
      playing: true,
    });
    expect(h.model.previewTrackPath).toBe("b.mp3");

    // Clicking the hovered row promotes it to playlist playback without a
    // restart; the inspector opens it and mirrors the playing state.
    rowB.click();
    expect(internals.audio.state).toMatchObject({
      path: "b.mp3",
      owner: "playlist",
      playing: true,
    });
    expect(h.inspector.startInspect).toHaveBeenLastCalledWith("b.mp3");
    expect(h.model.previewTrackPath).toBe("b.mp3");
    expect(h.model.previewPlaying).toBe(true);

    // Leaving the playlist keeps it playing in the inspector.
    const panel = document.getElementById("selection-playlist")!;
    panel.dispatchEvent(new MouseEvent("mouseleave"));
    expect(internals.audio.state).toMatchObject({
      path: "b.mp3",
      owner: "playlist",
      playing: true,
    });
    expect(h.model.previewTrackPath).toBe("b.mp3");
    expect(h.model.previewPlaying).toBe(true);
  });
});

describe("Controller hover preview blocked hint", () => {
  it("shows a sticky gesture + Safari setting hint when playback is blocked", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    const h = makeHarness();
    vi.spyOn(HTMLMediaElement.prototype, "play")
      .mockRejectedValueOnce(
        Object.assign(new Error("blocked"), { name: "NotAllowedError" }),
      )
      .mockResolvedValue(undefined);
    vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => {});
    h.model.hoverPreview = true;
    const internals = h.ctrl as unknown as {
      _startPreview(track: Track): void;
    };
    internals._startPreview(h.model.trackByPath("a.mp3")!);
    vi.advanceTimersByTime(HOVER_PREVIEW_DEBOUNCE_MS);
    await Promise.resolve();
    await Promise.resolve();

    const hint = document.querySelector<HTMLElement>(".toast-sticky");
    expect(hint).toBeTruthy();
    expect(hint!.textContent).toContain("Click or tap anywhere");
    expect(hint!.textContent).toContain("Auto-Play");
    expect(hint!.querySelector(".toast-close")).toBeTruthy();

    window.dispatchEvent(new MouseEvent("click"));
    await Promise.resolve();
    await Promise.resolve();
    vi.advanceTimersByTime(500);
    expect(document.querySelector(".toast-sticky")).toBeNull();
  });
});

describe("Controller non-map hover card", () => {
  it("shows the hover card for a hovered inspector result row and clears it on leave", async () => {
    const h = makeHarness();
    h.model.hoverPreview = true;
    const start = vi
      .spyOn(h.ctrl as unknown as { _startPreview(t: unknown): void }, "_startPreview")
      .mockImplementation(() => {});
    const internals = h.ctrl as unknown as {
      inspect: { action(action: string, path: string): Promise<void> };
    };
    await internals.inspect.action("hover", "a.mp3");
    expect(h.canvas.hoveredPath).toBe("a.mp3");
    expect(start).toHaveBeenCalledWith(h.model.trackByPath("a.mp3"));

    const onAction = (
      h.inspector as unknown as {
        onInspectAction?: (action: string, path: string) => void;
      }
    ).onInspectAction!;
    onAction("leave", "a.mp3");
    expect(h.canvas.hoveredPath).toBeNull();
  });

  it("shows the hover card for a hovered cluster-tree row and clears it on leave", () => {
    const h = makeHarness();
    h.model.hoverPreview = true;
    const start = vi
      .spyOn(h.ctrl as unknown as { _startPreview(t: unknown): void }, "_startPreview")
      .mockImplementation(() => {});
    const deps = (
      h.ctrl as unknown as {
        analysis: {
          deps: { previewTrack?(path: string): void; endPreview?(): void };
        };
      }
    ).analysis.deps;
    deps.previewTrack!("a.mp3");
    expect(h.canvas.hoveredPath).toBe("a.mp3");
    expect(start).toHaveBeenCalledWith(h.model.trackByPath("a.mp3"));

    deps.endPreview!();
    expect(h.canvas.hoveredPath).toBeNull();
  });

  it("shows the hover card from a list hover even when preview playback is off", async () => {
    const h = makeHarness();
    h.model.hoverPreview = false;
    const start = vi
      .spyOn(h.ctrl as unknown as { _startPreview(t: unknown): void }, "_startPreview")
      .mockImplementation(() => {});
    const internals = h.ctrl as unknown as {
      inspect: { action(action: string, path: string): Promise<void> };
      analysis: { deps: { previewTrack?(path: string): void } };
    };
    await internals.inspect.action("hover", "a.mp3");
    expect(h.canvas.hoveredPath).toBe("a.mp3");
    internals.analysis.deps.previewTrack!("b.mp3");
    expect(h.canvas.hoveredPath).toBe("b.mp3");
    expect(start).not.toHaveBeenCalled();
  });
});

describe("Controller playback glow", () => {
  it("repaints the glow when a transient hover preview becomes audible", () => {
    const h = makeHarness();
    const ctrl = h.ctrl as unknown as {
      _onPlaybackState(state: unknown): void;
      _fetchStructure(path: string): void;
    };
    vi.spyOn(ctrl, "_fetchStructure").mockImplementation(() => {});
    h.canvas.scheduleHoverDraw.mockClear();
    ctrl._onPlaybackState({
      path: "b.mp3",
      owner: "hover",
      playing: true,
      time: 0,
      duration: 10,
      section: null,
    });
    expect(h.canvas.scheduleHoverDraw).toHaveBeenCalled();
  });
});

describe("Controller neighbour structure warming", () => {
  function setupNeighbors() {
    const h = makeHarness();
    h.model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
      makeTrack({ path: "d.mp3" }),
    ]);
    h.model.embeddingPositions = new Map([
      ["a.mp3", { x: 0, y: 0 }],
      ["b.mp3", { x: 0.1, y: 0 }],
      ["c.mp3", { x: 0.2, y: 0 }],
      ["d.mp3", { x: 0.9, y: 0 }],
    ]);
    const internals = h.ctrl as unknown as {
      audio: { deps: { getNeighbors(path: string, limit: number): string[] } };
      structureQueue: Set<string>;
    };
    return { h, internals };
  }

  const emptyStructure = {
    intro_end: null,
    peak_start: null,
    peak_end: null,
    break_start: null,
    break_end: null,
  };

  it("queues neighbours' structure rows once and skips cached tracks", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    const { h, internals } = setupNeighbors();
    h.model.trackStructure.set("c.mp3", { ...emptyStructure });
    const urls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) => {
        urls.push(url);
        return Promise.resolve({
          ok: true,
          status: 200,
          statusText: "OK",
          json: () =>
            Promise.resolve({
              ok: true,
              tracks: [
                { path: "b.mp3", ...emptyStructure },
                { path: "d.mp3", ...emptyStructure },
              ],
            }),
        });
      }),
    );

    const getNeighbors = internals.audio.deps.getNeighbors;
    expect(getNeighbors("a.mp3", 20)).toEqual(["b.mp3", "c.mp3", "d.mp3"]);
    // A repeated neighbour lookup reuses the pending queue and cached row.
    expect(getNeighbors("a.mp3", 20)).toEqual(["b.mp3", "c.mp3", "d.mp3"]);
    expect([...internals.structureQueue]).toEqual(["b.mp3", "d.mp3"]);

    await vi.advanceTimersByTimeAsync(50);
    const structureUrls = urls.filter((u) => u.includes("/api/tracks/structure"));
    expect(structureUrls).toHaveLength(1);
    const params = new URL(structureUrls[0], "http://localhost").searchParams;
    expect(params.getAll("paths")).toEqual(["b.mp3", "d.mp3"]);
    expect(h.model.trackStructure.has("b.mp3")).toBe(true);
    expect(h.model.trackStructure.has("d.mp3")).toBe(true);
    expect(internals.structureQueue.size).toBe(0);
  });

  it("ignores structure fetch failures while warming neighbours", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    const { internals } = setupNeighbors();
    const urls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) => {
        urls.push(url);
        return Promise.reject(new Error("offline"));
      }),
    );

    internals.audio.deps.getNeighbors("a.mp3", 20);
    await vi.advanceTimersByTimeAsync(50);
    expect(urls.filter((u) => u.includes("/api/tracks/structure"))).toHaveLength(1);
    expect(internals.structureQueue.size).toBe(0);
  });
});

describe("Controller selection inspector", () => {
  it("preserves an explicit playlist choice while the centroid request resolves", async () => {
    const h = makeHarness();
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) => {
        const body = url.includes("/api/tracks/describe")
          ? { ok: true, results: [], coordinates: [] }
          : url.includes("/api/tracks/similar")
            ? { ok: true, results: [], ranking: [] }
            : { ok: true };
        return Promise.resolve({
          ok: true,
          status: 200,
          statusText: "OK",
          json: () => Promise.resolve(body),
        });
      }),
    );

    h.model.selected.add("a.mp3");
    h.model.emit("change");
    expect(h.inspector.startInspect).toHaveBeenCalledWith("a.mp3");

    // Multi-selection keeps the inspector on the primary track.
    h.model.selected.add("b.mp3");
    h.model.emit("change");
    expect(h.inspector.startInspect).toHaveBeenCalledTimes(1);
    expect(h.inspector.clearInspect).not.toHaveBeenCalled();

    // Clicking a playlist row makes that track the primary inspector track.
    const rowB = document.querySelector<HTMLElement>(
      '#playlist-list [data-playlist-path="b.mp3"]',
    )!;
    rowB.click();
    await flush();
    expect(h.inspector.startInspect).toHaveBeenLastCalledWith("b.mp3");

    h.model.selected.clear();
    h.model.emit("change");
    expect(h.inspector.clearInspect).toHaveBeenCalled();
  });

  it("focuses and previews the most central track when a batch selection changes", async () => {
    const h = makeHarness();
    h.model.hoverPreview = true;
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) => {
        const body = url.includes("/api/tracks/centroid")
          ? { ok: true, path: "center.mp3", order: ["center.mp3", "mid.mp3", "edge.mp3"] }
          : url.includes("/api/tracks/describe")
          ? { ok: true, results: [], coordinates: [] }
          : url.includes("/api/tracks/similar")
            ? { ok: true, results: [], ranking: [] }
            : { ok: true };
        return Promise.resolve({
          ok: true,
          status: 200,
          statusText: "OK",
          json: () => Promise.resolve(body),
        });
      }),
    );
    const internals = h.ctrl as unknown as {
      audio: { playSelection(path: string): void };
    };
    const playSelection = vi
      .spyOn(internals.audio, "playSelection")
      .mockImplementation(() => {});
    h.model.setAllTracks([
      makeTrack({ path: "edge.mp3" }),
      makeTrack({ path: "center.mp3" }),
      makeTrack({ path: "mid.mp3" }),
    ]);
    h.model.embeddingPositions = new Map([
      ["edge.mp3", { x: 0.9, y: 0.5 }],
      ["mid.mp3", { x: 0.6, y: 0.5 }],
      ["center.mp3", { x: 0.4, y: 0.5 }],
    ]);

    // An initial single selection makes edge primary automatically…
    h.model.selected.add("edge.mp3");
    h.model.emit("change");
    expect(h.canvas.focusedPath).toBe("edge.mp3");
    expect(h.inspector.startInspect).toHaveBeenLastCalledWith("edge.mp3");

    // …then widening the selection moves focus/first preview to the most central track.
    h.model.selected.add("center.mp3");
    h.model.selected.add("mid.mp3");
    h.model.emit("change");
    expect(playSelection).not.toHaveBeenCalledWith("mid.mp3");
    await flush();
    expect(h.canvas.focusedPath).toBe("center.mp3");
    expect(h.inspector.startInspect).toHaveBeenLastCalledWith("center.mp3");
    expect(playSelection).toHaveBeenLastCalledWith("center.mp3");
    const rows = [
      ...document.querySelectorAll<HTMLElement>("#playlist-list [data-playlist-path]"),
    ];
    expect(rows.map((r) => r.dataset.playlistPath)).toEqual([
      "center.mp3",
      "mid.mp3",
      "edge.mp3",
    ]);
  });

  it("sends repeated paths for a multi-selection proximity ranking", async () => {
    const h = makeHarness();
    const urls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) => {
        urls.push(url);
        const body = url.includes("/api/tracks/describe")
          ? { ok: true, results: [], coordinates: [] }
          : url.includes("/api/tracks/similar")
            ? { ok: true, results: [], ranking: ["c.mp3"] }
            : { ok: true };
        return Promise.resolve({
          ok: true,
          status: 200,
          statusText: "OK",
          json: () => Promise.resolve(body),
        });
      }),
    );
    h.model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    h.model.replaceSelection(["a.mp3", "b.mp3"]);
    await flush();
    const internals = h.ctrl as unknown as {
      inspect: { action(action: string, path: string, value?: number): Promise<void> };
    };
    await internals.inspect.action("proximity", "a.mp3", 50);
    const similarUrl = urls.find((u) => u.includes("/api/tracks/similar?"));
    expect(similarUrl).toBeTruthy();
    const params = new URL(similarUrl!, "http://localhost").searchParams;
    expect(params.getAll("paths")).toEqual(["a.mp3", "b.mp3"]);
    expect(params.get("all")).toBe("1");
  });

  it("switches a large multi-selection proximity ranking to POST", async () => {
    const h = makeHarness();
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string, init?: RequestInit) => {
        calls.push({ url, init });
        const body = url.includes("/api/tracks/describe")
          ? { ok: true, results: [], coordinates: [] }
          : url.includes("/api/tracks/similar")
            ? { ok: true, results: [], ranking: ["c.mp3"] }
            : { ok: true };
        return Promise.resolve({
          ok: true,
          status: 200,
          statusText: "OK",
          json: () => Promise.resolve(body),
        });
      }),
    );
    const longSegment = "x".repeat(80);
    const tracks = Array.from({ length: 100 }, (_, i) =>
      makeTrack({ path: `/music/${longSegment}/${i}.mp3` }),
    );
    h.model.setAllTracks(tracks);
    h.model.replaceSelection(tracks.map((t) => t.path));
    await flush();
    const internals = h.ctrl as unknown as {
      inspect: { action(action: string, path: string, value?: number): Promise<void> };
    };
    await internals.inspect.action("proximity", tracks[0].path, 50);
    const similarCalls = calls.filter((c) =>
      c.url.includes("/api/tracks/similar"),
    );
    const post = similarCalls.find((c) => c.init?.method === "POST");
    expect(post).toBeTruthy();
    expect(post!.url).toBe("/api/tracks/similar");
    const body = JSON.parse(String(post!.init!.body));
    expect(body.paths).toEqual(tracks.map((t) => t.path));
    expect(body.all).toBe(true);
  });

  it("continues a clicked hovered selected track after the pointer leaves its dot", () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    const h = makeHarness();
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) => {
        const body = url.includes("/api/tracks/describe")
          ? { ok: true, results: [], coordinates: [] }
          : url.includes("/api/tracks/similar")
            ? { ok: true, results: [], ranking: [] }
            : { ok: true };
        return Promise.resolve({
          ok: true,
          status: 200,
          statusText: "OK",
          json: () => Promise.resolve(body),
        });
      }),
    );
    const play = vi
      .spyOn(HTMLMediaElement.prototype, "play")
      .mockResolvedValue();
    vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => {});
    h.model.hoverPreview = true;
    h.model.selected.add("a.mp3");
    h.model.selected.add("b.mp3");
    h.model.emit("change");
    const internals = h.ctrl as unknown as {
      _handlePreview(): void;
      _setPrimaryTrack(path: string): void;
      audio: {
        state: {
          path: string | null;
          owner: string | null;
          playing: boolean;
        };
      };
    };

    // Hover B's dot: B auditions while A's selected preview is suspended.
    h.canvas.hoveredIdx = 1;
    internals._handlePreview();
    vi.advanceTimersByTime(HOVER_PREVIEW_DEBOUNCE_MS);
    expect(internals.audio.state).toMatchObject({
      path: "b.mp3",
      owner: "hover",
      playing: true,
    });
    const playsBeforeFocus = play.mock.calls.length;

    // Click B while its dot is hovered: it becomes the primary selected track
    // and keeps playing without a restart.
    internals._setPrimaryTrack("b.mp3");
    expect(internals.audio.state).toMatchObject({
      path: "b.mp3",
      owner: "selection",
      playing: true,
    });
    expect(play).toHaveBeenCalledTimes(playsBeforeFocus);

    // Moving off B's dot must not stop or restart the persistent preview.
    h.canvas.hoveredIdx = -1;
    internals._handlePreview();
    expect(internals.audio.state).toMatchObject({
      path: "b.mp3",
      owner: "selection",
      playing: true,
    });
    expect(play).toHaveBeenCalledTimes(playsBeforeFocus);
  });
});

describe("Controller selected-track preview", () => {
  it("falls back to the selected track after a hovered track is cleared", () => {
    const h = makeHarness();
    h.model.hoverPreview = true;
    const internals = h.ctrl as unknown as {
      _handlePreview(): void;
      audio: {
        preview(path: string): void;
        playSelection(path: string): void;
      };
    };
    const preview = vi.spyOn(internals.audio, "preview").mockImplementation(() => {});
    const playSelection = vi
      .spyOn(internals.audio, "playSelection")
      .mockImplementation(() => {});
    h.model.selected.add("a.mp3");

    internals._handlePreview();
    expect(playSelection).toHaveBeenLastCalledWith("a.mp3");

    // Grazing another dot auditions it temporarily.
    h.canvas.hoveredIdx = 1;
    internals._handlePreview();
    expect(preview).toHaveBeenLastCalledWith("b.mp3");

    // Clearing the hover resumes the selected track.
    h.canvas.hoveredIdx = -1;
    internals._handlePreview();
    expect(playSelection).toHaveBeenLastCalledWith("a.mp3");
  });

  it("starts the selected track's preview when it is selected", () => {
    const h = makeHarness();
    h.model.hoverPreview = true;
    const internals = h.ctrl as unknown as {
      audio: { playSelection(path: string): void };
    };
    const playSelection = vi
      .spyOn(internals.audio, "playSelection")
      .mockImplementation(() => {});
    vi.stubGlobal(
      "fetch",
      vi.fn(() =>
        Promise.resolve({
          ok: true,
          status: 200,
          statusText: "OK",
          json: () => Promise.resolve({ ok: true }),
        }),
      ),
    );

    h.model.selected.add("a.mp3");
    h.model.emit("change");
    expect(playSelection).toHaveBeenCalledWith("a.mp3");
  });
});

describe("Controller feature filter chips", () => {
  it("shows one active filter chip per feature-axis range", () => {
    const h = makeHarness();
    h.model.filterRanges = { energy: [0.05, 1], tempo: [0.2, 0.8] };
    h.model.emit("change");
    const mods = h.viewModifiers.render.mock.lastCall?.[0] as {
      kind: string;
      label?: string;
    }[];
    const filters = mods.filter((m) => m.kind === "filters");
    expect(filters.map((m) => m.label)).toEqual(["Energy", "Tempo"]);

    // Dismissing one removes only its filter range.
    h.model.filterRanges = { energy: [0.05, 1] };
    h.model.emit("change");
    const after = (h.viewModifiers.render.mock.lastCall?.[0] as { kind: string }[])
      .filter((m) => m.kind === "filters");
    expect(after).toHaveLength(1);
  });

  it("edits a feature filter range from its chip and persists it", () => {
    const h = makeHarness();
    const features = (energy: number) => ({
      tempo: 0.5,
      key: 0.25,
      mode: 1,
      energy,
      danceability: 0.5,
    });
    h.model.setAllTracks([
      makeTrack({ path: "low.mp3", audio_features: features(0.2) }),
      makeTrack({ path: "high.mp3", audio_features: features(0.8) }),
    ]);
    h.model.filterRanges = { energy: [0.2, 0.8] };
    h.model.emit("change");

    const chip = (
      h.viewModifiers.render.mock.lastCall?.[0] as {
        id: string;
        kind: string;
        detail?: string;
        range?: [number, number];
      }[]
    ).find((m) => m.kind === "filters")!;
    expect(chip.range).toEqual([0.2, 0.8]);
    expect(chip.detail).toBe("0.20–0.80");

    // Moving the chip's range updates the model, hides non-matching tracks and
    // persists the new range.
    h.viewModifiers.onFilterRange!(chip.id, [0.5, 1]);
    expect(h.model.filterRanges).toEqual({ energy: [0.5, 1] });
    expect(
      h.model.allTracks.filter((t) => h.model.isVisible(t)).map((t) => t.path),
    ).toEqual(["high.mp3"]);
    expect(
      JSON.parse(localStorage.getItem("trackspace")!).filterRanges,
    ).toEqual({ energy: [0.5, 1] });
    const updated = (
      h.viewModifiers.render.mock.lastCall?.[0] as {
        id: string;
        detail?: string;
        range?: [number, number];
      }[]
    ).find((m) => m.id === chip.id)!;
    expect(updated.detail).toBe("0.50–1.00");
    expect(updated.range).toEqual([0.5, 1]);

    // Out-of-domain input is clamped; a full 0–1 range clears the model filter
    // immediately, but the chip lingers for a grace period before dropping.
    vi.useFakeTimers();
    h.viewModifiers.onFilterRange!(chip.id, [-0.5, 1.5]);
    expect(h.model.filterRanges).toEqual({});
    const lingering = (
      h.viewModifiers.render.mock.lastCall?.[0] as {
        id: string;
        kind: string;
        range?: [number, number];
      }[]
    ).find((m) => m.kind === "filters")!;
    expect(lingering.id).toBe(chip.id);
    expect(lingering.range).toEqual([0, 1]);
    vi.advanceTimersByTime(NULL_FILTER_GRACE_MS - 1);
    expect(
      (h.viewModifiers.render.mock.lastCall?.[0] as { kind: string }[]).filter(
        (m) => m.kind === "filters",
      ),
    ).toHaveLength(1);
    vi.advanceTimersByTime(1);
    expect(
      (h.viewModifiers.render.mock.lastCall?.[0] as { kind: string }[]).filter(
        (m) => m.kind === "filters",
      ),
    ).toHaveLength(0);
  });

  it("keeps a nulled filter chip while hovered and expires it after leaving", () => {
    vi.useFakeTimers();
    const h = makeHarness();
    h.viewModifiers.onAddFilter!("energy");
    const chip = (
      h.viewModifiers.render.mock.lastCall?.[0] as {
        id: string;
        kind: string;
      }[]
    ).find((m) => m.kind === "filters")!;
    const filters = () =>
      (h.viewModifiers.render.mock.lastCall?.[0] as { kind: string }[]).filter(
        (m) => m.kind === "filters",
      );

    const fadingState = () =>
      (
        h.viewModifiers.render.mock.lastCall?.[0] as {
          kind: string;
          fading?: boolean;
        }[]
      ).find((m) => m.kind === "filters")?.fading ?? false;

    // Hovering the chip and dragging to the full range keeps it alive indefinitely.
    h.viewModifiers.onChipHover!(chip.id, true);
    h.viewModifiers.onFilterRange!(chip.id, [0, 1]);
    expect(h.model.filterRanges).toEqual({});
    vi.advanceTimersByTime(NULL_FILTER_GRACE_MS * 5);
    expect(filters()).toHaveLength(1);
    expect(fadingState()).toBe(false);

    // Leaving starts the grace timer and fades the chip out.
    h.viewModifiers.onChipHover!(chip.id, false);
    expect(fadingState()).toBe(true);
    vi.advanceTimersByTime(NULL_FILTER_GRACE_MS - 1);
    expect(filters()).toHaveLength(1);
    vi.advanceTimersByTime(1);
    expect(filters()).toHaveLength(0);
  });

  it("cancels a pending null-filter expiry when hovered or dragged back", () => {
    vi.useFakeTimers();
    const h = makeHarness();
    h.viewModifiers.onAddFilter!("tempo");
    const chip = (
      h.viewModifiers.render.mock.lastCall?.[0] as {
        id: string;
        kind: string;
      }[]
    ).find((m) => m.kind === "filters")!;
    const filters = () =>
      (h.viewModifiers.render.mock.lastCall?.[0] as { kind: string }[]).filter(
        (m) => m.kind === "filters",
      );

    const fading = () =>
      Boolean(
        (
          h.viewModifiers.render.mock.lastCall?.[0] as {
            kind: string;
            fading?: boolean;
          }[]
        ).find((m) => m.kind === "filters")?.fading,
      );

    // Not hovered: nulling starts the timer and fade immediately; re-entering
    // resets both.
    h.viewModifiers.onFilterRange!(chip.id, [0, 1]);
    expect(fading()).toBe(true);
    vi.advanceTimersByTime(NULL_FILTER_GRACE_MS / 2);
    h.viewModifiers.onChipHover!(chip.id, true);
    expect(fading()).toBe(false);
    vi.advanceTimersByTime(NULL_FILTER_GRACE_MS * 3);
    expect(filters()).toHaveLength(1);

    // Dragging back to a real range clears the null state and keeps the chip.
    h.viewModifiers.onFilterRange!(chip.id, [0.3, 0.6]);
    expect(h.model.filterRanges).toEqual({ tempo: [0.3, 0.6] });
    h.viewModifiers.onChipHover!(chip.id, false);
    vi.advanceTimersByTime(NULL_FILTER_GRACE_MS * 3);
    expect(filters()).toHaveLength(1);
  });

  it("adds a feature-axis filter from the stack entry point", () => {
    const h = makeHarness();
    h.viewModifiers.onAddFilter!("energy");
    expect(h.model.filterRanges).toEqual({ energy: [0.2, 0.8] });
    expect(
      JSON.parse(localStorage.getItem("trackspace")!).filterRanges,
    ).toEqual({ energy: [0.2, 0.8] });
    const chip = (
      h.viewModifiers.render.mock.lastCall?.[0] as {
        id: string;
        kind: string;
        label?: string;
      }[]
    ).find((m) => m.kind === "filters")!;
    expect(chip.label).toBe("Energy");

    // Adding an axis that is already filtered keeps its edited range.
    h.viewModifiers.onFilterRange!(chip.id, [0.4, 0.9]);
    h.viewModifiers.onAddFilter!("energy");
    expect(h.model.filterRanges).toEqual({ energy: [0.4, 0.9] });
  });

  it("renders effective values for scaled axes and preserves a circular key arc", () => {
    const h = makeHarness();
    h.model.filterRanges = { tempo: [0.2, 0.8], key: [0.5, 0.75] };
    h.model.emit("change");
    const mods = h.viewModifiers.render.mock.lastCall?.[0] as {
      id: string;
      kind: string;
      axis?: string;
      label?: string;
      detail?: string;
      range?: [number, number];
    }[];
    const tempo = mods.find((m) => m.axis === "tempo")!;
    const key = mods.find((m) => m.axis === "key")!;
    expect(tempo.label).toBe("Tempo");
    expect(tempo.detail).toBe("98–212 BPM");
    expect(key.detail).toBe("C–A");

    // A wrapping key arc (B → F#) keeps lo > hi instead of being sorted.
    h.viewModifiers.onFilterRange!(key.id, [11 / 12, 0]);
    expect(h.model.filterRanges).toEqual({
      tempo: [0.2, 0.8],
      key: [11 / 12, 0],
    });
    const wrapped = (
      h.viewModifiers.render.mock.lastCall?.[0] as {
        axis?: string;
        detail?: string;
      }[]
    ).find((m) => m.axis === "key")!;
    expect(wrapped.detail).toBe("B–F#");
  });

  it("adds every filter type, with axis-appropriate defaults", () => {
    const h = makeHarness();
    for (const axis of ["tempo", "key", "energy", "danceability"]) {
      h.viewModifiers.onAddFilter!(axis);
    }
    // Mode is not a standalone filter; it lives inside the Key widget.
    h.viewModifiers.onAddFilter!("mode");
    expect(h.model.filterRanges).toEqual({
      tempo: [0.2, 0.8],
      key: [0.5, 0.75],
      energy: [0.2, 0.8],
      danceability: [0.2, 0.8],
    });
    const filters = (
      h.viewModifiers.render.mock.lastCall?.[0] as {
        kind: string;
        axis?: string;
        detail?: string;
        range?: [number, number];
        modeRange?: [number, number];
      }[]
    ).filter((m) => m.kind === "filters");
    expect(filters.map((m) => m.axis)).toEqual([
      "tempo",
      "key",
      "energy",
      "danceability",
    ]);
    const key = filters.find((m) => m.axis === "key")!;
    expect(key.detail).toBe("C–A");
    expect(key.modeRange).toEqual([0, 1]);
  });

  it("combines Key and Mode in one chip and keeps it while either is active", () => {
    const h = makeHarness();
    const feats = (key: number, mode: number) => ({
      tempo: 0.5,
      key,
      mode,
      energy: 0.5,
      danceability: 0.5,
    });
    const cMajor = makeTrack({ path: "c.mp3", audio_features: feats(0.5, 1) });
    const aMinor = makeTrack({ path: "am.mp3", audio_features: feats(0.75, 0) });
    h.model.setAllTracks([cMajor, aMinor]);
    h.model.filterRanges = { key: [0.5, 0.75], mode: [1, 1] };
    h.model.emit("change");
    const filters = () =>
      (
        h.viewModifiers.render.mock.lastCall?.[0] as {
          id: string;
          kind: string;
          axis?: string;
          detail?: string;
          range?: [number, number];
          modeRange?: [number, number];
          matches?: (t: unknown) => boolean;
        }[]
      ).filter((m) => m.kind === "filters");
    expect(filters().map((m) => m.axis)).toEqual(["key"]);
    const key = filters()[0];
    expect(key.modeRange).toEqual([1, 1]);
    expect(key.matches!(cMajor)).toBe(true);
    expect(key.matches!(aMinor)).toBe(false);

    // Toggles restrict/clear Mode inside the Key chip.
    h.viewModifiers.onFilterModes!(key.id, [0, 0]);
    expect(h.model.filterRanges.mode).toEqual([0, 0]);
    expect(filters()[0].modeRange).toEqual([0, 0]);
    expect(filters()[0].matches!(cMajor)).toBe(false);
    expect(filters()[0].matches!(aMinor)).toBe(true);

    h.viewModifiers.onFilterModes!(key.id, [0, 1]);
    expect(h.model.filterRanges.mode).toBeUndefined();
    expect(filters()[0].modeRange).toEqual([0, 1]);
    expect(filters()[0].matches!(aMinor)).toBe(true);

    // A full key circle while Mode is restricted keeps the combined chip.
    h.viewModifiers.onFilterModes!(key.id, [1, 1]);
    h.viewModifiers.onFilterRange!(key.id, [0, 11 / 12]);
    expect(filters().map((m) => m.axis)).toEqual(["key"]);
    expect(filters()[0].range).toEqual([0, 11 / 12]);
    expect(filters()[0].detail).toBe("All keys");
    expect(filters()[0].modeRange).toEqual([1, 1]);

    // Clearing Mode too makes the combined filter null (lingers then fades).
    vi.useFakeTimers();
    h.viewModifiers.onFilterModes!(key.id, [0, 1]);
    expect(h.model.filterRanges).toEqual({});
    expect(filters()).toHaveLength(1);
    vi.advanceTimersByTime(NULL_FILTER_GRACE_MS * 5);
    expect(filters()).toHaveLength(0);
  });
});

describe("Controller external visibility", () => {
  it("refits the projection when externals are shown or hidden", () => {
    const h = makeHarness();
    const internals = h.ctrl as unknown as {
      embedding: { refreshProjection(): Promise<void> };
    };
    const refresh = vi
      .spyOn(internals.embedding, "refreshProjection")
      .mockResolvedValue();
    const label = () =>
      (
        h.viewModifiers.render.mock.lastCall?.[0] as {
          kind: string;
          label?: string;
        }[]
      ).find((m) => m.kind === "external")?.label;

    h.model.setShowExternal(true);
    expect(refresh).toHaveBeenCalledTimes(1);
    expect(label()).toBe("Showing External");

    h.model.setShowExternal(false);
    expect(refresh).toHaveBeenCalledTimes(2);
    expect(label()).toBe("Hiding External");
  });
});

describe("Controller inspector actions", () => {
  it("routes the inspector steering callback to the coordinator", () => {
    const h = makeHarness();
    const internals = h.ctrl as unknown as {
      inspect: {
        steer(p: string, toward: string, away: string | null, alpha: number): Promise<void>;
      };
    };
    const steer = vi.spyOn(internals.inspect, "steer").mockResolvedValue();
    (h.inspector as unknown as {
      onSteer: (p: string, toward: string, away: string | null, alpha: number) => void;
    }).onSteer("a.mp3", "more guitary", null, 0.6);
    expect(steer).toHaveBeenCalledWith("a.mp3", "more guitary", null, 0.6);
  });

  it("routes the inspector play/pause transport action", () => {
    const h = makeHarness();
    const internals = h.ctrl as unknown as {
      _togglePreviewPlayback(path?: string): void;
    };
    const toggle = vi
      .spyOn(internals, "_togglePreviewPlayback")
      .mockImplementation(() => {});
    (h.inspector as unknown as {
      onInspectAction: (a: string, p: string, v?: number) => void;
    }).onInspectAction("toggle-playback", "a.mp3");
    expect(toggle).toHaveBeenCalledWith("a.mp3");
  });
});

describe("Controller right-panel visibility", () => {
  it("collapses the right panel until something is selected", () => {
    document.body.insertAdjacentHTML("beforeend", '<aside id="right-panel"></aside>');
    const h = makeHarness();
    const panel = document.getElementById("right-panel")!;
    expect(panel.classList.contains("hidden")).toBe(true);

    h.model.selected.add("a.mp3");
    h.model.selected.add("b.mp3");
    h.model.emit("change");
    expect(panel.classList.contains("hidden")).toBe(false);

    h.model.selected.clear();
    h.model.emit("change");
    expect(panel.classList.contains("hidden")).toBe(true);
  });
});

describe("Controller analysis popout", () => {
  it("toggles the floating popout from the status button and closes it on Esc", () => {
    document.body.insertAdjacentHTML(
      "beforeend",
      `<button id="analysis-toggle" aria-expanded="false"></button>
       <div id="analysis-popout" class="hidden"><button id="analysis-popout-close"></button></div>`,
    );
    const h = makeHarness();
    const pop = document.getElementById("analysis-popout")!;
    const btn = document.getElementById("analysis-toggle")!;
    h.model.selected.add("a.mp3");

    btn.click();
    expect(pop.classList.contains("hidden")).toBe(false);
    expect(btn.getAttribute("aria-expanded")).toBe("true");

    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    expect(pop.classList.contains("hidden")).toBe(true);
    expect(btn.getAttribute("aria-expanded")).toBe("false");
    // Esc closed the popout instead of clearing the selection.
    expect(h.model.selected.has("a.mp3")).toBe(true);

    btn.click();
    document.getElementById("analysis-popout-close")!.click();
    expect(pop.classList.contains("hidden")).toBe(true);
  });
});

describe("Controller view-options popout", () => {
  it("toggles the View options popout from its status button and closes on Esc", () => {
    document.body.insertAdjacentHTML(
      "beforeend",
      `<button id="view-options-toggle" aria-expanded="false"></button>
       <div id="view-options-popout" class="hidden"><button id="view-options-popout-close"></button></div>`,
    );
    const h = makeHarness();
    const pop = document.getElementById("view-options-popout")!;
    const btn = document.getElementById("view-options-toggle")!;

    btn.click();
    expect(pop.classList.contains("hidden")).toBe(false);
    expect(btn.getAttribute("aria-expanded")).toBe("true");

    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    expect(pop.classList.contains("hidden")).toBe(true);
    expect(btn.getAttribute("aria-expanded")).toBe("false");

    btn.click();
    document.getElementById("view-options-popout-close")!.click();
    expect(pop.classList.contains("hidden")).toBe(true);
    expect(h.model.selected.size).toBe(0);
  });
});

describe("Controller 3D hotkey routing", () => {
  it("routes 3 to the eval dims toggle in eval mode and to production otherwise", () => {
    const h = makeHarness();
    const internals = h.ctrl as unknown as {
      eval: { toggleDims(): Promise<void> };
      embedding: { setView3D(on: boolean): Promise<void> };
    };
    const evalToggle = vi.spyOn(internals.eval, "toggleDims").mockResolvedValue();
    const prodToggle = vi.spyOn(internals.embedding, "setView3D").mockResolvedValue();
    const press = () =>
      document.dispatchEvent(
        new KeyboardEvent("keydown", { key: "3", code: "Digit3", bubbles: true }),
      );

    h.model.setEvalMode(true);
    press();
    expect(evalToggle).toHaveBeenCalledTimes(1);
    expect(prodToggle).not.toHaveBeenCalled();

    h.model.setEvalMode(false);
    press();
    expect(prodToggle).toHaveBeenCalledTimes(1);
    expect(evalToggle).toHaveBeenCalledTimes(1);
  });
});

describe("Controller Load defaults", () => {
  it("resets rendering defaults and delegates projection/weights resets", () => {
    document.body.insertAdjacentHTML(
      "beforeend",
      '<button id="btn-view-defaults" type="button"></button>',
    );
    const h = makeHarness();
    const internals = h.ctrl as unknown as {
      embedding: { resetProjectionDefaults(): void };
      analysis: { resetWeightDefaults(): Promise<void> };
    };
    const resetProjection = vi
      .spyOn(internals.embedding, "resetProjectionDefaults")
      .mockImplementation(() => {});
    const resetWeights = vi
      .spyOn(internals.analysis, "resetWeightDefaults")
      .mockResolvedValue();
    h.model.motionExposureMs = 0;
    h.model.externalOpacity = 0.8;
    h.model.shading = { azimuth: 0, elevation: 10, shadowEdge: 0.2, shadowTone: 0.1 };
    h.model.view3d.persp = 0.2;
    h.model.headColorConfident = false;

    document.getElementById("btn-view-defaults")!.click();

    expect(h.model.motionExposureMs).toBe(12);
    expect(h.model.externalOpacity).toBeCloseTo(0.3);
    expect(h.model.shading.azimuth).toBe(120);
    expect(h.model.view3d.persp).toBeCloseTo(0.6);
    expect(h.model.headColorConfident).toBe(true);
    expect(resetProjection).toHaveBeenCalled();
    expect(resetWeights).toHaveBeenCalled();
  });
});

describe("Controller eval read-only write guard", () => {
  it("does not move tracks while eval read-only is active", async () => {
    const h = makeHarness();
    const { model, canvas } = h;
    const a = model.trackByPath("a.mp3")!;
    const fetchSpy = vi.fn((_url: string) =>
      Promise.resolve({ ok: true, json: () => Promise.resolve({ ok: true }) }),
    );
    vi.stubGlobal("fetch", fetchSpy);

    model.setEvalMode(true);
    setEvalReadOnly(true);

    // Folder drop: no move command runs (paths and folders stay put).
    model.selected.clear();
    model.selected.add("a.mp3");
    canvas.hitTest.mockReturnValue(0);
    dragToFolder(canvas, "House");
    await flush();
    expect(a.folder).toBe("");

    // No write of any kind reached the server (read-only structure GETs are fine).
    const writeCalls = fetchSpy.mock.calls.filter(([url]) =>
      /\/api\/(tracks\/move|folders\/|embeddings\/generate|supervised\/(train|imprint|fanout))/.test(
        String(url),
      ),
    );
    expect(writeCalls).toEqual([]);
  });

  it("does not move tracks while the shared user port is read-only", async () => {
    const h = makeHarness();
    const { model, canvas } = h;
    const a = model.trackByPath("a.mp3")!;
    const fetchSpy = vi.fn((_url: string) =>
      Promise.resolve({ ok: true, json: () => Promise.resolve({ ok: true }) }),
    );
    vi.stubGlobal("fetch", fetchSpy);

    model.readOnly = true;
    model.selected.clear();
    model.selected.add("a.mp3");
    canvas.hitTest.mockReturnValue(0);
    dragToFolder(canvas, "House");
    await flush();
    expect(a.folder).toBe("");

    const writeCalls = fetchSpy.mock.calls.filter(([url]) =>
      /\/api\/(tracks\/move|folders\/|roots\/)/.test(String(url)),
    );
    expect(writeCalls).toEqual([]);
  });

  it("still moves tracks by folder drop outside eval mode", async () => {
    const h = makeHarness();
    const { model, canvas } = h;
    const a = model.trackByPath("a.mp3")!;
    const fetchSpy = vi.fn((url: string) => {
      const body = url.includes("/api/tracks/move")
        ? { ok: true, moved: 1, errors: [] }
        : { ok: true, count: 1, errors: [] };
      return Promise.resolve({
        ok: true,
        status: 200,
        statusText: "OK",
        json: () => Promise.resolve(body),
      });
    });
    vi.stubGlobal("fetch", fetchSpy);

    // Folder drop runs the move command.
    model.selected.clear();
    model.selected.add("a.mp3");
    canvas.hitTest.mockReturnValue(0);
    dragToFolder(canvas, "House");
    await flush();
    expect(a.folder).toBe("House");
  });
});

describe("Controller server read-only mode", () => {
  it("loads the read-only flag from the serving port", async () => {
    const h = makeHarness();
    let readOnly = true;
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) =>
        Promise.resolve({
          ok: true,
          status: 200,
          statusText: "OK",
          json: () =>
            Promise.resolve(
              url === "/api/settings/read-only"
                ? { ok: true, read_only: readOnly }
                : { ok: true },
            ),
        }),
      ),
    );
    const internals = h.ctrl as unknown as {
      _loadReadOnly(): Promise<void>;
    };

    await internals._loadReadOnly();
    expect(h.model.readOnly).toBe(true);

    readOnly = false;
    await internals._loadReadOnly();
    expect(h.model.readOnly).toBe(false);
  });
});

describe("Controller modal hotkey guard", () => {
  it("does not route hotkeys to the map while a modal is open", async () => {
    const modal = document.createElement("div");
    modal.id = "shortcuts-overlay";
    modal.className = "hidden";
    modal.innerHTML = '<button class="modal-close">×</button>';
    document.body.appendChild(modal);

    const h = makeHarness();
    const { model, canvas } = h;
    model.setAllTracks([
      makeTrack({ path: "a.mp3", bpm: 128 }),
      makeTrack({ path: "b.mp3", bpm: 128 }),
    ]);
    model.selectionBloom = "tempo";
    canvas.hoveredBloomTrack = model.trackByPath("a.mp3")!;

    modal.classList.remove("hidden");
    await flush();

    // Document-level hotkeys are disabled while the modal is visible.
    document.dispatchEvent(
      new KeyboardEvent("keydown", { key: "f", bubbles: true }),
    );
    expect(model.selected.size).toBe(0);
    // Keys bubbling from inside the modal never reach canvas handlers.
    modal
      .querySelector<HTMLElement>(".modal-close")!
      .dispatchEvent(new KeyboardEvent("keydown", { key: "f", bubbles: true }));
    expect(model.selected.size).toBe(0);

    modal.classList.add("hidden");
    await flush();
    document.dispatchEvent(
      new KeyboardEvent("keydown", { key: "f", bubbles: true }),
    );
    expect(model.selected).toEqual(new Set(["a.mp3", "b.mp3"]));
  });
});

describe("Controller D+scroll bloom", () => {
  it("steps the cluster bloom level finer/coarser and clamps at the edges", () => {
    const h = makeHarness();
    const { model, canvas } = h;
    model.selectionBloom = "cluster";
    model.clusterResolutions = [0.4, 1.5, 3.0];
    model.clusterResolution = 1.5;
    const adjust = (factor: number) =>
      (h.ctrl as unknown as { _adjustBloomRange(f: number): void })._adjustBloomRange(
        factor,
      );

    adjust(2);
    expect(model.clusterBloomResolution()).toBe(3.0);
    expect(canvas.scheduleHoverDraw).toHaveBeenCalled();
    // Already at the finest level: offset stays clamped, no banked steps.
    adjust(2);
    expect(model.clusterBloomOffset).toBe(1);
    // Down steps coarser through the active level to the coarsest bound.
    adjust(0.5);
    expect(model.clusterBloomResolution()).toBe(1.5);
    adjust(0.5);
    expect(model.clusterBloomResolution()).toBe(0.4);
    adjust(0.5);
    expect(model.clusterBloomOffset).toBe(-1);
  });
});

describe("Controller F select hotkey", () => {
  it("selects the hovered dot's bloom class on F and appends on Shift+F", () => {
    const h = makeHarness();
    const { model, canvas } = h;
    model.setAllTracks([
      makeTrack({ path: "a.mp3", bpm: 128 }),
      makeTrack({ path: "b.mp3", bpm: 128 }),
      makeTrack({ path: "c.mp3", bpm: 150 }),
    ]);
    model.selectionBloom = "tempo";
    canvas.hoveredBloomTrack = model.trackByPath("a.mp3")!;

    document.dispatchEvent(
      new KeyboardEvent("keydown", { key: "f", bubbles: true }),
    );
    expect(model.selected).toEqual(new Set(["a.mp3", "b.mp3"]));

    // Shift+F appends the other bloomed family instead of replacing.
    canvas.hoveredBloomTrack = model.trackByPath("c.mp3")!;
    document.dispatchEvent(
      new KeyboardEvent("keydown", { key: "f", shiftKey: true, bubbles: true }),
    );
    expect(model.selected).toEqual(new Set(["a.mp3", "b.mp3", "c.mp3"]));
  });

  it("shows a load error with retry when the library stream fails before any event", async () => {
    class FakeLibraryEventSource {
      static instances: FakeLibraryEventSource[] = [];
      readyState = 0;
      closed = false;
      onerror: (() => void) | null = null;
      private listeners: Record<string, ((e: MessageEvent) => void)[]> = {};
      constructor(readonly url: string) {
        FakeLibraryEventSource.instances.push(this);
      }
      addEventListener(type: string, fn: EventListener): void {
        (this.listeners[type] ??= []).push(fn as (e: MessageEvent) => void);
      }
      emit(type: string, payload?: unknown): void {
        const ev = { data: JSON.stringify(payload) } as MessageEvent;
        for (const fn of this.listeners[type] ?? []) fn(ev);
      }
      close(): void {
        this.closed = true;
        this.readyState = 2;
      }
      fail(): void {
        this.readyState = 2; // EventSource.CLOSED (e.g. HTTP 429 response)
        this.onerror?.();
      }
    }
    vi.stubGlobal("EventSource", FakeLibraryEventSource);

    const h = makeHarness();
    vi.spyOn(
      (h.ctrl as unknown as { inspect: { warmUp(): void } }).inspect,
      "warmUp",
    ).mockImplementation(() => {});
    const internals = h.ctrl as unknown as { _loadLibrary(): Promise<void> };

    const loading = internals._loadLibrary();
    const es = FakeLibraryEventSource.instances.at(-1)!;
    expect(es.url).toContain("/api/library/stream");
    es.fail();
    await loading;

    const box = document.getElementById("library-load-error")!;
    expect(box.classList.contains("hidden")).toBe(false);
    expect(
      document.getElementById("library-load-error-text")!.textContent,
    ).toContain("Could not load the library");

    const reload = vi
      .spyOn(
        h.ctrl as unknown as { _reloadLibraryAndTree(): Promise<void> },
        "_reloadLibraryAndTree",
      )
      .mockResolvedValue();
    document.getElementById("library-load-retry")!.click();
    expect(reload).toHaveBeenCalledOnce();
  });

  it("clears the load error on a new load and keeps partial tracks on mid-stream errors", async () => {
    class FakeLibraryEventSource {
      static instances: FakeLibraryEventSource[] = [];
      onerror: (() => void) | null = null;
      private listeners: Record<string, ((e: MessageEvent) => void)[]> = {};
      constructor(readonly url: string) {
        FakeLibraryEventSource.instances.push(this);
      }
      addEventListener(type: string, fn: EventListener): void {
        (this.listeners[type] ??= []).push(fn as (e: MessageEvent) => void);
      }
      emit(type: string, payload?: unknown): void {
        const ev = { data: JSON.stringify(payload) } as MessageEvent;
        for (const fn of this.listeners[type] ?? []) fn(ev);
      }
      close(): void {}
      fail(): void {
        this.onerror?.();
      }
    }
    vi.stubGlobal("EventSource", FakeLibraryEventSource);

    const h = makeHarness();
    vi.spyOn(
      (h.ctrl as unknown as { inspect: { warmUp(): void } }).inspect,
      "warmUp",
    ).mockImplementation(() => {});
    const internals = h.ctrl as unknown as { _loadLibrary(): Promise<void> };
    const box = document.getElementById("library-load-error")!;

    const first = internals._loadLibrary();
    FakeLibraryEventSource.instances.at(-1)!.fail();
    await first;
    expect(box.classList.contains("hidden")).toBe(false);

    const second = internals._loadLibrary();
    expect(box.classList.contains("hidden")).toBe(true);
    const es = FakeLibraryEventSource.instances.at(-1)!;
    es.emit("progress", {
      done: 1,
      total: 2,
      tracks: [makeTrack({ path: "a.mp3" })],
    });
    es.fail();
    await second;
    expect(h.model.allTracks.map((t) => t.path)).toEqual(["a.mp3"]);
    expect(box.classList.contains("hidden")).toBe(true);
  });

  it("parses a batched progress event from the library stream", () => {
    const parsed = parseLibraryProgressEvent(
      JSON.stringify({
        type: "progress",
        done: 2,
        total: 5,
        tracks: [makeTrack({ path: "a.mp3" }), makeTrack({ path: "b.mp3" })],
      }),
    );
    expect(parsed.done).toBe(2);
    expect(parsed.total).toBe(5);
    expect(parsed.tracks.map((t) => t.path)).toEqual(["a.mp3", "b.mp3"]);
  });

  it("merges freshly committed tracks without resetting selection", async () => {
    const h = makeHarness();
    h.model.selected.add("a.mp3");
    const fetchSpy = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.startsWith("/api/tracks?")) {
        return {
          ok: true,
          status: 200,
          json: async () => [
            makeTrack({ path: "a.mp3" }),
            makeTrack({ path: "c.mp3" }),
          ],
        } as Response;
      }
      return { ok: true, status: 200, json: async () => ({ ok: true }) } as Response;
    });
    vi.stubGlobal("fetch", fetchSpy);
    await h.ctrl.refreshTracks();
    expect(h.model.allTracks.map((t) => t.path)).toEqual(["a.mp3", "b.mp3", "c.mp3"]);
    expect(h.model.selected.has("a.mp3")).toBe(true);
    expect(fetchSpy).toHaveBeenCalledWith(
      expect.stringContaining("/api/tracks?folder=&recursive=1"),
      expect.anything(),
    );
  });

  it("opens a focused folder in the left browser", () => {
    const h = makeHarness();
    const { model, canvas } = h;
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    canvas.hoverTarget = { kind: "folder", prefix: "House" };
    document.dispatchEvent(
      new KeyboardEvent("keydown", { key: "f", bubbles: true }),
    );
    expect(model.selected).toEqual(new Set(["House/a.mp3"]));
    expect(model.folder).toBe("House");
  });
});

describe("Controller O reveal hotkey", () => {
  const revealPaths = (spy: ReturnType<typeof vi.fn>) =>
    spy.mock.calls
      .filter(([url]) => String(url).startsWith("/api/folders/reveal"))
      .map(([, init]) => JSON.parse(String(init?.body)).path);

  it("reveals the hovered folder and falls back to the focused selection", () => {
    const h = makeHarness();
    const { model, canvas } = h;
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    const fetchSpy = vi.fn(async () => ({
      ok: true,
      status: 200,
      statusText: "OK",
      json: async () => ({ ok: true }),
    }) as Response);
    vi.stubGlobal("fetch", fetchSpy);

    canvas.hoverTarget = { kind: "folder", prefix: "House" };
    document.dispatchEvent(
      new KeyboardEvent("keydown", { key: "o", bubbles: true }),
    );
    expect(revealPaths(fetchSpy)).toContain("House");

    fetchSpy.mockClear();
    canvas.hoverTarget = null;
    model.selected.add("Techno/b.mp3");
    document.dispatchEvent(
      new KeyboardEvent("keydown", { key: "o", bubbles: true }),
    );
    expect(revealPaths(fetchSpy)).toContain("Techno");
  });
});

describe("Controller exclusion filter chips", () => {
  const press = (
    key: string,
    opts: { shiftKey?: boolean; altKey?: boolean } = {},
  ) =>
    document.dispatchEvent(
      new KeyboardEvent("keydown", { key, ...opts, bubbles: true }),
    );
  const exclusionMods = (h: Harness) =>
    (h.viewModifiers.render.mock.lastCall?.[0] as {
      id: string;
      kind: string;
      entries?: Array<{ key: string; glyph: string; rule?: { value: string } }>;
    }[]).filter((m) => m.kind === "exclusions");

  it("replaces the previous solo chip when another solo is applied", () => {
    const h = makeHarness();
    const { model, canvas } = h;
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
      makeTrack({ path: "Disco/c.mp3", folder: "Disco" }),
    ]);
    canvas.hoverTarget = { kind: "folder", prefix: "House" };
    press("s");
    expect(exclusionMods(h)).toHaveLength(1);
    expect(exclusionMods(h)[0].entries?.map((e) => e.rule?.value)).toEqual([
      "House",
    ]);

    canvas.hoverTarget = { kind: "folder", prefix: "Techno" };
    press("s");
    // The old solo is invalidated: exactly one combined chip with the new rule.
    const mods = exclusionMods(h);
    expect(mods).toHaveLength(1);
    expect(mods[0].entries?.map((e) => e.rule?.value)).toEqual(["Techno"]);
    expect(
      model.allTracks.filter((t) => model.isVisible(t)).map((t) => t.path),
    ).toEqual(["Techno/b.mp3"]);
  });

  it("adds to the current solo filter with Shift+S", () => {
    const h = makeHarness();
    const { model, canvas } = h;
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
      makeTrack({ path: "Disco/c.mp3", folder: "Disco" }),
    ]);
    canvas.hoverTarget = { kind: "folder", prefix: "House" };
    press("s");
    canvas.hoverTarget = { kind: "folder", prefix: "Techno" };
    press("s", { shiftKey: true });
    const [mod] = exclusionMods(h);
    expect(mod.entries?.map((e) => [e.key, e.glyph])).toEqual([
      ["solo", "◉"],
      ["solo:2", "◉"],
    ]);
    expect(
      model.allTracks.filter((t) => model.isVisible(t)).map((t) => t.path),
    ).toEqual(["House/a.mp3", "Techno/b.mp3"]);

    // Removing one added rule leaves the other solo intact.
    h.viewModifiers.onDismissEntry!(mod.id, "solo:2");
    expect(
      model.allTracks.filter((t) => model.isVisible(t)).map((t) => t.path),
    ).toEqual(["House/a.mp3"]);
    expect(exclusionMods(h)[0].entries?.map((e) => e.key)).toEqual(["solo"]);
  });

  it("stacks an exclusion for a category already hidden by a solo without revealing it", () => {
    const h = makeHarness();
    const { model, canvas } = h;
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
      makeTrack({ path: "Disco/c.mp3", folder: "Disco" }),
    ]);
    canvas.hoverTarget = { kind: "folder", prefix: "House" };
    press("s");
    // Techno is hidden by the solo, but Alt+S still adds its NOT rule (AND).
    canvas.hoverTarget = { kind: "folder", prefix: "Techno" };
    press("s", { altKey: true });
    const [mod] = exclusionMods(h);
    expect(mod.entries?.map((e) => [e.key, e.glyph])).toEqual([
      ["solo", "◉"],
      ["folder:Techno", "⊘"],
    ]);
    expect(
      model.allTracks.filter((t) => model.isVisible(t)).map((t) => t.path),
    ).toEqual(["House/a.mp3"]);

    // Toggling the exclusion off keeps the solo's hides intact.
    press("s", { altKey: true });
    expect(exclusionMods(h)[0].entries?.map((e) => e.key)).toEqual(["solo"]);
    expect(
      model.allTracks.filter((t) => model.isVisible(t)).map((t) => t.path),
    ).toEqual(["House/a.mp3"]);
  });

  it("stacks combined exclusions inside one chip and removes one row at a time", () => {
    const h = makeHarness();
    const { model, canvas } = h;
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "House/b.mp3", folder: "House" }),
      makeTrack({ path: "House/Sub/e.mp3", folder: "House/Sub" }),
      makeTrack({ path: "Techno/c.mp3", folder: "Techno" }),
    ]);
    canvas.hoverTarget = { kind: "folder", prefix: "House" };
    press("s");
    canvas.hoverTarget = { kind: "track", path: "House/a.mp3" };
    press("s", { altKey: true });
    canvas.hoverTarget = { kind: "folder", prefix: "House/Sub" };
    press("s", { altKey: true });

    const [mod] = exclusionMods(h);
    expect(exclusionMods(h)).toHaveLength(1);
    expect(mod.entries?.map((e) => [e.key, e.glyph])).toEqual([
      ["solo", "◉"],
      ["track:House/a.mp3", "⊘"],
      ["folder:House/Sub", "⊘"],
    ]);
    expect(
      model.allTracks.filter((t) => model.isVisible(t)).map((t) => t.path),
    ).toEqual(["House/b.mp3"]);

    // Removing one rule revives only its target.
    h.viewModifiers.onDismissEntry!(mod.id, "track:House/a.mp3");
    expect(
      model.allTracks.filter((t) => model.isVisible(t)).map((t) => t.path),
    ).toEqual(["House/a.mp3", "House/b.mp3"]);
    expect(exclusionMods(h)[0].entries?.map((e) => e.key)).toEqual([
      "solo",
      "folder:House/Sub",
    ]);
  });
});
