import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Model, type HoverTarget, type Track } from "../model";
import { DEFAULT_PERSPECTIVE, ORBIT_RAD_PER_PX } from "../lib/camera3d";
import { LENS_PRESET_SAVE_TAB } from "../lib/lenses";
import { setEvalReadOnly } from "../lib/eval-readonly";
import type { CanvasView } from "../components";
import {
  CanvasInteractionController,
  type CanvasInteractionDeps,
} from "./canvas-interaction";

// ─── Fakes ───────────────────────────────────────────────────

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

interface FakeCanvas {
  $canvas: HTMLCanvasElement;
  $tip: HTMLElement;
  hoveredIdx: number;
  hoveredPath: string | null;
  hoveredBloomTrack: Track | null;
  hoverTarget: HoverTarget | null;
  inspect: unknown;
  boxSel: { x0: number; y0: number; x1: number; y1: number } | null;
  lassoPoints: [number, number][];
  intersectMode: boolean;
  scopeDrag: {
    x0: number;
    y0: number;
    x1: number;
    y1: number;
    sphere?: { cx: number; cy: number; cz: number };
  } | null;
  dragGhosts: Map<
    string,
    { wx: number; wy: number; wz?: number; folder: string }
  > | null;
  positions: { sx: number; sy: number; idx: number }[];
  hitTest: ReturnType<typeof vi.fn>;
  s2w: ReturnType<typeof vi.fn>;
  minZoom: ReturnType<typeof vi.fn>;
  viewportAspect: ReturnType<typeof vi.fn>;
  clearHover: ReturnType<typeof vi.fn>;
  worldPosForTrack: ReturnType<typeof vi.fn>;
  outerPosForTrack: ReturnType<typeof vi.fn>;
  scopeTabAt: ReturnType<typeof vi.fn>;
  scopeBoxHandleAt: ReturnType<typeof vi.fn>;
  topLensTabAt: ReturnType<typeof vi.fn>;
  topColorTabAt: ReturnType<typeof vi.fn>;
  topPresetTabAt: ReturnType<typeof vi.fn>;
  topViewTabAt: ReturnType<typeof vi.fn>;
  moodAxisLabelAt: ReturnType<typeof vi.fn>;
  tabTitleAt: ReturnType<typeof vi.fn>;
  scheduleHoverDraw: ReturnType<typeof vi.fn>;
  scheduleDraw: ReturnType<typeof vi.fn>;
  unpinInspect: ReturnType<typeof vi.fn>;
  toggleInspect: ReturnType<typeof vi.fn>;
  showVolumeHud: ReturnType<typeof vi.fn>;
  showBloomHud: ReturnType<typeof vi.fn>;
  pickCursorWorld3D: ReturnType<typeof vi.fn>;
  projectWorld3D: ReturnType<typeof vi.fn>;
  projectWorld3DWithScale: ReturnType<typeof vi.fn>;
  worldRadiusForPx: ReturnType<typeof vi.fn>;
  scopeScreenCircle: ReturnType<typeof vi.fn>;
}

function makeCanvas(): FakeCanvas {
  return {
    $canvas: document.createElement("canvas"),
    $tip: document.createElement("div"),
    hoveredIdx: -1,
    hoveredPath: null,
    hoveredBloomTrack: null,
    hoverTarget: null,
    inspect: null,
    boxSel: null,
    lassoPoints: [],
    intersectMode: false,
    scopeDrag: null,
    dragGhosts: null,
    positions: [],
    hitTest: vi.fn(() => -1),
    // 1 px == 0.001 world units; keeps drag deltas small but > DRAG_THRESH in px.
    s2w: vi.fn((sx: number, sy: number) => [sx / 1000, sy / 1000]),
    minZoom: vi.fn(() => 0.1),
    viewportAspect: vi.fn(() => 1),
    clearHover: vi.fn(),
    worldPosForTrack: vi.fn(() => ({ wx: 0.5, wy: 0.5 })),
    outerPosForTrack: vi.fn(() => ({ wx: 0.5, wy: 0.5 })),
    scopeTabAt: vi.fn(() => null),
    scopeBoxHandleAt: vi.fn(() => null),
    topLensTabAt: vi.fn(() => null),
    topColorTabAt: vi.fn(() => null),
    topPresetTabAt: vi.fn(() => null),
    topViewTabAt: vi.fn(() => null),
    moodAxisLabelAt: vi.fn(() => null),
    tabTitleAt: vi.fn(() => null),
    scheduleDraw: vi.fn(),
    scheduleHoverDraw: vi.fn(),
    unpinInspect: vi.fn(() => false),
    toggleInspect: vi.fn(),
    showVolumeHud: vi.fn(),
    showBloomHud: vi.fn(),
    pickCursorWorld3D: vi.fn(() => ({
      wx: 0.5,
      wy: 0.5,
      wz: 0.5,
      snapped: true,
    })),
    projectWorld3D: vi.fn(() => [100, 100]),
    projectWorld3DWithScale: vi.fn(() => [100, 100, 1]),
    worldRadiusForPx: vi.fn(() => 0.01),
    scopeScreenCircle: vi.fn(() => null),
  };
}

interface Harness {
  model: Model;
  canvas: FakeCanvas;
  deps: CanvasInteractionDeps;
  coord: CanvasInteractionController;
}

function makeHarness(): Harness {
  const model = new Model();
  const canvas = makeCanvas();
  document.body.appendChild(canvas.$canvas);
  const deps = {
    model,
    canvas: canvas as unknown as CanvasView,
    status: { update: vi.fn() },
    moveSelectionToFolder: vi.fn(),
    onPrimaryTrack: vi.fn(),
    onHoverFolderChanged: vi.fn(),
    onHoverPreview: vi.fn(),
    stopPreview: vi.fn(),
    tweenViewport: vi.fn(),
    openScope: vi.fn(),
    setScopeLens: vi.fn(),
    resizeScope: vi.fn(),
    resizeScopeBox: vi.fn(),
    closeScope: vi.fn(),
    switchLens: vi.fn(),
    openLensPresetMenu: vi.fn(),
    openMoodAxisPicker: vi.fn(),
    setColorMode: vi.fn(),
    toggleView3D: vi.fn(),
    moveSelectionBloom: vi.fn(),
    setSelectionBloom: vi.fn(),
    togglePreview: vi.fn(),
    adjustPreviewVolume: vi.fn(),
    commitPreviewVolume: vi.fn(),
    adjustBloomRange: vi.fn(),
    commitBloomRange: vi.fn(),
    adjustProximity: vi.fn(),
  } as CanvasInteractionDeps;
  const coord = new CanvasInteractionController(deps);
  coord.bind();
  return { model, canvas, deps, coord };
}

// ─── Event helpers ────────────────────────────────────────────

/** The viewport target the last fit tweened to. */
function tweenTarget(deps: CanvasInteractionDeps): {
  ox: number;
  oy: number;
  zoom: number;
} {
  const calls = (deps.tweenViewport as ReturnType<typeof vi.fn>).mock.calls;
  return calls[calls.length - 1][0] as { ox: number; oy: number; zoom: number };
}

type XY = { x?: number; y?: number };

function mouseEvent(
  type: string,
  opts: MouseEventInit & XY = {},
): MouseEvent {
  const { x, y, ...init } = opts;
  const ev = new MouseEvent(type, { bubbles: true, cancelable: true, ...init });
  if (x !== undefined) Object.defineProperty(ev, "offsetX", { value: x });
  if (y !== undefined) Object.defineProperty(ev, "offsetY", { value: y });
  return ev;
}

function wheelEvent(opts: WheelEventInit & XY = {}): WheelEvent {
  const { x, y, ...init } = opts;
  const ev = new WheelEvent("wheel", {
    bubbles: true,
    cancelable: true,
    ...init,
  });
  if (x !== undefined) Object.defineProperty(ev, "offsetX", { value: x });
  if (y !== undefined) Object.defineProperty(ev, "offsetY", { value: y });
  // happy-dom does not carry modifier state or pointer coords through the
  // WheelEvent init dict.
  if (opts.ctrlKey !== undefined)
    Object.defineProperty(ev, "ctrlKey", { value: opts.ctrlKey });
  if (opts.metaKey !== undefined)
    Object.defineProperty(ev, "metaKey", { value: opts.metaKey });
  if (opts.clientX !== undefined)
    Object.defineProperty(ev, "clientX", { value: opts.clientX });
  if (opts.clientY !== undefined)
    Object.defineProperty(ev, "clientY", { value: opts.clientY });
  return ev;
}

/** Press, move and release on the canvas element. */
function down(canvas: FakeCanvas, x: number, y: number, init: MouseEventInit = {}) {
  canvas.$canvas.dispatchEvent(mouseEvent("mousedown", { x, y, ...init }));
}
function move(canvas: FakeCanvas, x: number, y: number, init: MouseEventInit = {}) {
  canvas.$canvas.dispatchEvent(mouseEvent("mousemove", { x, y, ...init }));
}
function up(canvas: FakeCanvas, x: number, y: number, init: MouseEventInit = {}) {
  canvas.$canvas.dispatchEvent(mouseEvent("mouseup", { x, y, ...init }));
}

beforeEach(() => {
  document.body.innerHTML = `<div id="toast-container"></div>`;
});

afterEach(() => {
  vi.restoreAllMocks();
  setEvalReadOnly(false);
});

// ─── Selection ──────────────────────────────────────────────

describe("CanvasInteractionController selection", () => {
  it("selects a single track on a plain click", () => {
    const { model, canvas } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" }), makeTrack({ path: "b.mp3" })]);
    canvas.hitTest.mockReturnValue(0);
    down(canvas, 10, 10);
    up(canvas, 10, 10);
    expect([...model.selected]).toEqual(["a.mp3"]);
  });

  it("ignores selection while a lens layout is still pending", () => {
    const { model, canvas } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    model.projectionPending = true;
    canvas.hitTest.mockReturnValue(0);
    down(canvas, 10, 10);
    up(canvas, 10, 10);
    expect(model.selected.size).toBe(0);
  });

  it("clears the selection when clicking empty space", () => {
    const { model, canvas } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    model.selected.add("a.mp3");
    canvas.hitTest.mockReturnValue(-1);
    down(canvas, 10, 10);
    up(canvas, 10, 10);
    expect(model.selected.size).toBe(0);
  });

  it("keeps the selection and focuses the inspector on a plain click within it", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" }), makeTrack({ path: "b.mp3" })]);
    model.selected.add("a.mp3");
    model.selected.add("b.mp3");
    canvas.hitTest.mockReturnValue(1);
    down(canvas, 10, 10);
    up(canvas, 10, 10);
    expect([...model.selected]).toEqual(["a.mp3", "b.mp3"]);
    expect(deps.onPrimaryTrack).toHaveBeenCalledWith("b.mp3");
  });

  it("toggles an already-selected track off with ctrl", () => {
    const { model, canvas } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    model.selected.add("a.mp3");
    canvas.hitTest.mockReturnValue(0);
    down(canvas, 10, 10, { ctrlKey: true });
    up(canvas, 10, 10, { ctrlKey: true });
    expect(model.selected.size).toBe(0);
  });

  it("selects tracks inside a shift-lasso polygon", () => {
    const { model, canvas } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "in.mp3" }),
      makeTrack({ path: "out.mp3" }),
    ]);
    canvas.hitTest.mockReturnValue(-1);
    canvas.positions = [
      { sx: 30, sy: 30, idx: 0 },
      { sx: 200, sy: 200, idx: 1 },
    ];
    down(canvas, 10, 10, { shiftKey: true });
    move(canvas, 50, 10);
    move(canvas, 50, 50);
    move(canvas, 10, 50);
    up(canvas, 10, 50);
    expect([...model.selected]).toEqual(["in.mp3"]);
  });
});

// ─── Wheel ────────────────────────────────────────────────

describe("CanvasInteractionController wheel", () => {
  it("zooms in on ctrl+wheel", () => {
    const { model, canvas } = makeHarness();
    model.vp = { ox: 0, oy: 0, zoom: 1 };
    canvas.$canvas.dispatchEvent(
      wheelEvent({ x: 10, y: 10, ctrlKey: true, deltaY: -100 }),
    );
    expect(model.vp.zoom).toBeGreaterThan(1);
  });

  it("zooms in on cmd+wheel", () => {
    const { model, canvas } = makeHarness();
    model.vp = { ox: 0, oy: 0, zoom: 1 };
    canvas.$canvas.dispatchEvent(
      wheelEvent({ x: 10, y: 10, metaKey: true, deltaY: -100 }),
    );
    expect(model.vp.zoom).toBeGreaterThan(1);
  });

  it("clamps zoom to the canvas minimum", () => {
    const { model, canvas } = makeHarness();
    model.vp = { ox: 0, oy: 0, zoom: 1 };
    canvas.$canvas.dispatchEvent(
      wheelEvent({ x: 10, y: 10, ctrlKey: true, deltaY: 100000 }),
    );
    expect(model.vp.zoom).toBeCloseTo(0.1, 5);
  });

  it("anchors wheel zoom on the hovered track instead of the pointer", () => {
    const { model, canvas } = makeHarness();
    model.vp = { ox: 0, oy: 0, zoom: 1 };
    canvas.hoveredIdx = 0;
    canvas.positions = [{ idx: 0, sx: 300, sy: 400 }];
    const s2w = (sx: number, sy: number): [number, number] => {
      const z = model.vp.zoom;
      return [sx / (1000 * z) + model.vp.ox, sy / (1000 * z) + model.vp.oy];
    };
    canvas.s2w.mockImplementation(s2w);
    const beforeDot = s2w(300, 400);
    const beforePointer = s2w(10, 10);

    canvas.$canvas.dispatchEvent(
      wheelEvent({ x: 10, y: 10, ctrlKey: true, deltaY: -100 }),
    );

    expect(s2w(300, 400)).toEqual(beforeDot);
    expect(s2w(10, 10)).not.toEqual(beforePointer);
  });

  it("falls back to the pointer when no dot is hovered", () => {
    const { model, canvas } = makeHarness();
    model.vp = { ox: 0, oy: 0, zoom: 1 };
    canvas.hoveredIdx = -1;
    canvas.positions = [{ idx: 0, sx: 300, sy: 400 }];
    const s2w = (sx: number, sy: number): [number, number] => {
      const z = model.vp.zoom;
      return [sx / (1000 * z) + model.vp.ox, sy / (1000 * z) + model.vp.oy];
    };
    canvas.s2w.mockImplementation(s2w);
    const beforePointer = s2w(10, 10);

    canvas.$canvas.dispatchEvent(
      wheelEvent({ x: 10, y: 10, ctrlKey: true, deltaY: -100 }),
    );

    expect(s2w(10, 10)).toEqual(beforePointer);
  });

});

// ─── Folder drop ─────────────────────────────────────────

describe("CanvasInteractionController folder drop", () => {
  it("moves the selection into a dropped-on folder", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    canvas.hitTest.mockReturnValue(0);

    down(canvas, 10, 10, { ctrlKey: true });
    move(canvas, 30, 30);
    move(canvas, 40, 40);

    const folderLabel = document.createElement("span");
    folderLabel.className = "folder-label";
    folderLabel.dataset.path = "House";
    vi.spyOn(document, "elementFromPoint").mockReturnValue(folderLabel);

    document.dispatchEvent(mouseEvent("mouseup", { x: 900, y: 900 }));

    expect(deps.moveSelectionToFolder).toHaveBeenCalledWith("House");
  });
});

// ─── Gesture cancellation / hover ─────────────────────────

describe("CanvasInteractionController gesture state", () => {
  it("reports pointer busy during a drag", () => {
    const { model, canvas, coord } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    canvas.hitTest.mockReturnValue(0);
    expect(coord.isPointerBusy()).toBe(false);
    down(canvas, 10, 10, { ctrlKey: true });
    move(canvas, 30, 30);
    expect(coord.isPointerBusy()).toBe(true);
  });

  it("box-selects on a plain drag even when starting on a dot", () => {
    const { model, canvas, deps, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
    ]);
    canvas.hitTest.mockReturnValue(0);
    // Cursor snapped to dot 0 even though it starts slightly off the dot centre.
    canvas.positions = [
      { sx: 12, sy: 10, idx: 0 },
      { sx: 30, sy: 30, idx: 1 },
    ];

    down(canvas, 10, 10);
    move(canvas, 40, 40);
    expect(canvas.boxSel).not.toBeNull();
    expect(coord.isPointerBusy()).toBe(false);
    up(canvas, 40, 40);

    expect(canvas.boxSel).toBeNull();
    expect([...model.selected].sort()).toEqual(["a.mp3", "b.mp3"]);
    expect(deps.moveSelectionToFolder).not.toHaveBeenCalled();
  });

  it("lassos on Shift+drag even when starting on a snapped dot", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
    ]);
    // Snapped to dot a, which sits far outside the lasso polygon around b.
    canvas.hitTest.mockReturnValue(0);
    canvas.positions = [
      { sx: 300, sy: 300, idx: 0 },
      { sx: 50, sy: 50, idx: 1 },
    ];

    down(canvas, 10, 10, { shiftKey: true });
    move(canvas, 80, 10, { shiftKey: true });
    move(canvas, 80, 80, { shiftKey: true });
    move(canvas, 10, 80, { shiftKey: true });
    expect(canvas.boxSel).toBeNull();
    up(canvas, 10, 80, { shiftKey: true });

    expect([...model.selected]).toEqual(["b.mp3"]);
    expect(deps.moveSelectionToFolder).not.toHaveBeenCalled();
  });

  it("cancels an active box selection and reports it", () => {
    const { model, canvas, deps, coord } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    canvas.hitTest.mockReturnValue(-1);
    down(canvas, 10, 10);
    expect(canvas.boxSel).not.toBeNull();
    expect(coord.cancelActiveGesture()).toBe(true);
    expect(canvas.boxSel).toBeNull();
  });

  it("returns false from cancel when no gesture is active", () => {
    const { coord } = makeHarness();
    expect(coord.cancelActiveGesture()).toBe(false);
  });

  it("resyncs hover only when idle and over the canvas", () => {
    const { model, canvas, deps, coord } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    canvas.hitTest.mockReturnValue(0);
    canvas.$canvas.dispatchEvent(mouseEvent("mouseenter"));
    coord.resyncHoverFromLastPointer();
    expect(canvas.hoveredIdx).toBe(0);
    expect(canvas.scheduleHoverDraw).toHaveBeenCalled();
  });

  it("shows the hover card immediately without a debounce timer", () => {
    const { model, canvas } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    canvas.hitTest.mockReturnValue(0);
    vi.useFakeTimers();
    try {
      move(canvas, 10, 10);
      expect(canvas.hoveredIdx).toBe(0);
      expect(canvas.$tip.classList.contains("hidden")).toBe(false);
      expect(vi.getTimerCount()).toBe(0);
    } finally {
      vi.useRealTimers();
    }
  });

  it("keeps hover briefly across a gap and clears it if the pointer stays empty", () => {
    const { model, canvas, coord } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    canvas.hitTest.mockReturnValueOnce(0).mockReturnValue(-1);
    vi.useFakeTimers();
    try {
      move(canvas, 10, 10);
      expect(canvas.hoveredIdx).toBe(0);
      move(canvas, 20, 20);
      expect(canvas.hoveredIdx).toBe(0);
      expect(vi.getTimerCount()).toBe(1);
      // Returning to the dot cancels the pending clear.
      canvas.hitTest.mockReturnValue(0);
      move(canvas, 10, 10);
      expect(vi.getTimerCount()).toBe(0);
      // Leaving into empty space schedules the clear and it fires after 90ms.
      canvas.hitTest.mockReturnValue(-1);
      move(canvas, 30, 30);
      vi.advanceTimersByTime(90);
      expect(canvas.clearHover).toHaveBeenCalled();
      expect(coord.isPointerBusy()).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });

  it("retargets hover on a non-projection lens even with a stale 3-D blend", () => {
    const { model, canvas } = makeHarness();
    model.lensId = "camelot";
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    expect(model.lens().kind).not.toBe("projection");
    model.view3dBlend = 1; // e.g. after toggling 3-D on a projection lens and switching to a deterministic lens
    canvas.hitTest.mockReturnValue(0);
    move(canvas, 10, 10);
    expect(canvas.hoveredIdx).toBe(0);
  });

  it("cancels a pending gap clear when a position animation starts", () => {
    const { model, canvas } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    canvas.hitTest.mockReturnValueOnce(0).mockReturnValue(-1);
    vi.useFakeTimers();
    try {
      move(canvas, 10, 10);
      move(canvas, 20, 20);
      expect(vi.getTimerCount()).toBe(1);
      (canvas as unknown as { animPositions: Map<string, unknown> | null }).animPositions =
        new Map();
      move(canvas, 30, 30);
      expect(vi.getTimerCount()).toBe(0);
      vi.advanceTimersByTime(90);
      expect(canvas.clearHover).not.toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
    }
  });

  it("opens a box scope on an X + drag with the default lens", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    canvas.hitTest.mockReturnValue(-1);
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyX", bubbles: true }),
    );
    down(canvas, 100, 100);
    move(canvas, 140, 140);
    up(canvas, 140, 140);
    expect(deps.openScope).toHaveBeenCalledTimes(1);
    const [scope, lensId] = (deps.openScope as ReturnType<typeof vi.fn>).mock
      .calls[0] as [
      { shape: string; cx: number; cy: number; rx: number; ry: number },
      string,
    ];
    expect(scope.shape).toBe("box");
    expect(scope.cx).toBeCloseTo(0.12, 5);
    expect(scope.cy).toBeCloseTo(0.12, 5);
    expect(scope.rx).toBeCloseTo(0.02, 5);
    expect(scope.ry).toBeCloseTo(0.02, 5);
    expect(lensId).toBe(model.scopeLensId);
  });

  it("closes an open scope on a bare X tap", () => {
    const { model, deps } = makeHarness();
    model.scope = { shape: "circle", cx: 0.5, cy: 0.5, r: 0.1, lensId: "camelot" };
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyX", bubbles: true }),
    );
    document.dispatchEvent(
      new KeyboardEvent("keyup", { code: "KeyX", bubbles: true }),
    );
    expect(deps.closeScope).toHaveBeenCalledTimes(1);
  });

  it("fits a box scope around the selection on a bare X tap", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    canvas.outerPosForTrack.mockImplementation((t: Track) =>
      t.path === "a.mp3"
        ? { wx: 0.2, wy: 0.3 }
        : t.path === "b.mp3"
          ? { wx: 0.4, wy: 0.5 }
          : { wx: 0.9, wy: 0.9 },
    );
    model.selected.add("a.mp3");
    model.selected.add("b.mp3");
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyX", bubbles: true }),
    );
    document.dispatchEvent(
      new KeyboardEvent("keyup", { code: "KeyX", bubbles: true }),
    );
    expect(deps.openScope).toHaveBeenCalledTimes(1);
    const [scope, lensId, allowEmpty, restoreSelection] = (
      deps.openScope as ReturnType<typeof vi.fn>
    ).mock.calls[0] as [
      { shape: string; cx: number; cy: number; rx: number; ry: number },
      string,
      boolean,
      string[],
    ];
    expect(scope.shape).toBe("box");
    expect(scope.cx).toBeCloseTo(0.3);
    expect(scope.cy).toBeCloseTo(0.4);
    expect(scope.rx).toBeCloseTo(0.1);
    expect(scope.ry).toBeCloseTo(0.1);
    expect(lensId).toBe(model.scopeLensId);
    expect(allowEmpty).toBe(false);
    expect(restoreSelection).toEqual(["a.mp3", "b.mp3"]);
  });

  it("lasso-selects with X + Shift + drag and turns the result into a scope", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    canvas.positions = [
      { sx: 20, sy: 20, idx: 0 },
      { sx: 60, sy: 40, idx: 1 },
      { sx: 300, sy: 300, idx: 2 },
    ];
    canvas.outerPosForTrack.mockImplementation((t: Track) =>
      t.path === "a.mp3"
        ? { wx: 0.2, wy: 0.2 }
        : t.path === "b.mp3"
          ? { wx: 0.4, wy: 0.4 }
          : { wx: 0.9, wy: 0.9 },
    );
    canvas.hitTest.mockReturnValue(-1);
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyX", bubbles: true }),
    );
    down(canvas, 0, 0, { shiftKey: true });
    move(canvas, 100, 0, { shiftKey: true });
    move(canvas, 100, 100, { shiftKey: true });
    expect(canvas.lassoPoints.length).toBeGreaterThan(1);
    up(canvas, 0, 100, { shiftKey: true });
    document.dispatchEvent(
      new KeyboardEvent("keyup", { code: "KeyX", bubbles: true }),
    );
    expect(deps.openScope).toHaveBeenCalledTimes(1);
    const [scope, lensId, allowEmpty, restoreSelection] = (
      deps.openScope as ReturnType<typeof vi.fn>
    ).mock.calls[0] as [
      {
        shape: string;
        cx: number;
        cy: number;
        rx: number;
        ry: number;
        members?: ReadonlySet<string>;
      },
      string,
      boolean,
      string[],
    ];
    expect(scope.shape).toBe("box");
    expect(scope.cx).toBeCloseTo(0.3);
    expect(scope.cy).toBeCloseTo(0.3);
    expect(scope.rx).toBeCloseTo(0.1);
    expect(scope.ry).toBeCloseTo(0.1);
    expect([...(scope.members ?? [])].sort()).toEqual(["a.mp3", "b.mp3"]);
    expect(lensId).toBe(model.scopeLensId);
    expect(allowEmpty).toBe(false);
    expect(restoreSelection).toEqual(["a.mp3", "b.mp3"]);
    expect(canvas.lassoPoints).toEqual([]);
  });

  it("closes an active scope on an outside click even while it is refining", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    model.scope = {
      shape: "circle",
      cx: 0.1,
      cy: 0.1,
      r: 0.05,
      lensId: "clap",
    };
    model.scopeRefining = true;
    canvas.hitTest.mockReturnValue(0);
    down(canvas, 500, 500);
    up(canvas, 500, 500);
    expect(deps.closeScope).toHaveBeenCalledTimes(1);
    expect(model.selected.size).toBe(0);
  });

  it("fits a sphere scope around the selection in 3-D", () => {
    const { model, canvas, deps } = makeHarness();
    model.lensId = "clap";
    model.view3d.on = true;
    model.setAllTracks([makeTrack({ path: "a.mp3" }), makeTrack({ path: "b.mp3" })]);
    canvas.outerPosForTrack.mockImplementation((t: Track) =>
      t.path === "a.mp3"
        ? { wx: 0.4, wy: 0.4, wz: 0.4 }
        : { wx: 0.6, wy: 0.6, wz: 0.6 },
    );
    model.selected.add("a.mp3");
    model.selected.add("b.mp3");
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyX", bubbles: true }),
    );
    document.dispatchEvent(
      new KeyboardEvent("keyup", { code: "KeyX", bubbles: true }),
    );
    const [scope] = (deps.openScope as ReturnType<typeof vi.fn>).mock
      .calls[0] as [{ shape: string; cx: number; cy: number; cz: number; r: number }];
    expect(scope.shape).toBe("sphere");
    expect(scope.cx).toBeCloseTo(0.5);
    expect(scope.cy).toBeCloseTo(0.5);
    expect(scope.cz).toBeCloseTo(0.5);
    expect(scope.r).toBeCloseTo(Math.hypot(0.1, 0.1, 0.1), 5);
  });

  it("does not open a scope on a bare X tap with no selection", () => {
    const { deps } = makeHarness();
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyX", bubbles: true }),
    );
    document.dispatchEvent(
      new KeyboardEvent("keyup", { code: "KeyX", bubbles: true }),
    );
    expect(deps.openScope).not.toHaveBeenCalled();
  });

  it("cycles the scope lens on a bare X tap near the scope", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    model.scope = { shape: "circle", cx: 0.1, cy: 0.1, r: 0.05, lensId: "camelot" };
    canvas.$canvas.dispatchEvent(mouseEvent("mouseenter"));
    move(canvas, 100, 100); // pointer at the scope centre
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyX", bubbles: true }),
    );
    document.dispatchEvent(
      new KeyboardEvent("keyup", { code: "KeyX", bubbles: true }),
    );
    // Near the scope a tap switches its lens instead of closing it.
    expect(deps.setScopeLens).toHaveBeenCalled();
    expect(deps.closeScope).not.toHaveBeenCalled();
  });

  it("cycles a genre_full scope lens through the genre-enabled list", () => {
    const { model, canvas, deps } = makeHarness();
    model.genreFullEnabled = true;
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    model.scope = {
      shape: "circle",
      cx: 0.1,
      cy: 0.1,
      r: 0.05,
      lensId: "genre_full",
    };
    canvas.$canvas.dispatchEvent(mouseEvent("mouseenter"));
    move(canvas, 100, 100);
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyX", bubbles: true }),
    );
    document.dispatchEvent(
      new KeyboardEvent("keyup", { code: "KeyX", bubbles: true }),
    );
    expect(deps.setScopeLens).toHaveBeenCalledWith("timbre");
  });

  it("cycles the scope lens backward on Shift+X near the scope", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    model.scope = { shape: "circle", cx: 0.1, cy: 0.1, r: 0.05, lensId: "camelot" };
    canvas.$canvas.dispatchEvent(mouseEvent("mouseenter"));
    move(canvas, 100, 100);
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyX", bubbles: true }),
    );
    document.dispatchEvent(
      new KeyboardEvent("keyup", { code: "KeyX", shiftKey: true, bubbles: true }),
    );
    expect(deps.setScopeLens).toHaveBeenCalled();
    expect(deps.closeScope).not.toHaveBeenCalled();
  });

  it("closes the scope on a bare X tap far outside it", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    model.scope = { shape: "circle", cx: 0.1, cy: 0.1, r: 0.05, lensId: "camelot" };
    canvas.$canvas.dispatchEvent(mouseEvent("mouseenter"));
    move(canvas, 800, 800); // world (0.8, 0.8), far outside the scope
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyX", bubbles: true }),
    );
    document.dispatchEvent(
      new KeyboardEvent("keyup", { code: "KeyX", bubbles: true }),
    );
    expect(deps.closeScope).toHaveBeenCalledTimes(1);
    expect(deps.setScopeLens).not.toHaveBeenCalled();
  });

  it("opens or resizes a scope on X + scroll", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    canvas.$canvas.dispatchEvent(mouseEvent("mouseenter"));
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyX", bubbles: true }),
    );
    canvas.$canvas.dispatchEvent(wheelEvent({ x: 20, y: 20, deltaY: -100 }));
    expect(deps.openScope).toHaveBeenCalledTimes(1);
    const [scope, lensId, allowEmpty] = (
      deps.openScope as ReturnType<typeof vi.fn>
    ).mock.calls[0] as [{ shape: string; r: number }, string, boolean];
    // Starts small in *screen* space (14 px / the 0.001 world-per-px fake), round,
    // and may be empty so the scroll can grow it in.
    expect(scope.shape).toBe("circle");
    expect(scope.r).toBeCloseTo(0.014, 5);
    expect(lensId).toBe(model.scopeLensId);
    expect(allowEmpty).toBe(true);

    model.scope = { shape: "circle", cx: 0.5, cy: 0.5, r: 0.1, lensId: "camelot" };
    canvas.$canvas.dispatchEvent(wheelEvent({ x: 20, y: 20, deltaY: -100 }));
    expect(deps.resizeScope).toHaveBeenCalledTimes(1);
    // A scroll up scales the scope up by a factor > 1.
    expect((deps.resizeScope as ReturnType<typeof vi.fn>).mock.calls[0][0]).toBeGreaterThan(1);
  });

  it("resizes a box scope's width independently from an edge handle", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    model.scope = {
      shape: "box",
      cx: 0.5,
      cy: 0.5,
      r: 0.1,
      rx: 0.1,
      ry: 0.05,
      lensId: "camelot",
    };
    canvas.scopeBoxHandleAt.mockReturnValue("e");
    down(canvas, 600, 500); // right edge at world x 0.6
    move(canvas, 700, 500); // drag right edge to world x 0.7
    up(canvas, 700, 500);
    expect(deps.closeScope).not.toHaveBeenCalled();
    const bounds = (
      deps.resizeScopeBox as ReturnType<typeof vi.fn>
    ).mock.calls[0][0] as {
      cx: number;
      cy: number;
      rx: number;
      ry: number;
    };
    expect(bounds.cx).toBeCloseTo(0.55, 6);
    expect(bounds.cy).toBeCloseTo(0.5, 6);
    expect(bounds.rx).toBeCloseTo(0.15, 6);
    expect(bounds.ry).toBeCloseTo(0.05, 6);
  });

  it("resizes a box scope's width and height independently from a corner handle", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    model.scope = {
      shape: "box",
      cx: 0.5,
      cy: 0.5,
      r: 0.1,
      rx: 0.1,
      ry: 0.05,
      lensId: "camelot",
    };
    canvas.scopeBoxHandleAt.mockReturnValue("nw");
    down(canvas, 400, 550);
    move(canvas, 350, 500); // left edge 0.35, world-top edge 0.5
    const bounds = (
      deps.resizeScopeBox as ReturnType<typeof vi.fn>
    ).mock.calls[0][0] as {
      cx: number;
      cy: number;
      rx: number;
      ry: number;
    };
    expect(bounds.cx).toBeCloseTo(0.475, 6);
    expect(bounds.cy).toBeCloseTo(0.475, 6);
    expect(bounds.rx).toBeCloseTo(0.125, 6);
    expect(bounds.ry).toBeCloseTo(0.025, 6);
    // Opposite edges stay fixed.
    expect(bounds.cx + bounds.rx).toBeCloseTo(0.6, 6);
    expect(bounds.cy - bounds.ry).toBeCloseTo(0.45, 6);
    up(canvas, 350, 500);
    expect(deps.closeScope).not.toHaveBeenCalled();
  });

  it("closes the scope when clicking outside it", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    model.scope = { shape: "circle", cx: 0.1, cy: 0.1, r: 0.05, lensId: "camelot" };
    canvas.hitTest.mockReturnValue(-1);
    canvas.scopeTabAt.mockReturnValue(null);
    down(canvas, 500, 500);
    expect(deps.closeScope).toHaveBeenCalledTimes(1);
  });

  it("switches the scope lens from a tab click", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    model.scope = { shape: "circle", cx: 0.1, cy: 0.1, r: 0.05, lensId: "camelot" };
    canvas.scopeTabAt.mockReturnValue("clap");
    down(canvas, 500, 500);
    expect(deps.setScopeLens).toHaveBeenCalledWith("clap");
    expect(deps.closeScope).not.toHaveBeenCalled();
  });

  it("switches the main lens from the top lens tabber", () => {
    const { canvas, deps } = makeHarness();
    canvas.topLensTabAt.mockReturnValue("clap");
    down(canvas, 500, 20);
    expect(deps.switchLens).toHaveBeenCalledWith("clap");
    expect(deps.closeScope).not.toHaveBeenCalled();
  });

  it("switches to a saved view from the top preset row", () => {
    const { canvas, deps } = makeHarness();
    canvas.topPresetTabAt.mockReturnValue("preset:abc");
    down(canvas, 500, 64);
    expect(deps.switchLens).toHaveBeenCalledWith("preset:abc");
  });

  it("opens the saved-views menu from the preset row's save tab", () => {
    const { canvas, deps } = makeHarness();
    canvas.topPresetTabAt.mockReturnValue(LENS_PRESET_SAVE_TAB);
    down(canvas, 500, 64, { clientX: 512, clientY: 68 });
    expect(deps.openLensPresetMenu).toHaveBeenCalledWith(512, 68);
    expect(deps.switchLens).not.toHaveBeenCalled();
  });

  it("opens the Mood axis list picker from its pole label", () => {
    const { canvas, deps } = makeHarness();
    canvas.moodAxisLabelAt.mockReturnValue("y");
    down(canvas, 400, 60, { clientX: 412, clientY: 74 });
    expect(deps.openMoodAxisPicker).toHaveBeenCalledWith("y", 412, 74);
    expect(deps.switchLens).not.toHaveBeenCalled();
  });

  it("does not snap hover onto a track beneath a Mood axis label", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    canvas.moodAxisLabelAt.mockReturnValue("x");
    canvas.hitTest.mockReturnValue(0);
    move(canvas, 400, 60);
    expect(canvas.hitTest).not.toHaveBeenCalled();
    expect(canvas.hoveredIdx).toBe(-1);
    expect(deps.onHoverPreview).not.toHaveBeenCalled();
  });

  it("sets the colour mode from the top colour tabber", () => {
    const { canvas, deps } = makeHarness();
    canvas.topColorTabAt.mockReturnValue("tempo");
    down(canvas, 500, 40);
    expect(deps.setColorMode).toHaveBeenCalledWith("tempo");
  });

  it("toggles the preview on a bare M tap", () => {
    const { deps } = makeHarness();
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyM", bubbles: true }),
    );
    document.dispatchEvent(
      new KeyboardEvent("keyup", { code: "KeyM", bubbles: true }),
    );
    expect(deps.togglePreview).toHaveBeenCalledTimes(1);
  });

  it("adjusts the preview volume on M + scroll and suppresses the toggle", () => {
    const { canvas, deps } = makeHarness();
    canvas.$canvas.dispatchEvent(mouseEvent("mouseenter"));
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyM", bubbles: true }),
    );
    canvas.$canvas.dispatchEvent(wheelEvent({ x: 20, y: 20, deltaY: -100 }));
    expect(deps.adjustPreviewVolume).toHaveBeenCalledTimes(1);
    // A scroll up scales the volume up by a factor > 1.
    expect(
      (deps.adjustPreviewVolume as ReturnType<typeof vi.fn>).mock.calls[0][0],
    ).toBeGreaterThan(1);
    expect(canvas.showVolumeHud).toHaveBeenCalled();
    document.dispatchEvent(
      new KeyboardEvent("keyup", { code: "KeyM", bubbles: true }),
    );
    // The scroll marked the gesture used, so the tap does not toggle the preview.
    expect(deps.togglePreview).not.toHaveBeenCalled();
    expect(deps.commitPreviewVolume).toHaveBeenCalledTimes(1);
  });

  it("adjusts the preview volume on M + scroll outside the canvas", () => {
    const sidebar = document.createElement("div");
    document.body.appendChild(sidebar);
    const { deps, canvas } = makeHarness();
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyM", bubbles: true }),
    );
    const ev = new WheelEvent("wheel", {
      bubbles: true,
      cancelable: true,
      deltaY: -100,
    });
    Object.defineProperty(ev, "clientX", { value: 50 });
    Object.defineProperty(ev, "clientY", { value: 60 });
    sidebar.dispatchEvent(ev);
    expect(deps.adjustPreviewVolume).toHaveBeenCalledTimes(1);
    expect(canvas.showVolumeHud).toHaveBeenCalledWith(50, 60);
    document.dispatchEvent(
      new KeyboardEvent("keyup", { code: "KeyM", bubbles: true }),
    );
    expect(deps.togglePreview).not.toHaveBeenCalled();
    sidebar.remove();
  });

  it("moves the selection-bloom cursor on a bare D tap", () => {
    const { deps } = makeHarness();
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyD", bubbles: true }),
    );
    document.dispatchEvent(
      new KeyboardEvent("keyup", { code: "KeyD", bubbles: true }),
    );
    expect(deps.moveSelectionBloom).toHaveBeenCalledWith(1);
    expect(deps.commitBloomRange).not.toHaveBeenCalled();
  });

  it("moves the bloom cursor backward on Shift+D", () => {
    const { deps } = makeHarness();
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyD", bubbles: true }),
    );
    document.dispatchEvent(
      new KeyboardEvent("keyup", {
        code: "KeyD",
        shiftKey: true,
        bubbles: true,
      }),
    );
    expect(deps.moveSelectionBloom).toHaveBeenCalledWith(-1);
  });

  it("adjusts the bloom amount on D + scroll and suppresses the move", () => {
    const { canvas, deps } = makeHarness();
    canvas.$canvas.dispatchEvent(mouseEvent("mouseenter"));
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyD", bubbles: true }),
    );
    canvas.$canvas.dispatchEvent(wheelEvent({ x: 20, y: 20, deltaY: -100 }));
    expect(deps.adjustBloomRange).toHaveBeenCalledTimes(1);
    // A scroll up scales the amount up by a factor > 1.
    expect(
      (deps.adjustBloomRange as ReturnType<typeof vi.fn>).mock.calls[0][0],
    ).toBeGreaterThan(1);
    expect(canvas.showBloomHud).toHaveBeenCalled();
    document.dispatchEvent(
      new KeyboardEvent("keyup", { code: "KeyD", bubbles: true }),
    );
    expect(deps.moveSelectionBloom).not.toHaveBeenCalled();
    expect(deps.commitBloomRange).toHaveBeenCalledTimes(1);
  });

  it("adjusts the nearest filter on A + scroll anchored to the hovered track", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([
      { path: "a.mp3", filename: "a.mp3", folder: "", artist: "", title: "" },
    ]);
    canvas.$canvas.dispatchEvent(mouseEvent("mouseenter"));
    canvas.hoveredPath = "a.mp3";
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyA", bubbles: true }),
    );
    canvas.$canvas.dispatchEvent(
      wheelEvent({ x: 20, y: 20, deltaY: -100, clientX: 33, clientY: 44 }),
    );
    expect(deps.adjustProximity).toHaveBeenCalledTimes(1);
    const call = (deps.adjustProximity as ReturnType<typeof vi.fn>).mock
      .calls[0];
    expect(call[0]).toBeGreaterThan(1);
    expect(call[1]).toBe("a.mp3");
    expect(call[2]).toEqual({ x: 33, y: 44 });
    document.dispatchEvent(
      new KeyboardEvent("keyup", { code: "KeyA", bubbles: true }),
    );
  });

  it("sets the selection-bloom cursor from a colour-tab click", () => {
    const { canvas, deps } = makeHarness();
    canvas.topColorTabAt.mockReturnValue("cluster");
    down(canvas, 500, 40);
    expect(deps.setColorMode).toHaveBeenCalledWith("cluster");
    expect(deps.setSelectionBloom).toHaveBeenCalledWith("cluster");
  });

  it("remaps the hovered canvas track by path across a visibility list rebuild", () => {
    const { model, canvas, coord } = makeHarness();
    const tracks = ["a.mp3", "b.mp3", "c.mp3"].map((path) => ({
      path,
      filename: path,
      folder: "",
      artist: "",
      title: "",
    }));
    model.setAllTracks(tracks);
    canvas.hoveredIdx = 1;
    canvas.hoveredBloomTrack = tracks[1];
    const next = [tracks[1], tracks[0]];
    coord.remapHoveredTrack(tracks, next);
    expect(canvas.hoveredIdx).toBe(0);
    expect(canvas.hoveredBloomTrack?.path).toBe("b.mp3");
    // A hidden hovered track clears the index instead of pointing at another row.
    coord.remapHoveredTrack(next, [tracks[0]]);
    expect(canvas.hoveredIdx).toBe(-1);
    expect(canvas.hoveredBloomTrack).toBeNull();
  });

  it("disarms the scope gesture on X keyup", () => {
    const { canvas } = makeHarness();
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyX", bubbles: true }),
    );
    document.dispatchEvent(
      new KeyboardEvent("keyup", { code: "KeyX", bubbles: true }),
    );
    canvas.hitTest.mockReturnValue(-1);
    down(canvas, 10, 10);
    // Disarmed → a plain empty drag is a box selection, not a scope.
    expect(canvas.boxSel).not.toBeNull();
  });

  it("ends the hover audition on a plain background click", () => {
    const { canvas, deps } = makeHarness();
    canvas.hitTest.mockReturnValue(-1);
    down(canvas, 10, 10);
    expect(deps.stopPreview).toHaveBeenCalled();
  });
});

// ─── 3-D orbit view ─────────────────────────────────────

describe("CanvasInteractionController 3-D orbit", () => {
  /** Flip the model into the 3-D orbit view: toggle on + a projection lens. */
  function set3D(model: Model): void {
    model.view3d.on = true;
    model.lensId = "combined";
  }

  it("orbits on Alt+left-drag in 3-D without touching the viewport", () => {
    const { model, canvas } = makeHarness();
    set3D(model);
    model.view3d.yaw = 0.6;
    model.view3d.pitch = 0.35;
    const vpBefore = { ...model.vp };

    down(canvas, 100, 100, { altKey: true });
    move(canvas, 200, 120); // +100 px x, +20 px y
    up(canvas, 200, 120, { altKey: true });

    // yaw += dx * k, pitch += dy * k (clamped).
    expect(model.view3d.yaw).toBeCloseTo(0.6 + 100 * ORBIT_RAD_PER_PX, 5);
    expect(model.view3d.pitch).toBeCloseTo(0.35 + 20 * ORBIT_RAD_PER_PX, 5);
    expect(model.vp).toEqual(vpBefore);
  });

  it("orbits on middle-drag in 3-D without touching the viewport", () => {
    const { model, canvas } = makeHarness();
    set3D(model);
    model.view3d.yaw = 0.6;
    model.view3d.pitch = 0.35;
    const vpBefore = { ...model.vp };

    down(canvas, 100, 100, { button: 1 });
    move(canvas, 150, 130);
    up(canvas, 150, 130, { button: 1 });

    expect(model.view3d.yaw).toBeCloseTo(0.6 + 50 * ORBIT_RAD_PER_PX, 5);
    expect(model.view3d.pitch).toBeCloseTo(0.35 + 30 * ORBIT_RAD_PER_PX, 5);
    expect(model.vp).toEqual(vpBefore);
  });

  it("pivots around the nearest point under Alt+drag in 3-D", () => {
    const { model, canvas } = makeHarness();
    set3D(model);
    model.view3d.yaw = 0.6;
    model.view3d.pitch = 0.35;
    const vpBefore = { ...model.vp };
    canvas.pickCursorWorld3D.mockReturnValue({
      wx: 0.7,
      wy: 0.4,
      wz: 0.5,
      snapped: true,
    });
    // After the orbit step the picked point projects 20 px to the right.
    canvas.projectWorld3D.mockReturnValue([120, 100]);

    down(canvas, 100, 100, { altKey: true });
    move(canvas, 200, 120);
    up(canvas, 200, 120, { altKey: true });

    // Viewport shifts by the pivot's screen delta in world units (1 px → 0.001).
    expect(model.vp.ox).toBeCloseTo(vpBefore.ox + 0.02, 5);
    expect(model.vp.oy).toBeCloseTo(vpBefore.oy, 5);
  });

  it("pivots around the scope centre on Alt+drag from a scope member dot", () => {
    const { model, canvas } = makeHarness();
    set3D(model);
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    model.scope = {
      shape: "sphere",
      cx: 0.5,
      cy: 0.5,
      cz: 0.5,
      r: 0.2,
      lensId: "clap",
    };
    model.scopePositions = new Map([
      ["a.mp3", { x: 0.5, y: 0.5, billboard: { cx: 0.5, cy: 0.5, cz: 0.5 } }],
    ]);
    model.view3d.yaw = 0.6;
    model.view3d.pitch = 0.35;
    const vpBefore = { ...model.vp };
    canvas.hitTest.mockReturnValue(0);
    // Scope centre projects to 140,100 at grab; after the orbit step 160,100
    // and the depth change doubles its perspective scale.
    canvas.projectWorld3DWithScale
      .mockReturnValueOnce([140, 100, 1])
      .mockReturnValue([0, 0, 2]);
    canvas.projectWorld3D.mockReturnValue([160, 100]);
    canvas.pickCursorWorld3D.mockReturnValue({
      wx: 0.9,
      wy: 0.9,
      wz: 0.9,
      snapped: true,
    });

    down(canvas, 100, 100, { altKey: true });
    move(canvas, 200, 120);
    up(canvas, 200, 120, { altKey: true });

    expect(canvas.projectWorld3DWithScale).toHaveBeenCalledWith(0.5, 0.5, 0.5);
    // Perspective scale doubled, so vp.zoom halves to keep scale × zoom equal
    // (constant on-screen size), while the viewport shift pins the centre.
    expect(model.vp.zoom).toBeCloseTo(0.5, 5);
    expect(model.vp.ox).toBeCloseTo(vpBefore.ox + 0.02, 5);
    expect(model.vp.oy).toBeCloseTo(vpBefore.oy, 5);
  });

  it("keeps the origin pivot when no point is near the Alt+drag grab", () => {
    const { model, canvas } = makeHarness();
    set3D(model);
    const vpBefore = { ...model.vp };
    canvas.pickCursorWorld3D.mockReturnValue({
      wx: 0.7,
      wy: 0.4,
      wz: 0.5,
      snapped: false,
    });
    canvas.projectWorld3D.mockReturnValue([150, 150]);

    down(canvas, 100, 100, { altKey: true });
    move(canvas, 200, 120);
    up(canvas, 200, 120, { altKey: true });

    expect(model.vp).toEqual(vpBefore);
  });

  it("pans on Alt+Shift+drag in 3-D without changing the orbit", () => {
    const { model, canvas } = makeHarness();
    set3D(model);
    model.view3d.yaw = 0.6;
    model.view3d.pitch = 0.35;
    const vpBefore = { ...model.vp };
    const orbitBefore = { ...model.view3d };

    down(canvas, 100, 100, { altKey: true, shiftKey: true });
    move(canvas, 200, 120, { altKey: true, shiftKey: true });
    up(canvas, 200, 120, { altKey: true, shiftKey: true });

    // Pan: vp.ox -= (wx2 - wx1); the fake maps 1 px → 0.001 world units.
    expect(model.vp.ox).toBeCloseTo(vpBefore.ox - 100 / 1000, 5);
    expect(model.vp.oy).toBeCloseTo(vpBefore.oy - 20 / 1000, 5);
    expect(model.view3d).toEqual(orbitBefore);
  });

  it("pans on Alt+drag in 2-D, leaving the orbit untouched", () => {
    const { model, canvas } = makeHarness(); // view3d.on is false by default
    model.view3d.yaw = 0.6;
    model.view3d.pitch = 0.35;
    const vpBefore = { ...model.vp };

    down(canvas, 100, 100, { altKey: true });
    move(canvas, 200, 120, { altKey: true });
    up(canvas, 200, 120, { altKey: true });

    expect(model.vp.ox).toBeCloseTo(vpBefore.ox - 100 / 1000, 5);
    expect(model.vp.oy).toBeCloseTo(vpBefore.oy - 20 / 1000, 5);
    expect(model.view3d).toEqual({
      on: false,
      yaw: 0.6,
      pitch: 0.35,
      persp: DEFAULT_PERSPECTIVE,
    });
  });

  it("toggles 3-D from the on-canvas view tab without starting a gesture", () => {
    const { canvas, deps } = makeHarness();
    canvas.topViewTabAt.mockReturnValue("3d");
    down(canvas, 500, 60);
    expect(deps.toggleView3D).toHaveBeenCalledTimes(1);
    // Chrome: no gesture starts and selection logic never runs.
    expect(canvas.boxSel).toBeNull();
    expect(canvas.hitTest).not.toHaveBeenCalled();
    expect(canvas.$canvas.style.cursor).toBe("");
  });

  it("shows a pointer cursor and tooltip over canvas tabs, then restores crosshair", () => {
    const { canvas } = makeHarness();
    canvas.tabTitleAt.mockReturnValue("Tags (E)");
    move(canvas, 100, 16);
    expect(canvas.$canvas.style.cursor).toBe("pointer");
    expect(canvas.$canvas.title).toBe("Tags (E)");

    canvas.tabTitleAt.mockReturnValue(null);
    move(canvas, 100, 200);
    expect(canvas.$canvas.style.cursor).toBe("");
    expect(canvas.$canvas.title).toBe("");
  });

  it("arms the scope gesture in 3-D and opens a sphere on X + wheel", () => {
    const { model, canvas, deps } = makeHarness();
    set3D(model);
    canvas.pickCursorWorld3D.mockReturnValue({
      wx: 0.4,
      wy: 0.3,
      wz: 0.7,
      snapped: true,
    });
    canvas.worldRadiusForPx.mockReturnValue(0.05);
    canvas.$canvas.dispatchEvent(mouseEvent("mouseenter"));
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyX", bubbles: true }),
    );
    canvas.$canvas.dispatchEvent(wheelEvent({ x: 20, y: 20, deltaY: -100 }));
    expect(deps.openScope).toHaveBeenCalledTimes(1);
    const [scope, lensId, allowEmpty] = (
      deps.openScope as ReturnType<typeof vi.fn>
    ).mock.calls[0] as [
      { shape: string; cx: number; cy: number; cz: number; r: number },
      string,
      boolean,
    ];
    expect(scope.shape).toBe("sphere");
    expect(scope.cx).toBe(0.4);
    expect(scope.cy).toBe(0.3);
    expect(scope.cz).toBe(0.7);
    expect(scope.r).toBe(0.05);
    expect(lensId).toBe(model.scopeLensId);
    expect(allowEmpty).toBe(true);
    // The pick was at the cursor; the radius inverts the 14 px scroll start.
    expect(canvas.pickCursorWorld3D).toHaveBeenCalledWith(20, 20);
    expect(canvas.worldRadiusForPx).toHaveBeenCalledWith(0.4, 0.3, 0.7, 14);
  });

  it("opens a sphere scope on an X + drag from the snapped origin", () => {
    const { model, canvas, deps } = makeHarness();
    set3D(model);
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    canvas.pickCursorWorld3D.mockReturnValue({
      wx: 0.42,
      wy: 0.31,
      wz: 0.6,
      snapped: true,
    });
    canvas.worldRadiusForPx.mockReturnValue(0.03);
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyX", bubbles: true }),
    );
    down(canvas, 100, 100);
    // The drag preview carries the sphere origin snapped once at mouse-down.
    expect(canvas.scopeDrag).toEqual({
      x0: 100,
      y0: 100,
      x1: 100,
      y1: 100,
      sphere: { cx: 0.42, cy: 0.31, cz: 0.6 },
    });
    move(canvas, 140, 130);
    up(canvas, 140, 130);
    expect(deps.openScope).toHaveBeenCalledTimes(1);
    const [scope, lensId] = (deps.openScope as ReturnType<typeof vi.fn>).mock
      .calls[0] as [
      { shape: string; cx: number; cy: number; cz: number; r: number },
      string,
    ];
    expect(scope.shape).toBe("sphere");
    expect(scope.cx).toBe(0.42);
    expect(scope.cy).toBe(0.31);
    expect(scope.cz).toBe(0.6);
    expect(scope.r).toBe(0.03);
    expect(lensId).toBe(model.scopeLensId);
    // Radius = the drag distance in px (hypot(40, 30) = 50), inverted to world.
    expect(canvas.worldRadiusForPx).toHaveBeenCalledWith(0.42, 0.31, 0.6, 50);
  });

  it("ignores a 3-D scope drag shorter than 6 px", () => {
    const { model, canvas, deps } = makeHarness();
    set3D(model);
    canvas.pickCursorWorld3D.mockReturnValue({
      wx: 0.5,
      wy: 0.5,
      wz: 0.5,
      snapped: true,
    });
    document.dispatchEvent(
      new KeyboardEvent("keydown", { code: "KeyX", bubbles: true }),
    );
    down(canvas, 100, 100);
    move(canvas, 102, 101);
    up(canvas, 102, 101);
    expect(deps.openScope).not.toHaveBeenCalled();
  });

  it("closes a sphere scope on a click outside its screen circle, keeps one inside", () => {
    const { model, canvas, deps } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    model.scope = {
      shape: "sphere",
      cx: 0.5,
      cy: 0.5,
      cz: 0.5,
      r: 0.1,
      lensId: "camelot",
    };
    canvas.scopeScreenCircle.mockReturnValue({ cx: 500, cy: 250, r: 100 });
    canvas.scopeTabAt.mockReturnValue(null);
    canvas.hitTest.mockReturnValue(-1);
    // Inside the screen circle the click falls through to selection.
    down(canvas, 520, 250);
    expect(deps.closeScope).not.toHaveBeenCalled();
    // Outside the circle the scope closes.
    down(canvas, 700, 250);
    expect(deps.closeScope).toHaveBeenCalledTimes(1);
  });
});

// ─── Fit view ───────────────────────────────────────────

describe("CanvasInteractionController fit view", () => {
  it("resets the viewport when no folder is hovered", () => {
    const { model, deps, coord } = makeHarness();
    model.vp = { ox: 0.4, oy: 0.4, zoom: 2 };
    coord.fitView();
    expect(tweenTarget(deps)).toEqual({ ox: 0, oy: 0, zoom: 1 });
  });

  it("fits the embedding map's real bounds instead of forcing the unit viewport", () => {
    const { model, canvas, deps, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
    ]);
    canvas.worldPosForTrack.mockImplementation((t: Track) => ({
      wx: t.path === "a.mp3" ? 0.2 : 0.8,
      wy: t.path === "a.mp3" ? 0.3 : 0.7,
    }));
    model.vp = { ox: 0, oy: 0, zoom: 1 };
    coord.fitView();
    // The 0.6 × 0.4 box fits with the existing 10% margin (min axis wins), not
    // the old hard-coded {0,0,1}.
    expect(tweenTarget(deps).zoom).toBeCloseTo(4 / 3, 6);
    expect(tweenTarget(deps).ox).toBeCloseTo(0.125, 6);
    expect(tweenTarget(deps).oy).toBeCloseTo(0.125, 6);
  });

  it("uses the viewport aspect when fitting wide bounds, without stretching", () => {
    const { model, canvas, deps, coord } = makeHarness();
    canvas.viewportAspect.mockReturnValue(2);
    model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
    ]);
    canvas.worldPosForTrack.mockImplementation((t: Track) => ({
      wx: t.path === "a.mp3" ? 0.1 : 0.9,
      wy: t.path === "a.mp3" ? 0.3 : 0.7,
    }));
    model.vp = { ox: 0, oy: 0, zoom: 1 };
    coord.fitView();
    // The 0.8 × 0.4 bounds match a 2:1 viewport, so the fit uses the extra
    // width: 0.8 * (1 - 2*0.1) * 2 / 0.8 = 2 on both axes.
    expect(tweenTarget(deps).zoom).toBeCloseTo(2, 6);
    expect(tweenTarget(deps).ox).toBeCloseTo(0.25, 6);
    expect(tweenTarget(deps).oy).toBeCloseTo(0.25, 6);
  });

  it("fits the projected 3-D bounds without resetting the orbit", () => {
    const { model, canvas, deps, coord } = makeHarness();
    model.view3d.on = true;
    model.lensId = "combined";
    model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
    ]);
    canvas.worldPosForTrack.mockImplementation((t: Track) => ({
      wx: t.path === "a.mp3" ? 0.2 : 0.8,
      wy: t.path === "a.mp3" ? 0.3 : 0.7,
    }));
    const orbit = { ...model.view3d };
    coord.fitView();
    expect(tweenTarget(deps).zoom).toBeCloseTo(4 / 3, 6);
    expect(model.view3d).toEqual(orbit);
  });

  it("fits to the hovered folder disc", () => {
    const { model, canvas, deps, coord } = makeHarness();
    canvas.hoverTarget = { kind: "folder", prefix: "House" };
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "House/b.mp3", folder: "House" }),
    ]);
    canvas.worldPosForTrack.mockImplementation((t: Track) => ({
      wx: t.path.endsWith("a.mp3") ? 0.2 : 0.8,
      wy: 0.5,
    }));
    model.vp = { ox: 0, oy: 0, zoom: 1 };
    coord.fitView();
    expect(canvas.scheduleDraw).toHaveBeenCalled();
    expect(tweenTarget(deps).zoom).not.toBe(1);
  });

  it("fits to the hovered cluster's members", () => {
    const { model, canvas, deps, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    model.clusterAssignments = new Map([
      ["a.mp3", 1],
      ["b.mp3", 1],
      ["c.mp3", 2],
    ]);
    canvas.hoverTarget = { kind: "cluster", id: 1 };
    canvas.worldPosForTrack.mockImplementation((t: Track) => ({
      wx: t.path === "a.mp3" ? 0.2 : t.path === "b.mp3" ? 0.8 : 0.1,
      wy: 0.5,
    }));
    model.vp = { ox: 0, oy: 0, zoom: 1 };
    coord.fitView();
    expect(tweenTarget(deps).zoom).not.toBe(1);
  });

  it("fits to the tracks sharing a hovered key", () => {
    const { model, canvas, deps, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "a.mp3", musical_key: "Am" }),
      makeTrack({ path: "b.mp3", musical_key: "Am" }),
      makeTrack({ path: "c.mp3", musical_key: "F" }),
    ]);
    canvas.hoverTarget = { kind: "key", value: "Am" };
    canvas.worldPosForTrack.mockImplementation((t: Track) => ({
      wx: t.path === "a.mp3" ? 0.2 : 0.8,
      wy: 0.5,
    }));
    model.vp = { ox: 0, oy: 0, zoom: 1 };
    coord.fitView();
    expect(tweenTarget(deps).zoom).not.toBe(1);
  });

  it("falls back to the hovered dot's folder when no target is set", () => {
    const { model, canvas, deps, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "House/b.mp3", folder: "House" }),
    ]);
    canvas.hoveredIdx = 0;
    canvas.worldPosForTrack.mockImplementation((t: Track) => ({
      wx: t.path.endsWith("a.mp3") ? 0.2 : 0.8,
      wy: 0.5,
    }));
    model.vp = { ox: 0, oy: 0, zoom: 1 };
    coord.fitView();
    expect(tweenTarget(deps).zoom).not.toBe(1);
  });
});

// ─── Fit view to result paths ────────────────────────────

describe("CanvasInteractionController fitViewToPaths", () => {
  it("pans a single track at the current zoom instead of zooming in", () => {
    const { model, canvas, deps, coord } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    canvas.worldPosForTrack.mockReturnValue({ wx: 0.3, wy: 0.7 });
    model.vp = { ox: 0, oy: 0, zoom: 4 };
    coord.fitViewToPaths(["a.mp3"]);

    const target = tweenTarget(deps);
    // Zoom is retained; only the centre moves.
    expect(target.zoom).toBe(4);
    expect(target.ox).toBeCloseTo(0.3 - 1 / 8);
    expect(target.oy).toBeCloseTo(0.7 - 1 / 8);
  });

  it("fits a multi-track result set and tweens the move", () => {
    const { model, canvas, deps, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
    ]);
    canvas.worldPosForTrack.mockImplementation((t: Track) => ({
      wx: t.path === "a.mp3" ? 0.2 : 0.8,
      wy: 0.5,
    }));
    model.vp = { ox: 0, oy: 0, zoom: 1 };
    coord.fitViewToPaths(["a.mp3", "b.mp3"]);

    expect(tweenTarget(deps).zoom).toBeGreaterThan(1);
  });
});

// ─── Solo (isolate) ──────────────────────────────────────

describe("CanvasInteractionController solo", () => {
  it("isolates the hovered dot's bloom class", () => {
    const { model, canvas, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "a.mp3", bpm: 128 }),
      makeTrack({ path: "b.mp3", bpm: 128 }),
      makeTrack({ path: "c.mp3", bpm: 150 }),
    ]);
    model.selectionBloom = "tempo";
    canvas.hoveredBloomTrack = model.trackByPath("a.mp3")!;
    const outcome = coord.solo();
    expect(model.isTrackHidden(model.trackByPath("c.mp3")!)).toBe(true);
    expect(model.isTrackHidden(model.trackByPath("b.mp3")!)).toBe(false);
    // The outcome names the rule the press isolated with and its keep-set.
    expect(outcome?.rule?.value).toBe("128 BPM");
    expect(outcome?.keep).toEqual(new Set(["a.mp3", "b.mp3"]));
  });

  it("isolates the hovered folder even when a selection exists", () => {
    const { model, canvas, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
      makeTrack({ path: "Disco/c.mp3", folder: "Disco" }),
    ]);
    model.selected.add("Disco/c.mp3");
    canvas.hoverTarget = { kind: "folder", prefix: "House" };
    const outcome = coord.solo();
    expect(outcome?.rule?.value).toBe("House");
    expect(model.isTrackHidden(model.trackByPath("Techno/b.mp3")!)).toBe(true);
    expect(model.isTrackHidden(model.trackByPath("Disco/c.mp3")!)).toBe(true);
    expect(model.isTrackHidden(model.trackByPath("House/a.mp3")!)).toBe(false);
  });

  it("isolates the hovered folder's whole subtree for folder colour", () => {
    const { model, canvas, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "House/sub/b.mp3", folder: "House/sub" }),
      makeTrack({ path: "Techno/c.mp3", folder: "Techno" }),
    ]);
    model.selectionBloom = "folder";
    canvas.hoveredBloomTrack = model.trackByPath("House/a.mp3")!;
    const outcome = coord.solo();
    expect(model.isTrackHidden(model.trackByPath("Techno/c.mp3")!)).toBe(true);
    expect(model.isTrackHidden(model.trackByPath("House/a.mp3")!)).toBe(false);
    expect(model.isTrackHidden(model.trackByPath("House/sub/b.mp3")!)).toBe(false);
    expect(outcome?.rule?.value).toBe("House");
  });

  it("isolates to a hovered cluster", () => {
    const { model, canvas, deps, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    model.clusterAssignments = new Map([
      ["a.mp3", 1],
      ["b.mp3", 1],
      ["c.mp3", 2],
    ]);
    canvas.hoverTarget = { kind: "cluster", id: 1 };
    coord.solo();
    expect(model.isTrackHidden(model.trackByPath("c.mp3")!)).toBe(true);
    expect(model.isTrackHidden(model.trackByPath("a.mp3")!)).toBe(false);
  });

  it("clears the exclusions when the hovered cluster is already soloed", () => {
    const { model, canvas, deps, coord } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" }), makeTrack({ path: "b.mp3" })]);
    model.clusterAssignments = new Map([
      ["a.mp3", 1],
      ["b.mp3", 2],
    ]);
    canvas.hoverTarget = { kind: "cluster", id: 1 };
    coord.solo();
    expect(model.hasExclusions).toBe(true);
    coord.solo();
    expect(model.hasExclusions).toBe(false);
  });

  it("isolates to a hovered folder and reveals it when fully hidden", () => {
    const { model, canvas, deps, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    canvas.hoverTarget = { kind: "folder", prefix: "House" };
    coord.solo();
    expect(model.isTrackHidden(model.trackByPath("Techno/b.mp3")!)).toBe(true);
    expect(model.isTrackHidden(model.trackByPath("House/a.mp3")!)).toBe(false);

    // Hide the folder entirely, then a second press restores and isolates it.
    coord.solo(); // already soloed → show all
    model.hideFolderTree("House");
    expect(model.isTrackHidden(model.trackByPath("House/a.mp3")!)).toBe(true);
    coord.solo();
    expect(model.isTrackHidden(model.trackByPath("House/a.mp3")!)).toBe(false);
    expect(model.isTrackHidden(model.trackByPath("Techno/b.mp3")!)).toBe(true);
  });

  it("isolates to the tracks sharing a hovered key", () => {
    const { model, canvas, deps, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "a.mp3", musical_key: "Am" }),
      makeTrack({ path: "b.mp3", musical_key: "Am" }),
      makeTrack({ path: "c.mp3", musical_key: "F" }),
    ]);
    canvas.hoverTarget = { kind: "key", value: "Am" };
    coord.solo();
    expect(model.isTrackHidden(model.trackByPath("c.mp3")!)).toBe(true);
    expect(model.isTrackHidden(model.trackByPath("a.mp3")!)).toBe(false);
    expect(model.isTrackHidden(model.trackByPath("b.mp3")!)).toBe(false);
  });

  it("isolates tracks within the BPM tolerance of a hovered BPM chip", () => {
    const { model, canvas, deps, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "a.mp3", bpm: 128 }),
      makeTrack({ path: "b.mp3", bpm: 129.5 }),
      makeTrack({ path: "c.mp3", bpm: 140 }),
    ]);
    canvas.hoverTarget = { kind: "bpm", value: 128 };
    coord.solo();
    expect(model.isTrackHidden(model.trackByPath("c.mp3")!)).toBe(true);
    expect(model.isTrackHidden(model.trackByPath("a.mp3")!)).toBe(false);
    expect(model.isTrackHidden(model.trackByPath("b.mp3")!)).toBe(false);
  });

  it("shows everything when nothing is hovered and nothing is selected", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" }), makeTrack({ path: "b.mp3" })]);
    model.hidePaths(["b.mp3"]);
    expect(model.hasExclusions).toBe(true);
    coord.solo();
    expect(model.hasExclusions).toBe(false);
  });

  it("lets the live hovered dot win over a selection and a lingering target", () => {
    const { model, canvas, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House", bpm: 128 }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno", bpm: 150 }),
      makeTrack({ path: "Disco/c.mp3", folder: "Disco", bpm: 128 }),
    ]);
    model.selectionBloom = "folder";
    model.selected.add("Techno/b.mp3");
    // A stale folder target left over from a rebuilt sidebar row.
    canvas.hoverTarget = { kind: "folder", prefix: "Techno" };
    canvas.hoveredBloomTrack = model.trackByPath("House/a.mp3")!;
    canvas.hoveredIdx = 0;

    const outcome = coord.solo();
    expect(outcome?.rule?.value).toBe("House");
    expect(model.isTrackHidden(model.trackByPath("Techno/b.mp3")!)).toBe(true);
    expect(model.isTrackHidden(model.trackByPath("House/a.mp3")!)).toBe(false);
  });

  it("still isolates the selection when nothing is hovered", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" }), makeTrack({ path: "b.mp3" })]);
    model.selected.add("a.mp3");
    coord.solo();
    expect(model.isTrackHidden(model.trackByPath("b.mp3")!)).toBe(true);
    expect(model.isTrackHidden(model.trackByPath("a.mp3")!)).toBe(false);
  });

  it("returns null when a press reveals or clears instead of isolating", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" }), makeTrack({ path: "b.mp3" })]);
    // Nothing hovered and nothing selected: S shows everything.
    expect(coord.solo()).toBeNull();
  });

  it("names a multi-folder selection's rule", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
      makeTrack({ path: "Disco/c.mp3", folder: "Disco" }),
    ]);
    model.selected.add("House/a.mp3");
    model.selected.add("Techno/b.mp3");
    const outcome = coord.solo();
    expect(outcome?.rule?.value).toBe("House, Techno");
    expect(model.isTrackHidden(model.trackByPath("Disco/c.mp3")!)).toBe(true);
  });
});

// ─── Select from hover (F) ────────────────────────────────────

describe("CanvasInteractionController select from hover (F)", () => {
  it("selects the hovered dot's bloom class following the range", () => {
    const { model, canvas, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "a.mp3", bpm: 128 }),
      makeTrack({ path: "b.mp3", bpm: 128 }),
      makeTrack({ path: "c.mp3", bpm: 150 }),
    ]);
    model.selectionBloom = "tempo";
    canvas.hoveredBloomTrack = model.trackByPath("a.mp3")!;
    coord.selectFromHover(false);
    expect(model.selected).toEqual(new Set(["a.mp3", "b.mp3"]));
  });

  it("selects the whole bloomed subtree for folder colour", () => {
    const { model, canvas, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "House/sub/b.mp3", folder: "House/sub" }),
      makeTrack({ path: "Techno/c.mp3", folder: "Techno" }),
    ]);
    model.selectionBloom = "folder";
    canvas.hoveredBloomTrack = model.trackByPath("House/a.mp3")!;
    coord.selectFromHover(false);
    expect(model.selected).toEqual(new Set(["House/a.mp3", "House/sub/b.mp3"]));
  });

  it("selects the live hovered dot over a lingering target and selection", () => {
    const { model, canvas, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    model.selectionBloom = "folder";
    model.selected.add("Techno/b.mp3");
    canvas.hoverTarget = { kind: "folder", prefix: "Techno" };
    canvas.hoveredBloomTrack = model.trackByPath("House/a.mp3")!;
    canvas.hoveredIdx = 0;
    coord.selectFromHover(false);
    expect(model.selected).toEqual(new Set(["House/a.mp3"]));
  });

  it("selects the hovered navigation element", () => {
    const { model, canvas, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    model.clusterAssignments = new Map([
      ["a.mp3", 1],
      ["b.mp3", 1],
      ["c.mp3", 2],
    ]);
    canvas.hoverTarget = { kind: "cluster", id: 1 };
    coord.selectFromHover(false);
    expect(model.selected).toEqual(new Set(["a.mp3", "b.mp3"]));
  });

  it("appends to the current selection with append", () => {
    const { model, canvas, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "a.mp3", bpm: 128 }),
      makeTrack({ path: "b.mp3", bpm: 128 }),
      makeTrack({ path: "c.mp3", bpm: 150 }),
    ]);
    model.selectionBloom = "tempo";
    model.selected.add("c.mp3");
    canvas.hoveredBloomTrack = model.trackByPath("a.mp3")!;
    coord.selectFromHover(true);
    expect(model.selected).toEqual(new Set(["a.mp3", "b.mp3", "c.mp3"]));
  });

  it("leaves the selection alone when nothing is hovered", () => {
    const { model, coord } = makeHarness();
    model.setAllTracks([makeTrack({ path: "a.mp3" }), makeTrack({ path: "b.mp3" })]);
    model.selected.add("b.mp3");
    coord.selectFromHover(false);
    expect(model.selected).toEqual(new Set(["b.mp3"]));
  });

  it("does not select hidden tracks", () => {
    const { model, canvas, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "a.mp3", bpm: 128 }),
      makeTrack({ path: "b.mp3", bpm: 128 }),
      makeTrack({ path: "c.mp3", bpm: 150 }),
    ]);
    model.selectionBloom = "tempo";
    model.hidePaths(["b.mp3"]);
    canvas.hoveredBloomTrack = model.trackByPath("a.mp3")!;
    coord.selectFromHover(false);
    expect(model.selected).toEqual(new Set(["a.mp3"]));
  });

  it("clears the selection when F hits the already-selected target", () => {
    const { model, canvas, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "a.mp3", bpm: 128 }),
      makeTrack({ path: "b.mp3", bpm: 128 }),
      makeTrack({ path: "c.mp3", bpm: 150 }),
    ]);
    model.selectionBloom = "tempo";
    canvas.hoveredBloomTrack = model.trackByPath("a.mp3")!;
    coord.selectFromHover(false);
    expect(model.selected).toEqual(new Set(["a.mp3", "b.mp3"]));
    coord.selectFromHover(false);
    expect(model.selected.size).toBe(0);
  });

  it("returns the bloom ancestor in folder colour, for the left browser", () => {
    const { model, canvas, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/Deep/a.mp3", folder: "House/Deep" }),
      makeTrack({ path: "House/Deep/sub/b.mp3", folder: "House/Deep/sub" }),
      makeTrack({ path: "Techno/c.mp3", folder: "Techno" }),
    ]);
    model.selectionBloom = "folder";
    model.setBloomRange(0.25); // climb one level: House/Deep → House
    canvas.hoveredBloomTrack = model.trackByPath("House/Deep/a.mp3")!;
    expect(coord.selectFromHover(false)).toBe("House");
    expect(model.selected).toEqual(
      new Set(["House/Deep/a.mp3", "House/Deep/sub/b.mp3"]),
    );
  });

  it("returns the hovered folder target and null for other resolutions", () => {
    const { model, canvas, coord } = makeHarness();
    model.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    canvas.hoverTarget = { kind: "folder", prefix: "House" };
    expect(coord.selectFromHover(false)).toBe("House");

    model.clusterAssignments = new Map([["House/a.mp3", 1]]);
    canvas.hoverTarget = { kind: "cluster", id: 1 };
    expect(coord.selectFromHover(false)).toBeNull();

    canvas.hoverTarget = null;
    expect(coord.selectFromHover(false)).toBeNull();
  });
});

// ─── Read-only eval mode keeps hover playback ────────────────

describe("read-only eval mode keeps hover playback", () => {
  it("still drives the hover → audio chain under ?layout_eval=1", () => {
    const { model, canvas, deps, coord } = makeHarness();
    model.setEvalMode(true);
    setEvalReadOnly(true);
    model.setAllTracks([makeTrack({ path: "a.mp3" })]);
    canvas.hitTest.mockReturnValue(0);
    // Moving over a rendered dot must keep calling onHoverPreview → _handlePreview
    // → _startPreview → /api/audio, exactly as in normal mode. Read-only gating
    // must not disable hover to enforce itself.
    move(canvas, 20, 20);
    expect(deps.onHoverPreview).toHaveBeenCalled();
  });
});
