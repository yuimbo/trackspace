import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  Model,
  type QueueKindStatus,
  type QueueStatus,
  type Track,
} from "../model";
import {
  clusterColor,
  dirColor,
  keyColor,
  shiftOklchLightness,
  parseColor,
  tempoColor,
} from "../lib/colors";
import {
  bpmPulse,
  CanvasView,
  CONFIDENT_MISS_COLOR,
  depthShade,
  fogAmount,
  GLASS_BLUR_PX,
  GLASS_TINT,
  GLASS_TINT_FLAT,
  nearestInBlob,
  readGlassBlur,
  tabAt,
  SCOPE_SAFE_ZONE_PX,
  WORMHOLE_BAND,
  wormhole,
  type DotPosition,
} from "./canvas-view";
import { cssToken } from "../lib/tokens";
import { LENS_PRESET_SAVE_TAB } from "../lib/lenses";
import { POINT_RADIUS, type PointSpec } from "../lib/point-layer";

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

// ─── Cluster hover glow ───────────────────────────────────────

/** Minimal 2-D context stand-in that records every alpha the dot pass sets. */
function makeFakeCtx(): {
  ctx: CanvasRenderingContext2D;
  alphas: number[];
  ellipses: { x: number; y: number; rx: number; ry: number }[];
  rects: { x: number; y: number; w: number; h: number }[];
  arcs: { x: number; y: number; r: number; alpha: number }[];
  strokes: string[];
} {
  const alphas: number[] = [];
  const ellipses: { x: number; y: number; rx: number; ry: number }[] = [];
  const rects: { x: number; y: number; w: number; h: number }[] = [];
  const arcs: { x: number; y: number; r: number; alpha: number }[] = [];
  const strokes: string[] = [];
  let currentAlpha = 1;
  const target: Record<string, unknown> = {
    measureText: () => ({ width: 10 }),
    // Gradients are opaque paint sources; the glass just fills with them.
    createRadialGradient: () => ({ addColorStop: () => undefined }),
    createLinearGradient: () => ({ addColorStop: () => undefined }),
    ellipse: (x: number, y: number, rx: number, ry: number) => {
      ellipses.push({ x, y, rx, ry });
    },
    rect: (x: number, y: number, w: number, h: number) => {
      rects.push({ x, y, w, h });
    },
    arc: (x: number, y: number, r: number) => {
      arcs.push({ x, y, r, alpha: currentAlpha });
    },
    stroke: () => {
      strokes.push(String(target.strokeStyle ?? ""));
    },
  };
  const ctx = new Proxy(target, {
    get(t, prop: string) {
      if (prop in t) return t[prop];
      return () => undefined;
    },
    set(t, prop: string, value) {
      if (prop === "globalAlpha") {
        currentAlpha = value as number;
        alphas.push(value as number);
      } else t[prop] = value;
      return true;
    },
  });
  return {
    ctx: ctx as unknown as CanvasRenderingContext2D,
    alphas,
    ellipses,
    rects,
    arcs,
    strokes,
  };
}

/** Project a position through the canvas's own screen transform (drawing path). */
function trackScreen(cv: CanvasView) {
  return (
    cv as unknown as {
      _trackScreen(pos: {
        wx: number;
        wy: number;
        wz?: number;
        billboard?: { cx: number; cy: number; cz: number };
        from?: {
          wx: number;
          wy: number;
          wz?: number;
          billboard?: { cx: number; cy: number; cz: number };
        };
        mix?: number;
      }): { sx: number; sy: number; depth: number; scale: number };
    }
  )._trackScreen.bind(cv);
}

describe("CanvasView cluster hover glow", () => {
  let alphas: number[];
  let arcs: { x: number; y: number; r: number; alpha: number }[];
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    const fake = makeFakeCtx();
    alphas = fake.alphas;
    arcs = fake.arcs;
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      fake.ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  function makeCanvas(): CanvasView {
    const m = new Model();
    m.lensId = "combined";
    m.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3", folder: "House" }),
    ]);
    m.embeddingPositions = new Map([
      ["a.mp3", { x: 0.4, y: 0.5 }],
      ["b.mp3", { x: 0.6, y: 0.5 }],
    ]);
    return new CanvasView(m);
  }

  it("retains the scatter across hover, including synchronous preview refreshes", () => {
    const cv = makeCanvas();
    const render = vi.fn();
    const glow = vi.fn();
    cv.model.tracks[1].filename = "b.mp3";
    const frames: FrameRequestCallback[] = [];
    vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => frames.push(cb));
    Object.assign(cv, {
      points: { supported: true, canvas: {}, render, sync: vi.fn() },
      glow: { render: glow, sync: vi.fn() },
    });
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    const ctx = makeFakeCtx().ctx;
    Object.defineProperty(ctx, "canvas", { value: document.createElement("canvas") });
    HTMLCanvasElement.prototype.getContext = (() => ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
    cv.model.lensId = "combined";
    cv.model.embeddingPositions = new Map([
      ["a.mp3", { x: 0.4, y: 0.5 }],
      ["b.mp3", { x: 0.6, y: 0.5 }],
    ]);
    cv.resize();
    cv.draw();
    const positions = cv.positions;
    expect(positions).toHaveLength(2);
    for (const idx of [0, 1]) {
      cv.hoveredIdx = idx;
      cv.hoveredBloomTrack = cv.model.tracks[idx];
      cv.scheduleHoverDraw();
      cv.refreshTooltip();
      expect(frames).toHaveLength(1);
      frames.shift()!(0);
      expect(cv.positions).toBe(positions);
      expect(glow.mock.lastCall![0]).toMatchObject([{ x: positions[idx].sx }]);
      expect(cv.$tip.textContent).toContain(cv.model.tracks[idx].path);
    }
    expect(render).toHaveBeenCalledTimes(1);
    // Both callback orders must upgrade to a full frame.
    cv.scheduleHoverDraw();
    cv.scheduleDraw();
    frames.shift()!(0);
    cv.scheduleDraw();
    cv.scheduleHoverDraw();
    frames.shift()!(0);
    expect(render).toHaveBeenCalledTimes(3);
    cv.model.selected.add("a.mp3");
    cv.draw(true);
    expect(render).toHaveBeenCalledTimes(4);
  });

  it("matches the model for indexed blooms, missing features and changing ranges", () => {
    const cv = makeCanvas();
    const m = cv.model;
    const tracks = [0, 1, 2, 3].map(i => makeTrack({
      path: String(i), folder: "House/" + i,
      bpm: i === 3 ? null : 120 + i * 5,
      audio_features: i === 3 ? null : {
        key: i / 12, mode: 1, tempo: 0, energy: 0, danceability: 0,
      },
    }));
    m.setAllTracks(tracks);
    m.folderPredictions = new Map([["0", "A/B"], ["1", "A/C"]]);
    m.clusterAssignments = new Map([["0", 0], ["1", 0], ["2", 1]]);
    for (const mode of ["folder", "head", "tempo", "key", "cluster"] as const) {
      m.selectionBloom = mode;
      for (const range of [0, 0.5, 1, 0]) {
        m.setBloomRange(range);
        for (const hovered of tracks) {
          cv.hoveredBloomTrack = hovered;
          const expected = tracks.filter(t => t === hovered || m.trackBloomsWith(t, hovered));
          expect(cv.hoverHighlightSets().weakPaths).toEqual(new Set(expected.map(t => t.path)));
        }
      }
    }
  });

  it("coalesces scheduleDraw, so concurrent animation loops cannot cancel each other's draw", () => {
    const callbacks: FrameRequestCallback[] = [];
    vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => {
      callbacks.push(cb);
      return callbacks.length;
    });
    vi.stubGlobal("cancelAnimationFrame", () => {});
    const cv = makeCanvas();
    const draw = vi.spyOn(cv, "draw").mockImplementation(() => {});

    cv.scheduleDraw();
    cv.scheduleDraw();
    cv.scheduleDraw();
    expect(callbacks).toHaveLength(1);
    callbacks[0](0);
    expect(draw).toHaveBeenCalledTimes(1);

    // A request after the draw ran schedules a fresh frame.
    cv.scheduleDraw();
    expect(callbacks).toHaveLength(2);
  });

  it("schedules a trailing settle redraw after motion stops", () => {
    vi.useFakeTimers();
    let now = 1000;
    vi.spyOn(performance, "now").mockImplementation(() => now);
    try {
      const cv = makeCanvas();
      Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
      Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
      cv.draw();
      // A panned frame carries motion and arms the settle timer.
      now += 16;
      cv.model.vp.ox += 0.1;
      cv.draw();
      const state = cv as unknown as { _motionSettleTimer: number };
      expect(state._motionSettleTimer).not.toBe(0);

      // Letting time pass without further input requests the crisp redraw.
      const schedule = vi.spyOn(cv, "scheduleDraw").mockImplementation(() => {});
      vi.advanceTimersByTime(60);
      expect(schedule).toHaveBeenCalledTimes(1);
      expect(state._motionSettleTimer).toBe(0);
      schedule.mockRestore();

      // That redraw draws the same positions, so it has no motion and arms no timer.
      now += 16;
      cv.draw();
      expect(state._motionSettleTimer).toBe(0);
    } finally {
      vi.useRealTimers();
    }
  });

  it("collects a halo for a hovered cluster's members in its swatch colour", () => {
    const cv = makeCanvas();
    cv.model.clusterAssignments = new Map([["a.mp3", 2]]);
    cv.hoverTarget = { kind: "cluster", id: 2 };
    cv.draw();
    const pts = cv.collectHoverGlowPoints(cv.model.tracks);
    expect(pts).toHaveLength(1);
    expect(pts[0].color).toEqual(parseColor(clusterColor(2)));
  });

  it("haloes cluster members even at a non-active resolution", () => {
    const cv = makeCanvas();
    cv.model.clusterResolution = 0.4;
    cv.model.clusterAssignments = new Map([["a.mp3", 1]]);
    cv.model.clusterLevelAssignments = new Map([
      [0.4, cv.model.clusterAssignments],
      [1.5, new Map([["b.mp3", 7]])],
    ]);
    cv.hoverTarget = { kind: "cluster", id: 7, resolution: 1.5 };
    cv.draw();
    const pts = cv.collectHoverGlowPoints(cv.model.tracks);
    expect(pts).toHaveLength(1);
    expect(pts[0].color).toEqual(parseColor(clusterColor(7, 1.5)));
    expect(cv.hoverHighlightLevel(cv.model.tracks[0])).toBeNull();
    expect(cv.hoverHighlightLevel(cv.model.tracks[1])).toBe("weak");
  });

  it("collects no halo when nothing is hovered", () => {
    const cv = makeCanvas();
    cv.model.clusterAssignments = new Map([["a.mp3", 2]]);
    cv.draw();
    expect(cv.collectHoverGlowPoints(cv.model.tracks)).toEqual([]);
  });

  it("blooms the hovered dot's selection-cursor family, not its folder", () => {
    const cv = makeCanvas();
    cv.model.clusterAssignments = new Map([
      ["a.mp3", 2],
      ["b.mp3", 2],
    ]);
    cv.model.selectionBloom = "cluster";
    cv.hoveredBloomTrack = cv.model.tracks[0];
    cv.draw();
    const pts = cv.collectHoverGlowPoints(cv.model.tracks);
    // Both tracks share cluster 2, though their folders differ.
    expect(pts).toHaveLength(2);
    expect(pts[0].color).toEqual(parseColor(clusterColor(2)));
  });

  it("blooms the hovered dot's cluster at a finer bloom level", () => {
    const cv = makeCanvas();
    const m = cv.model;
    m.clusterAssignments = new Map([["a.mp3", 2], ["b.mp3", 3]]);
    m.clusterLevelAssignments = new Map([
      [1.5, m.clusterAssignments],
      [3.0, new Map([["a.mp3", 9], ["b.mp3", 9]])],
    ]);
    m.clusterResolutions = [1.5, 3.0];
    m.clusterResolution = 1.5;
    m.selectionBloom = "cluster";
    cv.hoveredBloomTrack = m.tracks[0];
    // At the active level a and b are in different clusters.
    cv.draw();
    expect(cv.collectHoverGlowPoints(m.tracks)).toHaveLength(1);
    // One level finer they share cluster 9, and the bloom follows.
    m.clusterBloomOffset = 1;
    cv.draw();
    const pts = cv.collectHoverGlowPoints(m.tracks);
    expect(pts).toHaveLength(2);
    expect(pts[0].color).toEqual(parseColor(clusterColor(9, 3.0)));
  });

  it("blooms folder ancestors as the range widens", () => {
    const cv = makeCanvas();
    cv.model.selectionBloom = "folder";
    cv.model.setBloomRange(0);
    cv.hoveredBloomTrack = cv.model.tracks[0];
    cv.draw();
    // a.mp3 is at the root; b.mp3 is in House. At range 0 only the exact
    // folder matches, so the root track blooms alone.
    expect(cv.collectHoverGlowPoints(cv.model.tracks)).toHaveLength(1);
    // +2 parent levels: both share the "" root ancestor.
    cv.model.setBloomRange(0.5);
    expect(cv.collectHoverGlowPoints(cv.model.tracks)).toHaveLength(2);
  });

  it("fades tracks outside the active search result set", () => {
    const cv = makeCanvas();
    cv.searchResults = new Set(["a.mp3"]);
    cv.draw();
    // The non-match fades; the match does not.
    expect(alphas).toContain(0.15);
    expect(alphas.filter((a) => a === 0.15)).toHaveLength(1);
  });

  it("does not fade anything without an active search", () => {
    const cv = makeCanvas();
    cv.draw();
    expect(alphas).not.toContain(0.15);
  });

  it("fades external tracks outside eval but not when the artifact cohort is shown", () => {
    const m = new Model();
    m.lensId = "combined";
    m.setAllTracks([
      makeTrack({ path: "a.mp3", folder: "lib" }),
      makeTrack({ path: "b.mp3", folder: "ext" }),
    ]);
    m.setExternalRoots(["ext"]);
    m.setShowExternal(true);
    m.embeddingPositions = new Map([
      ["a.mp3", { x: 0.3, y: 0.3 }],
      ["b.mp3", { x: 0.7, y: 0.7 }],
    ]);
    const cv = new CanvasView(m);

    cv.draw();
    // Normal view: the external track is secondary in the dot pass.
    expect(arcs.some((a) => a.alpha === 0.3)).toBe(true);

    m.externalOpacity = 0.75;
    arcs.length = 0;
    cv.draw();
    expect(arcs.some((a) => a.alpha === 0.75)).toBe(true);

    m.setEvalMode(true);
    arcs.length = 0;
    cv.draw();
    // Eval: the artifact cohort is all equally visible; no external fade.
    expect(arcs.some((a) => a.alpha === 0.3)).toBe(false);
  });
});

describe("CanvasView search field", () => {
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      makeFakeCtx().ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  function makeCanvas(): CanvasView {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.lensId = "clap";
    m.embeddingPositions = new Map([["a.mp3", { x: 0.5, y: 0.5 }]]);
    return new CanvasView(m);
  }

  it("collects a glow point per landmark while the box is active", () => {
    const cv = makeCanvas();
    cv.searchField = [{ path: "a.mp3", score: 0.5 }];
    cv.searchActive = true;
    cv.draw();
    expect(cv.collectSearchGlowPoints()).toHaveLength(1);
  });

  it("collects no field while the search box is not active", () => {
    const cv = makeCanvas();
    cv.searchField = [{ path: "a.mp3", score: 0.5 }];
    cv.searchActive = false;
    cv.draw();
    expect(cv.collectSearchGlowPoints()).toEqual([]);
  });

  it("highlights matched tracks on every lens (AllMusicCaps or not)", () => {
    const cv = makeCanvas();
    cv.searchField = [{ path: "a.mp3", score: 0.5 }];
    cv.searchActive = true;
    cv.model.lensId = "rhythm";
    cv.draw();
    expect(cv.collectSearchGlowPoints()).toHaveLength(1);
  });

  it("keeps a single flat-score match visibly lit", () => {
    const cv = makeCanvas();
    cv.searchField = [{ path: "a.mp3", score: 0.5 }];
    cv.searchActive = true;
    cv.draw();
    const pts = cv.collectSearchGlowPoints();
    expect(pts[0].alpha).toBeGreaterThan(0.1);
    expect(pts[0].radius).toBeGreaterThan(20);
  });

  it("skips matches hidden from the current view", () => {
    const cv = makeCanvas();
    cv.model.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
    ]);
    cv.model.hidePaths(["a.mp3"]);
    cv.searchField = [{ path: "a.mp3", score: 0.5 }];
    cv.searchActive = true;
    cv.draw();
    expect(cv.collectSearchGlowPoints()).toEqual([]);
  });

  it("collects the field under a AllMusicCaps scope", () => {
    const cv = makeCanvas();
    cv.searchField = [{ path: "a.mp3", score: 0.5 }];
    cv.searchActive = true;
    cv.model.lensId = "combined";
    cv.model.scope = { shape: "circle", cx: 0.5, cy: 0.5, r: 0.2, lensId: "clap" };
    cv.model.scopePositions = new Map([["a.mp3", { x: 0.5, y: 0.5 }]]);
    cv.draw();
    expect(cv.collectSearchGlowPoints()).toHaveLength(1);
  });
});

// ─── 3-D glow compositing (occlusion + blit) ─────────────────

describe("CanvasView 3-D glow compositing", () => {
  let drawImages: unknown[];
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    drawImages = [];
    const target: Record<string, unknown> = {
      measureText: () => ({ width: 10 }),
      drawImage: (img: unknown) => {
        drawImages.push(img);
      },
    };
    const ctx = new Proxy(target, {
      get(t, prop: string) {
        if (prop in t) return t[prop];
        return () => undefined;
      },
      set(t, prop: string, value) {
        t[prop] = value;
        return true;
      },
    });
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  /**
   * A 3-D canvas whose WebGL layers are fakes that record their render calls.
   * WebGL is unavailable in happy-dom, so the fakes keep the view's DOM-facing
   * surface — the glow canvas the visibility toggle touches.
   */
  function make3dCanvas(): {
    cv: CanvasView;
    glow: { render: ReturnType<typeof vi.fn>; canvas: { style: { visibility: string } } };
    points: {
      supported: true;
      render: ReturnType<typeof vi.fn>;
      canvas: Record<string, never>;
    };
  } {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3", folder: "House" }),
    ]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 1;
    m.embeddingPositions = new Map([
      ["a.mp3", { x: 0.3, y: 0.4, z: 0.8 }],
      ["b.mp3", { x: 0.6, y: 0.5, z: 0.2 }],
    ]);
    const cv = new CanvasView(m);
    const glow = { render: vi.fn(), canvas: { style: { visibility: "" } } };
    const points = { supported: true as const, render: vi.fn(), canvas: {} };
    (cv as unknown as { glow: typeof glow; points: typeof points }).glow = glow;
    (cv as unknown as { glow: typeof glow; points: typeof points }).points = points;
    return { cv, glow, points };
  }

  it("still haloes a background dot, faded with its fog", () => {
    const { cv } = make3dCanvas();
    cv.model.clusterAssignments = new Map([
      ["a.mp3", 2],
      ["b.mp3", 2],
    ]);
    cv.hoverTarget = { kind: "cluster", id: 2 };
    cv.draw();
    // b.mp3 is background fog, so only a.mp3 is hittable…
    expect(cv.positions.map((p) => p.idx)).toEqual([0]);
    // …but the halo covers the whole target, the background dot faded with its
    // fog: one halo at full strength, one dimmer, both visible.
    const pts = cv.collectHoverGlowPoints(cv.model.tracks);
    expect(pts).toHaveLength(2);
    const alphas = pts.map((p) => p.alpha);
    expect(Math.min(...alphas)).toBeGreaterThan(0);
    expect(Math.min(...alphas)).toBeLessThan(Math.max(...alphas));
  });

  it("keeps a far selected dot crisp with its lifted colour (selection fog immunity)", () => {
    const { cv, points } = make3dCanvas();
    cv.model.selected.add("b.mp3");
    cv.draw();
    // A selection is active colouring, not depth context: no DoF layer, and the
    // far dot stays hittable rather than becoming background.
    expect(points.render).toHaveBeenCalledTimes(1);
    expect(cv.positions.map((p) => p.idx)).toEqual([0, 1]);
    // It is drawn as a crisp (yellow) dot, not a fogged/blurred splat.
    const crisp = (
      cv as unknown as { _crispDots: { idx: number }[] }
    )._crispDots;
    expect(crisp.map((c) => c.idx)).toEqual([1]);
    const splats = points.render.mock.calls.flatMap(
      (call) => call[0] as PointSpec[],
    );
    expect(splats).toHaveLength(1); // only the unselected near dot
  });

  it("routes external tracks through the external layer outside eval", () => {
    const { cv, points } = make3dCanvas();
    cv.model.setExternalRoots(["House"]);
    cv.model.setShowExternal(true);
    cv.draw();
    const specs = points.render.mock.calls.flatMap(
      (call) => call[0] as PointSpec[],
    );
    // b.mp3 lives under the external House root; its inner layer alpha is not
    // multiplied by externalOpacity (the layer composite owns that).
    const external = specs.filter((s) => s.external);
    expect(external).toHaveLength(1);
    expect(external[0].alpha).toBeGreaterThan(0);
    // Every render call receives the layer opacity argument.
    for (const call of points.render.mock.calls) {
      expect(call[3]).toBeCloseTo(cv.model.externalOpacity, 5);
    }

    cv.model.setEvalMode(true);
    points.render.mockClear();
    cv.draw();
    const evalSpecs = points.render.mock.calls.flatMap(
      (call) => call[0] as PointSpec[],
    );
    expect(evalSpecs.some((s) => s.external)).toBe(false);
  });

  it("renders the glow on its under-canvas layer instead of blitting it in 3-D", () => {
    const { cv, glow, points } = make3dCanvas();
    cv.model.selected.add("a.mp3");
    cv.draw();
    // The glow canvas is stacked beneath the transparent scatter canvas by CSS,
    // so the main canvas only receives the fogged and sharp point layers.
    expect(drawImages).toEqual([points.canvas, points.canvas]);
    expect(glow.render).toHaveBeenCalledTimes(1);
    expect(glow.render.mock.calls[0]).toHaveLength(1);
  });

  it("renders the glow on its under-canvas layer instead of blitting it in 2-D", () => {
    const { cv, glow, points } = make3dCanvas();
    cv.model.selected.add("a.mp3");
    cv.model.view3d.on = false;
    cv.model.view3dBlend = 0;
    cv.draw();
    expect(glow.render).toHaveBeenCalledTimes(1);
    expect(glow.render.mock.calls[0]).toHaveLength(1);
    expect(drawImages).toEqual([points.canvas]);
  });
});

describe("CanvasView scope positions", () => {
  let ellipses: { x: number; y: number; rx: number; ry: number }[];
  let rects: { x: number; y: number; w: number; h: number }[];
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    const fake = makeFakeCtx();
    ellipses = fake.ellipses;
    rects = fake.rects;
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      fake.ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("resolves in-scope tracks, hides unplaced in-region ones, keeps the rest", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3", folder: "House" }),
      makeTrack({ path: "c.mp3", folder: "Techno" }),
    ]);
    const cv = new CanvasView(m);
    m.scope = { shape: "circle", cx: 0.5, cy: 0.5, r: 0.2, lensId: "camelot" };
    m.scopePositions = new Map([["a.mp3", { x: 0.4, y: 0.6 }]]);
    // c.mp3's outer position is outside the circle.
    m.embeddingPositions = new Map([
      ["a.mp3", { x: 0.5, y: 0.5 }],
      ["b.mp3", { x: 0.52, y: 0.5 }],
      ["c.mp3", { x: 0.95, y: 0.95 }],
    ]);

    // In scope → its scope position.
    expect(cv.worldPosForTrack(m.trackByPath("a.mp3")!)).toEqual({
      wx: 0.4,
      wy: 0.6,
    });
    // In the circle but unplaced by the scope lens → hidden, not left inside.
    expect(cv.worldPosForTrack(m.trackByPath("b.mp3")!)).toBeNull();
    // Outside the circle → its normal outer position.
    expect(cv.worldPosForTrack(m.trackByPath("c.mp3")!)).toEqual({
      wx: 0.95,
      wy: 0.95,
    });
  });

  it("draws a circle scope as a circle on a wide viewport (isotropic scale)", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    const cv = new CanvasView(m);
    // Non-square viewport: the world→screen transform still uses one uniform
    // scale, so the world circle keeps its aspect on screen.
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    m.embeddingPositions = new Map([["a.mp3", { x: 0.5, y: 0.5 }]]);
    m.scope = { shape: "circle", cx: 0.5, cy: 0.5, r: 0.2, lensId: "camelot" };
    m.scopePositions = new Map([["a.mp3", { x: 0.5, y: 0.5 }]]);

    cv.draw();

    // The scope outline must be the world circle's screen image — a circle
    // whose radius is the world radius scaled by the shorter inset side — so
    // nothing outside the world circle can render inside it.
    const outline = ellipses.find((e) => e.rx > 1);
    expect(outline).toBeDefined();
    const side = 400 - 2 * 40;
    expect(outline!.rx).toBeCloseTo(0.2 * side, 3);
    expect(outline!.ry).toBeCloseTo(0.2 * side, 3);
    expect(outline!.rx / outline!.ry).toBeCloseTo(1, 3);
  });

  it("draws a box scope as a rectangle matching its world extent", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    m.embeddingPositions = new Map([["a.mp3", { x: 0.5, y: 0.5 }]]);
    m.scope = {
      shape: "box",
      cx: 0.5,
      cy: 0.5,
      r: 0.2,
      rx: 0.2,
      ry: 0.1,
      lensId: "camelot",
    };
    m.scopePositions = new Map([["a.mp3", { x: 0.5, y: 0.5 }]]);

    cv.draw();

    // The box region's screen image is a rectangle: each world half-extent
    // scaled by the same uniform pixels-per-world.
    const side = 400 - 2 * 40;
    const box = rects.find((r) => r.w > 1);
    expect(box).toBeDefined();
    expect(box!.w).toBeCloseTo(2 * 0.2 * side, 3);
    expect(box!.h).toBeCloseTo(2 * 0.1 * side, 3);
    expect(ellipses.some((e) => e.rx > 1)).toBe(false);
  });

  it("hit-tests box scope edge and corner drag handles", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    m.embeddingPositions = new Map([["a.mp3", { x: 0.5, y: 0.5 }]]);
    m.scope = {
      shape: "box",
      cx: 0.5,
      cy: 0.5,
      r: 0.2,
      rx: 0.2,
      ry: 0.1,
      lensId: "camelot",
    };
    m.scopePositions = new Map([["a.mp3", { x: 0.5, y: 0.5 }]]);
    const rect = cv.scopeBoxScreenRect()!;
    expect(rect).not.toBeNull();
    expect(cv.scopeBoxHandleAt(rect.right, rect.cy)).toBe("e");
    expect(cv.scopeBoxHandleAt(rect.left, rect.top)).toBe("nw");
    expect(cv.scopeBoxHandleAt(rect.cx, rect.bottom)).toBe("s");
    expect(cv.scopeBoxHandleAt(rect.cx, rect.cy)).toBeNull();
    expect(cv.scopeBoxHandleAt(rect.right + 20, rect.cy)).toBeNull();

    // Circle scopes have no box handles.
    m.scope = { shape: "circle", cx: 0.5, cy: 0.5, r: 0.2, lensId: "camelot" };
    expect(cv.scopeBoxScreenRect()).toBeNull();
    expect(cv.scopeBoxHandleAt(rect.right, rect.cy)).toBeNull();
  });
});

// ─── Glow dot sizing (hover) ──────────────────────────────────

describe("CanvasView glow dot", () => {
  let arcs: { x: number; y: number; r: number; alpha: number }[];
  let strokes: string[];
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    const fake = makeFakeCtx();
    arcs = fake.arcs;
    strokes = fake.strokes;
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      fake.ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("grows a glowing dot by 1.5 screen px, not scaled by perspective", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 1;
    m.embeddingPositions = new Map([["a.mp3", { x: 0.3, y: 0.4, z: 0.8 }]]);
    const cv = new CanvasView(m);
    const points = { supported: true as const, render: vi.fn(), canvas: {} };
    (cv as unknown as { points: unknown }).points = points;
    (cv as unknown as { glow: unknown }).glow = {
      render: vi.fn(),
      canvas: { style: { visibility: "" } },
    };
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    const { sx, sy, scale } = (
      cv as unknown as {
        _trackScreen(p: { wx: number; wy: number; wz?: number }): {
          sx: number;
          sy: number;
          scale: number;
        };
      }
    )._trackScreen({ wx: 0.3, wy: 0.4, wz: 0.8 });

    cv.hoveredIdx = 0;
    cv.draw();
    const dot = arcs.find((a) => Math.hypot(a.x - sx, a.y - sy) < 1)!;
    // DOT_R is 4: the growth lands on top of the perspective-scaled radius.
    expect(dot.r).toBeCloseTo(4 * scale + 1.5, 5);
    expect(dot.r).not.toBeCloseTo((4 + 1.5) * scale, 5);
    // The ring is the dot's own colour at half brightness (50 % toward black).
    (
      cv as unknown as {
        _dot(
          x: number,
          y: number,
          track: Track,
          idx: number,
          scale: number,
        ): void;
      }
    )._dot(sx, sy, m.trackByPath("a.mp3")!, 0, scale);
    const [r, g, b] = parseColor(cv.trackColor(m.trackByPath("a.mp3")!));
    const hex = (v: number): string =>
      Math.round(v * 127.5)
        .toString(16)
        .padStart(2, "0");
    expect((cv.ctx as unknown as { strokeStyle: string }).strokeStyle).toBe(
      `#${hex(r)}${hex(g)}${hex(b)}`,
    );
  });

  it("adds a slight SDF glow for every selected track", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
    ]);
    m.lensId = "combined";
    m.embeddingPositions = new Map([
      ["a.mp3", { x: 0.3, y: 0.4 }],
      ["b.mp3", { x: 0.6, y: 0.5 }],
    ]);
    const cv = new CanvasView(m);
    m.selected.add("a.mp3");
    m.selected.add("b.mp3");
    cv.draw();
    const pts = cv.collectSelectionGlowPoints(m.tracks);
    expect(pts).toHaveLength(2);
    for (const p of pts) {
      expect(p.alpha).toBeGreaterThan(0);
      expect(p.alpha).toBeLessThan(0.5);
      expect(p.radius).toBeGreaterThan(6);
    }
  });

  it("gives the focused selected track a stronger glow and pulses it at its BPM during preview", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3", bpm: 120 }),
      makeTrack({ path: "b.mp3", bpm: 120 }),
    ]);
    m.lensId = "combined";
    m.embeddingPositions = new Map([
      ["a.mp3", { x: 0.3, y: 0.4 }],
      ["b.mp3", { x: 0.6, y: 0.5 }],
    ]);
    const cv = new CanvasView(m);
    m.selected.add("a.mp3");
    m.selected.add("b.mp3");
    cv.focusedPath = "a.mp3";
    cv.draw();

    const selected = cv.collectSelectionGlowPoints(m.tracks);
    expect(selected).toHaveLength(1); // the focused track has its own halo
    const focused = cv.collectFocusedGlowPoints(m.tracks);
    expect(focused).toHaveLength(1);
    expect(focused[0].radius).toBeGreaterThan(selected[0].radius);
    expect(focused[0].alpha).toBeGreaterThan(selected[0].alpha);
    // The focus halo takes the track's own colour, not the selection colour.
    expect(focused[0].color).toEqual(
      parseColor(cv.trackColor(m.trackByPath("a.mp3")!)),
    );

    // With the preview playing, the halo geometry stays static and the beat
    // pulse is carried in the shader via the per-point BPM rate.
    m.previewTrackPath = "a.mp3";
    m.previewPlaying = true;
    cv.previewClock = () => 0;
    const onBeat = cv.collectFocusedGlowPoints(m.tracks)[0];
    cv.previewClock = () => 0.25;
    const same = cv.collectFocusedGlowPoints(m.tracks)[0];
    expect(same.radius).toBe(onBeat.radius);
    expect(same.alpha).toBe(onBeat.alpha);
    expect(onBeat.pulse?.rate).toBeCloseTo((Math.PI * 2 * 120) / 60);
    expect(onBeat.pulse?.radius).toBeGreaterThan(0);
    expect(onBeat.pulse?.alpha).toBeGreaterThan(0);
  });

  it("moves the pulsing halo to the audible hovered track in its own colour", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3", folder: "Ambient", bpm: 120 }),
      makeTrack({ path: "b.mp3", folder: "House", bpm: 140 }),
    ]);
    m.lensId = "combined";
    m.embeddingPositions = new Map([
      ["a.mp3", { x: 0.3, y: 0.4 }],
      ["b.mp3", { x: 0.6, y: 0.5 }],
    ]);
    const cv = new CanvasView(m);
    m.selected.add("a.mp3");
    cv.focusedPath = "a.mp3";
    cv.draw();
    const aPos = cv.positions.find((p) => m.tracks[p.idx].path === "a.mp3")!;
    const bPos = cv.positions.find((p) => m.tracks[p.idx].path === "b.mp3")!;

    // A transient hover preview of b: the focused a keeps its static halo and b
    // gets the beat pulse, in b's own colour, at b's dot.
    m.previewTrackPath = "b.mp3";
    m.previewPlaying = true;
    const points = cv.collectFocusedGlowPoints(m.tracks);
    expect(points).toHaveLength(2);
    const focusPoint = points.find((p) => p.x === aPos.sx && p.y === aPos.sy)!;
    const playingPoint = points.find((p) => p.x === bPos.sx && p.y === bPos.sy)!;
    expect(focusPoint.pulse).toBeUndefined();
    expect(focusPoint.color).toEqual(
      parseColor(cv.trackColor(m.trackByPath("a.mp3")!)),
    );
    expect(playingPoint.color).toEqual(
      parseColor(cv.trackColor(m.trackByPath("b.mp3")!)),
    );
    expect(playingPoint.pulse?.rate).toBeCloseTo((Math.PI * 2 * 140) / 60);
    expect(playingPoint.pulse?.radius).toBeGreaterThan(0);
  });

  it("keeps the focused track's BPM pulse animating via a glow-only loop", () => {
    const raf: FrameRequestCallback[] = [];
    vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => {
      raf.push(cb);
      return raf.length;
    });
    vi.stubGlobal("cancelAnimationFrame", () => {});
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3", bpm: 120 })]);
    m.lensId = "combined";
    m.embeddingPositions = new Map([["a.mp3", { x: 0.3, y: 0.4 }]]);
    const cv = new CanvasView(m);
    const advance = vi.fn();
    const setBassFlux = vi.fn();
    const pushImpulse = vi.fn();
    (cv as unknown as { glow: unknown }).glow = {
      supported: true,
      setAudioTime: vi.fn(),
      render: vi.fn(),
      advanceTime: advance,
      setBassFlux,
      pushImpulse,
      clearImpulses: vi.fn(),
      canvas: { style: { visibility: "" } },
    };
    m.selected.add("a.mp3");
    cv.focusedPath = "a.mp3";
    m.previewTrackPath = "a.mp3";
    m.previewPlaying = true;
    cv.previewClock = () => 0.25;
    cv.previewFlux = () => 0.7;
    cv.previewImpulse = () => 0.8;
    const schedule = vi.spyOn(cv, "scheduleDraw").mockImplementation(() => {});
    cv.draw();
    // Draw itself does not re-arm a full scene redraw; it starts a glow-only rAF.
    expect(schedule).not.toHaveBeenCalled();
    expect(raf).toHaveLength(1);
    raf[0](0);
    expect(setBassFlux).toHaveBeenLastCalledWith(0.7);
    expect(pushImpulse).toHaveBeenLastCalledWith(0.8, expect.any(Number));
    expect(advance).toHaveBeenCalledWith(0.25);
  });

  it("gives a BPM-less audible track the audio-reactive pulse (rate 0)", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.lensId = "combined";
    m.embeddingPositions = new Map([["a.mp3", { x: 0.3, y: 0.4 }]]);
    const cv = new CanvasView(m);
    m.selected.add("a.mp3");
    cv.focusedPath = "a.mp3";
    cv.draw();
    m.previewTrackPath = "a.mp3";
    m.previewPlaying = true;
    const [point] = cv.collectFocusedGlowPoints(m.tracks);
    expect(point.pulse).toBeDefined();
    expect(point.pulse?.rate).toBe(0);
    expect(point.pulse?.radius).toBeGreaterThan(0);
  });

  it("matches hover highlight for hovered dots and category targets", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "House/a.mp3", folder: "House" }),
      makeTrack({ path: "Techno/b.mp3", folder: "Techno" }),
    ]);
    const cv = new CanvasView(m);
    const a = m.trackByPath("House/a.mp3")!;
    const b = m.trackByPath("Techno/b.mp3")!;

    cv.hoverTarget = { kind: "folder", prefix: "House" };
    expect(cv.hoverHighlightLevel(a)).toBe("weak");
    expect(cv.hoverHighlightLevel(b)).toBeNull();

    cv.hoverTarget = null;
    cv.hoveredIdx = 1;
    expect(cv.hoverHighlightLevel(b)).toBe("full");
    expect(cv.hoverHighlightLevel(a)).toBeNull();
    expect(cv.matchesHoverHighlight(b)).toBe(true);

    cv.hoveredIdx = -1;
    cv.hoveredPath = "House/a.mp3";
    expect(cv.hoverHighlightLevel(a)).toBe("full");
  });

  it("keeps the track colour in a selected dot's fill, rings it and adds a hover ring", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 1;
    m.embeddingPositions = new Map([["a.mp3", { x: 0.3, y: 0.4, z: 0.8 }]]);
    const cv = new CanvasView(m);
    const points = { supported: true as const, render: vi.fn(), canvas: {} };
    (cv as unknown as { points: unknown }).points = points;
    (cv as unknown as { glow: unknown }).glow = {
      render: vi.fn(),
      canvas: { style: { visibility: "" } },
    };
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    const { sx, sy, scale } = (
      cv as unknown as {
        _trackScreen(p: { wx: number; wy: number; wz?: number }): {
          sx: number;
          sy: number;
          scale: number;
        };
      }
    )._trackScreen({ wx: 0.3, wy: 0.4, wz: 0.8 });

    cv.model.selected.add("a.mp3");
    cv.hoveredIdx = 0;
    cv.draw();
    const near = arcs.filter((a) => Math.hypot(a.x - sx, a.y - sy) < 1);
    // Selection wins over glow: DOT_R_SEL at its own scale, no growth.
    const dot = near.find((a) => Math.abs(a.r - 6 * scale) < 1e-6)!;
    expect(dot).toBeTruthy();
    // The iso-outline is the expanded silhouette behind the selected fill.
    expect(
      near.some((a) => Math.abs(a.r - (6 * scale + 1)) < 1e-6),
    ).toBe(true);
    // The hover state is a separate outer ring around the unchanged dot.
    const ring = near.find(
      (a) => Math.abs(a.r - (6 * scale + 3.5)) < 1e-6,
    )!;
    expect(ring).toBeTruthy();
    // Selected dots are no longer stroke-ringed individually.
    expect(strokes).not.toContain(cssToken("--canvas-selection"));
    // …the fill is the track's own colour lifted in OKLCH.
    const track = m.trackByPath("a.mp3")!;
    (
      cv as unknown as {
        _dot(
          x: number,
          y: number,
          track: Track,
          idx: number,
          scale: number,
        ): void;
      }
    )._dot(sx, sy, track, 0, scale);
    const ctx = cv.ctx as unknown as { fillStyle: string };
    expect(ctx.fillStyle).toBe(
      shiftOklchLightness(cv.trackColor(track), 0.12),
    );

    // Row/target hover (playlist, search, Properties) gets the same ring.
    arcs.length = 0;
    cv.hoveredIdx = -1;
    cv.hoveredPath = "a.mp3";
    cv.draw();
    expect(
      arcs.some(
        (a) =>
          Math.hypot(a.x - sx, a.y - sy) < 1 && a.r > 6 * scale + 1,
      ),
    ).toBe(true);
  });

  it("draws a previewed track like a selected dot: bigger with an outline stroke", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
    ]);
    m.lensId = "combined";
    m.embeddingPositions = new Map([
      ["a.mp3", { x: 0.4, y: 0.5 }],
      ["b.mp3", { x: 0.6, y: 0.5 }],
    ]);
    const cv = new CanvasView(m);
    const points = { supported: true as const, render: vi.fn(), canvas: {} };
    (cv as unknown as { points: unknown }).points = points;
    (cv as unknown as { glow: unknown }).glow = {
      render: vi.fn(),
      canvas: { style: { visibility: "" } },
    };
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    cv.draw();
    const { sx, sy, scale } = (
      cv as unknown as {
        _trackScreen(p: { wx: number; wy: number }): {
          sx: number;
          sy: number;
          scale: number;
        };
      }
    )._trackScreen({ wx: 0.6, wy: 0.5 });

    arcs.length = 0;
    m.previewTrackPath = "b.mp3";
    // A hover-only redraw must still rebuild the scatter when the preview changes.
    cv.draw(true);
    const near = arcs.filter((a) => Math.hypot(a.x - sx, a.y - sy) < 1);
    expect(
      near.some((a) => Math.abs(a.r - 6 * scale) < 1e-6),
    ).toBe(true);
    expect(
      near.some((a) => Math.abs(a.r - (6 * scale + 1)) < 1e-6),
    ).toBe(true);
    expect(near.some((a) => Math.abs(a.r - 4 * scale) < 1e-6)).toBe(false);
  });

  it("draws one iso-selection silhouette rather than per-dot selection strokes", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
    ]);
    m.lensId = "combined";
    m.embeddingPositions = new Map([
      ["a.mp3", { x: 0.4, y: 0.5 }],
      ["b.mp3", { x: 0.43, y: 0.5 }],
    ]);
    const cv = new CanvasView(m);
    const points = { supported: true as const, render: vi.fn(), canvas: {} };
    (cv as unknown as { points: unknown }).points = points;
    (cv as unknown as { glow: unknown }).glow = {
      render: vi.fn(),
      canvas: { style: { visibility: "" } },
    };
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    m.selected.add("a.mp3");
    m.selected.add("b.mp3");
    cv.draw();
    const selection = cssToken("--canvas-selection");
    expect(strokes).not.toContain(selection);
    const outlines = arcs.filter((a) => Math.abs(a.r - 7) < 1e-6);
    expect(outlines).toHaveLength(2);
    const fills = arcs.filter((a) => Math.abs(a.r - 6) < 1e-6);
    expect(fills).toHaveLength(2);
  });
});

// ─── 3-D sphere scopes ────────────────────────────────────────

describe("CanvasView sphere scope", () => {
  let arcs: { x: number; y: number; r: number; alpha: number }[];
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    const fake = makeFakeCtx();
    arcs = fake.arcs;
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      fake.ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("returns the scope position's z for an in-scope track", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.embeddingPositions = new Map([["a.mp3", { x: 0.5, y: 0.5 }]]);
    m.scope = {
      shape: "sphere",
      cx: 0.5,
      cy: 0.5,
      cz: 0.6,
      r: 0.2,
      lensId: "camelot",
    };
    m.scopePositions = new Map([["a.mp3", { x: 0.4, y: 0.6, z: 0.7 }]]);
    const cv = new CanvasView(m);
    expect(cv.worldPosForTrack(m.trackByPath("a.mp3")!)).toEqual({
      wx: 0.4,
      wy: 0.6,
      wz: 0.7,
    });
  });

  it("tests the sphere hide-in-region branch with the outer z", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
    ]);
    // Both sit at the sphere's xy centre; only b's z falls inside the sphere.
    m.embeddingPositions = new Map([
      ["a.mp3", { x: 0.5, y: 0.5, z: 0.1 }],
      ["b.mp3", { x: 0.5, y: 0.5, z: 0.55 }],
    ]);
    m.scope = {
      shape: "sphere",
      cx: 0.5,
      cy: 0.5,
      cz: 0.5,
      r: 0.2,
      lensId: "camelot",
    };
    const cv = new CanvasView(m);
    expect(cv.worldPosForTrack(m.trackByPath("a.mp3")!)).toEqual({
      wx: 0.5,
      wy: 0.5,
      wz: 0.1,
    });
    expect(cv.worldPosForTrack(m.trackByPath("b.mp3")!)).toBeNull();
  });

  it("highlights the active Genre scope tab when genre_full is enabled", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.genreFullEnabled = true;
    m.embeddingPositions = new Map([["a.mp3", { x: 0.5, y: 0.5 }]]);
    m.scope = {
      shape: "circle",
      cx: 0.5,
      cy: 0.5,
      r: 0.2,
      lensId: "genre_full",
    };
    m.scopePositions = new Map([["a.mp3", { x: 0.5, y: 0.5 }]]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    const spy = vi.spyOn(
      cv as unknown as {
        _drawTabs(
          tabs: readonly { id: string; label: string }[],
          activeId: string,
          cx: number,
          cy: number,
          opts?: unknown,
        ): unknown[];
      },
      "_drawTabs",
    );

    cv.draw();

    const scopeCall = spy.mock.calls.find((call) => {
      const tabs = call[0] as readonly { id: string }[];
      return (
        tabs.some((t) => t.id === "harmony") &&
        !tabs.some((t) => t.id === "tags")
      );
    });
    expect(scopeCall).toBeDefined();
    const tabs = scopeCall![0] as readonly { id: string }[];
    expect(tabs.map((t) => t.id)).toContain("genre_full");
    expect(scopeCall![1]).toBe("genre_full");
  });

  it("draws the refining progress pill attached to the scope outline", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 1;
    m.embeddingPositions = new Map([["a.mp3", { x: 0.5, y: 0.5, z: 0.5 }]]);
    m.scope = {
      shape: "sphere",
      cx: 0.5,
      cy: 0.5,
      cz: 0.5,
      r: 0.1,
      lensId: "clap",
    };
    m.scopePositions = new Map([["a.mp3", { x: 0.5, y: 0.5, z: 0.5 }]]);
    m.scopeRefining = true;
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    const pill = vi
      .spyOn(
        cv as unknown as {
          _drawScopeRefiningPill: (
            cx: number,
            cy: number,
            rx: number,
            ry: number,
            tabsAbove: boolean,
          ) => void;
        },
        "_drawScopeRefiningPill",
      )
      .mockImplementation(() => {});
    vi.spyOn(cv, "scheduleDraw").mockImplementation(() => {});

    cv.draw();

    expect(pill).toHaveBeenCalledTimes(1);
    const args = pill.mock.calls[0];
    expect(args[2]).toBeGreaterThan(0);
    expect(args[3]).toBe(args[2]);
  });

  it("draws a sphere scope as a single screen circle", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 1;
    m.embeddingPositions = new Map([["a.mp3", { x: 0.5, y: 0.5, z: 0.5 }]]);
    m.scope = {
      shape: "sphere",
      cx: 0.5,
      cy: 0.5,
      cz: 0.5,
      r: 0.1,
      lensId: "camelot",
    };
    m.scopePositions = new Map([["a.mp3", { x: 0.5, y: 0.5, z: 0.5 }]]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });

    cv.draw();

    // One outline at the projected radius — the spheriness cue lives on the
    // glass (glint + reflection), not in a second ring.
    const ring = arcs.filter((a) => a.r > 10);
    expect(ring).toHaveLength(1);
    const c = trackScreen(cv)({ wx: 0.5, wy: 0.5, wz: 0.5 });
    const [outer] = ring;
    // 0.1 world radius at the centre plane and zoom 1 → 0.1 * 320 px.
    expect(outer.r).toBeCloseTo(0.1 * 320, 3);
    expect(outer.x).toBeCloseTo(c.sx, 3);
    expect(outer.y).toBeCloseTo(c.sy, 3);
  });
});

// ─── Sphere-scope wormhole (pure) ────────────────────────────

describe("wormhole", () => {
  const circle = { cx: 400, cy: 200, r: 100 };
  const outer = 100 * (1 + WORMHOLE_BAND);

  it("leaves points at or beyond the circle untouched", () => {
    expect(wormhole({ sx: 500, sy: 200 }, circle)).toEqual({
      sx: 500,
      sy: 200,
      ghost: 0,
    });
    expect(wormhole({ sx: 600, sy: 200 }, circle)).toEqual({
      sx: 600,
      sy: 200,
      ghost: 0,
    });
  });

  it("squeezes the disc centre to the outer edge of the rim band, fully ghosted", () => {
    const res = wormhole({ sx: 400, sy: 200 }, circle);
    // d < 1e-3 picks the fixed +x direction, so the result lands exactly on +x.
    expect(res.sx).toBeCloseTo(400 + outer, 5);
    expect(res.sy).toBeCloseTo(200, 5);
    expect(res.ghost).toBeCloseTo(1, 5);
  });

  it("keeps every covered point in a thin band hugging the rim", () => {
    const at = (d: number) => wormhole({ sx: 400 + d, sy: 200 }, circle);
    const dist = (d: number) => Math.hypot(at(d).sx - 400, at(d).sy - 200);
    // Every point leaves the disc: the raw distance never survives…
    for (const d of [0, 25, 50, 99.9]) expect(dist(d)).toBeGreaterThanOrEqual(100);
    // …and none is sprayed beyond the band, so the pushed dots stay on the rim.
    for (const d of [0, 25, 50, 99.9]) expect(dist(d)).toBeLessThanOrEqual(outer);
    for (const d of [25, 50, 99.9]) expect(dist(d)).toBeLessThan(dist(d - 25));
    expect(at(0).ghost).toBeGreaterThan(at(60).ghost);
    expect(at(60).ghost).toBeGreaterThan(at(99.9).ghost);
  });

  it("is continuous at the rim", () => {
    const justInside = wormhole({ sx: 400 + 99.999, sy: 200 }, circle);
    expect(Math.hypot(justInside.sx - 400, justInside.sy - 200)).toBeCloseTo(
      100,
      2,
    );
    expect(justInside.ghost).toBeLessThan(0.001);
  });

  it("displaces radially outward along the ray from the centre", () => {
    // A point at 45° inside the circle is pushed further out on the same ray.
    const res = wormhole({ sx: 420, sy: 220 }, circle);
    const dx = res.sx - 400;
    const dy = res.sy - 200;
    expect(dx).toBeGreaterThan(20);
    expect(dy).toBeGreaterThan(20);
    expect(dx / 20).toBeCloseTo(dy / 20, 5);
    expect(Math.hypot(dx, dy)).toBeGreaterThan(Math.hypot(20, 20));
    expect(res.ghost).toBeGreaterThan(0);
  });
});

// ─── Distance fog (pure) ─────────────────────────────────────

describe("fogAmount", () => {
  it("clears the near half and the horizon band", () => {
    expect(fogAmount(1)).toBe(0);
    expect(fogAmount(0.55)).toBe(0);
    expect(fogAmount(0.5)).toBe(0);
  });

  it("fully fogs the far cap", () => {
    expect(fogAmount(0.3)).toBe(1);
    expect(fogAmount(0.05)).toBe(1);
  });

  it("ramps monotonically between the window edges", () => {
    const depths = [0.5, 0.47, 0.43, 0.39, 0.35, 0.32, 0.3];
    for (let i = 1; i < depths.length; i++) {
      expect(fogAmount(depths[i])).toBeGreaterThan(fogAmount(depths[i - 1]));
    }
    expect(fogAmount(0.4)).toBeGreaterThan(0);
    expect(fogAmount(0.4)).toBeLessThan(1);
  });

  it("recedes the window when the view is panned off axis", () => {
    // Same depth, less fog on a panned view — the far side stays legible there.
    expect(fogAmount(0.4, 1)).toBeLessThan(fogAmount(0.4, 0));
    expect(fogAmount(0.55, 1)).toBe(0);
    // The bias is clamped to 0..1.
    expect(fogAmount(0.35, 5)).toBe(fogAmount(0.35, 1));
    expect(fogAmount(0.35, -1)).toBe(fogAmount(0.35, 0));
  });

  it("is continuous at both ends of the window", () => {
    expect(fogAmount(0.5001)).toBeCloseTo(0, 4);
    expect(fogAmount(0.2999)).toBeCloseTo(1, 4);
  });
});

// ─── Sphere-scope glass blur reader (pure) ───────────────────

describe("bpmPulse", () => {
  it("peaks on the beat and decays to zero half a beat later", () => {
    expect(bpmPulse(0, 120)).toBeCloseTo(1, 6);
    expect(bpmPulse(250, 120)).toBeCloseTo(0, 6);
    expect(bpmPulse(500, 120)).toBeCloseTo(1, 6);
    expect(bpmPulse(0, 0)).toBe(0);
  });
});

describe("readGlassBlur", () => {
  it("defaults to the blur preset and reads the glass param", () => {
    expect(readGlassBlur("")).toBe(GLASS_BLUR_PX);
    expect(readGlassBlur("?foo=1")).toBe(GLASS_BLUR_PX);
    expect(readGlassBlur("?glassx=12")).toBe(GLASS_BLUR_PX);
    expect(readGlassBlur("?glass=0")).toBe(0);
    expect(readGlassBlur("?glass=12")).toBe(12);
    expect(readGlassBlur("glass=12")).toBe(12);
    expect(readGlassBlur("?foo=1&glass=3")).toBe(3);
  });

  it("falls back on junk and clamps to [0, 24]", () => {
    expect(readGlassBlur("?glass=abc")).toBe(GLASS_BLUR_PX);
    expect(readGlassBlur("?glass=")).toBe(GLASS_BLUR_PX);
    expect(readGlassBlur("?glass=-3")).toBe(0);
    expect(readGlassBlur("?glass=100")).toBe(24);
    expect(readGlassBlur("?glass=24")).toBe(24);
  });
});

// ─── Sphere-scope billboard + wormhole (drawing) ─────────────

describe("CanvasView sphere scope billboard + wormhole", () => {
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      makeFakeCtx().ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  /** A 3-D canvas whose WebGL layers are fakes that record their render calls. */
  function make3dCanvas(): {
    cv: CanvasView;
    points: {
      supported: true;
      render: ReturnType<typeof vi.fn>;
      canvas: Record<string, never>;
    };
  } {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "front.mp3" }),
      makeTrack({ path: "behind.mp3" }),
    ]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 1;
    m.embeddingPositions = new Map([
      ["front.mp3", { x: 0.5, y: 0.5, z: 0.8 }],
      ["behind.mp3", { x: 0.5, y: 0.5, z: 0.1 }],
    ]);
    m.scope = {
      shape: "sphere",
      cx: 0.5,
      cy: 0.5,
      cz: 0.5,
      r: 0.25,
      lensId: "camelot",
    };
    const cv = new CanvasView(m);
    const glow = { render: vi.fn(), canvas: { style: { visibility: "" } } };
    const points = { supported: true as const, render: vi.fn(), canvas: {} };
    (cv as unknown as { glow: typeof glow; points: typeof points }).glow = glow;
    (cv as unknown as { glow: typeof glow; points: typeof points }).points =
      points;
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    return { cv, points };
  }

  it("billboards scope members: pinned to the sphere at any orbit, unlike a non-member", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "member.mp3" }),
      makeTrack({ path: "other.mp3" }),
    ]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 1;
    // The non-member sits outside the sphere (0.412 > r) so it stays visible.
    m.embeddingPositions = new Map([
      ["member.mp3", { x: 0.5, y: 0.5 }],
      ["other.mp3", { x: 0.6, y: 0.5, z: 0.9 }],
    ]);
    m.scope = {
      shape: "sphere",
      cx: 0.5,
      cy: 0.5,
      cz: 0.5,
      r: 0.2,
      lensId: "camelot",
    };
    // The member's scope position is a flat {x, y} with no z: a billboard at the
    // sphere centre, carried by the position itself.
    m.scopePositions = new Map([
      ["member.mp3", { x: 0.6, y: 0.5, billboard: { cx: 0.5, cy: 0.5, cz: 0.5 } }],
    ]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    const member = m.trackByPath("member.mp3")!;
    const other = m.trackByPath("other.mp3")!;

    // Default camera: the member resolves to the sphere centre + flat offset at
    // the centre's perspective scale (the centre is the cube centre → scale 1),
    // pulled SCOPE_SAFE_ZONE_PX toward the centre — 10 px at zoom 1 → 10/320.
    const inset = SCOPE_SAFE_ZONE_PX / 320;
    const pinned = cv.worldPosForTrack(member)!;
    expect(pinned.wx).toBeCloseTo(0.6 - inset, 9);
    expect(pinned.wy).toBeCloseTo(0.5, 9);
    const otherBefore = cv.worldPosForTrack(other);
    expect(otherBefore!.wx).not.toBeCloseTo(0.6 - inset, 9);

    // Orbiting leaves the member pinned to the sphere; the non-member moves.
    m.view3d.yaw = 1.2;
    m.view3d.pitch = 0.1;
    const pinnedAfter = cv.worldPosForTrack(member)!;
    expect(pinnedAfter.wx).toBeCloseTo(0.6 - inset, 9);
    expect(pinnedAfter.wy).toBeCloseTo(0.5, 9);
    const otherAfter = cv.worldPosForTrack(other);
    expect(otherAfter).not.toEqual(otherBefore);

    // On screen the member sits at the projected centre + (x − cx, y − cy)·scale
    // (scale 1 here), pulled SCOPE_SAFE_ZONE_PX toward the centre, i.e. fixed on
    // the billboarded disc, at both orbits.
    const ts = trackScreen(cv);
    const centre = ts({ wx: 0.5, wy: 0.5, wz: 0.5 });
    const memberScreen = ts({
      wx: 0.6,
      wy: 0.5,
      billboard: { cx: 0.5, cy: 0.5, cz: 0.5 },
    });
    expect(memberScreen.sx - centre.sx).toBeCloseTo(
      0.1 * 320 - SCOPE_SAFE_ZONE_PX,
      5,
    );
    expect(memberScreen.sy - centre.sy).toBeCloseTo(0, 5);
  });

  it("keeps scope members a fixed px inside the rim at any zoom", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "member.mp3" })]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 1;
    m.embeddingPositions = new Map([["member.mp3", { x: 0.5, y: 0.5 }]]);
    m.scope = {
      shape: "sphere",
      cx: 0.5,
      cy: 0.5,
      cz: 0.5,
      r: 0.2,
      lensId: "camelot",
    };
    // The layout's extreme: on the rim, 0.2 world units from the sphere centre.
    m.scopePositions = new Map([
      [
        "member.mp3",
        { x: 0.7, y: 0.5, billboard: { cx: 0.5, cy: 0.5, cz: 0.5 } },
      ],
    ]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    const ts = trackScreen(cv);
    // 0.2 world radius at the centre plane → 0.2·320 px at zoom 1; the member
    // laid out on that rim keeps the same px clearance at every zoom, because
    // the safe zone is a screen distance, not a fraction of the radius.
    for (const zoom of [1, 2, 0.5]) {
      m.vp.zoom = zoom;
      const c = ts({ wx: 0.5, wy: 0.5, wz: 0.5 });
      const at = ts({
        wx: 0.7,
        wy: 0.5,
        billboard: { cx: 0.5, cy: 0.5, cz: 0.5 },
      });
      expect(Math.hypot(at.sx - c.sx, at.sy - c.sy)).toBeCloseTo(
        0.2 * 320 * zoom - SCOPE_SAFE_ZONE_PX,
        5,
      );
    }
  });

  it("fogs the far cap: drawn faintly, never hittable", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "near.mp3" }),
      makeTrack({ path: "far.mp3" }),
    ]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 1;
    m.embeddingPositions = new Map([
      ["near.mp3", { x: 0.5, y: 0.5, z: 1 }],
      ["far.mp3", { x: 0.5, y: 0.5, z: 0 }],
    ]);
    const cv = new CanvasView(m);
    const glow = { render: vi.fn(), canvas: { style: { visibility: "" } } };
    const points = { supported: true as const, render: vi.fn(), canvas: {} };
    (cv as unknown as { glow: typeof glow; points: typeof points }).glow = glow;
    (cv as unknown as { glow: typeof glow; points: typeof points }).points =
      points;
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    cv.draw();
    // Only the near half takes hits; the far pole is background.
    expect(cv.positions.map((p) => p.idx)).toEqual([0]);
    // The far dot is drawn as its own blurred depth-of-field layer (no depth
    // pre-pass: it sits under the sharp field), the near dot in the sharp field.
    const [fogLayer, sharp] = points.render.mock.calls as [
      PointSpec[],
      boolean,
    ][];
    expect(fogLayer[0]).toHaveLength(1);
    expect(fogLayer[1]).toBe(false);
    expect(sharp[0]).toHaveLength(1);
    expect(sharp[0][0].alpha).toBeCloseTo(1, 5);
    // Still drawn, just faded into the fog.
    expect(fogLayer[0][0].alpha).toBeGreaterThan(0);
    expect(fogLayer[0][0].alpha).toBeLessThan(0.5);
  });

  it("never fogs a scope member, even at the back of the cube", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "member.mp3" })]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 1;
    m.embeddingPositions = new Map([["member.mp3", { x: 0.5, y: 0.5, z: 0.1 }]]);
    // A sphere whose centre sits deep in the cube: its disc would be in the fog
    // band, but the opened lens must stay fully legible and hittable.
    m.scope = {
      shape: "sphere",
      cx: 0.5,
      cy: 0.5,
      cz: 0.1,
      r: 0.2,
      lensId: "camelot",
    };
    m.scopePositions = new Map([
      ["member.mp3", { x: 0.6, y: 0.5, billboard: { cx: 0.5, cy: 0.5, cz: 0.1 } }],
    ]);
    const cv = new CanvasView(m);
    const glow = { render: vi.fn(), canvas: { style: { visibility: "" } } };
    const points = { supported: true as const, render: vi.fn(), canvas: {} };
    (cv as unknown as { glow: typeof glow; points: typeof points }).glow = glow;
    (cv as unknown as { glow: typeof glow; points: typeof points }).points =
      points;
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    cv.draw();
    expect(cv.positions.map((p) => p.idx)).toEqual([0]);
    const inner = points.render.mock.calls.at(-1)![0] as PointSpec[];
    expect(inner[0].alpha).toBeCloseTo(1, 5);
  });

  it("draws a member at the plain 2-D scope position at blend 0", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 0; // head-on orthographic: the disc is exactly the 2-D scope
    m.embeddingPositions = new Map([["a.mp3", { x: 0.5, y: 0.5 }]]);
    m.scope = {
      shape: "sphere",
      cx: 0.5,
      cy: 0.5,
      cz: 0.5,
      r: 0.2,
      lensId: "camelot",
    };
    m.scopePositions = new Map([
      ["a.mp3", { x: 0.6, y: 0.7, billboard: { cx: 0.5, cy: 0.5, cz: 0.5 } }],
    ]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });

    const s = trackScreen(cv)({
      wx: 0.6,
      wy: 0.7,
      billboard: { cx: 0.5, cy: 0.5, cz: 0.5 },
    });
    const [px, py] = cv.w2s(0.6, 0.7);
    expect(s.sx).toBeCloseTo(px, 8);
    expect(s.sy).toBeCloseTo(py, 8);
    // The disc sits at the sphere centre's depth (centre = cube centre → 0.525).
    expect(s.depth).toBeCloseTo(0.05 + 0.95 * 0.5, 8);
  });

  it("pushes every non-member out of the disc, ghosting the deeper one harder", () => {
    const { cv, points } = make3dCanvas();
    cv.draw();
    const circle = cv.scopeScreenCircle()!;
    const specs = points.render.mock.calls.flatMap(
      (call) => call[0] as PointSpec[],
    );
    expect(specs).toHaveLength(2);
    // Nothing foreign survives inside the outline: every splat clears the rim,
    // however deep the point sat in the disc.
    for (const s of specs) {
      expect(
        Math.hypot(s.x - circle.cx, s.y - circle.cy),
      ).toBeGreaterThanOrEqual(circle.r - 1e-6);
      // Pushed points fade with how much of the disc covered them.
      expect(s.alpha).toBeGreaterThan(0);
      expect(s.alpha).toBeLessThan(1);
    }
    // front.mp3 projects nearer the disc centre than behind.mp3, so it is the
    // ghosted-harder of the two.
    expect(Math.min(...specs.map((s) => s.alpha))).toBeLessThan(
      Math.max(...specs.map((s) => s.alpha)),
    );
    // The near one was only lightly covered, so it stays hittable outside the
    // disc; the deep one is background fog now (blurred layer, no hits).
    expect(cv.positions.map((p) => p.idx)).toEqual([0]);
  });
});

// ─── Cross-frame scope animation blending ────────────────────

describe("CanvasView cross-frame scope animation blend", () => {
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      makeFakeCtx().ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  const BB = { cx: 0.5, cy: 0.5, cz: 0.5 };

  function viewFrame(cv: CanvasView) {
    return (cv as unknown as {
      _viewFrame(pos: {
        wx: number;
        wy: number;
        wz?: number;
        billboard?: { cx: number; cy: number; cz: number };
      }): { rx: number; ry: number; d: number; scale: number };
    })._viewFrame.bind(cv);
  }

  /** A 3-D canvas with a sphere scope at the cube centre and one member. */
  function make3d(orbit: { yaw: number; pitch: number }): {
    cv: CanvasView;
    m: Model;
  } {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 1;
    m.view3d.yaw = orbit.yaw;
    m.view3d.pitch = orbit.pitch;
    m.embeddingPositions = new Map([["a.mp3", { x: 0.7, y: 0.3, z: 0.5 }]]);
    m.scope = {
      shape: "sphere",
      cx: 0.5,
      cy: 0.5,
      cz: 0.5,
      r: 0.2,
      lensId: "camelot",
    };
    m.scopePositions = new Map([["a.mp3", { x: 0.6, y: 0.5, billboard: BB }]]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    return { cv, m };
  }

  it("blends the cube and billboard frames linearly in view space", () => {
    const { cv } = make3d({ yaw: 0.9, pitch: 0.15 });
    const ts = trackScreen(cv);
    const billboardEnd = ts({ wx: 0.6, wy: 0.5, billboard: BB });
    const cubeEnd = ts({ wx: 0.7, wy: 0.3, wz: 0.5 });
    for (const mix of [0.25, 0.5, 0.75]) {
      const blended = ts({
        wx: 0.6,
        wy: 0.5,
        billboard: BB,
        from: { wx: 0.7, wy: 0.3, wz: 0.5 },
        mix,
      });
      expect(blended.sx).toBeCloseTo(
        billboardEnd.sx * (1 - mix) + cubeEnd.sx * mix,
        6,
      );
      expect(blended.sy).toBeCloseTo(
        billboardEnd.sy * (1 - mix) + cubeEnd.sy * mix,
        6,
      );
      expect(blended.scale).toBeCloseTo(
        billboardEnd.scale * (1 - mix) + cubeEnd.scale * mix,
        6,
      );
      expect(blended.depth).toBeCloseTo(
        billboardEnd.depth * (1 - mix) + cubeEnd.depth * mix,
        6,
      );
    }
  });

  it("lands exactly on the settled billboard at mix 0 and the outer projection at mix 1", () => {
    const { cv, m } = make3d({ yaw: 0, pitch: 0 });
    const ts = trackScreen(cv);
    // At mix 0 the overlay entry is pixel-identical to the settled scope member,
    // so the open animation ends with no snap.
    cv.animPositions = new Map([
      [
        "a.mp3",
        { x: 0.6, y: 0.5, billboard: BB, from: { x: 0.7, y: 0.3, z: 0.5 }, mix: 0 },
      ],
    ]);
    const settled = ts({ wx: 0.6, wy: 0.5, billboard: BB });
    const throughOverlay = ts({
      wx: 0.6,
      wy: 0.5,
      billboard: BB,
      from: { wx: 0.7, wy: 0.3, wz: 0.5 },
      mix: 0,
    });
    expect(throughOverlay.sx).toBe(settled.sx);
    expect(throughOverlay.sy).toBe(settled.sy);
    // The settled billboard point, minus the safe zone (10 px at zoom 1).
    const settledPos = cv.worldPosForTrack(m.trackByPath("a.mp3")!)!;
    expect(settledPos.wx).toBeCloseTo(0.6 - SCOPE_SAFE_ZONE_PX / 320, 9);
    expect(settledPos.wy).toBeCloseTo(0.5, 9);
    // At mix 1 the entry is exactly the outer cube projection (head-on camera,
    // and the outer sits on the centre depth plane → scale 1).
    cv.animPositions = new Map([
      [
        "a.mp3",
        { x: 0.6, y: 0.5, billboard: BB, from: { x: 0.7, y: 0.3, z: 0.5 }, mix: 1 },
      ],
    ]);
    expect(cv.worldPosForTrack(m.trackByPath("a.mp3")!)).toEqual({
      wx: 0.7,
      wy: 0.3,
    });
  });

  it("anchors the billboard from the entry itself once the scope is gone (close)", () => {
    const { cv, m } = make3d({ yaw: 0, pitch: 0 });
    const ts = trackScreen(cv);
    const vf = viewFrame(cv);
    const ANCHOR = { cx: 0.55, cy: 0.45, cz: 0.6 };
    // The close animation runs after the scope is gone; the overlay entry must
    // still project, its anchor coming from the entry, not `model.scope`.
    m.scope = null;
    m.scopePositions = new Map();
    cv.animPositions = new Map([
      [
        "a.mp3",
        { x: 0.6, y: 0.5, billboard: ANCHOR, from: { x: 0.7, y: 0.3, z: 0.5 }, mix: 0.5 },
      ],
    ]);
    const s = ts({
      wx: 0.6,
      wy: 0.5,
      billboard: ANCHOR,
      from: { wx: 0.7, wy: 0.3, wz: 0.5 },
      mix: 0.5,
    });
    const billboardEnd = ts({ wx: 0.6, wy: 0.5, billboard: ANCHOR });
    const cubeEnd = ts({ wx: 0.7, wy: 0.3, wz: 0.5 });
    expect(s.sx).toBeCloseTo(billboardEnd.sx * 0.5 + cubeEnd.sx * 0.5, 6);
    expect(s.sy).toBeCloseTo(billboardEnd.sy * 0.5 + cubeEnd.sy * 0.5, 6);
    const bbF = vf({ wx: 0.6, wy: 0.5, billboard: ANCHOR });
    const cubeF = vf({ wx: 0.7, wy: 0.3, wz: 0.5 });
    expect(cv.worldPosForTrack(m.trackByPath("a.mp3")!)).toEqual({
      wx: bbF.rx * 0.5 + cubeF.rx * 0.5,
      wy: bbF.ry * 0.5 + cubeF.ry * 0.5,
    });
  });

  it("orbiting between frames moves the cube part while the billboard stays pinned", () => {
    const { cv: cv1 } = make3d({ yaw: 0.9, pitch: 0.15 });
    const { cv: cv2 } = make3d({ yaw: 1.6, pitch: 0.35 });
    const ts1 = trackScreen(cv1);
    const ts2 = trackScreen(cv2);
    const mix = 0.25;
    const frame = (ts: ReturnType<typeof trackScreen>) => {
      const billboardEnd = ts({ wx: 0.6, wy: 0.5, billboard: BB });
      const cubeEnd = ts({ wx: 0.7, wy: 0.3, wz: 0.5 });
      const blended = ts({
        wx: 0.6,
        wy: 0.5,
        billboard: BB,
        from: { wx: 0.7, wy: 0.3, wz: 0.5 },
        mix,
      });
      return { billboardEnd, cubeEnd, blended };
    };
    const a = frame(ts1);
    const b = frame(ts2);
    // The billboard endpoint is identical across orbits; the cube endpoint moves.
    expect(a.billboardEnd.sx).toBe(b.billboardEnd.sx);
    expect(a.billboardEnd.sy).toBe(b.billboardEnd.sy);
    expect(a.cubeEnd.sx).not.toBeCloseTo(b.cubeEnd.sx, 3);
    // The blend moves by exactly the cube part's share of the mix.
    expect(b.blended.sx - a.blended.sx).toBeCloseTo(
      mix * (b.cubeEnd.sx - a.cubeEnd.sx),
      6,
    );
    expect(b.blended.sy - a.blended.sy).toBeCloseTo(
      mix * (b.cubeEnd.sy - a.cubeEnd.sy),
      6,
    );
  });

  it("ignores the frames in 2-D: an entry draws at the plain lerped position", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.lensId = "combined";
    m.embeddingPositions = new Map([["a.mp3", { x: 0.2, y: 0.8 }]]);
    m.scope = { shape: "circle", cx: 0.5, cy: 0.5, r: 0.2, lensId: "camelot" };
    m.scopePositions = new Map([["a.mp3", { x: 0.6, y: 0.4, billboard: BB }]]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    const ts = trackScreen(cv);
    const s = ts({
      wx: 0.6,
      wy: 0.4,
      billboard: BB,
      from: { wx: 0.2, wy: 0.8 },
      mix: 0.25,
    });
    const [px, py] = cv.w2s(0.6 * 0.75 + 0.2 * 0.25, 0.4 * 0.75 + 0.8 * 0.25);
    expect(s.sx).toBeCloseTo(px, 6);
    expect(s.sy).toBeCloseTo(py, 6);
    expect(s.depth).toBe(1);
    expect(s.scale).toBe(1);
  });

  it("keeps cube-frame rendering for circle-scope positions and from-less entries", () => {
    const { cv, m } = make3d({ yaw: 0, pitch: 0 });
    const ts = trackScreen(cv);
    // A circle scope's flat positions carry no billboard → drawn as cube positions.
    m.scope = { shape: "circle", cx: 0.5, cy: 0.5, r: 0.2, lensId: "camelot" };
    m.scopePositions = new Map([["a.mp3", { x: 0.6, y: 0.5 }]]);
    expect(cv.worldPosForTrack(m.trackByPath("a.mp3")!)).toEqual({
      wx: 0.6,
      wy: 0.5,
    });
    // A from-less animation entry is just the position, same as before.
    cv.animPositions = new Map([["a.mp3", { x: 0.65, y: 0.55 }]]);
    expect(cv.worldPosForTrack(m.trackByPath("a.mp3")!)).toEqual({
      wx: 0.65,
      wy: 0.55,
    });
    expect(ts({ wx: 0.65, wy: 0.55 }).depth).toBeCloseTo(0.05 + 0.95 * 0.5, 8);
  });
});

// ─── Sphere-scope frosted glass ─────────────────────────────

describe("CanvasView sphere scope frosted glass", () => {
  type Ev =
    | { type: "drawImage"; img: unknown }
    | { type: "fill"; style: string; alpha: number }
    | { type: "arc"; x: number; y: number; r: number }
    | { type: "clip" }
    | { type: "filter"; value: string };
  let log: Ev[];
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  /**
   * A 2-D context stand-in that logs every drawImage / fill / arc / clip /
   * filter call. With no *filter* the fake cannot blur (an unknown property
   * reads back as a function, so the glass falls back to a flat tint); pass
   * `"none"` for a context that does support the canvas filter.
   */
  function makeCtx(filter?: string): {
    ctx: CanvasRenderingContext2D;
    log: Ev[];
  } {
    const log: Ev[] = [];
    let currentAlpha = 1;
    // Gradients stringify to their kind, so the fill log names the paint source.
    const gradient = (kind: string) => ({
      addColorStop: () => undefined,
      toString: () => kind,
    });
    const target: Record<string, unknown> = {
      measureText: () => ({ width: 10 }),
      ...(filter !== undefined ? { filter } : {}),
      drawImage: (img: unknown) => {
        log.push({ type: "drawImage", img });
      },
      createRadialGradient: () => gradient("radial"),
      createLinearGradient: () => gradient("linear"),
      fill: () => {
        log.push({
          type: "fill",
          style: String(target.fillStyle),
          alpha: currentAlpha,
        });
      },
      arc: (x: number, y: number, r: number) => {
        log.push({ type: "arc", x, y, r });
      },
      clip: () => {
        log.push({ type: "clip" });
      },
    };
    const ctx = new Proxy(target, {
      get(t, prop: string) {
        if (prop in t) return t[prop];
        return () => undefined;
      },
      set(t, prop: string, value) {
        if (prop === "globalAlpha") currentAlpha = value as number;
        if (prop === "filter") log.push({ type: "filter", value: String(value) });
        t[prop] = value;
        return true;
      },
    });
    return { ctx: ctx as unknown as CanvasRenderingContext2D, log };
  }

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    const fake = makeCtx();
    log = fake.log;
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      fake.ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  /**
   * A 3-D canvas with a sphere scope at the cube centre (projected circle
   * 400, 200, r 80 on the 800×400 viewport) and three tracks: a member laid
   * out by the scope lens, a non-member projecting to the circle centre behind
   * the sphere (inside the circle), and a non-member outside the circle.
   */
  function makeCanvas(): {
    cv: CanvasView;
    points: {
      supported: true;
      render: ReturnType<typeof vi.fn>;
      canvas: Record<string, never>;
    };
    glow: {
      render: ReturnType<typeof vi.fn>;
      canvas: { style: { visibility: string } };
    };
  } {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "member.mp3" }),
      makeTrack({ path: "inside.mp3" }),
      makeTrack({ path: "outside.mp3" }),
    ]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 1;
    // Head-on orbit so the world positions map to fixed screen positions.
    m.view3d.yaw = 0;
    m.view3d.pitch = 0;
    m.embeddingPositions = new Map([
      ["member.mp3", { x: 0.5, y: 0.5, z: 0.5 }],
      ["inside.mp3", { x: 0.5, y: 0.5, z: 0.1 }],
      ["outside.mp3", { x: 0.8, y: 0.5, z: 0.5 }],
    ]);
    m.scope = {
      shape: "sphere",
      cx: 0.5,
      cy: 0.5,
      cz: 0.5,
      r: 0.25,
      lensId: "clap",
    };
    // The scope lens places the member on the billboarded disc; the others are
    // non-members at their outer positions.
    m.scopePositions = new Map([
      ["member.mp3", { x: 0.55, y: 0.45, billboard: { cx: 0.5, cy: 0.5, cz: 0.5 } }],
    ]);
    const cv = new CanvasView(m);
    const glow = { render: vi.fn(), canvas: { style: { visibility: "" } } };
    const points = { supported: true as const, render: vi.fn(), canvas: {} };
    (cv as unknown as { glow: typeof glow; points: typeof points }).glow = glow;
    (cv as unknown as { glow: typeof glow; points: typeof points }).points =
      points;
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    return { cv, points, glow };
  }

  // Screen geometry: the member billboards a hair inside (416, 216) — pulled
  // SCOPE_SAFE_ZONE_PX toward the disc centre — inside.mp3 sits at the circle
  // centre (400, 200), outside.mp3 at (496, 200).
  const memberAt = (cv: CanvasView, specs: PointSpec[]) => {
    const p = trackScreen(cv)({
      wx: 0.55,
      wy: 0.45,
      billboard: { cx: 0.5, cy: 0.5, cz: 0.5 },
    });
    return specs.find((s) => Math.hypot(s.x - p.sx, s.y - p.sy) < 1);
  };

  it("pushes a covered non-member clear of the disc, ghosted and unhittable", () => {
    const { cv, points } = makeCanvas();
    cv.draw();
    // inside.mp3 projects at the circle centre: it is thrown out to the reach
    // radius, fully ghosted — never inside the outline, never hittable.
    expect(cv.positions.find((p) => p.idx === 1)).toBeUndefined();
    const all = points.render.mock.calls.flatMap(
      (call) => call[0] as PointSpec[],
    );
    // At the exact centre the fixed +x direction puts it on the +x rim band.
    const pushed = all.find(
      (s) =>
        Math.abs(s.x - 400 - 80 * (1 + WORMHOLE_BAND)) < 1 &&
        Math.abs(s.y - 200) < 1,
    );
    expect(pushed).toBeDefined();
    // Fully ghosted, and this point also sits in the fog window, so the two fades
    // stack: it is a faint silhouette just outside the rim.
    expect(pushed!.alpha).toBeLessThan(0.15);

    // The same track is still drawn at its raw projection with no scope — though
    // it sits in the fog band, so it stays un-hittable… (the member shares that
    // screen point but sits at the centre plane, unfogged). It renders in the
    // blurred fog layer, so search every pass of this frame.
    cv.model.scope = null;
    points.render.mockClear();
    cv.draw();
    expect(cv.positions.find((p) => p.idx === 1)).toBeUndefined();
    const fogged = points.render.mock.calls
      .flatMap((call) => call[0] as PointSpec[])
      .find((s) => Math.hypot(s.x - 400, s.y - 200) < 1 && s.alpha < 0.5);
    expect(fogged).toBeDefined();

    // …and with the sphere scope kept but the 3-D view off it is flat again, so
    // no fog: it is drawn and hittable at its raw position.
    cv.model.scope = {
      shape: "sphere",
      cx: 0.5,
      cy: 0.5,
      cz: 0.5,
      r: 0.25,
      lensId: "clap",
    };
    cv.model.view3d.on = false;
    cv.model.view3dBlend = 0;
    cv.draw();
    const pos = cv.positions.find((p) => p.idx === 1);
    expect(pos).toBeDefined();
    expect(pos!.sx).toBeCloseTo(400, 3);
    expect(pos!.sy).toBeCloseTo(200, 3);
  });

  it("routes the fog, the outer field and the members to their own passes", () => {
    const { cv, points } = makeCanvas();
    cv.draw();
    // fog (the deep non-member) → outer field → scope members.
    expect(points.render).toHaveBeenCalledTimes(3);
    const [fog] = points.render.mock.calls[0] as [PointSpec[], boolean];
    const [outer] = points.render.mock.calls[1] as [PointSpec[], boolean];
    const [inner] = points.render.mock.calls[2] as [PointSpec[], boolean];
    // inside.mp3's ghost is deep enough to be background fog, so it is the only
    // splat in the blurred layer; outside.mp3 (496, 200) keeps the outer field
    // and the member's spec goes to the second pass only.
    expect(fog).toHaveLength(1);
    expect(outer.find((s) => Math.hypot(s.x - 496, s.y - 200) < 1)).toBeDefined();
    expect(memberAt(cv, outer)).toBeUndefined();
    expect(memberAt(cv, inner)).toBeDefined();
    // The member and the outside non-member stay hittable.
    expect(cv.positions.map((p) => p.idx)).toEqual([0, 2]);
  });

  it("blits the fog, outer points, the frosted glass, then the member points", () => {
    const { cv, points, glow } = makeCanvas();
    cv.draw();
    // The composition order: fog → outer points → glass → member points. With no
    // halo active there is no glow blit (it skips the full-canvas copy).
    const blits = log.filter(
      (e): e is Extract<Ev, { type: "drawImage" }> => e.type === "drawImage",
    );
    const glassFill = log.find(
      (e) => e.type === "fill" && e.style === cssToken("--canvas-map-bg"),
    ) as Extract<Ev, { type: "fill" }>;
    expect(blits).toHaveLength(3);
    expect(log.indexOf(glassFill)).toBeGreaterThan(log.indexOf(blits[1]));
    expect(log.indexOf(glassFill)).toBeLessThan(log.indexOf(blits[2]));
    // Fog, outer points and member points all go through the point canvas; no
    // empty glow blit is layered over them.
    expect(blits[0].img).toBe(points.canvas);
    expect(blits[1].img).toBe(points.canvas);
    expect(blits[2].img).toBe(points.canvas);
    expect(blits.some((b) => b.img === glow.canvas)).toBe(false);
    // The glass is a clip of the projected circle, tinted with the map
    // background, between the outer and the member blits.
    const clipIdx = log.findIndex((e) => e.type === "clip");
    expect(clipIdx).toBeGreaterThan(log.indexOf(blits[1]));
    expect(clipIdx).toBeLessThan(log.indexOf(blits[2]));
    const glassArc = log.find(
      (e) => e.type === "arc" && Math.abs(e.r - 80) < 1,
    ) as Extract<Ev, { type: "arc" }>;
    expect(glassArc.x).toBeCloseTo(400, 5);
    expect(glassArc.y).toBeCloseTo(200, 5);
    // The fake context cannot blur (no `filter`), so the tint alone hides more —
    // and there is no canvas self-copy to blur with.
    expect(glassFill.alpha).toBe(GLASS_TINT_FLAT);
    expect(
      log.some((e) => e.type === "drawImage" && e.img === cv.$canvas),
    ).toBe(false);
  });

  it("paints the spheriness cues on the glass: reflection, then the sun glint", () => {
    const { cv } = makeCanvas();
    cv.draw();
    const fills = log.filter(
      (e): e is Extract<Ev, { type: "fill" }> => e.type === "fill",
    );
    const tintAt = fills.findIndex((f) => f.style === cssToken("--canvas-map-bg"));
    const skyAt = fills.findIndex((f) => f.style === "linear");
    const glintAt = fills.findIndex((f) => f.style === "radial");
    expect(tintAt).toBeGreaterThan(-1);
    // Both cues go over the tint, the reflection first so the glint reads on top,
    // and each paints once.
    expect(skyAt).toBeGreaterThan(tintAt);
    expect(glintAt).toBeGreaterThan(skyAt);
    expect(fills.filter((f) => f.style === "radial")).toHaveLength(1);
  });

  it("skips the glass self-blur while a sphere resize gesture is active", () => {
    const fake = makeCtx("none");
    const prev = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      fake.ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
    const { cv } = makeCanvas();
    cv.model.scopeResizing = true;
    cv.draw();
    HTMLCanvasElement.prototype.getContext = prev;
    expect(
      fake.log.some((e) => e.type === "drawImage" && e.img === cv.$canvas),
    ).toBe(false);
    const glassFill = fake.log.find(
      (e) => e.type === "fill" && e.style === cssToken("--canvas-map-bg"),
    ) as Extract<Ev, { type: "fill" }>;
    expect(glassFill.alpha).toBe(GLASS_TINT_FLAT);
  });

  it("self-copies the canvas under the clip and blurs it when ctx.filter is a string", () => {
    const fake = makeCtx("none");
    const prev = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      fake.ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
    const { cv, points } = makeCanvas();
    cv.draw();
    HTMLCanvasElement.prototype.getContext = prev;
    // The self-copy of the view canvas happens between the outer and member
    // metaball blits, clipped to the circle.
    const selfCopy = fake.log.find(
      (e) => e.type === "drawImage" && e.img === cv.$canvas,
    );
    expect(selfCopy).toBeDefined();
    const outerIdx = fake.log.findIndex(
      (e) => e.type === "drawImage" && e.img === points.canvas,
    );
    let memberIdx = -1;
    for (let i = fake.log.length - 1; i >= 0; i--) {
      const e = fake.log[i];
      if (e.type === "drawImage" && e.img === points.canvas) {
        memberIdx = i;
        break;
      }
    }
    const copyIdx = fake.log.indexOf(selfCopy!);
    expect(copyIdx).toBeGreaterThan(outerIdx);
    expect(copyIdx).toBeLessThan(memberIdx);
    // The blur filter is set before the copy and reset to "none" after.
    const blurAt = fake.log.findIndex(
      (e) => e.type === "filter" && e.value === "blur(7px)",
    );
    const noneAt = fake.log.findIndex(
      (e) => e.type === "filter" && e.value === "none",
    );
    expect(blurAt).toBeGreaterThan(-1);
    expect(noneAt).toBeGreaterThan(blurAt);
    // With the blur softening the disc, the tint can be lighter.
    const glassFill = fake.log.find(
      (e) => e.type === "fill" && e.style === cssToken("--canvas-map-bg"),
    ) as Extract<Ev, { type: "fill" }>;
    expect(glassFill.alpha).toBe(GLASS_TINT);
  });

  it("draws no glass pass without a sphere scope, for no scope and for a circle scope", () => {
    const { cv, points } = makeCanvas();
    cv.model.scope = null;
    cv.draw();
    // Fog layer + sharp field, and no member pass.
    expect(points.render).toHaveBeenCalledTimes(2);
    // No glass, so no tint fill anywhere in the frame.
    expect(log.some((e) => e.type === "fill" && e.style === cssToken("--canvas-map-bg"))).toBe(
      false,
    );

    // A circle scope adds no glass pass either — the glass is a sphere-only
    // behaviour, even while the 3-D view is still armed.
    points.render.mockClear();
    log.length = 0;
    cv.model.scope = {
      shape: "circle",
      cx: 0.5,
      cy: 0.5,
      r: 0.25,
      lensId: "camelot",
    };
    cv.draw();
    // One pass: a circle scope hides the only fogged track (its outer position
    // is inside the region), so there is no DoF layer and no member pass.
    expect(points.render).toHaveBeenCalledTimes(1);
    expect(log.some((e) => e.type === "fill" && e.style === cssToken("--canvas-map-bg"))).toBe(
      false,
    );
  });

  it("moves a non-member's search-field glow out of the disc and keeps a member's", () => {
    const { cv } = makeCanvas();
    cv.searchField = [
      { path: "member.mp3", score: 0.5 },
      { path: "inside.mp3", score: 0.5 },
      { path: "outside.mp3", score: 0.5 },
    ];
    cv.searchActive = true;
    cv.draw();
    const pts = cv.collectSearchGlowPoints();
    // inside.mp3 projects at the circle centre: its glow follows the dot out to
    // the rim band instead of bleeding under the glass; the member and the
    // outside landmark keep theirs.
    expect(pts).toHaveLength(3);
    expect(pts.find((p) => Math.hypot(p.x - 400, p.y - 200) < 1)).toBeUndefined();
    expect(
      pts.find(
        (p) => Math.hypot(p.x - 400 - 80 * (1 + WORMHOLE_BAND), p.y - 200) < 1,
      ),
    ).toBeDefined();
    expect(memberAt(cv, pts)).toBeDefined();
    expect(pts.find((p) => Math.hypot(p.x - 496, p.y - 200) < 1)).toBeDefined();
  });

  it("reads the map background from the canvas design token", () => {
    const bg = (cv: CanvasView) =>
      (cv as unknown as { mapBackground(): string }).mapBackground.bind(cv);
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    const cv = new CanvasView(m);
    expect(bg(cv)()).toBe(cssToken("--canvas-map-bg"));
    // The token resolves from the theme, not a hard-coded colour.
    expect(cssToken("--canvas-map-bg")).toMatch(/^#[0-9a-f]{6}$/i);
  });
});

// ─── 3-D scope picking ────────────────────────────────────────

describe("CanvasView scope picking", () => {
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      makeFakeCtx().ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  /** A 3-D canvas whose dots are well separated on screen. */
  function make3d(): CanvasView {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 1;
    // Head-on camera so the unproject lands on the z = 0.5 centre plane.
    m.view3d.yaw = 0;
    m.view3d.pitch = 0;
    m.embeddingPositions = new Map([
      ["a.mp3", { x: 0.3, y: 0.3, z: 0.8 }],
      ["b.mp3", { x: 0.6, y: 0.4, z: 0.2 }],
      ["c.mp3", { x: 0.5, y: 0.7, z: 0.5 }],
    ]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    cv.draw();
    return cv;
  }

  it("snaps to the nearest on-screen dot within 20 px and returns its cube position", () => {
    const cv = make3d();
    const pos = cv.positions.find((p) => p.idx === 0)!;
    const picked = cv.pickCursorWorld3D(pos.sx + 5, pos.sy - 5);
    expect(picked.snapped).toBe(true);
    // The cube position — membership is orbit-invariant — not the view frame.
    expect(picked.wx).toBeCloseTo(0.3, 8);
    expect(picked.wy).toBeCloseTo(0.3, 8);
    expect(picked.wz).toBeCloseTo(0.8, 8);
  });

  it("prefers the front-most among dots within 2 px of each other", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "back.mp3" }),
      makeTrack({ path: "front.mp3" }),
    ]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 1;
    m.embeddingPositions = new Map([
      ["back.mp3", { x: 0.3, y: 0.3, z: 0.2 }],
      ["front.mp3", { x: 0.31, y: 0.3, z: 0.9 }],
    ]);
    const cv = new CanvasView(m);
    cv.positions = [
      { idx: 0, sx: 100, sy: 100, depth: 0.2 },
      { idx: 1, sx: 101, sy: 100, depth: 0.9 },
    ];
    const picked = cv.pickCursorWorld3D(100, 100);
    expect(picked.snapped).toBe(true);
    expect(picked.wx).toBeCloseTo(0.31, 8);
    expect(picked.wz).toBeCloseTo(0.9, 8);
  });

  it("unprojects onto the cube-centre plane when no dot is near", () => {
    const cv = make3d();
    const picked = cv.pickCursorWorld3D(700, 350);
    expect(picked.snapped).toBe(false);
    expect(picked.wz).toBeCloseTo(0.5, 8);
    // Round-trips: projecting the pick back lands on the cursor.
    const back = trackScreen(cv)({
      wx: picked.wx,
      wy: picked.wy,
      wz: picked.wz,
    });
    expect(back.sx).toBeCloseTo(700, 6);
    expect(back.sy).toBeCloseTo(350, 6);
  });

  it("round-trips with _trackScreen under a rotated camera", () => {
    const cv = make3d();
    cv.model.view3d.yaw = 0.5;
    cv.model.view3d.pitch = 0.3;
    cv.draw();
    const picked = cv.pickCursorWorld3D(300, 120);
    expect(picked.snapped).toBe(false);
    const back = trackScreen(cv)({
      wx: picked.wx,
      wy: picked.wy,
      wz: picked.wz,
    });
    expect(back.sx).toBeCloseTo(300, 6);
    expect(back.sy).toBeCloseTo(120, 6);
  });

  it("inverts the projection scale for worldRadiusForPx at the centre plane", () => {
    const cv = make3d();
    // At the cube-centre plane the perspective scale is 1, so the world radius
    // is px per world unit (320 px across the unit square at zoom 1).
    const r = cv.worldRadiusForPx(0.5, 0.5, 0.5, 14);
    expect(r).toBeCloseTo(14 / 320, 8);
    // A sphere of that radius projects back to a 14 px screen circle.
    cv.model.scope = {
      shape: "sphere",
      cx: 0.5,
      cy: 0.5,
      cz: 0.5,
      r,
      lensId: "camelot",
    };
    expect(cv.scopeScreenCircle()!.r).toBeCloseTo(14, 3);
  });

  it("accounts for perspective at an off-centre depth", () => {
    const cv = make3d();
    cv.model.view3d.yaw = 0.5;
    cv.model.view3d.pitch = 0.3;
    const cz = 1; // rotated depth +0.5 → perspective scale > 1
    const ts = trackScreen(cv);
    const c = ts({ wx: 0.5, wy: 0.5, wz: cz });
    expect(c.scale).not.toBe(1);
    const r = cv.worldRadiusForPx(0.5, 0.5, cz, 14);
    cv.model.scope = {
      shape: "sphere",
      cx: 0.5,
      cy: 0.5,
      cz,
      r,
      lensId: "camelot",
    };
    expect(cv.scopeScreenCircle()!.r).toBeCloseTo(14, 3);
  });

  it("projects the sphere centre to the screen circle and returns null for circle/box", () => {
    const cv = make3d();
    cv.model.scope = {
      shape: "sphere",
      cx: 0.4,
      cy: 0.6,
      cz: 0.8,
      r: 0.12,
      lensId: "camelot",
    };
    const circle = cv.scopeScreenCircle();
    expect(circle).not.toBeNull();
    const c = trackScreen(cv)({ wx: 0.4, wy: 0.6, wz: 0.8 });
    expect(circle!.cx).toBeCloseTo(c.sx, 5);
    expect(circle!.cy).toBeCloseTo(c.sy, 5);
    cv.model.scope = {
      shape: "circle",
      cx: 0.5,
      cy: 0.5,
      r: 0.1,
      lensId: "camelot",
    };
    expect(cv.scopeScreenCircle()).toBeNull();
    cv.model.scope = {
      shape: "box",
      cx: 0.5,
      cy: 0.5,
      r: 0.1,
      rx: 0.1,
      ry: 0.05,
      lensId: "camelot",
    };
    expect(cv.scopeScreenCircle()).toBeNull();
  });
});

// ─── Loading indicators (stacked) ─────────────────────────────

describe("CanvasView loading indicators", () => {
  let texts: string[];
  let arcs: { a0: number; a1: number }[];
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    texts = [];
    arcs = [];
    const target: Record<string, unknown> = {
      measureText: () => ({ width: 10 }),
      fillText: (t: string) => {
        texts.push(t);
      },
      arc: (_x: number, _y: number, _r: number, a0: number, a1: number) => {
        arcs.push({ a0, a1 });
      },
      roundRect: () => undefined,
    };
    const ctx = new Proxy(target, {
      get(t, prop: string) {
        if (prop in t) return t[prop];
        return () => undefined;
      },
      set(t, prop: string, value) {
        t[prop] = value;
        return true;
      },
    });
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  function kind(over: Partial<QueueKindStatus> = {}): QueueKindStatus {
    return {
      label: "MAEST embeddings",
      pending: 0,
      running: 1,
      done: 0,
      failed: 0,
      total: 10,
      finished: 1,
      outstanding: 1,
      ...over,
    };
  }

  function makeCanvas(): CanvasView {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.lensId = "clap";
    m.embeddingPositions = new Map([["a.mp3", { x: 0.5, y: 0.5 }]]);
    return new CanvasView(m);
  }

  it("stacks the layout wait under the analysis progress", () => {
    const cv = makeCanvas();
    const m = cv.model;
    m.queueStatus = {
      kinds: { maest: kind() },
      order: ["maest"],
      outstanding: 1,
      total: 10,
      finished: 1,
      active: true,
      epoch: 1,
    } satisfies QueueStatus;
    m.projectionPending = true;
    m.layoutProgress = { phase: "layout", done: 0, total: 0 };
    cv.draw();
    expect(texts.some((t) => t.includes("MAEST embeddings"))).toBe(true);
    expect(texts.some((t) => t.includes("Loading Timbre"))).toBe(true);
  });

  it("draws a rotating throbber while the layout is in flight", () => {
    const cv = makeCanvas();
    cv.model.projectionPending = true;
    cv.model.layoutProgress = { phase: "layout", done: 0, total: 0 };
    cv.draw();
    // A full ring plus a partial highlight arc.
    expect(arcs.some((a) => a.a1 - a.a0 < Math.PI * 2 - 1e-6)).toBe(true);
  });

  it("hides the layout wait once positions are ready", () => {
    const cv = makeCanvas();
    cv.model.embeddingsReady = true;
    cv.draw();
    expect(texts.some((t) => t.includes("Loading"))).toBe(false);
  });
});

// ─── Hovered-row info card ───────────────────────────────────

describe("CanvasView hovered-row info card", () => {
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      makeFakeCtx().ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  function makeCanvas(): CanvasView {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3", title: "Song", artist: "A" })]);
    m.lensId = "clap";
    m.embeddingPositions = new Map([["a.mp3", { x: 0.5, y: 0.5 }]]);
    return new CanvasView(m);
  }

  it("shows the info card for a hovered search-result track", () => {
    const cv = makeCanvas();
    cv.hoveredPath = "a.mp3";
    cv.draw();
    expect(cv.$tip.classList.contains("hidden")).toBe(false);
    expect(cv.$tip.textContent).toContain("Song");
  });

  function sizeView(cv: CanvasView, w = 200, h = 80): void {
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800, configurable: true });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 600, configurable: true });
    Object.defineProperty(cv.$tip, "offsetWidth", { value: w, configurable: true });
    Object.defineProperty(cv.$tip, "offsetHeight", { value: h, configurable: true });
  }

  function tipXY(el: HTMLElement): [number, number] {
    const m = /translate3d\((-?[\d.]+)px, (-?[\d.]+)px/.exec(el.style.transform)!;
    return [Number(m[1]), Number(m[2])];
  }

  it("anchors the hover card above its dot, centred horizontally", () => {
    const cv = makeCanvas();
    sizeView(cv, 200, 80);
    cv.hoveredIdx = 0;
    cv.draw();
    const dot = cv.positions.find((p) => p.idx === 0)!;
    const [tx, ty] = tipXY(cv.$tip);
    expect(Math.abs(tx + 100 - dot.sx)).toBeLessThanOrEqual(1);
    expect(ty + 80).toBeLessThanOrEqual(dot.sy);
  });

  it("sticks an off-screen dot's card to the canvas edge in its direction", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3", title: "Song" })]);
    m.lensId = "clap";
    m.embeddingPositions = new Map([["a.mp3", { x: 5, y: 5 }]]);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="tooltip hidden"></div>';
    const cv = new CanvasView(m);
    sizeView(cv, 200, 80);
    cv.hoveredPath = "a.mp3";
    cv.draw();
    const [tx, ty] = tipXY(cv.$tip);
    expect(tx).toBe(800 - 4 - 200);
    expect(ty).toBe(4);
  });

  it("renders title, artist, colour-mode categories and seekbar in the hover preview", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({
        path: "a.mp3",
        title: "Song",
        artist: "Artist",
        folder: "House",
        bpm: 128,
        musical_key: "Am",
        audio_features: {
          tempo: 0.5,
          key: 0.3,
          mode: 1,
          energy: 0.75,
          danceability: 0.6,
        },
      }),
    ]);
    m.clusterAssignments = new Map([["a.mp3", 3]]);
    m.clusterNames = new Map([[3, "Techno"]]);
    m.lensId = "clap";
    m.embeddingPositions = new Map([["a.mp3", { x: 0.5, y: 0.5 }]]);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="tooltip hidden"></div>';
    const cv = new CanvasView(m);
    cv.hoveredIdx = 0;
    cv.draw();
    expect(cv.$tip.querySelector(".tt-title")?.textContent).toBe("Song");
    expect(cv.$tip.querySelector(".tt-artist")?.textContent).toBe("Artist");
    expect(cv.$tip.querySelector(".tt-seek")).not.toBeNull();
    expect(
      [...cv.$tip.querySelectorAll(".tt-cat-col-meta .chip-value")].map(
        (v) => v.textContent,
      ),
    ).toEqual(["128 BPM", "Am"]);
    expect(
      [...cv.$tip.querySelectorAll(".tt-cat-col-folders .chip-value")].map(
        (v) => v.textContent,
      ),
    ).toEqual(["House", "Techno"]);
    // Rich inspector content is gone from the hover preview.
    expect(cv.$tip.querySelector(".tt-genres")).toBeNull();
    expect(cv.$tip.querySelector(".tt-stat")).toBeNull();
    expect(cv.$tip.querySelector(".tt-inspect")).toBeNull();
  });

  it("hides the card when no row or dot is hovered", () => {
    const cv = makeCanvas();
    cv.draw();
    expect(cv.$tip.classList.contains("hidden")).toBe(true);
  });

  it("does not hide the card when a between-frames refresh has no anchor yet", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3", title: "One" }),
      makeTrack({ path: "b.mp3", title: "Two" }),
    ]);
    m.lensId = "clap";
    m.embeddingPositions = new Map([
      ["a.mp3", { x: 0.4, y: 0.5 }],
      ["b.mp3", { x: 0.6, y: 0.5 }],
    ]);
    const cv = new CanvasView(m);
    cv.hoveredIdx = 0;
    cv.draw();
    expect(cv.$tip.classList.contains("hidden")).toBe(false);
    expect(cv.$tip.textContent).toContain("One");

    // Hover moved to b.mp3 but the scheduled draw has not run; refreshTooltip
    // fires synchronously from hover-preview start. Keep the card mounted.
    cv.hoveredIdx = 1;
    cv.refreshTooltip();
    expect(cv.$tip.classList.contains("hidden")).toBe(false);

    cv.draw();
    expect(cv.$tip.textContent).toContain("Two");
  });

  it("keeps the card up briefly across a gap between dots", () => {
    const cv = makeCanvas();
    cv.hoveredIdx = 0;
    cv.draw();
    expect(cv.$tip.classList.contains("hidden")).toBe(false);
    cv.hoveredIdx = -1;
    cv.draw();
    // Grace period: still mounted; clearHover hides immediately on leave.
    expect(cv.$tip.classList.contains("hidden")).toBe(false);
    cv.clearHover();
    expect(cv.$tip.classList.contains("hidden")).toBe(true);
  });
});

describe("nearestInBlob", () => {
  const at = (idx: number, sx: number, sy: number): DotPosition => ({
    idx,
    sx,
    sy,
    depth: 1,
  });

  function grid(points: DotPosition[]): Map<string, DotPosition[]> {
    const g = new Map<string, DotPosition[]>();
    for (const p of points) {
      const key = `${Math.round(p.sx / 24)},${Math.round(p.sy / 24)}`;
      const cell = g.get(key);
      if (cell) cell.push(p);
      else g.set(key, [p]);
    }
    return g;
  }

  it("picks the nearest member when the cursor sits in a blob", () => {
    const g = grid([at(0, 100, 100), at(1, 110, 100), at(2, 100, 110)]);
    // 30 px from the cluster, still inside the 3×3 cell reach.
    expect(nearestInBlob(g, 130, 100)).toBe(1);
  });

  it("returns nothing for a lone dot's cell", () => {
    const g = grid([at(0, 100, 100)]);
    expect(nearestInBlob(g, 130, 100)).toBe(-1);
  });

  it("returns nothing when no cell is near the cursor", () => {
    const g = grid([at(0, 100, 100), at(1, 110, 100)]);
    expect(nearestInBlob(g, 400, 400)).toBe(-1);
  });
});

describe("CanvasView track colour modes", () => {
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    const fake = makeFakeCtx();
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      fake.ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  function view(track: Track): CanvasView {
    const m = new Model();
    m.setAllTracks([track]);
    return new CanvasView(m);
  }

  it("colours by tempo and key from cached features", () => {
    const t = makeTrack({
      path: "a.mp3",
      audio_features: {
        tempo: 0.5,
        key: 0.25,
        mode: 1,
        energy: 0.5,
        danceability: 0.5,
      },
    });
    const cv = view(t);
    cv.model.colorMode = "tempo";
    expect(cv.trackColor(t)).toBe(tempoColor(0.5));
    cv.model.colorMode = "key";
    expect(cv.trackColor(t)).toBe(keyColor(0.25, 1));
  });

  it("falls back to the folder colour when the feature is missing", () => {
    const t = makeTrack({ path: "a.mp3", folder: "House" });
    const cv = view(t);
    cv.model.colorMode = "tempo";
    expect(cv.trackColor(t)).toBe(dirColor("House"));
    cv.model.colorMode = "key";
    expect(cv.trackColor(t)).toBe(dirColor("House"));
  });

  it("colours by cluster when assignments exist", () => {
    const t = makeTrack({ path: "a.mp3", folder: "House" });
    const cv = view(t);
    cv.model.colorMode = "cluster";
    cv.model.clusterAssignments = new Map([["a.mp3", 4]]);
    expect(cv.trackColor(t)).toBe(clusterColor(4));
  });

  it("accepts an explicit colour mode for the selection bloom", () => {
    const t = makeTrack({ path: "a.mp3", folder: "House" });
    const cv = view(t);
    cv.model.clusterAssignments = new Map([["a.mp3", 4]]);
    cv.model.colorMode = "folder";
    expect(cv.trackColor(t, "cluster")).toBe(clusterColor(4));
  });

  it("colours by the head's predicted folder, gated by confidence", () => {
    const t = makeTrack({ path: "a.mp3", folder: "House" });
    const cv = view(t);
    cv.model.colorMode = "head";
    cv.model.folderPredictions = new Map([["a.mp3", "Root/Techno"]]);
    // Confident (default): a weak match is grey, not its own folder colour.
    cv.model.folderPredictionMatches = new Set();
    expect(cv.trackColor(t)).toBe(CONFIDENT_MISS_COLOR);
    // A confident match takes the predicted folder's colour.
    cv.model.folderPredictionMatches = new Set(["a.mp3"]);
    expect(cv.trackColor(t)).toBe(dirColor("Root/Techno"));
    // "All nearest" drops the gate, so the prediction wins regardless.
    cv.model.headColorConfident = false;
    cv.model.folderPredictionMatches = new Set();
    expect(cv.trackColor(t)).toBe(dirColor("Root/Techno"));
  });

  it("greys only a track the head has no prediction for", () => {
    const t = makeTrack({ path: "a.mp3", folder: "House" });
    const cv = view(t);
    cv.model.colorMode = "head";
    cv.model.folderPredictions = new Map();
    cv.model.folderPredictionMatches = new Set();
    expect(cv.trackColor(t)).toBe(CONFIDENT_MISS_COLOR);
    cv.model.headColorConfident = false;
    expect(cv.trackColor(t)).toBe(CONFIDENT_MISS_COLOR);

    // A prediction equal to the current folder still takes that folder's colour.
    cv.model.folderPredictions = new Map([["a.mp3", "House"]]);
    cv.model.folderPredictionMatches = new Set(["a.mp3"]);
    expect(cv.trackColor(t)).toBe(dirColor("House"));
  });
});

describe("CanvasView top tabbers", () => {
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    const fake = makeFakeCtx();
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      fake.ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("draws the lens and colour tabbers and hit-tests both", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });

    cv.draw();

    expect(cv.lensTabs.length).toBeGreaterThan(0);
    expect(cv.colorTabs.length).toBeGreaterThan(0);
    // The lens tabber is the top row, the colour tabber sits below it.
    expect(cv.lensTabs[0].y1).toBeLessThan(cv.colorTabs[0].y0);
    const lens = cv.lensTabs[0];
    const lensCx = (lens.x0 + lens.x1) / 2;
    expect(cv.topLensTabAt(lensCx, (lens.y0 + lens.y1) / 2)).toBe(lens.id);
    const color = cv.colorTabs[2];
    const colorCx = (color.x0 + color.x1) / 2;
    expect(cv.topColorTabAt(colorCx, (color.y0 + color.y1) / 2)).toBe(color.id);
    // The gap between the two rows belongs to neither.
    const gap = (cv.lensTabs[0].y1 + cv.colorTabs[0].y0) / 2;
    expect(cv.topLensTabAt(lensCx, gap)).toBeNull();
    expect(cv.topColorTabAt(lensCx, gap)).toBeNull();
  });

  it("draws the saved-view preset row with a save tab and hit-tests it", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.lensId = "timbre";
    const preset = m.addLensPreset("My view");
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });

    cv.draw();

    expect(cv.presetTabs.map((t) => t.id)).toEqual([
      preset.id,
      LENS_PRESET_SAVE_TAB,
    ]);
    expect(cv.colorTabs[0].y1).toBeLessThan(cv.presetTabs[0].y0);
    const saved = cv.presetTabs[0];
    expect(
      cv.topPresetTabAt((saved.x0 + saved.x1) / 2, (saved.y0 + saved.y1) / 2),
    ).toBe(preset.id);
    const save = cv.presetTabs[1];
    expect(
      cv.topPresetTabAt((save.x0 + save.x1) / 2, (save.y0 + save.y1) / 2),
    ).toBe(LENS_PRESET_SAVE_TAB);
    expect(cv.tabTitleAt(save.x0 + 1, save.y0 + 1)).toContain("Save view");
  });

  it("draws the 3-D toggle tab right of the lens row and hit-tests it", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });

    cv.draw();

    expect(cv.viewTabs).toHaveLength(1);
    const tab = cv.viewTabs[0];
    expect(tab.id).toBe("3d");
    const lastLens = cv.lensTabs[cv.lensTabs.length - 1];
    // Just right of the last lens tab, on the lens row.
    expect(tab.x0).toBeGreaterThan(lastLens.x1);
    expect(tab.y0).toBe(lastLens.y0);
    const cx = (tab.x0 + tab.x1) / 2;
    const cy = (tab.y0 + tab.y1) / 2;
    expect(cv.topViewTabAt(cx, cy)).toBe("3d");
    expect(cv.topViewTabAt(cx + 50, cy)).toBeNull();
  });

  it("highlights the 3-D tab while the orbit is armed", () => {
    const activeFill = cssToken("--canvas-tab-bg-active");
    const fills: string[] = [];
    const target: Record<string, unknown> = { measureText: () => ({ width: 10 }) };
    const ctx = new Proxy(target, {
      get(t, prop: string) {
        if (prop === "fill") return () => fills.push(String(t.fillStyle));
        if (prop in t) return t[prop];
        return () => undefined;
      },
      set(t, prop: string, value) {
        t[prop] = value;
        return true;
      },
    });
    const origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;

    const m = new Model();
    m.lensId = "combined";
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.embeddingPositions = new Map([["a.mp3", { x: 0.5, y: 0.5 }]]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    cv.model.view3d.on = true;
    cv.draw();
    // Active fills: the active lens tab, the active colour tab, and the armed
    // 3-D toggle.
    expect(fills.filter((f) => f === activeFill)).toHaveLength(3);

    // Disarming the orbit leaves only the lens and colour tabs highlighted.
    fills.length = 0;
    cv.model.view3d.on = false;
    cv.draw();
    expect(fills.filter((f) => f === activeFill)).toHaveLength(2);

    HTMLCanvasElement.prototype.getContext = origGetContext;
  });

  it("centres the tab rows in the map area beside an overlaying sidebar", () => {
    document.body.innerHTML =
      '<aside id="sidebar"></aside><canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    const sidebar = document.getElementById("sidebar")!;
    sidebar.getBoundingClientRect = () =>
      ({ top: 0, bottom: 400, left: 0, right: 280, width: 280, height: 400 }) as DOMRect;
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 1400 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });

    cv.draw();

    const groupLeft = cv.lensTabs[0].x0;
    const groupRight = cv.viewTabs[cv.viewTabs.length - 1].x1;
    expect((groupLeft + groupRight) / 2).toBeCloseTo((286 + 1394) / 2, 0);
    const colorLeft = cv.colorTabs[0].x0;
    const colorRight = cv.colorTabs[cv.colorTabs.length - 1].x1;
    expect((colorLeft + colorRight) / 2).toBeCloseTo((286 + 1394) / 2, 0);
  });

  it("centres tab rows inside the canvas visible between the left panels and inspector", () => {
    document.body.innerHTML =
      '<aside id="library-rail"></aside><aside id="sidebar"></aside><section id="right-panel"></section><canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    document.getElementById("library-rail")!.getBoundingClientRect = () =>
      ({ top: 0, bottom: 400, left: 0, right: 172, width: 172, height: 400 }) as DOMRect;
    document.getElementById("sidebar")!.getBoundingClientRect = () =>
      ({ top: 0, bottom: 400, left: 172, right: 452, width: 280, height: 400 }) as DOMRect;
    document.getElementById("right-panel")!.getBoundingClientRect = () =>
      ({ top: 0, bottom: 400, left: 1000, right: 1400, width: 400, height: 400 }) as DOMRect;
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 1400 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });

    cv.draw();

    // Visible canvas spans x 452..1000, inset by the tab edge pad on both sides.
    for (const tabs of [cv.lensTabs, cv.colorTabs, cv.viewTabs]) {
      for (const t of tabs) {
        expect(t.x0).toBeGreaterThanOrEqual(458 - 1e-6);
        expect(t.x1).toBeLessThanOrEqual(994 + 1e-6);
      }
    }
    const groupLeft = cv.lensTabs[0].x0;
    const groupRight = cv.viewTabs[cv.viewTabs.length - 1].x1;
    expect((groupLeft + groupRight) / 2).toBeCloseTo((458 + 994) / 2, 0);
  });

  it("centres the lens row and 3-D toggle together as one group", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });

    cv.draw();

    const groupLeft = cv.lensTabs[0].x0;
    const groupRight = cv.viewTabs[cv.viewTabs.length - 1].x1;
    expect((groupLeft + groupRight) / 2).toBeCloseTo(400, 0);
  });

  it("left-clamps a tab row on a narrow canvas instead of running off the left edge", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 320 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });

    cv.draw();

    for (const tabs of [cv.lensTabs, cv.colorTabs, cv.viewTabs]) {
      expect(tabs[0].x0).toBeGreaterThanOrEqual(6);
    }
  });

  it("draws the 3-D tab even if the lens list is empty", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    const drawTabs = (
      cv as unknown as {
        _drawTabs(
          tabs: readonly { id: string; label: string }[],
          activeId: string,
          cx: number,
          cy: number,
          opts?: unknown,
        ): unknown[];
      }
    )._drawTabs.bind(cv);
    const spy = vi
      .spyOn(cv as unknown as { _drawTabs: typeof drawTabs }, "_drawTabs")
      .mockImplementationOnce(() => [])
      .mockImplementation(drawTabs);

    cv.draw();

    expect(spy).toHaveBeenCalled();
    expect(cv.lensTabs).toEqual([]);
    expect(cv.viewTabs).toHaveLength(1);
  });

  it("exposes a title naming each tab and its hotkey", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });

    cv.draw();

    const lens = cv.lensTabs[0];
    expect(lens.title).toContain("(E)");
    expect(cv.tabTitleAt(lens.x0 + 1, lens.y0 + 1)).toBe(lens.title);
    const color = cv.colorTabs[0];
    expect(color.title).toContain("(C)");
    expect(cv.tabTitleAt(color.x0 + 1, color.y0 + 1)).toBe(color.title);
    expect(cv.tabTitleAt(-10, -10)).toBeNull();
  });

  it("draws Mood axis labels from the selected contrasts and hit-tests them", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.lensId = "mood_axes";
    m.moodAxisOptions = [
      { pos: "melancholic", neg: "euphoric", reliability: 5.2, category: "Mood" },
      { pos: "loungy", neg: "energetic", reliability: 4.3, category: "Energy" },
      { pos: "dark", neg: "bright", reliability: 2.9, category: "Timbre" },
    ];
    m.moodXAxis = "dark";
    m.moodYAxis = "loungy";
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });

    cv.draw();

    expect(cv.moodAxisHits).toHaveLength(4);
    expect(cv.moodAxisHits.map((h) => h.id).sort()).toEqual(["x", "x", "y", "y"]);
    const xHit = cv.moodAxisHits.find((h) => h.id === "x")!;
    expect(cv.moodAxisLabelAt((xHit.x0 + xHit.x1) / 2, (xHit.y0 + xHit.y1) / 2)).toBe("x");
    expect(cv.tabTitleAt(xHit.x0 + 1, xHit.y0 + 1)).toContain("Dark ↔ Bright");
    const yHit = cv.moodAxisHits.find((h) => h.id === "y")!;
    expect(cv.moodAxisLabelAt((yHit.x0 + yHit.x1) / 2, (yHit.y0 + yHit.y1) / 2)).toBe("y");
  });

  it("renders the displayed spread coordinates only while the option is on", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
    ]);
    m.lensId = "mood_axes";
    m.moodAxisOptions = [
      { pos: "melancholic", neg: "euphoric", reliability: 5.2, category: "Mood" },
      { pos: "loungy", neg: "energetic", reliability: 4.3, category: "Energy" },
    ];
    m.embeddingPositions = new Map([
      ["a.mp3", { x: 0.1, y: 0.9 }],
      ["b.mp3", { x: 0.2, y: 0.8 }],
    ]);
    m.moodSpread = true;
    m.moodSpreadPositions = new Map([
      ["a.mp3", { x: 0.75, y: 0.75 }],
      ["b.mp3", { x: 0.25, y: 0.25 }],
    ]);
    const cv = new CanvasView(m);
    const a = m.trackByPath("a.mp3")!;
    expect(cv.worldPosForTrack(a)!.wx).toBeCloseTo(0.75, 6);
    expect(cv.worldPosForTrack(a)!.wy).toBeCloseTo(0.75, 6);
    m.moodSpread = false;
    expect(cv.worldPosForTrack(a)!.wx).toBeCloseTo(0.1, 6);
  });

  it("hides the 3-D toggle tab during the eval gallery", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.evalMode = true;
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });

    cv.draw();

    expect(cv.viewTabs).toEqual([]);
  });
});

// ─── 3-D orbit view ──────────────────────────────────────────

describe("CanvasView 3-D hit testing", () => {
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      makeFakeCtx().ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  function make3dCanvas(): CanvasView {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.lensId = "combined";
    m.view3d.on = true;
    return new CanvasView(m);
  }

  it("picks the front-most candidate in 3-D, not the nearest", () => {
    const cv = make3dCanvas();
    expect(cv.model.is3d).toBe(true);
    // A nearer but deeper dot loses to a farther but front-most one.
    cv.positions = [
      { idx: 0, sx: 100, sy: 100, depth: 0.3 },
      { idx: 1, sx: 104, sy: 100, depth: 0.9 },
    ];
    expect(cv.hitTest(100, 100)).toBe(1);
  });

  it("breaks a 3-D depth tie by distance", () => {
    const cv = make3dCanvas();
    cv.positions = [
      { idx: 0, sx: 100, sy: 100, depth: 0.9 },
      { idx: 1, sx: 104, sy: 100, depth: 0.9 },
    ];
    expect(cv.hitTest(100, 100)).toBe(0);
  });

  it("keeps the nearest rule in 2-D", () => {
    const cv = make3dCanvas();
    cv.model.view3d.on = false;
    cv.positions = [
      { idx: 0, sx: 100, sy: 100, depth: 1 },
      { idx: 1, sx: 104, sy: 100, depth: 1 },
    ];
    expect(cv.hitTest(100, 100)).toBe(0);
  });

  it("keeps the preferred dot stable while the pointer stays inside its radius", () => {
    const cv = make3dCanvas();
    cv.model.view3d.on = false;
    cv.positions = [
      { idx: 0, sx: 100, sy: 100, depth: 1 },
      { idx: 1, sx: 104, sy: 100, depth: 1 },
    ];
    // Without preference the nearer dot 1 wins; with hover on dot 0 the
    // overlapping dot 0 stays selected across a sub-radius wiggle.
    expect(cv.hitTest(104, 100)).toBe(1);
    expect(cv.hitTest(104, 100, 0)).toBe(0);
    // Moving well away from dot 0 retargets (and out of range misses).
    const far = make3dCanvas();
    far.model.view3d.on = false;
    far.positions = [
      { idx: 0, sx: 100, sy: 100, depth: 1 },
      { idx: 1, sx: 120, sy: 100, depth: 1 },
    ];
    expect(far.hitTest(118, 100, 0)).toBe(1);
    expect(cv.hitTest(115, 100, 0)).toBe(-1);
  });

  it("keeps the front-most rule during the collapse tween", () => {
    const cv = make3dCanvas();
    // Turned off but still blending back to head-on: rendering stays 3-D.
    cv.model.view3d.on = false;
    cv.model.view3dBlend = 0.5;
    cv.positions = [
      { idx: 0, sx: 100, sy: 100, depth: 0.3 },
      { idx: 1, sx: 104, sy: 100, depth: 0.9 },
    ];
    expect(cv.hitTest(100, 100)).toBe(1);
  });

  it("ignores dots outside the hit radius in 3-D", () => {
    const cv = make3dCanvas();
    cv.positions = [{ idx: 0, sx: 200, sy: 200, depth: 1 }];
    expect(cv.hitTest(100, 100)).toBe(-1);
  });
});

describe("CanvasView 3-D world positions", () => {
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      makeFakeCtx().ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("returns the rotated view-frame position in 3-D", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 1; // full orbit + perspective
    m.view3d.yaw = Math.PI / 2;
    m.view3d.pitch = 0;
    m.embeddingPositions = new Map([["a.mp3", { x: 1, y: 0.5, z: 0.5 }]]);
    const cv = new CanvasView(m);
    // A 90° yaw swings the +z front face to +x: the point's x collapses to the
    // cube centre while its y is untouched. z=0.5 sits at the cube centre, so
    // perspective leaves it unchanged.
    expect(cv.worldPosForTrack(m.trackByPath("a.mp3")!)).toEqual({
      wx: 0.5,
      wy: 0.5,
    });
  });

  it("applies perspective to the rotated frame position", () => {
    vi.stubGlobal("location", { search: "?persp=0.3" });
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 1;
    m.view3d.yaw = 0;
    m.view3d.pitch = 0;
    // A near point (z=1 → rotated depth +0.5) scales its centred offset up.
    m.embeddingPositions = new Map([["a.mp3", { x: 0.8, y: 0.5, z: 1 }]]);
    const cv = new CanvasView(m);
    const pos = cv.worldPosForTrack(m.trackByPath("a.mp3")!);
    expect(pos).not.toBeNull();
    const scale = 1 / (1 - 0.3 * 0.5);
    expect(pos!.wx).toBeCloseTo(0.5 + 0.3 * scale, 8);
    expect(pos!.wy).toBeCloseTo(0.5, 8);
  });

  it("returns the raw position unchanged in 2-D", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.lensId = "combined";
    m.embeddingPositions = new Map([["a.mp3", { x: 1, y: 0.5, z: 0.5 }]]);
    const cv = new CanvasView(m);
    expect(cv.worldPosForTrack(m.trackByPath("a.mp3")!)).toEqual({
      wx: 1,
      wy: 0.5,
      wz: 0.5,
    });
  });
});

// ─── 3-D perspective projection ──────────────────────────────

describe("CanvasView 3-D perspective projection", () => {
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      makeFakeCtx().ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  /** Cast through the private `_trackScreen` so the projection is unit-tested. */

  it("scales a near point up and a far point down under perspective", () => {
    vi.stubGlobal("location", { search: "?persp=0.28" });
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m.lensId = "combined";
    m.view3d.on = true;
    m.view3dBlend = 1;
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    const ts = trackScreen(cv);
    // z=1 is the near face (rotated depth +0.5), z=0 the far face, z=0.5 centre.
    const near = ts({ wx: 0.5, wy: 0.5, wz: 1 });
    const far = ts({ wx: 0.5, wy: 0.5, wz: 0 });
    const centre = ts({ wx: 0.5, wy: 0.5, wz: 0.5 });
    expect(near.scale).toBeGreaterThan(1);
    expect(far.scale).toBeLessThan(1);
    expect(centre.scale).toBe(1);
    // The centre point never moves, whatever the perspective.
    expect(centre.sx).toBeCloseTo(400, 5);
    expect(centre.sy).toBeCloseTo(200, 5);
  });

  it("projects head-on orthographic at blend 0 even with 3-D armed", () => {
    // A strong persp that must NOT apply while the camera is still at blend 0.
    vi.stubGlobal("location", { search: "?persp=0.5" });
    const m3d = new Model();
    m3d.setAllTracks([makeTrack({ path: "a.mp3" })]);
    m3d.lensId = "combined";
    m3d.view3d.on = true;
    m3d.view3dBlend = 0; // the collapse tween's start: still head-on
    const cv3d = new CanvasView(m3d);
    Object.defineProperty(cv3d.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv3d.$canvas, "clientHeight", { value: 400 });

    const m2d = new Model();
    m2d.setAllTracks([makeTrack({ path: "a.mp3" })]);
    const cv2d = new CanvasView(m2d);
    Object.defineProperty(cv2d.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(cv2d.$canvas, "clientHeight", { value: 400 });

    const p3d = trackScreen(cv3d)({ wx: 0.7, wy: 0.3, wz: 0.9 });
    const p2d = trackScreen(cv2d)({ wx: 0.7, wy: 0.3 });
    expect(p3d.sx).toBeCloseTo(p2d.sx, 10);
    expect(p3d.sy).toBeCloseTo(p2d.sy, 10);
    expect(p3d.scale).toBe(1);
  });
});

describe("CanvasView aspect-consistent projection", () => {
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      makeFakeCtx().ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("maps the unit world square to one uniform centred scale and round-trips", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    const cv = new CanvasView(m);
    Object.defineProperty(cv.$canvas, "clientWidth", { value: 1600 });
    Object.defineProperty(cv.$canvas, "clientHeight", { value: 400 });
    const side = 400 - 2 * 40;
    const [cx, cy] = cv.w2s(0.5, 0.5);
    expect(cx).toBeCloseTo(800, 6);
    expect(cy).toBeCloseTo(200, 6);
    const [left, bottom] = cv.w2s(0, 0);
    const [right, top] = cv.w2s(1, 1);
    expect(right - left).toBeCloseTo(side, 6);
    expect(bottom - top).toBeCloseTo(side, 6);
    // Equal world offsets map to equal pixel offsets on both axes, even wide.
    const [px] = cv.w2s(0.7, 0.5);
    const [, py] = cv.w2s(0.5, 0.7);
    expect(Math.abs(px - cx)).toBeCloseTo(Math.abs(py - cy), 6);
    const [wx, wy] = cv.s2w(px, py);
    expect(wx).toBeCloseTo(0.7, 10);
    expect(wy).toBeCloseTo(0.7, 10);
    expect(cv.viewportAspect()).toBeCloseTo((1600 - 80) / (400 - 80), 10);
  });

  it("keeps 3-D perspective isotropic when the viewport gets wide", () => {
    vi.stubGlobal("location", { search: "?persp=0.28" });
    const make3d = (): CanvasView => {
      const m = new Model();
      m.setAllTracks([makeTrack({ path: "a.mp3" })]);
      m.lensId = "combined";
      m.view3d.on = true;
      m.view3dBlend = 1;
      m.view3d.yaw = 0;
      m.view3d.pitch = 0;
      return new CanvasView(m);
    };
    const wide = make3d();
    Object.defineProperty(wide.$canvas, "clientWidth", { value: 1600 });
    Object.defineProperty(wide.$canvas, "clientHeight", { value: 400 });
    const ts = trackScreen(wide);
    // Same depth (near face) and equal off-centre x/y offsets: the projected
    // screen offsets must have equal length, not be stretched horizontally.
    const centre = ts({ wx: 0.5, wy: 0.5, wz: 1 });
    const right = ts({ wx: 0.7, wy: 0.5, wz: 1 });
    const up = ts({ wx: 0.5, wy: 0.7, wz: 1 });
    expect(right.scale).toBeCloseTo(up.scale, 10);
    expect(Math.abs(right.sx - centre.sx)).toBeCloseTo(
      Math.abs(up.sy - centre.sy),
      6,
    );
    // Widening the screen adds margin rather than stretching the projection.
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    const base = make3d();
    Object.defineProperty(base.$canvas, "clientWidth", { value: 800 });
    Object.defineProperty(base.$canvas, "clientHeight", { value: 400 });
    const baseCentre = trackScreen(base)({ wx: 0.5, wy: 0.5, wz: 1 });
    const baseRight = trackScreen(base)({ wx: 0.7, wy: 0.5, wz: 1 });
    expect(right.sx - centre.sx).toBeCloseTo(baseRight.sx - baseCentre.sx, 6);
    expect(right.sy - centre.sy).toBeCloseTo(baseRight.sy - baseCentre.sy, 6);
  });
});

describe("depthShade", () => {
  it("is monotonic in depth at full blend", () => {
    const back = depthShade(0);
    const mid = depthShade(0.5);
    const front = depthShade(1);
    expect(front).toBeGreaterThan(mid);
    expect(mid).toBeGreaterThan(back);
  });

  it("anchors the front at full brightness", () => {
    expect(depthShade(1)).toBe(1);
    expect(depthShade(0)).toBe(0.45);
  });

  it("at blend 0 every depth draws at full brightness (the 2-D colours)", () => {
    expect(depthShade(0, 0)).toBe(1);
    expect(depthShade(0.5, 0)).toBe(1);
    expect(depthShade(1, 0)).toBe(1);
  });

  it("interpolates linearly between the 2-D and full-shade colours", () => {
    expect(depthShade(0, 0.5)).toBeCloseTo((1 + 0.45) / 2, 5);
    expect(depthShade(1, 0.5)).toBeCloseTo(1, 5);
    expect(depthShade(0.5, 0.5)).toBeCloseTo(
      1 - (1 - (0.45 + 0.55 * 0.5)) * 0.5,
      5,
    );
  });

  it("clamps the blend to [0, 1]", () => {
    expect(depthShade(0, -1)).toBe(1);
    expect(depthShade(0, 2)).toBe(0.45);
  });
});

describe("CanvasView volume HUD", () => {
  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
  });

  afterEach(() => {
    document.body.innerHTML = "";
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("renders a labelled progress bar for the preview volume", () => {
    const m = new Model();
    const cv = new CanvasView(m);
    m.previewVolume = 0.4;
    cv.showVolumeHud(100, 100);
    const hud = document.getElementById("volume-hud")!;
    expect(hud.classList.contains("hidden")).toBe(false);
    expect(hud.querySelector(".volume-hud-label")?.textContent).toBe(
      "Volume 40%",
    );
    expect(
      (hud.querySelector(".volume-hud-track > i") as HTMLElement).style.width,
    ).toBe("40%");
  });

  it("renders the bloom range with its per-variable meaning", () => {
    const m = new Model();
    const cv = new CanvasView(m);
    m.selectionBloom = "tempo";
    m.setBloomRange(0.6);
    cv.showBloomHud(100, 100);
    const hud = document.getElementById("bloom-hud")!;
    expect(hud.classList.contains("hidden")).toBe(false);
    // 0.6 of a full range is ±15% BPM.
    expect(hud.querySelector(".bloom-hud-label")?.textContent).toBe(
      "Bloom · ±15% BPM",
    );
    expect(
      (hud.querySelector(".bloom-hud-track > i") as HTMLElement).style.width,
    ).toBe("60%");
  });

  it("shows the cluster bloom level and a position meter", () => {
    const m = new Model();
    const cv = new CanvasView(m);
    m.selectionBloom = "cluster";
    m.clusterResolutions = [0.4, 1.5, 3.0];
    m.clusterResolution = 1.5;
    m.clusterBloomOffset = 1;
    cv.showBloomHud(100, 100);
    const hud = document.getElementById("bloom-hud")!;
    expect(hud.classList.contains("hidden")).toBe(false);
    expect(hud.querySelector(".bloom-hud-label")?.textContent).toBe(
      "Bloom · 1 level finer (3)",
    );
    expect(
      (hud.querySelector(".bloom-hud-track > i") as HTMLElement).style.width,
    ).toBe("100%");
  });

  it("omits the slider when there is only one cluster level", () => {
    const m = new Model();
    const cv = new CanvasView(m);
    m.selectionBloom = "cluster";
    cv.showBloomHud(100, 100);
    const hud = document.getElementById("bloom-hud")!;
    expect(hud.classList.contains("hidden")).toBe(false);
    expect(hud.querySelector(".bloom-hud-label")?.textContent).toBe(
      "Bloom · current level (1.5)",
    );
    expect(hud.querySelector(".bloom-hud-track")).toBeNull();
  });
});

describe("tabAt", () => {
  it("returns the id inside a rect and null outside", () => {
    const tabs = [{ id: "x", x0: 10, y0: 10, x1: 20, y1: 20 }];
    expect(tabAt(tabs, 15, 15)).toBe("x");
    expect(tabAt(tabs, 25, 15)).toBeNull();
  });
});

describe("CanvasView glow-only hover redraw", () => {
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;
  beforeEach(() => {
    vi.stubGlobal("devicePixelRatio", 1);
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div><div id="coords-panel" class="hidden"></div>';
    const ctx = new Proxy(
      { measureText: () => ({ width: 10 }) },
      {
        get(t, prop: string) {
          return prop in t ? (t as Record<string, unknown>)[prop] : () => undefined;
        },
        set(t, prop: string, value) {
          (t as Record<string, unknown>)[prop] = value;
          return true;
        },
      },
    );
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });
  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("redraws only the glow layer for category hover when crisp dots are unchanged", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
    ]);
    m.lensId = "combined";
    m.embeddingPositions = new Map([
      ["a.mp3", { x: 0.3, y: 0.4 }],
      ["b.mp3", { x: 0.6, y: 0.5 }],
    ]);
    m.clusterAssignments = new Map([
      ["a.mp3", 1],
      ["b.mp3", 2],
    ]);
    const cv = new CanvasView(m);
    const glow = {
      supported: true,
      render: vi.fn(),
      setAudioTime: vi.fn(),
      canvas: { style: { visibility: "" } },
    };
    (cv as unknown as { glow: typeof glow }).glow = glow;
    const points = { supported: true as const, render: vi.fn(), canvas: {} };
    (cv as unknown as { points: typeof points }).points = points;
    const draw = vi.spyOn(cv, "draw").mockImplementation(() => {
      (
        cv as unknown as { _drawnCrispKey: string }
      )._drawnCrispKey = "";
    });
    // Mark the static scene as already drawn for category hover.
    (cv as unknown as { _drawnCrispKey: string })._drawnCrispKey = (
      cv as unknown as { _hoverCrispKey(): string }
    )._hoverCrispKey();
    cv.hoverTarget = { kind: "cluster", id: 1 };
    const callbacks: FrameRequestCallback[] = [];
    vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => {
      callbacks.push(cb);
      return callbacks.length;
    });
    vi.stubGlobal("cancelAnimationFrame", () => {});
    cv.scheduleGlowDraw();
    expect(draw).not.toHaveBeenCalled();
    expect(callbacks).toHaveLength(1);
    callbacks[0](0);
    expect(glow.render).toHaveBeenCalled();
    expect(draw).not.toHaveBeenCalled();

    // A hover change that affects crisp dots still needs a full draw.
    cv.hoveredIdx = 0;
    cv.scheduleGlowDraw();
    expect(callbacks).toHaveLength(2);
    callbacks[1](0);
    expect(draw).toHaveBeenCalled();
  });
});


describe("CanvasView proximity widget", () => {
  let origGetContext: typeof HTMLCanvasElement.prototype.getContext;

  beforeEach(() => {
    document.body.innerHTML =
      '<canvas id="viewport"></canvas><div id="tooltip" class="hidden"></div>';
    const fake = makeFakeCtx();
    origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = (() =>
      fake.ctx) as unknown as typeof HTMLCanvasElement.prototype.getContext;
  });

  afterEach(() => {
    HTMLCanvasElement.prototype.getContext = origGetContext;
    document.body.innerHTML = "";
    vi.restoreAllMocks();
  });

  function makeCanvas(): CanvasView {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    const cv = new CanvasView(m);
    cv.positions = [{ idx: 0, sx: 120, sy: 240, depth: 1 }];
    return cv;
  }

  it("shows a cursor meter and anchors a pill on the track", () => {
    const cv = makeCanvas();
    cv.showProximityWidget({
      path: "a.mp3",
      label: "a.mp3",
      level: 60,
      cursor: { x: 30, y: 40 },
    });
    const hud = document.getElementById("proximity-hud")!;
    const anchor = document.getElementById("proximity-anchor")!;
    expect(hud.classList.contains("hidden")).toBe(false);
    expect(hud.style.left).toBe("44px");
    expect(hud.style.top).toBe("54px");
    expect(hud.querySelector(".proximity-hud-label")?.textContent).toBe(
      "Nearest 40%",
    );
    const track = hud.querySelector<HTMLElement>(".proximity-hud-track")!;
    expect(track.classList.contains("bipolar-near")).toBe(true);
    const bar = track.querySelector<HTMLElement>("i")!;
    expect(bar.style.right).toBe("50%");
    expect(bar.style.width).toBe("30%");
    expect(anchor.classList.contains("hidden")).toBe(false);
    expect(anchor.textContent).toBe("a.mp3 · Nearest 40%");
    expect(anchor.style.left).toBe("120px");
    expect(anchor.style.top).toBe("240px");

    // A redraw re-anchors the pill to the track's new screen position.
    cv.positions = [{ idx: 0, sx: 200, sy: 310, depth: 1 }];
    (cv as unknown as { _positionProximityAnchor(): void })._positionProximityAnchor();
    expect(anchor.style.left).toBe("200px");
    expect(anchor.style.top).toBe("310px");

    cv.hideProximityWidget();
    expect(hud.classList.contains("hidden")).toBe(true);
    expect(anchor.classList.contains("hidden")).toBe(true);
  });

  it("fills the bipolar meter right in anti-track mode", () => {
    const cv = makeCanvas();
    cv.showProximityWidget({
      path: "a.mp3",
      label: "a.mp3",
      level: -35,
      cursor: { x: 10, y: 10 },
    });
    const hud = document.getElementById("proximity-hud")!;
    expect(hud.querySelector(".proximity-hud-label")?.textContent).toBe(
      "Anti-track 65%",
    );
    const track = hud.querySelector<HTMLElement>(".proximity-hud-track")!;
    expect(track.classList.contains("bipolar-far")).toBe(true);
    const bar = track.querySelector<HTMLElement>("i")!;
    expect(bar.style.left).toBe("50%");
    expect(bar.style.width).toBe("17.5%");
    expect(document.getElementById("proximity-anchor")?.textContent).toBe(
      "a.mp3 · Anti-track 65%",
    );
  });
});
