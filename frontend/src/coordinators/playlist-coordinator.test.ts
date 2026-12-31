import { beforeEach, describe, expect, it, vi } from "vitest";
import { Model, type Track } from "../model";
import {
  AudioPreviewContext,
  HOVER_PREVIEW_DEBOUNCE_MS,
  type AudioElementLike,
} from "./audio-preview-context";
import { PlaylistCoordinator } from "./playlist-coordinator";

function makeTrack(over: Partial<Track> = {}): Track {
  return {
    path: "a.mp3",
    filename: "a.mp3",
    folder: "",
    tags: {},
    artist: "",
    title: "",
    ...over,
  };
}

class FakeAudio implements AudioElementLike {
  src = "";
  currentTime = 0;
  duration = 0;
  volume = 1;
  paused = true;
  private listeners = new Map<string, (() => void)[]>();
  play = vi.fn(() => {
    this.paused = false;
    return Promise.resolve();
  });
  pause = vi.fn(() => {
    this.paused = true;
  });
  load = vi.fn(() => {});
  removeAttribute = vi.fn((name: string) => {
    if (name === "src") this.src = "";
  });
  addEventListener(type: string, listener: () => void): void {
    const arr = this.listeners.get(type) ?? [];
    arr.push(listener);
    this.listeners.set(type, arr);
  }
  emit(type: string): void {
    for (const l of this.listeners.get(type) ?? []) l();
  }
}

const SHELL_HTML = `
  <section id="selection-playlist" class="hidden">
    <button id="playlist-play">▶</button>
    <div id="playlist-list"></div>
  </section>
  <div id="hover-card"></div>
`;

function makeHarness(
  tracks: Track[],
  selected: string[],
  opts: {
    trackColor?: (track: Track) => string;
    hoverHighlightSets?: () => { fullPath: string | null; weakPaths: Set<string> };
    highlightLevel?: (track: Track) => "full" | "weak" | null;
    selectionOrder?: () => readonly string[] | null;
  } = {},
) {
  const model = new Model();
  model.setAllTracks(tracks);
  for (const p of selected) model.selected.add(p);
  const panel = document.getElementById("selection-playlist")!;
  const list = document.getElementById("playlist-list")!;
  const playBtn = document.getElementById(
    "playlist-play",
  ) as HTMLButtonElement;
  const card = document.getElementById("hover-card")!;
  const audio = new FakeAudio();
  const playback = new AudioPreviewContext({
    audio,
    getStructure: () => undefined,
    getSearchSection: () => undefined,
  });
  const coord = new PlaylistCoordinator({
    model,
    panel,
    list,
    playBtn,
    playback,
    card,
    hoverHighlightSets: opts.hoverHighlightSets,
    selectionOrder: opts.selectionOrder,
    trackColor: opts.trackColor ?? (() => "#ffdd8b"),
    highlightLevel: opts.highlightLevel ?? (() => null),
  });
  coord.bind();
  coord.render();
  return { model, panel, list, playBtn, audio, playback, card, coord };
}

beforeEach(() => {
  document.body.innerHTML = SHELL_HTML;
});

describe("PlaylistCoordinator", () => {
  it("windows large playlists and restores active and hover state across jumps", () => {
    const paths = Array.from({ length: 1000 }, (_, i) => String(i).padStart(4, "0"));
    let fullPath: string | null = null;
    const { list, model, coord, playback } = makeHarness(
      paths.map(path => makeTrack({ path, title: path })), paths,
      { hoverHighlightSets: () => ({ fullPath, weakPaths: new Set<string>() }) },
    );
    const rows = () => list.querySelectorAll<HTMLButtonElement>("[data-playlist-path]");
    expect(rows().length).toBeLessThan(80);
    rows()[0].click();
    fullPath = paths[950];
    coord.syncHover();
    expect(list.querySelector<HTMLElement>(".hover-target")?.dataset.playlistPath).toBe(fullPath);
    expect(playback.state.path).toBe(paths[0]);
    const focused = list.querySelector<HTMLButtonElement>(".hover-target")!;
    focused.focus();
    fullPath = null;
    list.scrollTop -= 8 * 34;
    list.dispatchEvent(new Event("scroll"));
    expect((document.activeElement as HTMLElement).dataset.playlistPath).toBe(paths[950]);
    list.scrollTop = 0;
    list.dispatchEvent(new Event("scroll"));
    expect(list.querySelector<HTMLElement>(".active")?.dataset.playlistPath).toBe(paths[0]);
    model.clearSelection();
    coord.render();
    expect(rows().length).toBe(0);
    expect(playback.state.path).toBeNull();
  });

  it("falls back to artist/title order without embeddings and hides when empty", () => {
    const { model, panel, list, coord } = makeHarness(
      [
        makeTrack({ path: "z.mp3", artist: "Zed", title: "Z" }),
        makeTrack({ path: "a.mp3", artist: "Amy", title: "A" }),
      ],
      ["z.mp3", "a.mp3"],
    );
    expect(panel.classList.contains("hidden")).toBe(false);
    const rows = [...list.querySelectorAll<HTMLElement>("[data-playlist-path]")];
    expect(rows.map((r) => r.dataset.playlistPath)).toEqual(["a.mp3", "z.mp3"]);
    expect(rows.every((r) => !r.hasAttribute("title"))).toBe(true);

    model.selected.clear();
    coord.render();
    expect(panel.classList.contains("hidden")).toBe(true);
    expect(list.children.length).toBe(0);
  });

  it("orders selected tracks by embedding-space centrality within the selection", () => {
    const { model, list, coord } = makeHarness(
      [
        makeTrack({ path: "edge.mp3", artist: "A", title: "Edge" }),
        makeTrack({ path: "center.mp3", artist: "Z", title: "Center" }),
        makeTrack({ path: "mid.mp3", artist: "M", title: "Mid" }),
        makeTrack({ path: "unplaced.mp3", artist: "B", title: "Unplaced" }),
      ],
      ["edge.mp3", "center.mp3", "mid.mp3", "unplaced.mp3"],
    );
    model.embeddingPositions = new Map([
      ["edge.mp3", { x: 0.9, y: 0.5 }],
      ["mid.mp3", { x: 0.6, y: 0.5 }],
      ["center.mp3", { x: 0.4, y: 0.5 }],
    ]);
    coord.render();
    const rows = [...list.querySelectorAll<HTMLElement>("[data-playlist-path]")];
    // Centroid is (0.633, 0.5): mid, center, edge; unpositioned falls back alphabetically last.
    expect(rows.map((r) => r.dataset.playlistPath)).toEqual([
      "mid.mp3",
      "center.mp3",
      "edge.mp3",
      "unplaced.mp3",
    ]);
  });

  it("orders by the deep-embedding selection order and puts missing vectors last", () => {
    const { list } = makeHarness(
      [
        makeTrack({ path: "a.mp3", artist: "A" }),
        makeTrack({ path: "b.mp3", artist: "B" }),
        makeTrack({ path: "c.mp3", artist: "C" }),
        makeTrack({ path: "d.mp3", artist: "D" }),
      ],
      ["a.mp3", "b.mp3", "c.mp3", "d.mp3"],
      { selectionOrder: () => ["c.mp3", "a.mp3"] },
    );
    const rows = [...list.querySelectorAll<HTMLElement>("[data-playlist-path]")];
    expect(rows.map((r) => r.dataset.playlistPath)).toEqual([
      "c.mp3",
      "a.mp3",
      "b.mp3",
      "d.mp3",
    ]);
  });

  it("prefers scoped layout positions over outer embedding positions", () => {
    const { model, list, coord } = makeHarness(
      [
        makeTrack({ path: "a.mp3" }),
        makeTrack({ path: "b.mp3" }),
        makeTrack({ path: "c.mp3" }),
      ],
      ["a.mp3", "b.mp3", "c.mp3"],
    );
    model.embeddingPositions = new Map([
      ["a.mp3", { x: 0.5, y: 0.5 }],
      ["b.mp3", { x: 0.1, y: 0.5 }],
      ["c.mp3", { x: 0.9, y: 0.5 }],
    ]);
    model.scopePositions = new Map([
      ["a.mp3", { x: 0.1, y: 0.5 }],
      ["b.mp3", { x: 0.5, y: 0.5 }],
      ["c.mp3", { x: 0.9, y: 0.5 }],
    ]);
    coord.render();
    const rows = [...list.querySelectorAll<HTMLElement>("[data-playlist-path]")];
    expect(rows.map((r) => r.dataset.playlistPath)).toEqual([
      "b.mp3",
      "a.mp3",
      "c.mp3",
    ]);
  });

  it("includes z when measuring 3-D centrality", () => {
    const { model, list, coord } = makeHarness(
      [
        makeTrack({ path: "a.mp3" }),
        makeTrack({ path: "b.mp3" }),
        makeTrack({ path: "c.mp3" }),
      ],
      ["a.mp3", "b.mp3", "c.mp3"],
    );
    model.embeddingPositions = new Map([
      ["a.mp3", { x: 0.5, y: 0.5, z: 0.9 }],
      ["b.mp3", { x: 0.5, y: 0.5, z: 0.5 }],
      ["c.mp3", { x: 0.5, y: 0.5, z: 0.7 }],
    ]);
    coord.render();
    const rows = [...list.querySelectorAll<HTMLElement>("[data-playlist-path]")];
    expect(rows.map((r) => r.dataset.playlistPath)).toEqual([
      "c.mp3",
      "a.mp3",
      "b.mp3",
    ]);
  });

  it("plays from the start and advances through the list on ended", () => {
    const { playBtn, audio, list } = makeHarness(
      [
        makeTrack({ path: "a.mp3", title: "A" }),
        makeTrack({ path: "b.mp3", title: "B" }),
      ],
      ["a.mp3", "b.mp3"],
    );
    playBtn.click();
    expect(audio.src).toBe("/api/audio/a.mp3");
    expect(audio.play).toHaveBeenCalledTimes(1);
    expect(playBtn.textContent).toBe("⏸");
    expect(
      list.querySelector('[data-playlist-path="a.mp3"]')?.classList.contains("playing"),
    ).toBe(true);

    audio.emit("ended");
    expect(audio.src).toBe("/api/audio/b.mp3");
    expect(audio.play).toHaveBeenCalledTimes(2);
    expect(
      list.querySelector('[data-playlist-path="b.mp3"]')?.classList.contains("active"),
    ).toBe(true);

    audio.emit("ended");
    expect(audio.pause).toHaveBeenCalled();
    expect(audio.currentTime).toBe(0);
    expect(playBtn.textContent).toBe("▶");
  });

  it("starts at a clicked row, reports it as primary, and toggles pause/resume", () => {
    const { audio, list, coord } = makeHarness(
      [
        makeTrack({ path: "a.mp3", title: "A" }),
        makeTrack({ path: "b.mp3", title: "B" }),
      ],
      ["a.mp3", "b.mp3"],
    );
    const primary = vi.fn();
    coord.onPrimaryTrack = primary;
    const rowB = list.querySelector<HTMLElement>(
      '[data-playlist-path="b.mp3"]',
    )!;
    rowB.click();
    expect(audio.src).toBe("/api/audio/b.mp3");
    expect(primary).toHaveBeenCalledWith("b.mp3");

    primary.mockClear();
    rowB.click();
    expect(audio.paused).toBe(true);
    expect(primary).toHaveBeenCalledWith("b.mp3");
    rowB.click();
    expect(audio.paused).toBe(false);
  });

  it("reports the track as primary when playback starts or advances", () => {
    const { playBtn, audio, coord } = makeHarness(
      [
        makeTrack({ path: "a.mp3", title: "A" }),
        makeTrack({ path: "b.mp3", title: "B" }),
      ],
      ["a.mp3", "b.mp3"],
    );
    const primary = vi.fn();
    coord.onPrimaryTrack = primary;
    playBtn.click();
    expect(primary).toHaveBeenLastCalledWith("a.mp3");
    audio.emit("ended");
    expect(primary).toHaveBeenLastCalledWith("b.mp3");
  });

  it("mirrors playlist playback state while a hover audition suspends another track", () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    const { audio, list, playBtn, playback } = makeHarness(
      [
        makeTrack({ path: "a.mp3", title: "A" }),
        makeTrack({ path: "b.mp3", title: "B" }),
      ],
      ["a.mp3", "b.mp3"],
    );
    const rowB = list.querySelector<HTMLElement>(
      '[data-playlist-path="b.mp3"]',
    )!;
    rowB.click();
    expect(audio.paused).toBe(false);
    expect(playBtn.textContent).toBe("⏸");

    // Hovering another track suspends playlist playback; the row stays active
    // but loses its playing marker, and the shared context owns the hover track.
    playback.preview("a.mp3");
    vi.advanceTimersByTime(HOVER_PREVIEW_DEBOUNCE_MS);
    expect(playback.state).toMatchObject({ path: "a.mp3", owner: "hover" });
    expect(rowB.classList.contains("active")).toBe(true);
    expect(rowB.classList.contains("playing")).toBe(false);
    expect(playBtn.textContent).toBe("▶");

    playback.endPreview();
    expect(playback.state).toMatchObject({
      path: "b.mp3",
      owner: "playlist",
      playing: true,
    });
    expect(rowB.classList.contains("playing")).toBe(true);
    expect(playBtn.textContent).toBe("⏸");

    // Hovering the active track itself does not double-play or pause it.
    playback.preview("b.mp3");
    vi.advanceTimersByTime(HOVER_PREVIEW_DEBOUNCE_MS);
    expect(playback.state).toMatchObject({
      path: "b.mp3",
      owner: "playlist",
      playing: true,
    });
    expect(audio.paused).toBe(false);
  });

  it("stops when the active track leaves the selection", () => {
    const { model, audio, coord } = makeHarness(
      [
        makeTrack({ path: "a.mp3", title: "A" }),
        makeTrack({ path: "b.mp3", title: "B" }),
      ],
      ["a.mp3", "b.mp3"],
    );
    document.getElementById("playlist-play")!.click();
    expect(audio.paused).toBe(false);

    model.selected.delete("a.mp3");
    coord.render();
    expect(audio.paused).toBe(true);
    expect(audio.currentTime).toBe(0);
  });

  it("intersects both broad and sparse blooms with the rendered rows", () => {
    const weakPaths = new Set(["a", "c", "d"]);
    const { list, coord } = makeHarness(
      [makeTrack({ path: "a" }), makeTrack({ path: "b" })], ["a", "b"],
      { hoverHighlightSets: () => ({ fullPath: null, weakPaths }) },
    );
    expect(list.querySelector(".hover-match")?.getAttribute("data-playlist-path")).toBe("a");
    weakPaths.clear();
    weakPaths.add("b");
    coord.syncHover();
    expect(list.querySelectorAll(".hover-match")).toHaveLength(1);
    expect(list.querySelector(".hover-match")?.getAttribute("data-playlist-path")).toBe("b");
  });

  it("colors rows from the active mode and mirrors map hover highlights", () => {
    const colors: Record<string, string> = {
      "a.mp3": "rgb(1, 2, 3)",
      "b.mp3": "rgb(4, 5, 6)",
    };
    const levels: Record<string, "full" | "weak" | null> = {
      "a.mp3": null,
      "b.mp3": "weak",
    };
    const { list, coord } = makeHarness(
      [
        makeTrack({ path: "a.mp3", title: "A" }),
        makeTrack({ path: "b.mp3", title: "B" }),
      ],
      ["a.mp3", "b.mp3"],
      {
        trackColor: (t) => colors[t.path],
        highlightLevel: (t) => levels[t.path] ?? null,
      },
    );
    const rowA = list.querySelector<HTMLElement>('[data-playlist-path="a.mp3"]')!;
    const rowB = list.querySelector<HTMLElement>('[data-playlist-path="b.mp3"]')!;
    expect(rowA.style.getPropertyValue("--playlist-track-color")).toBe(
      "rgb(1, 2, 3)",
    );
    expect(rowB.style.getPropertyValue("--playlist-track-color")).toBe(
      "rgb(4, 5, 6)",
    );
    expect(
      rowA.querySelector<HTMLElement>(".playlist-row-swatch")?.style.background,
    ).toContain("1, 2, 3");
    expect(rowB.classList.contains("hover-match")).toBe(true);
    expect(rowB.classList.contains("hover-target")).toBe(false);
    expect(rowA.classList.contains("hover-match")).toBe(false);

    // A colour-mode change repaints the rows without rebuilding the list.
    colors["a.mp3"] = "rgb(9, 9, 9)";
    colors["b.mp3"] = "rgb(7, 7, 7)";
    coord.syncColors();
    expect(rowA.style.getPropertyValue("--playlist-track-color")).toBe(
      "rgb(9, 9, 9)",
    );
    expect(rowB.style.getPropertyValue("--playlist-track-color")).toBe(
      "rgb(7, 7, 7)",
    );

    levels["b.mp3"] = null;
    levels["a.mp3"] = "full";
    coord.syncHover();
    expect(rowA.classList.contains("hover-match")).toBe(true);
    expect(rowA.classList.contains("hover-target")).toBe(true);
    expect(rowB.classList.contains("hover-match")).toBe(false);
  });

  it("scrolls a specifically hovered row into view", () => {
    const { list, coord } = makeHarness(
      [
        makeTrack({ path: "a.mp3", title: "A" }),
        makeTrack({ path: "b.mp3", title: "B" }),
      ],
      ["a.mp3", "b.mp3"],
      { highlightLevel: (t) => (t.path === "b.mp3" ? "full" : null) },
    );
    const rowB = list.querySelector<HTMLElement>('[data-playlist-path="b.mp3"]')!;
    list.getBoundingClientRect = () =>
      ({ top: 0, bottom: 100, left: 0, right: 200 }) as DOMRect;
    rowB.getBoundingClientRect = () =>
      ({ top: 150, bottom: 170, left: 0, right: 200 }) as DOMRect;
    list.scrollTop = 0;
    coord.syncHover();
    expect(list.scrollTop).toBe(74);
  });

  it("reports row hover and keeps it while moving onto the docked card", () => {
    const { panel, list, card, coord } = makeHarness(
      [makeTrack({ path: "a.mp3", title: "A" })],
      ["a.mp3"],
    );
    const onHoverTrack = vi.fn();
    const onHoverEnd = vi.fn();
    coord.onHoverTrack = onHoverTrack;
    coord.onHoverEnd = onHoverEnd;

    const row = list.querySelector<HTMLElement>('[data-playlist-path="a.mp3"]')!;
    row.dispatchEvent(new MouseEvent("mouseenter"));
    expect(onHoverTrack).toHaveBeenCalledWith("a.mp3");

    panel.dispatchEvent(
      new MouseEvent("mouseleave", { relatedTarget: card }),
    );
    expect(onHoverEnd).not.toHaveBeenCalled();
    card.dispatchEvent(new MouseEvent("mouseleave"));
    expect(onHoverEnd).toHaveBeenCalledTimes(1);
  });
});
