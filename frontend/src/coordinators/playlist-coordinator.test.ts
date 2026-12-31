import { beforeEach, describe, expect, it, vi } from "vitest";
import { Model, type Track } from "../model";
import {
  PlaylistCoordinator,
  type PlaylistAudio,
} from "./playlist-coordinator";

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

class FakeAudio implements PlaylistAudio {
  src = "";
  currentTime = 0;
  paused = true;
  private listeners = new Map<string, (() => void)[]>();
  play = vi.fn(() => {
    this.paused = false;
    this.emit("play");
    return Promise.resolve();
  });
  pause = vi.fn(() => {
    this.paused = true;
    this.emit("pause");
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
    highlightLevel?: (track: Track) => "full" | "weak" | null;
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
  const coord = new PlaylistCoordinator({
    model,
    panel,
    list,
    playBtn,
    audio,
    card,
    trackColor: opts.trackColor ?? (() => "#ffdd8b"),
    highlightLevel: opts.highlightLevel ?? (() => null),
  });
  coord.bind();
  coord.render();
  return { model, panel, list, playBtn, audio, card, coord };
}

beforeEach(() => {
  document.body.innerHTML = SHELL_HTML;
});

describe("PlaylistCoordinator", () => {
  it("lists selected tracks in artist/title order and hides when empty", () => {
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

  it("suspends full playback while another track is hover-previewed", () => {
    const { audio, list, coord } = makeHarness(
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

    // Hovering another track pauses full playback and can preview.
    expect(coord.beginHoverPreview("a.mp3")).toBe(true);
    expect(audio.paused).toBe(true);
    coord.endHoverPreview();
    expect(audio.paused).toBe(false);

    // Hovering the active track itself does not double-play or pause it.
    expect(coord.beginHoverPreview("b.mp3")).toBe(false);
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

  it("reports that playback blocks the selected preview while active or suspended", () => {
    const { playBtn, coord } = makeHarness(
      [makeTrack({ path: "a.mp3" }), makeTrack({ path: "b.mp3" })],
      ["a.mp3", "b.mp3"],
    );
    expect(coord.blocksPreview()).toBe(false);
    playBtn.click();
    expect(coord.blocksPreview()).toBe(true);
    expect(coord.beginHoverPreview("b.mp3")).toBe(true);
    expect(coord.blocksPreview()).toBe(true);
    coord.endHoverPreview();
    expect(coord.blocksPreview()).toBe(true);
  });
});
