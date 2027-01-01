import { afterEach, describe, expect, it } from "vitest";
import { Model, type Track } from "../model";
import { keyColor, shiftOklchLightness, tempoColor } from "./colors";
import { CHIP_BADGE_LIGHTNESS, CHIP_ICON_LIGHTNESS } from "./chip";
import {
  buildHoverPreview,
  buildTooltip,
  describeKeyword,
  renderHoverPreview,
  renderTooltip,
  updateResultWaveProgress,
  updateSeekbar,
  updateSeekProgress,
  type InspectState,
} from "./tooltip";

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

function structure(over: Partial<import("../model").TrackStructure> = {}) {
  return {
    intro_start: null,
    intro_end: null,
    peak_start: null,
    peak_end: null,
    break_start: null,
    break_end: null,
    ...over,
  };
}

/** One coordinate, leaning dark at the 98th percentile. */
const coord = {
  axis: "dark <-> bright",
  pos: "dark",
  neg: "bright",
  pole: "dark",
  z: 2.1,
  percentile: 0.98,
  reliability: 2.58,
};

afterEach(() => {
  document.body.innerHTML = "";
});

describe("buildTooltip", () => {
  it("splits the title and artist", () => {
    const card = buildTooltip(
      makeTrack({ folder: "House", artist: "A", title: "B" }),
      new Model(),
    );
    expect(card.folder).toBe("House");
    expect(card.title).toBe("B");
    expect(card.artist).toBe("A");
  });

  it("collapses to just the filename when artist and title are missing", () => {
    const card = buildTooltip(makeTrack({ filename: "x.mp3" }), new Model());
    expect(card.title).toBe("x.mp3");
    expect(card.artist).toBeNull();
  });

  it("gives a nested folder a parent→own gradient tag", () => {
    const root = buildTooltip(
      makeTrack({ folder: "abc12345/GENRES/Rock" }),
      new Model(),
    );
    expect(root.folderColors).toHaveLength(2);
    expect(root.folderColors[0]).not.toBe(root.folderColors[1]);

    const top = buildTooltip(makeTrack({ folder: "abc12345/GENRES" }), new Model());
    expect(top.folderColors).toHaveLength(1);
  });

  it("builds seekbar markers and highlights the previewed section", () => {
    const m = new Model();
    m.trackStructure = new Map([
      ["a.mp3", structure({ peak_start: 64, break_start: 192, duration: 256 })],
    ]);
    const idle = buildTooltip(makeTrack(), m);
    // Not auditioning: the seekbar is inactive but still shows its markers.
    expect(idle.seek.playing).toBe(false);
    expect(idle.seek.duration).toBe(256);
    expect(idle.seek.markers.map((c) => c.section)).toEqual(["drop", "break"]);
    expect(idle.activeSection).toBeNull();

    m.previewTrackPath = "a.mp3";
    m.previewSection = "break";
    const previewing = buildTooltip(makeTrack(), m);
    expect(previewing.seek.playing).toBe(true);
    expect(previewing.activeSection).toBe("break");

    // A different track's tooltip is never highlighted by the preview.
    m.previewTrackPath = "other.mp3";
    expect(buildTooltip(makeTrack(), m).activeSection).toBeNull();
  });

  it("places the sections as markers of the structure duration", () => {
    const m = new Model();
    m.trackStructure = new Map([
      ["a.mp3", structure({ peak_start: 64, break_start: 192, duration: 256 })],
    ]);
    m.previewTrackPath = "a.mp3";
    m.previewSection = "drop";
    m.previewTime = 80;

    const card = buildTooltip(makeTrack(), m);
    expect(card.seek.time).toBe(80);
    expect(card.seek.duration).toBe(256);
    expect(card.seek.markers.map((mk) => mk.section)).toEqual(["drop", "break"]);
    expect(card.seek.markers.map((mk) => mk.fraction)).toEqual([
      64 / 256,
      192 / 256,
    ]);
  });

  it("builds the genre group from the cluster assignment", () => {
    const m = new Model();
    m.clusterAssignments = new Map([["a.mp3", 3]]);
    m.clusterNames = new Map([[3, "Techno"]]);

    const card = buildTooltip(makeTrack(), m);
    expect(card.genre?.name).toBe("Techno");
    expect(card.genre?.color).toBeTruthy();
  });

  it("has no genre group without a cluster", () => {
    expect(buildTooltip(makeTrack(), new Model()).genre).toBeNull();
  });

  it("has no genre group for an unclustered track even when spanning", () => {
    const m = new Model();
    m.trackStructure = new Map([["a.mp3", structure({ peak_start: 10, genre_spanning: true })]]);
    const card = buildTooltip(makeTrack(), m);
    expect(card.genre).toBeNull();
  });

  it("ignores folder-head predictions in the inspector's card key", () => {
    const m = new Model();
    m.clusterAssignments = new Map([["a.mp3", 3]]);
    m.clusterNames = new Map([[3, "Techno"]]);
    const before = buildTooltip(makeTrack(), m).key;
    m.folderPredictions = new Map([["a.mp3", "Root/House"]]);
    expect(buildTooltip(makeTrack(), m).key).toBe(before);
  });

  it("chips key and BPM and bars the remaining features", () => {
    const card = buildTooltip(
      makeTrack({
        bpm: 128.4,
        musical_key: "Am",
        audio_features: {
          tempo: 0.5,
          key: 0.3,
          mode: 1,
          energy: 0.75,
          danceability: 0.6,
        },
      }),
      new Model(),
    );
    // Mode is folded into the key label, so it is not its own row.
    expect(card.features.map((f) => f.label)).toEqual([
      "Tempo",
      "Key",
      "Energy",
      "Dance",
    ]);
    expect(card.features[0]).toEqual({
      label: "Tempo",
      value: 0,
      readout: "128 BPM",
      chip: true,
      color: tempoColor(0.5),
      target: { kind: "bpm", value: 128.4 },
    });
    expect(card.features[1]).toEqual({
      label: "Key",
      value: 0,
      readout: "Am",
      chip: true,
      color: keyColor(0.3, 1),
      target: { kind: "key", value: "Am" },
    });
    expect(card.features[2]).toEqual({ label: "Energy", value: 0.75, readout: "0.75" });
  });

  it("changes only the seek key when the previewed section changes", () => {
    const m = new Model();
    m.trackStructure = new Map([["a.mp3", structure({ peak_start: 64 })]]);
    const before = buildTooltip(makeTrack(), m);
    m.previewTrackPath = "a.mp3";
    m.previewSection = "drop";
    const after = buildTooltip(makeTrack(), m);
    expect(after.key).toBe(before.key);
    expect(after.seekKey).not.toBe(before.seekKey);
  });

  it("marks the seekbar as buffering while the preview loads", () => {
    const m = new Model();
    m.trackStructure = new Map([["a.mp3", structure({ peak_start: 64, duration: 256 })]]);
    m.previewTrackPath = "a.mp3";
    m.previewBuffering = true;
    const loading = buildTooltip(makeTrack(), m);
    expect(loading.seek.buffering).toBe(true);
    const host = document.createElement("div");
    renderTooltip(host, loading);
    expect(host.querySelector(".tt-seek")?.classList.contains("tt-seek-buffering")).toBe(true);
    expect(host.querySelector(".tt-seek")?.getAttribute("aria-busy")).toBe("true");

    m.previewBuffering = false;
    const ready = buildTooltip(makeTrack(), m);
    expect(ready.seekKey).not.toBe(loading.seekKey);
    updateSeekbar(host, ready.seek, ready.activeSection);
    expect(host.querySelector(".tt-seek")?.classList.contains("tt-seek-buffering")).toBe(false);
    expect(host.querySelector(".tt-seek")?.getAttribute("aria-busy")).toBe("false");
  });

  it("has no inspect state for the plain hover card", () => {
    const card = buildTooltip(makeTrack(), new Model());
    expect(card.inspect).toBeNull();
    expect(card.results).toEqual([]);
  });

  it("resolves inspect results against the loaded library", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({
        path: "b.mp3",
        folder: "House",
        artist: "A",
        title: "B",
      }),
    ]);
    const card = buildTooltip(makeTrack(), m, {
      path: "a.mp3",
      busy: false,
      message: null,
      mode: "far",
      results: [{ path: "b.mp3", score: -0.42 }],
      describe: {
          path: "a.mp3",
          busy: false,
          message: null,
          results: [],
          coordinates: [],
        },
    });
    expect(card.inspect?.mode).toBe("far");
    expect(card.results).toEqual([
      {
        path: "b.mp3",
        title: "A — B",
        folder: "House",
        folderPath: "House",
        score: -0.42,
        waveform: [],
        duration: 0,
      },
    ]);
  });

  it("keeps a result for a track added since the library load", () => {
    const card = buildTooltip(makeTrack(), new Model(), {
      path: "a.mp3",
      busy: false,
      message: null,
      mode: "near",
      results: [{ path: "new.mp3", score: 0.5 }],
      describe: {
          path: "a.mp3",
          busy: false,
          message: null,
          results: [],
          coordinates: [],
        },
    });
    expect(card.results[0]).toMatchObject({ path: "new.mp3", title: "new.mp3" });
  });

  it("marks the folder, cluster, key and BPM as navigation targets", () => {
    const m = new Model();
    m.clusterAssignments = new Map([["a.mp3", 3]]);
    m.clusterNames = new Map([[3, "Techno"]]);
    const card = buildTooltip(
      makeTrack({
        folder: "House",
        bpm: 128.4,
        musical_key: "Am",
        audio_features: {
          tempo: 0.5,
          key: 0.3,
          mode: 1,
          energy: 0.75,
          danceability: 0.6,
        },
      }),
      m,
    );
    expect(card.folderTarget).toEqual({ kind: "folder", prefix: "House" });
    expect(card.genre?.target).toEqual({ kind: "cluster", id: 3 });
    const row = (label: string) => card.features.find((f) => f.label === label);
    expect(row("Tempo")?.target).toEqual({ kind: "bpm", value: 128.4 });
    expect(row("Key")?.target).toEqual({ kind: "key", value: "Am" });
    expect(row("Energy")?.target).toBeUndefined();
  });

});

describe("renderTooltip", () => {
  it("shows the tagged key and reveals the audio estimate in a hover tip", () => {
    const m = new Model();
    const t = makeTrack({
      embedded_key: "Am", embedded_key_turns: 0.75, embedded_bpm: 64.5,
      musical_key: "C", bpm: 129,
      audio_features: { key: 0.5, mode: 1, tempo: 0.36, energy: 0.7, danceability: 0.6 },
    });
    const card = buildTooltip(t, m, pinned());
    const key = card.features.find((f) => f.label === "Key")!;
    expect(key.readout).toBe("Am");
    expect(key.color).toBe(keyColor(0.75, 0));
    expect(key.info).toContain("C · Audio estimate");
    expect(m.trackMatchesHoverTarget(t, key.target!)).toBe(true);
    expect(m.trackMatchesHoverTarget(t, { kind: "key", value: "C" })).toBe(false);
    const host = document.createElement("div");
    renderTooltip(host, card);
    const tips = [...host.querySelectorAll<HTMLElement>(".tt-info-tip")];
    expect(tips.map((tip) => tip.textContent)).toEqual([
      "Other tempo estimates:64.5 BPM · File tag",
      "Other key estimates:C · Audio estimate",
    ]);
    expect(host.querySelector("[title]")).toBeNull();
    expect(buildTooltip({ ...t, embedded_bpm: 99 }, m, pinned()).key).not.toBe(card.key);
  });

  it("keeps catalogue and section estimates in the tempo hover tip", () => {
    const t = makeTrack({
      predicted_key: "Am", predicted_key_turns: 0.75, key_fused: true,
      fused_bpm: 120.5, catalogue_key: "Em", catalogue_bpm: 128.012,
      resolved_bpm: 128.012, tempo_source: "catalogue",
    });
    const card = buildTooltip(t, new Model(), pinned());
    expect(card.features.find((f) => f.label === "Key")?.info).toContain(
      "Em · ReccoBeats",
    );
    expect(card.features.find((f) => f.label === "Tempo")?.info).toContain(
      "120.5 BPM · Multi-excerpt estimate",
    );
    expect(card.features.find((f) => f.label === "Key")?.target).toEqual({
      kind: "key",
      value: "Am",
    });
  });

  it("uses precise resolved BPM for colour and navigation and identifies the source", () => {
    const t = makeTrack({
      bpm: 65, resolved_bpm: 130.12, tempo_source: "catalogue", catalogue_bpm: 130.12,
      audio_features: { tempo: 0.02, key: 0.5, mode: 1, energy: 0.7, danceability: 0.6 },
    });
    const card = buildTooltip(t, new Model(), pinned());
    const tempo = card.features.find(f => f.label === "Tempo")!;
    expect(tempo.readout).toBe("130 BPM");
    expect(tempo.info).toContain("130.12 BPM · ReccoBeats");
    expect(tempo.info).toContain("65 BPM · Audio estimate");
    expect(tempo).toMatchObject({
      target: { kind: "bpm", value: 130.12 },
      color: tempoColor((130.12 - 60) / 190),
    });
  });

  it("shows a model key before the audio estimate arrives", () => {
    const card = buildTooltip(makeTrack({ predicted_key: "C", predicted_key_turns: 0.5 }), new Model(), pinned());
    expect(card.features[0].target).toEqual({ kind: "key", value: "C" });
    expect(card.features[0].info).toBeUndefined();
  });

  it("renders seekbar markers, the active label, and stat bars", () => {
    const m = new Model();
    m.trackStructure = new Map([
      [
        "a.mp3",
        structure({
          intro_start: 12,
          intro_end: 32,
          peak_start: 64,
          duration: 256,
        }),
      ],
    ]);
    m.previewTrackPath = "a.mp3";
    m.previewSection = "drop";
    const host = document.createElement("div");
    renderTooltip(
      host,
      buildTooltip(
        makeTrack({
          audio_features: {
            tempo: 0.5,
            key: 0.3,
            mode: 1,
            energy: 0.5,
            danceability: 0.5,
          },
        }),
        m,
      ),
    );

    expect(host.querySelector(".tt-seek-marker.active")?.getAttribute("data-section")).toBe(
      "drop",
    );
    expect(host.querySelector(".tt-seek-marker[data-section='intro']")).not.toBeNull();
    expect(host.querySelectorAll(".tt-stat-bar i").length).toBe(2);
    expect(host.querySelector(".tt-stat-value")?.textContent).toBe("0.50");
  });

  it("renders the inactive seekbar with markers when not auditioning", () => {
    const m = new Model();
    m.trackStructure = new Map([
      ["a.mp3", structure({ peak_start: 64, break_start: 192, duration: 256 })],
    ]);
    const host = document.createElement("div");
    renderTooltip(host, buildTooltip(makeTrack(), m));

    const box = host.querySelector(".tt-seek");
    expect(box?.classList.contains("tt-seek-inactive")).toBe(true);
    // The track is the seek surface the card's delegated mousedown reads.
    expect(host.querySelector("[data-seek]")).not.toBeNull();
    expect(host.querySelector<HTMLElement>(".tt-seek-fill")?.style.width).toBe("0%");
    expect(host.querySelector<HTMLElement>(".tt-seek-head")?.style.left).toBe("0%");
    expect(host.querySelector(".tt-seek-time")?.textContent).toBe("0:00 / 4:16");
    // The hotkey hint floats beside the seekbar.
    const hint = host.querySelector<HTMLElement>(".tt-seek-hint");
    expect(hint?.textContent).toBe("W section · M mute · A+scroll distance");
    // Markers stay visible and carry hover-revealed bookmark titles.
    expect(host.querySelectorAll(".tt-seek-marker")).toHaveLength(2);
    expect(host.querySelector(".tt-seek-marker.active")).toBeNull();
    expect(host.querySelectorAll(".tt-seek-label")).toHaveLength(2);
  });

  it("renders a seekbar with markers and bookmark titles", () => {
    const m = new Model();
    m.trackStructure = new Map([
      ["a.mp3", structure({ peak_start: 64, break_start: 192, duration: 256 })],
    ]);
    m.previewTrackPath = "a.mp3";
    m.previewSection = "drop";
    m.previewTime = 128;
    const host = document.createElement("div");
    renderTooltip(host, buildTooltip(makeTrack(), m));

    const fill = host.querySelector<HTMLElement>(".tt-seek-fill");
    expect(fill?.style.width).toBe("50%");
    expect(host.querySelector<HTMLElement>(".tt-seek-head")?.style.left).toBe("50%");
    expect(host.querySelector(".tt-seek-time")?.textContent).toBe("2:08 / 4:16");
    const markers = host.querySelectorAll(".tt-seek-marker");
    expect(markers).toHaveLength(2);
    expect((markers[0] as HTMLElement).style.left).toBe("25%");
    expect((markers[1] as HTMLElement).style.left).toBe("75%");
    // Every bookmark has a label; CSS reveals them on waveform hover.
    const labels = [
      ...host.querySelectorAll<HTMLElement>(".tt-seek-label"),
    ];
    expect(labels).toHaveLength(2);
    expect(labels.map((l) => l.dataset.section)).toEqual(["drop", "break"]);
    expect(labels[0].textContent).toBe("drop 1:04");
    expect(labels[0].style.left).toBe("25%");
    expect(markers[0].classList.contains("active")).toBe(true);
  });

  it("anchors a late section's label on the right so it stays in the card", () => {
    const m = new Model();
    m.trackStructure = new Map([
      ["a.mp3", structure({ peak_start: 64, break_start: 192, duration: 256 })],
    ]);
    m.previewTrackPath = "a.mp3";
    m.previewSection = "break";
    const host = document.createElement("div");
    renderTooltip(host, buildTooltip(makeTrack(), m));

    const label = host.querySelector<HTMLElement>(
      ".tt-seek-label[data-section='break']",
    );
    expect(label?.textContent).toBe("break 3:12");
    expect(label?.style.right).toBe("25%");
    expect(label?.style.left).toBe("");
  });

  it("updates preview markers in place without rebuilding the card", () => {
    const m = new Model();
    m.trackStructure = new Map([
      ["a.mp3", structure({ peak_start: 64, break_start: 192, duration: 256 })],
    ]);
    const host = document.createElement("div");
    const idle = buildTooltip(makeTrack(), m);
    renderTooltip(host, idle);
    const root = host.querySelector(".tt-card");
    m.previewTrackPath = "a.mp3";
    m.previewSection = "drop";
    const playing = buildTooltip(makeTrack(), m);
    expect(playing.key).toBe(idle.key);
    updateSeekbar(host, playing.seek, playing.activeSection);
    expect(host.querySelector(".tt-card")).toBe(root);
    expect(host.querySelector(".tt-seek")?.classList.contains("tt-seek-inactive")).toBe(false);
    expect(
      host.querySelector(".tt-seek-marker.active")?.getAttribute("data-section"),
    ).toBe("drop");
  });

  it("moves the seekbar fill, playhead, and readout without rebuilding the card", () => {
    const host = document.createElement("div");
    const m = new Model();
    m.trackStructure = new Map([
      ["a.mp3", structure({ peak_start: 64, duration: 256 })],
    ]);
    m.previewTrackPath = "a.mp3";
    m.previewSection = "drop";
    m.previewTime = 64;
    renderTooltip(host, buildTooltip(makeTrack(), m));

    updateSeekProgress(host, 192, 256);
    expect(host.querySelector<HTMLElement>(".tt-seek-fill")?.style.width).toBe(
      "75%",
    );
    expect(host.querySelector<HTMLElement>(".tt-seek-head")?.style.left).toBe("75%");
    expect(host.querySelector(".tt-seek-time")?.textContent).toBe("3:12 / 4:16");
  });

  it("chips BPM and key, with no meta chips and no bars", () => {
    const host = document.createElement("div");
    renderTooltip(
      host,
      buildTooltip(
        makeTrack({ bpm: 128.4, musical_key: "Am" }),
        new Model(),
      ),
    );
    expect(host.querySelector(".tt-meta")).toBeNull();
    // BPM and key are labels: chips in Features, not magnitude bars.
    expect(host.querySelectorAll(".tt-stat-chips .chip")).toHaveLength(2);
    const values = [
      ...host.querySelectorAll(".tt-stat-chips .chip-value"),
    ].map((v) => v.textContent);
    expect(values).toEqual(["128 BPM", "Am"]);
    const targets = [
      ...host.querySelectorAll<HTMLElement>(".tt-stat-chips .chip"),
    ].map((c) => c.dataset.hoverTarget);
    expect(targets).toEqual([
      JSON.stringify({ kind: "bpm", value: 128.4 }),
      JSON.stringify({ kind: "key", value: "Am" }),
    ]);
    // Feature chips use the same glyphs as the inspector header.
    expect(host.querySelector(".chip-icon-tempo")).not.toBeNull();
    expect(host.querySelector(".chip-icon-key-signature")).not.toBeNull();
    expect(host.querySelector(".tt-stat-chips")?.textContent).not.toContain("Tempo");
    expect(host.querySelector(".tt-stat-chips")?.textContent).not.toContain("Key");
    expect(host.querySelectorAll(".tt-stat-bar i").length).toBe(0);
  });

  it("puts the feature-lens colour only on the key and BPM icon badges", () => {
    const host = document.createElement("div");
    renderTooltip(
      host,
      buildTooltip(
        makeTrack({
          bpm: 128.4,
          musical_key: "Am",
          audio_features: {
            tempo: 0.5,
            key: 0.3,
            mode: 1,
            energy: 0.5,
            danceability: 0.5,
          },
        }),
        new Model(),
      ),
    );
    const chips = [
      ...host.querySelectorAll<HTMLElement>(".tt-stat-chips .chip"),
    ];
    const tempo = chips.find((c) => c.querySelector(".chip-icon-tempo"))!;
    const key = chips.find((c) => c.querySelector(".chip-icon-key-signature"))!;
    expect(tempo.classList.contains("chip-filled")).toBe(false);
    expect(key.classList.contains("chip-filled")).toBe(false);
    expect(tempo.style.background).toBe("");
    expect(key.style.background).toBe("");
    // The badge fill is the lens colour shifted darker in OKLCH for white glyphs.
    // happy-dom normalises the `hsl()` spacing, so compare space-insensitively.
    const norm = (c: string) => c.replace(/\s/g, "");
    const tempoBadge = tempo.querySelector<HTMLElement>(".chip-icon-badge")!;
    const keyBadge = key.querySelector<HTMLElement>(".chip-icon-badge")!;
    expect(norm(tempoBadge.style.background)).toBe(
      norm(shiftOklchLightness(tempoColor(0.5), CHIP_BADGE_LIGHTNESS)),
    );
    expect(norm(keyBadge.style.background)).toBe(
      norm(shiftOklchLightness(keyColor(0.3, 1), CHIP_BADGE_LIGHTNESS)),
    );
    // The glyph is a very bright tint of the badge colour, not white.
    expect(tempoBadge.style.color).not.toBe("rgb(255, 255, 255)");
    expect(tempoBadge.style.color).not.toBe("#fff");
    expect(norm(tempoBadge.style.color)).toBe(
      norm(shiftOklchLightness(tempoColor(0.5), CHIP_ICON_LIGHTNESS)),
    );
    expect(norm(keyBadge.style.color)).toBe(
      norm(shiftOklchLightness(keyColor(0.3, 1), CHIP_ICON_LIGHTNESS)),
    );
  });

  it("renders a play/pause transport button in the inspector seekbar", () => {
    const host = document.createElement("div");
    const state: InspectState = {
      path: "a.mp3",
      busy: false,
      message: null,
      mode: null,
      results: [],
      describe: { path: "a.mp3", busy: false, message: null, results: [], coordinates: [] },
    };
    renderTooltip(host, buildTooltip(makeTrack(), new Model(), state));
    const btn = host.querySelector<HTMLButtonElement>(".tt-transport-btn")!;
    expect(btn).not.toBeNull();
    expect(btn.dataset.inspectAction).toBe("toggle-playback");
    expect(btn.getAttribute("aria-label")).toBe("Play preview");

    // A plain hover card has no transport button.
    const simple = document.createElement("div");
    renderTooltip(simple, buildTooltip(makeTrack(), new Model()));
    expect(simple.querySelector(".tt-transport-btn")).toBeNull();
  });

  it("replaces previous content on re-render", () => {
    const host = document.createElement("div");
    const m = new Model();
    renderTooltip(host, buildTooltip(makeTrack({ title: "One" }), m));
    renderTooltip(host, buildTooltip(makeTrack({ title: "Two" }), m));
    expect(host.querySelectorAll(".tt-card").length).toBe(1);
    expect(host.querySelector(".tt-title")?.textContent).toBe("Two");
  });

  it("omits the old hold-Shift hint and previews result rows in inspector state", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" }), makeTrack({ path: "b.mp3" })]);
    const plain = document.createElement("div");
    renderTooltip(plain, buildTooltip(makeTrack({ path: "a.mp3" }), m));
    expect(plain.querySelector(".tt-hint")).toBeNull();
    expect(plain.querySelectorAll("[data-preview]").length).toBe(0);

    const pinned = document.createElement("div");
    renderTooltip(
      pinned,
      buildTooltip(makeTrack({ path: "a.mp3" }), m, {
        path: "a.mp3",
        busy: false,
        message: null,
        mode: "far",
        results: [{ path: "b.mp3", score: -0.42 }],
        describe: {
          path: "a.mp3",
          busy: false,
          message: null,
          results: [],
          coordinates: [],
        },
      }),
    );
    // The hint is for the plain card; a pinned card is already interactive.
    expect(pinned.querySelector(".tt-hint")).toBeNull();
    expect(
      pinned.querySelector<HTMLElement>("[data-preview]")?.dataset.preview,
    ).toBe("b.mp3");
  });

  it("omits the navigate section while the card is not pinned", () => {
    const host = document.createElement("div");
    renderTooltip(host, buildTooltip(makeTrack(), new Model()));
    expect(host.querySelector(".tt-inspect")).toBeNull();
    expect(host.querySelectorAll("[data-inspect-action]").length).toBe(0);
  });

  it("renders card navigation targets", () => {
    const m = new Model();
    m.clusterAssignments = new Map([["a.mp3", 3]]);
    m.clusterNames = new Map([[3, "Techno"]]);
    const host = document.createElement("div");
    renderTooltip(
      host,
      buildTooltip(
        makeTrack({
          folder: "House",
          bpm: 128.4,
          musical_key: "Am",
          audio_features: {
            tempo: 0.5,
            key: 0.3,
            mode: 1,
            energy: 0.75,
            danceability: 0.6,
          },
        }),
        m,
      ),
    );

    const [folder, cluster] = [
      ...host.querySelectorAll<HTMLElement>(".tt-loc .chip"),
    ];
    expect(folder.dataset.hoverTarget).toBe(
      JSON.stringify({ kind: "folder", prefix: "House" }),
    );
    expect(folder.classList.contains("tt-target")).toBe(true);

    expect(cluster.dataset.hoverTarget).toBe(
      JSON.stringify({ kind: "cluster", id: 3 }),
    );

    const chips = [
      ...host.querySelectorAll<HTMLElement>(".tt-stat-chips .chip"),
    ];
    const tempo = chips.find((c) => c.querySelector(".chip-icon-tempo"));
    expect(tempo?.dataset.hoverTarget).toBe(
      JSON.stringify({ kind: "bpm", value: 128.4 }),
    );
    const rows = [...host.querySelectorAll<HTMLElement>(".tt-stat")];
    const energy = rows.find((r) => r.textContent?.startsWith("Energy"));
    expect(energy?.dataset.hoverTarget).toBeUndefined();
  });

  it("pairs the folder and cluster tags with distinct icons", () => {
    const m = new Model();
    m.clusterAssignments = new Map([["a.mp3", 3]]);
    m.clusterNames = new Map([[3, "Techno"]]);
    const host = document.createElement("div");
    renderTooltip(
      host,
      buildTooltip(makeTrack({ folder: "abc12345/GENRES/Rock", title: "B", artist: "A" }), m),
    );

    const [folder, cluster] = [
      ...host.querySelectorAll<HTMLElement>(".tt-loc .chip"),
    ];
    // The glyph shape, not the colour, tells a folder from a cluster.
    expect(folder.querySelector(".chip-icon-folder")).not.toBeNull();
    expect(cluster.querySelector(".chip-icon-tag")).not.toBeNull();
    // Only the icon badge is filled: a nested folder gets a parent→own gradient.
    const folderBadge = folder.querySelector<HTMLElement>(".chip-icon-badge")!;
    const clusterBadge = cluster.querySelector<HTMLElement>(".chip-icon-badge")!;
    expect(folder.classList.contains("chip-filled")).toBe(false);
    expect(folderBadge.style.background).toContain("linear-gradient");
    // The cluster badge takes its solid colour.
    expect(cluster.classList.contains("chip-filled")).toBe(false);
    expect(clusterBadge.style.background).not.toContain("linear-gradient");
    expect(host.querySelector(".tt-artist")?.textContent).toBe("A");
  });

  it("renders the navigate buttons and ranked rows when pinned", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3", artist: "A", title: "B" }),
    ]);
    const host = document.createElement("div");
    renderTooltip(
      host,
      buildTooltip(makeTrack(), m, {
        path: "a.mp3",
        busy: false,
        message: null,
        mode: "far",
        results: [{ path: "b.mp3", score: -0.42 }],
        describe: {
          path: "a.mp3",
          busy: false,
          message: null,
          results: [],
          coordinates: [],
        },
      }),
    );

    // Ranking direction is an explicit two-option control.
    const actions = [...host.querySelectorAll(".tt-rank-btn")].map(
      (b) => (b as HTMLElement).dataset.inspectAction,
    );
    expect(actions).toEqual(["set-rank-near", "set-rank-far"]);
    expect(host.querySelector(".tt-rank-btn.active")?.textContent).toBe(
      "Farthest",
    );
    // The distance filter lives on A+scroll, not an inspector slider.
    expect(host.querySelector("[data-inspect-proximity]")).toBeNull();
    expect(host.querySelector(".tt-proximity")).toBeNull();
    // "Similar tracks" is the only list heading.
    expect(host.querySelector(".tt-results-head")).toBeNull();
    // The anti-track ranking is shown directly, with no expand button.
    expect(
      host.querySelector<HTMLElement>("[data-inspect-action='anti-more']"),
    ).toBeNull();
    expect(host.querySelector("[data-inspect-close]")).not.toBeNull();
    // The inspector is flat: no tab strip, just section headings.
    expect(host.querySelector(".tt-tabs")).toBeNull();
    expect(
      [...host.querySelectorAll(".tt-section-title")].map((t) => t.textContent),
    ).toContain("Similar tracks");

    const row = host.querySelector("[data-inspect-focus]") as HTMLElement;
    expect(row.dataset.inspectFocus).toBe("b.mp3");
    expect(row.textContent).toContain("A — B");
    expect(row.querySelector(".tt-result-score")).toBeNull();
    // Hovering the row glows the track in the map.
    expect(JSON.parse(row.dataset.hoverTarget!)).toEqual({
      kind: "track",
      path: "b.mp3",
    });
    // Same-folder jump is always available; same-cluster only when assigned.
    const jump = row.querySelector<HTMLElement>("[data-inspect-jump='select-folder']")!;
    expect(jump.dataset.inspectJumpPath).toBe("b.mp3");
    expect(JSON.parse(jump.dataset.hoverTarget!)).toEqual({
      kind: "folder",
      prefix: "",
    });
    expect(
      row.querySelector("[data-inspect-jump='select-cluster']"),
    ).toBeNull();
  });

  it("renders same-cluster and same-folder jump affordances on result rows", () => {
    const m = new Model();
    m.clusterAssignments = new Map([
      ["a.mp3", 1],
      ["b.mp3", 2],
    ]);
    m.clusterNames = new Map([[2, "House"]]);
    m.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3", folder: "House", title: "B" }),
    ]);
    const host = document.createElement("div");
    renderTooltip(
      host,
      buildTooltip(makeTrack(), m, {
        ...pinned(),
        results: [{ path: "b.mp3", score: 0.8 }],
      }),
    );
    const folder = host.querySelector<HTMLElement>(
      "[data-inspect-jump='select-folder']",
    )!;
    const cluster = host.querySelector<HTMLElement>(
      "[data-inspect-jump='select-cluster']",
    )!;
    expect(JSON.parse(folder.dataset.hoverTarget!)).toEqual({
      kind: "folder",
      prefix: "House",
    });
    expect(JSON.parse(cluster.dataset.hoverTarget!)).toEqual({
      kind: "cluster",
      id: 2,
    });
    expect(cluster.getAttribute("aria-label")).toContain("same cluster");
    // Both jumps render as the inspector header's chips.
    expect(folder.classList.contains("chip")).toBe(true);
    expect(folder.querySelector(".chip-icon-folder")).not.toBeNull();
    expect(cluster.classList.contains("chip")).toBe(true);
    expect(cluster.querySelector(".chip-icon-tag")).not.toBeNull();
    expect(cluster.textContent).toBe("House");
  });

  it("renders a small waveform between the title and category chips", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3", title: "B" }),
    ]);
    m.trackStructure = new Map([
      ["b.mp3", { ...structure(), waveform: [0.2, 0.8, 0.4] }],
    ]);
    const host = document.createElement("div");
    renderTooltip(
      host,
      buildTooltip(makeTrack(), m, {
        ...pinned(),
        results: [{ path: "b.mp3", score: 0.8 }],
      }),
    );
    const text = host.querySelector(".tt-result-text")!;
    expect([...text.children].map((n) => n.className)).toEqual([
      "tt-result-title",
      "tt-result-wavebox",
      "tt-result-chips",
    ]);
    const wave = text.querySelector(".tt-result-wave")!;
    expect(wave.getAttribute("viewBox")).toBe("0 0 3 1");
    const box = text.querySelector<HTMLElement>("[data-result-wave]")!;
    expect(box.dataset.resultSeek).toBe("b.mp3");
    expect(box.querySelector(".tt-result-wave-played")).not.toBeNull();
    expect(box.querySelector(".tt-result-wave-head")).not.toBeNull();
    // The playhead follows the shared preview player while this row is active.
    updateResultWaveProgress(host, "b.mp3", 100, 200);
    expect(box.classList.contains("active")).toBe(true);
    expect(box.querySelector<HTMLElement>(".tt-result-wave-head")!.style.left).toBe(
      "50%",
    );
    expect(
      box.querySelector<HTMLElement>(".tt-result-wave-played")!.style.clipPath,
    ).toBe("inset(0 50% 0 0)");
    updateResultWaveProgress(host, "a.mp3", 100, 200);
    expect(box.classList.contains("active")).toBe(false);
    expect(box.querySelector<HTMLElement>(".tt-result-wave-head")!.style.left).toBe(
      "0%",
    );
  });

  it("virtualizes the similar-results list without a k picker", () => {
    const m = new Model();
    const results = Array.from({ length: 40 }, (_, i) => ({
      path: `r${i}.mp3`,
      score: 1 - i / 100,
    }));
    const host = document.createElement("div");
    renderTooltip(
      host,
      buildTooltip(makeTrack(), m, { ...pinned(), results }),
    );
    expect(host.querySelector("[data-inspect-k]")).toBeNull();
    const scroll = host.querySelector<HTMLElement>("[data-results-scroll]")!;
    const virtual = scroll.querySelector<HTMLElement>("[data-results-virtual]")!;
    expect(virtual.style.height).toBe(`${40 * 62}px`);
    // Only the viewport window (plus overscan) is in the DOM.
    expect(virtual.querySelectorAll("[data-inspect-focus]").length).toBe(12);
    expect(scroll.style.maxHeight).toBe(`${8 * 62}px`);
  });

  it("renders audio features inside the coordinates block", () => {
    const m = new Model();
    const host = document.createElement("div");
    renderTooltip(
      host,
      buildTooltip(
        makeTrack({
          audio_features: {
            tempo: 0.5,
            key: 0.3,
            mode: 1,
            energy: 0.75,
            danceability: 0.6,
          },
        }),
        m,
        {
          ...pinned(),
          describe: {
            path: "a.mp3",
            busy: false,
            message: null,
            results: [],
            coordinates: [
              {
                axis: "dark <-> bright",
                pos: "dark",
                neg: "bright",
                pole: "dark",
                z: 2,
                percentile: 0.9,
                reliability: 2,
                section: null,
              },
            ],
          },
        },
      ),
    );
    expect(host.querySelector(".tt-features")).toBeNull();
    const coords = host.querySelector<HTMLElement>(".tt-coordinates")!;
    const rows = [...coords.querySelectorAll<HTMLElement>(".tt-coord")];
    expect(rows).toHaveLength(3);
    expect(rows.map((row) => row.className)).toEqual([
      "tt-coord",
      "tt-coord",
      "tt-coord",
    ]);
    expect(coords.querySelector(".tt-coord-value")).toBeNull();
    expect(coords.querySelector(".tt-coord-fill")).toBeNull();
    expect(
      [...rows[0].querySelectorAll(".tt-coord-pole")].map((p) => p.textContent),
    ).toEqual(["low energy", "high energy"]);
    expect(rows[0].querySelector(".tt-coord-pole.lean")?.textContent).toBe(
      "high energy",
    );
    expect(rows[0].querySelector<HTMLElement>(".tt-coord-marker")?.style.left).toBe(
      "75%",
    );
    expect(
      [...rows[1].querySelectorAll(".tt-coord-pole")].map((p) => p.textContent),
    ).toEqual(["not danceable", "danceable"]);
    expect(rows[1].querySelector(".tt-coord-pole.lean")?.textContent).toBe(
      "danceable",
    );
    expect(rows[1].querySelector<HTMLElement>(".tt-coord-marker")?.style.left).toBe(
      "60%",
    );
    expect(rows[0].querySelector<HTMLElement>(".tt-coord-track")?.dataset.tip).toBe(
      "0.75",
    );
    expect(rows[2].querySelector<HTMLElement>(".tt-coord-track")?.dataset.tip).toBe(
      "90th percentile",
    );
    expect(rows[2].querySelector<HTMLElement>(".tt-coord-marker")?.style.left).toBe(
      "10%",
    );
  });

  it("shows a busy note while a ranking is in flight", () => {
    const host = document.createElement("div");
    renderTooltip(
      host,
      buildTooltip(makeTrack(), new Model(), {
        path: "a.mp3",
        busy: true,
        message: null,
        mode: null,
        results: [],
        describe: {
          path: "a.mp3",
          busy: false,
          message: null,
          results: [],
          coordinates: [],
        },
      }),
    );
    expect(
      host.querySelector(".tt-inspect .tt-note")?.textContent,
    ).toContain("Searching");
    expect(
      (host.querySelector(".tt-rank-btn") as HTMLButtonElement).disabled,
    ).toBe(true);
  });

  it("shows the inspect error message", () => {
    const host = document.createElement("div");
    renderTooltip(
      host,
      buildTooltip(makeTrack(), new Model(), {
        path: "a.mp3",
        busy: false,
        message: "No analysed tracks yet",
        mode: null,
        results: [],
        describe: {
          path: "a.mp3",
          busy: false,
          message: null,
          results: [],
          coordinates: [],
        },
      }),
    );
    expect(host.querySelector(".tt-note-error")?.textContent).toBe(
      "No analysed tracks yet",
    );
  });

  it("shows navigate, describe terms and coordinates flattened side by side", () => {
    const host = document.createElement("div");
    renderTooltip(
      host,
      buildTooltip(makeTrack(), new Model(), {
        path: "a.mp3",
        busy: false,
        message: null,
        mode: null,
        results: [],
        describe: {
          path: "a.mp3",
          busy: false,
          message: null,
          results: [{ text: "a techno track", facet: "Genre", score: 0.31 }],
          coordinates: [coord],
        },
      }),
    );
    // No tabs: both columns are rendered at once.
    expect(host.querySelector(".tt-tabs")).toBeNull();
    expect(host.querySelector(".tt-rank-btn")).not.toBeNull();
    expect(host.querySelector(".tt-describe-row")?.textContent).toBe("techno");
    expect(host.querySelector("[data-describe-phrase-input]")).toBeNull();
    expect(host.querySelector(".tt-coord")).not.toBeNull();
    expect(host.querySelector(".tt-inspector-grid .tt-col-details")).toBeNull();
    expect(host.querySelector(".tt-inspector-grid .tt-col-explore")).not.toBeNull();
    // Coordinates sit directly after Describe, before the similar-tracks grid.
    const describe = host.querySelector(".tt-describe")!;
    const coords = host.querySelector(".tt-coordinates")!;
    const grid = host.querySelector(".tt-inspector-grid")!;
    expect(describe.nextElementSibling).toBe(coords);
    expect(coords.nextElementSibling).toBe(grid);
  });

  it("normalizes caption wrappers to the interesting keyword", () => {
    expect(describeKeyword("a techno track")).toBe("techno");
    expect(describeKeyword("an ambient interlude")).toBe("ambient interlude");
    expect(describeKeyword("a track with saxophone")).toBe("saxophone");
    expect(describeKeyword("a track with a sub-heavy low-end")).toBe(
      "sub-heavy low-end",
    );
    expect(describeKeyword("a track that drops hard")).toBe("drops hard");
    expect(describeKeyword("Deep House")).toBe("Deep House");
  });

  it("hides section figures and exposes strengths/numbers as hover tips", () => {
    const host = document.createElement("div");
    renderTooltip(
      host,
      buildTooltip(makeTrack(), new Model(), {
        path: "a.mp3",
        busy: false,
        message: null,
        mode: null,
        results: [],
        describe: {
          path: "a.mp3",
          busy: false,
          message: null,
          results: [
            { text: "a techno track", facet: "Genre", score: 0.31, section: 0.2 },
            { text: "a calm track", facet: "Mood", score: 0.3, section: null },
          ],
          coordinates: [{ ...coord, section: 0.8 }],
        },
      }),
    );
    expect(host.querySelector(".tt-describe-section")).toBeNull();
    expect(host.querySelector(".tt-coord-section")).toBeNull();
    const items = [...host.querySelectorAll<HTMLElement>(".tt-describe-item")];
    expect(items.map((i) => i.dataset.tip)).toEqual([
      "strength 0.31",
      "strength 0.30",
    ]);
    expect(items[0].querySelector(".tt-describe-row")?.textContent).toBe("techno");
    expect(
      host.querySelector<HTMLElement>(".tt-coord-track")?.dataset.tip,
    ).toBe("98th percentile");
    expect(host.querySelector("[title]")).toBeNull();

    // With structure bookmarks, the segment location is named rather than a %.
    const m = new Model();
    m.trackStructure = new Map([
      [
        "a.mp3",
        structure({
          intro_end: 30,
          peak_start: 64,
          peak_end: 128,
          break_start: 192,
          break_end: 224,
          duration: 256,
        }),
      ],
    ]);
    renderTooltip(
      host,
      buildTooltip(makeTrack(), m, {
        path: "a.mp3",
        busy: false,
        message: null,
        mode: null,
        results: [],
        describe: {
          path: "a.mp3",
          busy: false,
          message: null,
          results: [
            { text: "a techno track", facet: "Genre", score: 0.31, section: 0.02 },
          ],
          coordinates: [],
        },
      }),
    );
    expect(
      host.querySelector<HTMLElement>(".tt-describe-item")?.dataset.tip,
    ).toBe("strength 0.31\nbest segment near intro");
  });
});

/** A pinned inspect state for *path* (Shift-focusing the card). */
function pinned(path = "a.mp3"): InspectState {
  return {
    path,
    busy: false,
    message: null,
    mode: null,
    results: [],
    describe: { path, busy: false, message: null, results: [], coordinates: [] },
  };
}

describe("steering block", () => {
  it("renders suggestions, input, strength and steered results", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3", title: "Seed" }),
      makeTrack({ path: "b.mp3", title: "Guitar track" }),
    ]);
    const state = {
      ...pinned(),
      steer: {
        path: "a.mp3",
        toward: "more guitary",
        away: null,
        alpha: 0.5,
        busy: false,
        message: null,
        suggestions: [
          {
            id: "dark <-> bright",
            label: "More bright",
            toward: "bright music",
            away: "dark music",
          },
        ],
        results: [{ path: "b.mp3", score: 0.88 }],
      },
    };
    const host = document.createElement("div");
    renderTooltip(host, buildTooltip(makeTrack({ path: "a.mp3" }), m, state));
    expect(host.querySelector(".tt-steer-chip")?.textContent).toBe("More bright");
    expect(host.querySelector<HTMLInputElement>("[data-steer-toward]")?.value).toBe(
      "more guitary",
    );
    expect(host.querySelector<HTMLInputElement>("[data-steer-alpha]")?.value).toBe(
      "0.5",
    );
    expect(host.querySelector("[data-steer-alpha-value]")?.textContent).toBe("0.50");
    expect(host.querySelector(".tt-steer .tt-results-title")?.textContent).toBe(
      "Steered · top 1",
    );
    expect(host.querySelector("[data-inspect-focus]")?.textContent).toContain(
      "Guitar track",
    );
    // Interactive steer controls carry aria labels, not native title tooltips.
    expect(host.querySelector(".tt-steer-chip")?.hasAttribute("title")).toBe(false);
    expect(host.querySelector(".tt-steer-input")?.hasAttribute("title")).toBe(false);
  });
});

describe("heading meta (pinned card)", () => {
  it("puts folder and cluster tags in the heading next to key and tempo", () => {
    const m = new Model();
    m.clusterAssignments = new Map([["a.mp3", 3]]);
    m.clusterNames = new Map([[3, "Very Long Genre Name That Would Truncate"]]);
    const host = document.createElement("div");
    renderTooltip(
      host,
      buildTooltip(
        makeTrack({ folder: "Techno", bpm: 128, musical_key: "Am" }),
        m,
        pinned(),
      ),
    );

    expect(host.querySelector(".tt-placement")).toBeNull();
    expect(host.querySelector(".tt-genres")).toBeNull();
    expect(host.querySelector(".tt-loc")).toBeNull();
    expect(host.querySelector(".tt-head-meta")?.classList.contains("tt-cats")).toBe(
      true,
    );
    const metaChips = [
      ...host.querySelectorAll<HTMLElement>(".tt-cat-col-meta .chip"),
    ];
    const folderChips = [
      ...host.querySelectorAll<HTMLElement>(".tt-cat-col-folders .chip"),
    ];
    expect(metaChips).toHaveLength(2);
    expect(folderChips).toHaveLength(2);
    expect(folderChips[0].textContent).toContain("Techno");
    expect(folderChips[0].querySelector(".chip-icon-folder")).not.toBeNull();
    expect(folderChips[1].textContent).toContain(
      "Very Long Genre Name That Would Truncate",
    );
    expect(folderChips[1].querySelector(".chip-icon-tag")).not.toBeNull();
    expect(JSON.parse(folderChips[0].dataset.hoverTarget!)).toEqual({
      kind: "folder",
      prefix: "Techno",
    });
    expect(JSON.parse(folderChips[1].dataset.hoverTarget!)).toEqual({
      kind: "cluster",
      id: 3,
    });
    // Key and tempo use icons, not the words "Key"/"Tempo".
    const tempoChip = metaChips.find((c) => c.querySelector(".chip-icon-tempo"));
    const keyChip = metaChips.find((c) => c.querySelector(".chip-icon-key-signature"));
    expect(tempoChip?.textContent).toBe("128 BPM");
    expect(keyChip?.textContent).toBe("Am");
    expect(tempoChip?.querySelector(".chip-label")).toBeNull();
    expect(keyChip?.querySelector(".chip-label")).toBeNull();
    expect(host.querySelector(".tt-head-meta")?.textContent).not.toContain("Tempo");
    expect(host.querySelector(".tt-head-meta")?.textContent).not.toContain("Key");
    // Nested folder paths emphasise the leaf and mute the parent prefix.
    renderTooltip(
      host,
      buildTooltip(
        makeTrack({ folder: "Root/Sub/Leaf" }),
        new Model(),
        pinned(),
      ),
    );
    const folderChip = host.querySelector<HTMLElement>(
      ".tt-cat-col-folders .chip",
    )!;
    expect(
      [...folderChip.querySelectorAll(".folder-path-segment")].map(
        (s) => s.textContent,
      ),
    ).toEqual(["Root/", "Sub/"]);
    expect(folderChip.querySelector(".folder-path-leaf")?.textContent).toBe(
      "Leaf",
    );
    // The folder-head prediction stays out of the inspector.
    expect(host.textContent).not.toContain("Predicted folder");
    expect(host.querySelector("[data-inspect-action='move-projected']")).toBeNull();
  });

  it("renders no browser title tooltips anywhere in the card", () => {
    const m = new Model();
    m.clusterAssignments = new Map([["a.mp3", 3]]);
    m.clusterNames = new Map([[3, "Techno"]]);
    m.trackStructure = new Map([
      ["a.mp3", structure({ peak_start: 10, genre_spanning: true })],
    ]);
    m.folderPredictions = new Map([["a.mp3", "Root/House"]]);
    const host = document.createElement("div");
    renderTooltip(
      host,
      buildTooltip(
        makeTrack({ bpm: 128, musical_key: "Am" }),
        m,
        pinned(),
      ),
    );
    expect(host.querySelector("[title]")).toBeNull();
  });

  it("draws the key chip as the key's staff signature", () => {
    const render = (key: string) => {
      const host = document.createElement("div");
      renderTooltip(
        host,
        buildTooltip(makeTrack({ musical_key: key }), new Model(), pinned()),
      );
      const glyph = host.querySelector(".chip-icon-key-signature")!;
      return {
        glyph,
        sharps: [...glyph.querySelectorAll('[data-accidental="sharp"]')].length,
        flats: [...glyph.querySelectorAll('[data-accidental="flat"]')].length,
        staffLines: (glyph.querySelector("path")?.getAttribute("d") ?? "").split("M")
          .length - 1,
      };
    };
    expect(render("Am")).toMatchObject({ sharps: 0, flats: 0, staffLines: 5 });
    expect(render("C#m")).toMatchObject({ sharps: 4, flats: 0 });
    expect(render("F#")).toMatchObject({ sharps: 6, flats: 0 });
    expect(render("Bb")).toMatchObject({ sharps: 0, flats: 2 });
    expect(render("Db")).toMatchObject({ sharps: 0, flats: 5 });
    // Every signature lives in the same fixed glyph box, with no inline sizing.
    for (const key of ["Am", "C#m", "F#", "Bb", "Db"]) {
      const glyph = render(key).glyph;
      expect(glyph.getAttribute("viewBox")).toBe(
        render("Am").glyph.getAttribute("viewBox"),
      );
      expect(glyph.getAttribute("style")).toBeNull();
    }
  });

  it("omits the cluster tag for an unclustered track", () => {
    const host = document.createElement("div");
    renderTooltip(
      host,
      buildTooltip(makeTrack({ folder: "Techno" }), new Model(), pinned()),
    );
    const chips = [...host.querySelectorAll<HTMLElement>(".tt-head-meta .chip")];
    expect(chips).toHaveLength(1);
    expect(chips[0].textContent).toContain("Techno");
    expect(chips[0].querySelector(".chip-icon-tag")).toBeNull();
  });
});

describe("hover preview", () => {
  it("keeps identity, all colour-mode categories and the audition seekbar", () => {
    const m = new Model();
    m.trackStructure = new Map([
      ["a.mp3", structure({ peak_start: 64, duration: 256 })],
    ]);
    m.previewTrackPath = "a.mp3";
    m.previewSection = "drop";
    m.clusterAssignments = new Map([["a.mp3", 3]]);
    m.clusterNames = new Map([[3, "Techno"]]);
    const track = makeTrack({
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
        energy: 0.5,
        danceability: 0.5,
      },
    });
    const card = buildHoverPreview(track, m);
    expect(card.title).toBe("Song");
    expect(card.artist).toBe("Artist");
    expect(card.seek.playing).toBe(true);
    expect(card.activeSection).toBe("drop");
    expect(card.categories.map((c) => c.label)).toEqual([
      "Folder",
      "Cluster",
      "Tempo",
      "Key",
    ]);

    const host = document.createElement("div");
    renderHoverPreview(host, card);
    expect(host.querySelector(".tt-title")?.textContent).toBe("Song");
    expect(host.querySelector(".tt-artist")?.textContent).toBe("Artist");
    expect(host.querySelector(".tt-seek")).not.toBeNull();
    const columnValues = (selector: string) =>
      [...host.querySelectorAll(`${selector} .chip-value`)].map(
        (v) => v.textContent,
      );
    expect(columnValues(".tt-cat-col-meta")).toEqual(["128 BPM", "Am"]);
    expect(columnValues(".tt-cat-col-folders")).toEqual(["House", "Techno"]);
    // Same chip styling as the inspector: icon badges instead of caption words.
    expect(host.querySelector(".tt-cats .chip-icon-folder")).not.toBeNull();
    expect(host.querySelector(".tt-cats .chip-icon-tag")).not.toBeNull();
    expect(host.querySelector(".tt-cats .chip-icon-tempo")).not.toBeNull();
    expect(host.querySelector(".tt-cats .chip-icon-key-signature")).not.toBeNull();
    expect(host.querySelectorAll(".tt-cats .chip-icon-badge")).toHaveLength(4);
    expect(host.querySelector(".tt-cats .chip-label")).toBeNull();
    // Rich inspector data is deliberately absent.
    expect(host.querySelector(".tt-genres")).toBeNull();
    expect(host.querySelector(".tt-stat")).toBeNull();
    expect(host.querySelector(".tt-loc")).toBeNull();
  });

  it("styles the hover folder path like the inspector, keeping the leaf", () => {
    const m = new Model();
    const track = makeTrack({ folder: "Root/Sub/Leaf" });
    const host = document.createElement("div");
    renderHoverPreview(host, buildHoverPreview(track, m));
    const folder = host.querySelector<HTMLElement>(".tt-cat-col-folders .chip")!;
    const value = folder.querySelector(".chip-value")!;
    expect(value.classList.contains("folder-path")).toBe(true);
    // Whole parent folders are separate segments so truncation can drop them one
    // by one without cutting a folder name in half.
    expect(
      [...value.querySelectorAll(".folder-path-segment")].map(
        (s) => s.textContent,
      ),
    ).toEqual(["Root/", "Sub/"]);
    expect(value.querySelector(".folder-path-leaf")?.textContent).toBe("Leaf");
    // A bloom-climbed path keeps the leaf folder as the emphasised leaf and puts
    // the trailing ellipsis in its own muted, fixed-width span.
    m.setBloomRange(0.25, "folder");
    renderHoverPreview(host, buildHoverPreview(track, m));
    const bloomValue = host.querySelector(".tt-cat-col-folders .chip-value")!;
    expect(bloomValue.textContent).toBe("Root/Sub/…");
    expect(
      [...bloomValue.querySelectorAll(".folder-path-segment")].map(
        (s) => s.textContent,
      ),
    ).toEqual(["Root/"]);
    expect(bloomValue.querySelector(".folder-path-leaf")?.textContent).toBe("Sub");
    expect(bloomValue.querySelector(".folder-path-bloom")?.textContent).toBe(
      "/…",
    );
  });

  it("shows each category at its own bloom range", () => {
    const m = new Model();
    m.setBloomRange(0.25, "folder");
    m.setBloomRange(0.6, "tempo");
    m.setBloomRange(0.5, "key");
    const track = makeTrack({
      path: "a.mp3",
      folder: "GENRES/Ambient/dark",
      bpm: 128,
      musical_key: "Am",
    });
    const host = document.createElement("div");
    renderHoverPreview(host, buildHoverPreview(track, m));
    const metaTexts = [...host.querySelectorAll(".tt-cat-col-meta .chip")].map(
      (c) => c.textContent,
    );
    const folderTexts = [
      ...host.querySelectorAll(".tt-cat-col-folders .chip"),
    ].map((c) => c.textContent);
    expect(metaTexts[0]).toContain("±15% BPM");
    expect(metaTexts[1]).toContain("±3 steps");
    expect(folderTexts[0]).toContain("GENRES/Ambient/…");
    expect(folderTexts[0]).not.toContain("parent director");
  });

  it("falls back to a thin timeline without a cached waveform", () => {
    const m = new Model();
    m.trackStructure = new Map([["a.mp3", { ...structure(), duration: 200 }]]);
    const track = makeTrack({ path: "a.mp3", title: "Song" });
    const host = document.createElement("div");
    renderHoverPreview(host, buildHoverPreview(track, m));
    expect(host.querySelector(".tt-seek.tt-seek-no-wave")).not.toBeNull();
    expect(host.querySelector(".tt-seek-wave")).toBeNull();
  });

  it("draws a continuous waveform using every cached sample", () => {
    const m = new Model();
    m.trackStructure = new Map([
      [
        "a.mp3",
        {
          ...structure(),
          duration: 200,
          waveform: Array.from({ length: 128 }, (_, i) => (i % 2 ? 1 : 0.2)),
        },
      ],
    ]);
    const host = document.createElement("div");
    renderHoverPreview(
      host,
      buildHoverPreview(makeTrack({ path: "a.mp3" }), m),
    );
    const wave = host.querySelector(".tt-seek-wave")!;
    expect(wave.getAttribute("viewBox")).toBe("0 0 128 1");
    const d = wave.querySelector("path")!.getAttribute("d")!;
    // One closed envelope polygon (top edge + bottom edge), not 128 bar subpaths.
    expect(d.match(/M/g)).toHaveLength(1);
    expect(d.endsWith("Z")).toBe(true);
  });

  it("collapses to the filename when metadata is missing", () => {
    const card = buildHoverPreview(makeTrack({ filename: "x.mp3" }), new Model());
    expect(card.title).toBe("x.mp3");
    expect(card.artist).toBeNull();
  });

  it("renders the RMS amplitude waveform and updates it in place", () => {
    const m = new Model();
    m.trackStructure = new Map([
      [
        "a.mp3",
        { ...structure(), duration: 200, waveform: [0.1, 0.5, 1.0, 0.4] },
      ],
    ]);
    const track = makeTrack({ path: "a.mp3", title: "Song" });
    const host = document.createElement("div");
    renderHoverPreview(host, buildHoverPreview(track, m));
    const wave = host.querySelector(".tt-seek-wave");
    expect(wave).not.toBeNull();
    expect(wave?.getAttribute("viewBox")).toBe("0 0 4 1");
    expect(wave?.querySelector("path")?.getAttribute("d")).toContain("M");
    // The played copy is clipped to the progress fraction.
    const played = host.querySelector<HTMLElement>(".tt-seek-wave-played")!;
    expect(played.style.clipPath).toBe("inset(0 100% 0 0)");
    updateSeekProgress(host, 100, 200);
    expect(played.style.clipPath).toBe("inset(0 50% 0 0)");

    // A late structure fetch replaces the waveform without rebuilding the card.
    m.trackStructure.set("a.mp3", {
      ...structure(),
      duration: 200,
      waveform: [1.0, 0.2],
    });
    const next = buildHoverPreview(track, m);
    updateSeekbar(host, next.seek, next.activeSection);
    expect(host.querySelectorAll(".tt-seek-wave")).toHaveLength(2);
    expect(host.querySelector(".tt-seek-wave")?.getAttribute("viewBox")).toBe(
      "0 0 2 1",
    );
  });
});
