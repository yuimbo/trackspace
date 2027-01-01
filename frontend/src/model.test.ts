import { beforeEach, describe, expect, it } from "vitest";
import { Model, type Track } from "./model";
import {
  DEFAULT_PERSPECTIVE,
  MAX_PERSPECTIVE,
  MAX_PITCH,
} from "./lib/camera3d";

function track(path: string, folder: string): Track {
  return { path, filename: path, folder, artist: "", title: "" };
}

describe("Model external-root view", () => {
  beforeEach(() => localStorage.clear());

  it("hides external-root tracks by default", () => {
    const m = new Model();
    m.setAllTracks([
      track("a.mp3", "lib"),
      track("b.mp3", "ext"),
      track("c.mp3", "ext/sub"),
    ]);
    m.setExternalRoots(["ext"]);
    expect(m.tracks.map((t) => t.path)).toEqual(["a.mp3"]);
    // External tracks stay loaded (they have positions), just not drawn.
    expect(m.allTracks).toHaveLength(3);
  });

  it("shows external-root tracks when toggled on", () => {
    const m = new Model();
    m.setAllTracks([track("a.mp3", "lib"), track("b.mp3", "ext")]);
    m.setExternalRoots(["ext"]);
    m.setShowExternal(true);
    expect(m.tracks.map((t) => t.path)).toEqual(["a.mp3", "b.mp3"]);
  });

  it("identifies external-root tracks for the canvas treatment", () => {
    const m = new Model();
    m.setExternalRoots(["ext"]);
    expect(m.isExternalTrack(track("b.mp3", "ext/sub"))).toBe(true);
    expect(m.isExternalTrack(track("a.mp3", "lib"))).toBe(false);
  });

  it("persists the show-external toggle", () => {
    const m = new Model();
    m.setShowExternal(true);
    m.saveLS();
    const m2 = new Model();
    m2.loadLS();
    expect(m2.showExternal).toBe(true);
  });

  it("persists and clamps client-side rendering effects", () => {
    const m = new Model();
    m.motionExposureMs = 20;
    m.motionMaxPx = 96;
    m.externalOpacity = 0.7;
    m.colorContrast = 1.8;
    m.shading = {
      azimuth: 210,
      elevation: 30,
      shadowEdge: 0.4,
      shadowTone: 0.35,
    };
    m.saveLS();
    const m2 = new Model();
    m2.loadLS();
    expect(m2.motionExposureMs).toBe(20);
    expect(m2.motionMaxPx).toBe(96);
    expect(m2.externalOpacity).toBe(0.7);
    expect(m2.colorContrast).toBe(1.8);
    expect(m2.shading).toEqual({
      azimuth: 210,
      elevation: 30,
      shadowEdge: 0.4,
      shadowTone: 0.35,
    });

    localStorage.setItem(
      "trackspace",
      JSON.stringify({
        motionExposureMs: 999,
        motionMaxPx: -5,
        externalOpacity: 0.05,
        colorContrast: 99,
        shading: { azimuth: 999, elevation: -3, shadowEdge: 2, shadowTone: 0.2 },
      }),
    );
    const clamped = new Model();
    clamped.loadLS();
    expect(clamped.motionExposureMs).toBe(100);
    expect(clamped.motionMaxPx).toBe(0);
    expect(clamped.externalOpacity).toBe(0.2);
    expect(clamped.colorContrast).toBe(5);

    localStorage.setItem(
      "trackspace",
      JSON.stringify({ externalOpacity: 0.5 }),
    );
    const migrated = new Model();
    migrated.loadLS();
    expect(migrated.externalOpacity).toBe(0.3);
    expect(clamped.shading).toEqual({
      azimuth: 360,
      elevation: 0,
      shadowEdge: 1,
      shadowTone: 0.2,
    });
  });
});

describe("Model proximity keep", () => {
  beforeEach(() => localStorage.clear());

  function fourTracks(m: Model): void {
    m.setAllTracks([
      track("a.mp3", "x"),
      track("b.mp3", "x"),
      track("c.mp3", "x"),
    ]);
  }

  it("hides everything outside the keep-set and returns what it hid", () => {
    const m = new Model();
    fourTracks(m);
    const hidden = m.setProximityKeep(new Set(["a.mp3"]), new Set());
    expect(hidden).toEqual(new Set(["b.mp3", "c.mp3"]));
    expect(m.isTrackHidden(m.trackByPath("b.mp3")!)).toBe(true);
    expect(m.isTrackHidden(m.trackByPath("a.mp3")!)).toBe(false);
  });

  it("reveals the previous step's hides when the neighbourhood widens", () => {
    const m = new Model();
    fourTracks(m);
    const hidden = m.setProximityKeep(new Set(["a.mp3"]), new Set());
    m.setProximityKeep(new Set(["a.mp3", "b.mp3"]), hidden);
    expect(m.isTrackHidden(m.trackByPath("b.mp3")!)).toBe(false);
    expect(m.isTrackHidden(m.trackByPath("c.mp3")!)).toBe(true);
  });

  it("does not count a proximity hide as an explicit exclusion", () => {
    const m = new Model();
    fourTracks(m);
    m.setProximityKeep(new Set(["a.mp3"]), new Set());
    // The Excluded chip counts only explicit exclusions, not the distance filter.
    expect(m.hasExclusions).toBe(false);
    m.hidePaths(["b.mp3"]);
    expect(m.hasExclusions).toBe(true);
    // Clearing exclusions leaves the proximity filter's hides in place.
    m.clearExclusions();
    expect(m.isTrackHidden(m.trackByPath("b.mp3")!)).toBe(true);
    expect(m.isTrackHidden(m.trackByPath("c.mp3")!)).toBe(true);
  });

  it("reveals only the proximity filter's hides when it is dismissed", () => {
    const m = new Model();
    fourTracks(m);
    m.hidePaths(["a.mp3"]); // an explicit exclusion
    m.setProximityKeep(new Set(["a.mp3"]), new Set());
    expect(m.isTrackHidden(m.trackByPath("c.mp3")!)).toBe(true);
    m.clearProximityHidden();
    expect(m.isTrackHidden(m.trackByPath("c.mp3")!)).toBe(false);
    // The explicit exclusion survives the proximity dismiss.
    expect(m.isTrackHidden(m.trackByPath("a.mp3")!)).toBe(true);
  });
});

describe("Model visible tree prefixes", () => {
  beforeEach(() => localStorage.clear());

  it("marks the root and every ancestor folder with a visible track", () => {
    const m = new Model();
    m.setAllTracks([track("a.mp3", "x/y/z"), track("b.mp3", "q")]);
    const prefixes = m.visibleTreePrefixes();
    expect(prefixes.has("")).toBe(true);
    expect(prefixes.has("x")).toBe(true);
    expect(prefixes.has("x/y")).toBe(true);
    expect(prefixes.has("x/y/z")).toBe(true);
    expect(prefixes.has("q")).toBe(true);
    expect(prefixes.has("x/w")).toBe(false);
    expect(m.hasVisibleTracksUnderTreePrefix("x/y")).toBe(true);
    expect(m.hasVisibleTracksUnderTreePrefix("x/w")).toBe(false);
  });

  it("drops prefixes whose only tracks are excluded", () => {
    const m = new Model();
    m.setAllTracks([track("a.mp3", "x/y"), track("b.mp3", "q")]);
    m.focusPaths(new Set(["a.mp3"]));
    const prefixes = m.visibleTreePrefixes();
    expect(prefixes.has("x/y")).toBe(true);
    expect(prefixes.has("q")).toBe(false);
    expect(m.hasVisibleTracksUnderTreePrefix("q")).toBe(false);
  });

  it("invalidates the cache when visibility changes", () => {
    const m = new Model();
    m.setAllTracks([track("a.mp3", "x"), track("b.mp3", "q")]);
    expect(m.hasVisibleTracksUnderTreePrefix("q")).toBe(true);
    m.focusPaths(new Set(["a.mp3"]));
    expect(m.hasVisibleTracksUnderTreePrefix("q")).toBe(false);
    m.clearExclusions();
    expect(m.hasVisibleTracksUnderTreePrefix("q")).toBe(true);
  });
});

describe("Model sidebar tab", () => {
  beforeEach(() => localStorage.clear());

  it("defaults to Folder", () => {
    expect(new Model().sidebarTab).toBe("folders");
  });

  it("persists the active tab", () => {
    const m = new Model();
    m.sidebarTab = "clusters";
    m.saveLS();
    const m2 = new Model();
    m2.loadLS();
    expect(m2.sidebarTab).toBe("clusters");
  });

  it("falls back to Folder for an unknown persisted tab", () => {
    localStorage.setItem(
      "trackspace",
      JSON.stringify({ sidebarTab: "bogus" }),
    );
    const m = new Model();
    m.loadLS();
    expect(m.sidebarTab).toBe("folders");
  });
});

describe("Model lens", () => {
  beforeEach(() => localStorage.clear());

  it("defaults to the Genre map lens", () => {
    const m = new Model();
    expect(m.lensId).toBe("genre_full");
    expect(m.lens().kind).toBe("projection");
  });

  it("migrates a legacy viewMode", () => {
    localStorage.setItem(
      "trackspace",
      JSON.stringify({ viewMode: "embeddings" }),
    );
    const m = new Model();
    m.loadLS();
    // The legacy combined map resolves to the genre recipe, now the default map.
    expect(m.lensId).toBe("genre_full");
  });

  it("migrates saved combined/maest/supervised lens ids to the genre map", () => {
    for (const legacy of ["combined", "maest", "supervised"]) {
      localStorage.setItem("trackspace", JSON.stringify({ lensId: legacy }));
      const m = new Model();
      m.loadLS();
      expect(m.lensId).toBe("genre_full");
    }
  });

  it("a fresh loadLS lands on the Genre map", () => {
    localStorage.clear();
    const m = new Model();
    m.loadLS();
    expect(m.lensId).toBe("genre_full");
  });

  it("migrates a saved tags lens to the Genre map", () => {
    localStorage.setItem("trackspace", JSON.stringify({ lensId: "tags" }));
    const m = new Model();
    m.loadLS();
    expect(m.lensId).toBe("genre_full");
  });

  it("migrates saved musical lenses, presets and scopes together", () => {
    for (const [id, current] of Object.entries({ camelot: "camelot", harmony: "harmony", genre_l23: "genre_full", clap: "timbre", rhythm: "rhythm", mood: "mood" })) {
      localStorage.setItem("trackspace", JSON.stringify({
        lensId: id, scopeLensId: id, lensPresets: [{ id: "p", name: "Saved", baseLens: id }],
      }));
      const m = new Model();
      m.loadLS();
      expect(m.lensId).toBe(current);
      expect(m.scopeLensId).toBe(current);
      expect(m.lensPresets[0].baseLens).toBe(current);
    }
  });

  it("migrates stored preset base lenses to the genre map", () => {
    for (const legacy of ["combined", "maest", "supervised"]) {
      localStorage.setItem(
        "trackspace",
        JSON.stringify({
          lensPresets: [{ id: "preset:1", name: "My view", baseLens: legacy }],
        }),
      );
      const m = new Model();
      m.loadLS();
      expect(m.lensPresets[0].baseLens).toBe("genre_full");
    }
  });

  it("migrates a saved scope lens id to the genre map", () => {
    localStorage.setItem(
      "trackspace",
      JSON.stringify({ scopeLensId: "combined" }),
    );
    const m = new Model();
    m.loadLS();
    expect(m.scopeLensId).toBe("genre_full");
  });

  it("persists the active lens and presets", () => {
    const m = new Model();
    m.lensId = "clap";
    const p = m.addLensPreset("My view");
    m.saveLS();
    const m2 = new Model();
    m2.loadLS();
    expect(m2.lensId).toBe(p.id);
    expect(m2.lensPresets.map((x) => x.name)).toEqual(["My view"]);
    expect(m2.lensPresets[0].baseLens).toBe("timbre");
  });

  it("persists the selected Mood axes", () => {
    localStorage.clear();
    const m = new Model();
    m.moodXAxis = "dark";
    m.moodYAxis = "warm";
    m.saveLS();
    const m2 = new Model();
    m2.loadLS();
    expect(m2.moodXAxis).toBe("dark");
    expect(m2.moodYAxis).toBe("warm");

    localStorage.setItem(
      "trackspace",
      JSON.stringify({ moodXAxis: "dark", moodYAxis: "dark" }),
    );
    const m3 = new Model();
    m3.loadLS();
    expect(m3.moodXAxis).toBe("dark");
    expect(m3.moodYAxis).toBe("loungy");
    expect(m3.moodSpread).toBe(false);

    m.moodSpread = true;
    m.saveLS();
    const m4 = new Model();
    m4.loadLS();
    expect(m4.moodSpread).toBe(true);
  });

  it("persists the colour mode and migrates the legacy cluster flag", () => {
    localStorage.clear();
    const m = new Model();
    m.colorMode = "key";
    m.saveLS();
    const m2 = new Model();
    m2.loadLS();
    expect(m2.colorMode).toBe("key");

    localStorage.setItem("trackspace", JSON.stringify({ colorByCluster: true }));
    const m3 = new Model();
    m3.loadLS();
    expect(m3.colorMode).toBe("cluster");
  });

  it("persists the per-variable selection-bloom ranges", () => {
    localStorage.clear();
    const m = new Model();
    m.selectionBloom = "cluster";
    m.setBloomRange(0.9, "cluster");
    m.setBloomRange(0.4, "tempo");
    m.saveLS();
    const m2 = new Model();
    m2.loadLS();
    expect(m2.selectionBloom).toBe("cluster");
    expect(m2.bloomRange("cluster")).toBeCloseTo(0.9, 6);
    expect(m2.bloomRange("tempo")).toBeCloseTo(0.4, 6);
    // Folder and predicted folder share one persisted slot.
    m2.setBloomRange(0.3, "head");
    expect(m2.bloomRange("folder")).toBeCloseTo(0.3, 6);
  });

  it("keeps a stored zero bloom range as the exact class", () => {
    localStorage.clear();
    localStorage.setItem(
      "trackspace",
      JSON.stringify({ bloomRanges: { tempo: 0 } }),
    );
    const m = new Model();
    m.loadLS();
    expect(m.bloomRange("tempo")).toBe(0);
  });

  it("migrates the legacy bloom range into every variable", () => {
    localStorage.clear();
    localStorage.setItem("trackspace", JSON.stringify({ bloomAmount: 0.7 }));
    const m = new Model();
    m.loadLS();
    expect(m.bloomRange("tempo")).toBeCloseTo(0.7, 6);
    expect(m.bloomRange("key")).toBeCloseTo(0.7, 6);
  });

  it("persists the predicted-folder confidence gate, defaulting to on", () => {
    localStorage.clear();
    const m = new Model();
    expect(m.headColorConfident).toBe(true);
    m.headColorConfident = false;
    m.saveLS();
    const m2 = new Model();
    m2.loadLS();
    expect(m2.headColorConfident).toBe(false);
  });

  it("applying a preset restores its display options", () => {
    const m = new Model();
    m.clusterWeights = { ...m.clusterWeights, rhythm: 0.5 };
    m.colorMode = "tempo";
    m.clusterResolution = 3;
    const p = m.addLensPreset("loud");
    m.clusterWeights = { ...m.clusterWeights, rhythm: 0.1 };
    m.colorMode = "folder";
    m.applyLensPreset(p);
    expect(m.lensId).toBe(p.id);
    expect(m.clusterWeights.rhythm).toBeCloseTo(0.5, 6);
    expect(m.colorMode).toBe("tempo");
    expect(m.clusterResolution).toBe(3);
  });

  it("deleting the active preset falls back to the default map lens", () => {
    const m = new Model();
    const p = m.addLensPreset("x");
    m.deleteLensPreset(p.id);
    expect(m.lensId).toBe("combined");
    expect(m.lensPresets).toEqual([]);
  });
});

describe("Model selection bloom", () => {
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

  it("steps the cursor through the colour modes and wraps", () => {
    const m = new Model();
    m.selectionBloom = "folder";
    m.moveSelectionBloom(1);
    expect(m.selectionBloom).toBe("cluster");
    m.moveSelectionBloom(-1);
    expect(m.selectionBloom).toBe("folder");
    // Backward from the first wraps to the last.
    m.moveSelectionBloom(-1);
    expect(m.selectionBloom).toBe("key");
  });

  it("blooms same-folder tracks by default", () => {
    const m = new Model();
    const a = makeTrack({ path: "House/a.mp3", folder: "House" });
    expect(m.trackBloomsWith(a, makeTrack({ path: "House/b.mp3", folder: "House" }))).toBe(true);
    expect(m.trackBloomsWith(a, makeTrack({ path: "Techno/c.mp3", folder: "Techno" }))).toBe(false);
  });

  it("filters and blooms on the same resolved tempo used for navigation", () => {
    const m = new Model();
    const t = makeTrack({ path: "a.mp3", bpm: 64, resolved_bpm: 128.12,
      audio_features: { tempo: 0.02, key: 0, mode: 1, energy: 0, danceability: 0 } });
    m.selectionBloom = "tempo";
    m.setBloomRange(0);
    expect(m.trackBloomsWith(t, makeTrack({ path: "b.mp3", bpm: 128 }))).toBe(true);
    expect(m.trackMatchesHoverTarget(t, { kind: "bpm", value: 64 })).toBe(false);
    expect(m.trackMatchesHoverTarget(t, { kind: "bpm", value: 128 })).toBe(true);
    m.filterRanges = { tempo: [0.35, 0.37] };
    expect(m.passesFilter(t)).toBe(true);
    expect(m.passesFilter({ ...t, resolved_bpm: null })).toBe(false);
  });

  it("blooms by cluster, key, tempo and predicted folder", () => {
    const m = new Model();
    const af = (key: number, mode: number) => ({
      tempo: 0.5,
      key,
      mode,
      energy: 0.5,
      danceability: 0.5,
    });
    // a/b share a key; c is five Camelot steps away (minor vs major).
    const a = makeTrack({ path: "a.mp3", bpm: 128, audio_features: af(0, 0) });
    const b = makeTrack({ path: "b.mp3", bpm: 129, audio_features: af(0, 0) });
    const c = makeTrack({ path: "c.mp3", bpm: 150, audio_features: af(4 / 12, 1) });

    m.selectionBloom = "cluster";
    m.clusterAssignments = new Map([
      ["a.mp3", 3],
      ["b.mp3", 3],
      ["c.mp3", 7],
    ]);
    expect(m.trackBloomsWith(a, b)).toBe(true);
    expect(m.trackBloomsWith(a, c)).toBe(false);

    // A finer level merges a and c into one microcluster; the bloom follows it.
    m.clusterResolutions = [0.4, 1.5, 3.0];
    m.clusterResolution = 1.5;
    m.clusterLevelAssignments = new Map([
      [0.4, m.clusterAssignments],
      [1.5, m.clusterAssignments],
      [3.0, new Map([["a.mp3", 11], ["b.mp3", 11], ["c.mp3", 11]])],
    ]);
    expect(m.trackBloomsWith(a, c)).toBe(false);
    expect(m.stepClusterBloom(1)).toBe(true);
    expect(m.clusterBloomResolution()).toBe(3.0);
    expect(m.trackBloomsWith(a, c)).toBe(true);
    // Stepping past the finest level clamps and reports no move.
    expect(m.stepClusterBloom(1)).toBe(false);
    expect(m.clusterBloomOffset).toBe(1);

    m.selectionBloom = "key";
    expect(m.trackBloomsWith(a, b)).toBe(true);
    expect(m.trackBloomsWith(a, c)).toBe(false);
    // A full range reaches ±6 Camelot steps, so c's five steps now bloom.
    m.setBloomRange(1);
    expect(m.trackBloomsWith(a, c)).toBe(true);

    m.selectionBloom = "tempo";
    m.setBloomRange(0);
    expect(m.trackBloomsWith(a, b)).toBe(false);
    // 0.5 → ±13%: 128 vs 129 blooms, 128 vs 150 does not.
    m.setBloomRange(0.5);
    expect(m.trackBloomsWith(a, b)).toBe(true);
    expect(m.trackBloomsWith(a, c)).toBe(false);

    m.selectionBloom = "head";
    m.folderPredictions = new Map([
      ["a.mp3", "Root/Techno"],
      ["b.mp3", "Root/Techno"],
      ["c.mp3", "Root/House"],
    ]);
    m.setBloomRange(0);
    expect(m.trackBloomsWith(a, b)).toBe(true);
    expect(m.trackBloomsWith(a, c)).toBe(false);
    // One parent level up, both predicted folders share "Root".
    m.setBloomRange(0.25);
    expect(m.trackBloomsWith(a, c)).toBe(true);
  });

  it("keeps a separate range per variable, sharing folder and predicted folder", () => {
    const m = new Model();
    m.setBloomRange(0.9, "tempo");
    m.setBloomRange(0.2, "cluster");
    // Widening the tempo range leaves the others untouched.
    expect(m.bloomRange("tempo")).toBeCloseTo(0.9, 6);
    expect(m.bloomRange("cluster")).toBeCloseTo(0.2, 6);
    expect(m.bloomRange("key")).toBe(0);
    // Folder and predicted folder are the same directory climb, so one slot.
    m.setBloomRange(0.4, "head");
    expect(m.bloomRange("folder")).toBeCloseTo(0.4, 6);
  });

  it("isolates the folder subtree for folder colour, the class otherwise", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "GENRES/Ambient/a.mp3", folder: "GENRES/Ambient", bpm: 128 }),
      makeTrack({ path: "GENRES/Ambient/sub/b.mp3", folder: "GENRES/Ambient/sub", bpm: 128 }),
      makeTrack({ path: "GENRES/dark/c.mp3", folder: "GENRES/dark", bpm: 150 }),
    ]);
    const a = m.trackByPath("GENRES/Ambient/a.mp3")!;

    // Folder colour: the whole subtree, like the left browser.
    m.selectionBloom = "folder";
    expect([...m.bloomPaths(a)].sort()).toEqual([
      "GENRES/Ambient/a.mp3",
      "GENRES/Ambient/sub/b.mp3",
    ]);

    // Any other variable: the range-aware bloom class.
    m.selectionBloom = "tempo";
    expect([...m.bloomPaths(a)].sort()).toEqual([
      "GENRES/Ambient/a.mp3",
      "GENRES/Ambient/sub/b.mp3",
    ]);
  });

  it("never blooms a track the variable cannot place", () => {
    const m = new Model();
    const a = makeTrack({ path: "a.mp3" });
    const b = makeTrack({ path: "b.mp3" });
    m.selectionBloom = "cluster";
    expect(m.trackBloomsWith(a, b)).toBe(false);
    m.selectionBloom = "head";
    expect(m.trackBloomsWith(a, b)).toBe(false);
    m.selectionBloom = "tempo";
    expect(m.trackBloomsWith(a, b)).toBe(false);
    m.selectionBloom = "key";
    expect(m.trackBloomsWith(a, b)).toBe(false);
  });
});

describe("Model selectPaths", () => {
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

  it("replaces the selection with the in-view paths", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    m.selected.add("c.mp3");
    m.selectPaths(["a.mp3", "b.mp3"], false);
    expect(m.selected).toEqual(new Set(["a.mp3", "b.mp3"]));
  });

  it("appends to the current selection instead of replacing", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    m.selected.add("c.mp3");
    m.selectPaths(["a.mp3"], true);
    expect(m.selected).toEqual(new Set(["a.mp3", "c.mp3"]));
  });

  it("skips hidden tracks", () => {
    const m = new Model();
    m.setAllTracks([
      makeTrack({ path: "a.mp3" }),
      makeTrack({ path: "b.mp3" }),
      makeTrack({ path: "c.mp3" }),
    ]);
    m.hidePaths(["b.mp3"]);
    m.selectPaths(["a.mp3", "b.mp3"], false);
    expect(m.selected).toEqual(new Set(["a.mp3"]));
  });

  it("clears the selection when a bare call re-selects the same target", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" }), makeTrack({ path: "b.mp3" })]);
    m.selected.add("a.mp3");
    m.selectPaths(["a.mp3"], false);
    expect(m.selected.size).toBe(0);
    // An append over the same target is a no-op, not a toggle.
    m.selected.add("a.mp3");
    m.selectPaths(["a.mp3"], true);
    expect(m.selected).toEqual(new Set(["a.mp3"]));
  });

  it("no-ops when nothing would change", () => {
    const m = new Model();
    m.setAllTracks([makeTrack({ path: "a.mp3" })]);
    const events: unknown[] = [];
    m.on("change", () => events.push("change"));
    // Empty target with an empty selection: nothing to select or clear.
    m.selectPaths([], false);
    expect(events.length).toBe(0);
  });
});

describe("Model view rules", () => {
  beforeEach(() => localStorage.clear());

  it("exposes the rule stack as the view modifiers", () => {
    const m = new Model();
    m.viewRules = [{ id: "vm-1", kind: "search", label: "kick" }];
    expect(m.viewModifiers).toEqual([
      { id: "vm-1", kind: "search", label: "kick" },
    ]);
  });

  it("hides a track whose rule does not match", () => {
    const m = new Model();
    const a = track("a.mp3", "lib");
    const b = track("b.mp3", "lib");
    m.setAllTracks([a, b]);
    m.viewRules = [
      {
        id: "vm-1",
        kind: "filters",
        label: "Tempo",
        matches: (t) => t.path === "a.mp3",
      },
    ];
    expect(m.isVisible(a)).toBe(true);
    expect(m.isVisible(b)).toBe(false);
    // The explicit-hidden predicate is untouched by the rule.
    expect(m.isTrackHidden(b)).toBe(false);
  });

  it("keeps a rule without a matcher from hiding anything", () => {
    const m = new Model();
    const b = track("b.mp3", "lib");
    m.setAllTracks([b]);
    m.viewRules = [{ id: "vm-1", kind: "search", label: "kick" }];
    expect(m.isVisible(b)).toBe(true);
  });
});

describe("Model feature filter ranges", () => {
  beforeEach(() => localStorage.clear());

  it("does not store a full-range filter as active", () => {
    const m = new Model();
    m.setFilterRange("energy", [0.2, 0.8]);
    expect(m.filterRanges).toEqual({ energy: [0.2, 0.8] });
    m.setFilterRange("energy", [0, 1]);
    expect(m.filterRanges).toEqual({});
  });

  it("only stores audio-feature axes", () => {
    const m = new Model();
    m.setFilterRange("moody", [0.2, 0.8]);
    expect(m.filterRanges).toEqual({});
    m.setFilterRange("energy", [0.2, 0.8]);
    expect(m.filterRanges).toEqual({ energy: [0.2, 0.8] });
  });

  it("drops persisted identity ranges and legacy custom tags on load", () => {
    localStorage.setItem(
      "trackspace",
      JSON.stringify({
        filterRanges: {
          old_tag: [0.1, 0.9],
          energy: [0.2, 0.8],
        },
      }),
    );
    const m = new Model();
    m.loadLS();
    expect(m.filterRanges).toEqual({ energy: [0.2, 0.8] });
  });

  it("filters Key on a wrapping circle-of-fifths arc", () => {
    const m = new Model();
    const feats = (key: number, mode: number): Track["audio_features"] => ({
      tempo: 0.5,
      key,
      mode,
      energy: 0.5,
      danceability: 0.5,
    });
    const c = { ...track("c.mp3", "lib"), audio_features: feats(0.5, 1) };
    const g = { ...track("g.mp3", "lib"), audio_features: feats(7 / 12, 1) };
    const b = { ...track("b.mp3", "lib"), audio_features: feats(11 / 12, 1) };
    const fsharp = { ...track("f.mp3", "lib"), audio_features: feats(0, 1) };

    m.filterRanges = { key: [0.5, 0.75] };
    expect(m.passesFilterTag(c, "key")).toBe(true);
    expect(m.passesFilterTag(g, "key")).toBe(true);
    expect(m.passesFilterTag(b, "key")).toBe(false);

    // B → F# wraps through 0 and keeps only those two keys.
    m.filterRanges = { key: [11 / 12, 0] };
    expect(m.passesFilterTag(b, "key")).toBe(true);
    expect(m.passesFilterTag(fsharp, "key")).toBe(true);
    expect(m.passesFilterTag(c, "key")).toBe(false);

    // A full key circle is not stored as an active filter.
    m.setFilterRange("key", [0, 1]);
    expect(m.filterRanges).toEqual({});
  });

  it("filters Mode categorically and drops unusable persisted mode ranges", () => {
    const m = new Model();
    const feats = (mode: number): Track["audio_features"] => ({
      tempo: 0.5,
      key: 0.5,
      mode,
      energy: 0.5,
      danceability: 0.5,
    });
    const major = { ...track("maj.mp3", "lib"), audio_features: feats(1) };
    const minor = { ...track("min.mp3", "lib"), audio_features: feats(0) };
    m.filterRanges = { mode: [1, 1] };
    expect(m.passesFilterTag(major, "mode")).toBe(true);
    expect(m.passesFilterTag(minor, "mode")).toBe(false);
    m.filterRanges = { mode: [0, 0] };
    expect(m.passesFilterTag(minor, "mode")).toBe(true);
    expect(m.passesFilterTag(major, "mode")).toBe(false);

    localStorage.setItem(
      "trackspace",
      JSON.stringify({
        filterRanges: { mode: [0.2, 0.8], energy: [0.2, 0.8] },
      }),
    );
    const loaded = new Model();
    loaded.loadLS();
    expect(loaded.filterRanges).toEqual({ energy: [0.2, 0.8] });
  });
});

describe("Model rule readouts", () => {
  beforeEach(() => localStorage.clear());

  function featureTrack(path: string, folder: string): Track {
    return {
      ...track(path, folder),
      bpm: 128,
      musical_key: "Am",
      audio_features: {
        tempo: 0.5,
        key: 0.25,
        mode: 1,
        energy: 0.5,
        danceability: 0.5,
      },
    };
  }

  it("names a folder target with its colour family", () => {
    const m = new Model();
    const rule = m.hoverTargetRule({ kind: "folder", prefix: "House/sub" })!;
    expect(rule.value).toBe("House/sub");
    expect(rule.icon).toBe("folder");
    expect(rule.colors).toHaveLength(1);
    expect(rule.title).toBe("House/sub");
    const nested = m.hoverTargetRule({ kind: "folder", prefix: "House/sub/deep" })!;
    expect(nested.colors).toHaveLength(2);
  });

  it("names the library root", () => {
    const m = new Model();
    const rule = m.hoverTargetRule({ kind: "folder", prefix: "" })!;
    expect(rule.value).toBe("Library root");
    expect(rule.title).toBe("Library root");
  });

  it("names a cluster with its label and hue", () => {
    const m = new Model();
    m.clusterNames = new Map([[3, "Deep house"]]);
    const rule = m.hoverTargetRule({ kind: "cluster", id: 3 })!;
    expect(rule.value).toBe("Deep house");
    expect(rule.icon).toBe("tag");
    expect(rule.colors).toHaveLength(1);
    expect(rule.title).toBe("Cluster 3");
  });

  it("matches cluster hover targets at any resolution", () => {
    const m = new Model();
    const a = track("a.mp3", "House");
    m.setAllTracks([a]);
    m.clusterResolution = 0.4;
    m.clusterAssignments = new Map([["a.mp3", 1]]);
    m.clusterLevelAssignments = new Map([
      [0.4, m.clusterAssignments],
      [1.5, new Map([["a.mp3", 7]])],
    ]);
    m.clusterLevelNames = new Map([
      [0.4, new Map([[1, "Broad"]])],
      [1.5, new Map([[7, "Micro"]])],
    ]);
    const target = { kind: "cluster" as const, id: 7, resolution: 1.5 };
    expect(m.trackMatchesHoverTarget(a, target)).toBe(true);
    expect(m.trackMatchesHoverTarget(a, { kind: "cluster", id: 1 })).toBe(true);
    const rule = m.hoverTargetRule(target)!;
    expect(rule.value).toBe("Micro");
    expect(m.clusterNameAt(1.5, 7)).toBe("Micro");
  });

  it("names a BPM and key target", () => {
    const m = new Model();
    expect(m.hoverTargetRule({ kind: "bpm", value: 128.4 })!.value).toBe(
      "128 BPM ±2",
    );
    expect(m.hoverTargetRule({ kind: "key", value: "Am" })!.value).toBe("Key Am");
  });

  it("colours BPM and key targets from a matching track's audio features", () => {
    const m = new Model();
    m.setAllTracks([featureTrack("a.mp3", "House")]);
    expect(m.hoverTargetRule({ kind: "bpm", value: 128 })!.colors).toHaveLength(1);
    expect(m.hoverTargetRule({ kind: "key", value: "Am" })!.colors).toHaveLength(1);
    // No matching track → neutral, as before.
    expect(m.hoverTargetRule({ kind: "key", value: "C" })!.colors).toEqual([]);
  });

  it("names a track target by title, falling back to filename", () => {
    const m = new Model();
    m.setAllTracks([{ ...track("a.mp3", "x"), title: "Untitled" }]);
    expect(m.hoverTargetRule({ kind: "track", path: "a.mp3" })!.value).toBe(
      "Untitled",
    );
    expect(m.hoverTargetRule({ kind: "track", path: "b.mp3" })!.value).toBe(
      "b.mp3",
    );
  });

  it("uses a path set's own label, else its size", () => {
    const m = new Model();
    expect(
      m.hoverTargetRule({
        kind: "paths",
        paths: ["a.mp3", "b.mp3"],
        label: "120–130 BPM",
      })!.value,
    ).toBe("120–130 BPM");
    expect(m.hoverTargetRule({ kind: "paths", paths: ["a.mp3"] })!.value).toBe(
      "1 track",
    );
  });

  it("matches paths targets by set membership", () => {
    const m = new Model();
    const a = track("a.mp3", "House");
    const b = track("b.mp3", "House");
    m.setAllTracks([a, b]);
    const target = { kind: "paths" as const, paths: ["a.mp3", "c.mp3"] };
    expect(m.trackMatchesHoverTarget(a, target)).toBe(true);
    expect(m.trackMatchesHoverTarget(b, target)).toBe(false);
    // A new array on the same target object is reflected (no stale cache).
    target.paths = ["b.mp3"];
    expect(m.trackMatchesHoverTarget(a, target)).toBe(false);
    expect(m.trackMatchesHoverTarget(b, target)).toBe(true);
  });

  it("names the bloom's folder at its current range", () => {
    const m = new Model();
    m.selectionBloom = "folder";
    const t = featureTrack("House/sub/deep/a.mp3", "House/sub/deep");
    m.setBloomRange(0, "folder");
    expect(m.bloomRule(t).value).toBe("House/sub/deep");
    m.setBloomRange(0.25, "folder");
    expect(m.bloomRule(t).value).toBe("House/sub");
    expect(m.bloomRule(t).title).toContain("parent");
  });

  it("names the bloom's tempo with its tolerance", () => {
    const m = new Model();
    m.selectionBloom = "tempo";
    const t = featureTrack("a.mp3", "x");
    m.setBloomRange(0, "tempo");
    expect(m.bloomRule(t).value).toBe("128 BPM");
    m.setBloomRange(0.4, "tempo");
    expect(m.bloomRule(t).value).toBe("128 BPM ±10%");
  });

  it("names the bloom's key with its step count", () => {
    const m = new Model();
    m.selectionBloom = "key";
    const t = featureTrack("a.mp3", "x");
    m.setBloomRange(0, "key");
    expect(m.bloomRule(t).value).toBe("Key Am");
    m.setBloomRange(0.5, "key");
    expect(m.bloomRule(t).value).toBe("Key Am ±3 steps");
  });

  it("names a single-folder selection with its colour family", () => {
    const m = new Model();
    m.setAllTracks([track("House/a.mp3", "House")]);
    m.selected = new Set(["House/a.mp3"]);
    const rule = m.selectionRule()!;
    expect(rule.value).toBe("House");
    expect(rule.colors).toHaveLength(1);
  });

  it("caps a multi-folder selection and lists it on hover", () => {
    const m = new Model();
    m.setAllTracks([
      track("House/a.mp3", "House"),
      track("Techno/b.mp3", "Techno"),
      track("Trance/c.mp3", "Trance"),
      track("Disco/d.mp3", "Disco"),
    ]);
    m.selected = new Set([
      "House/a.mp3",
      "Techno/b.mp3",
      "Trance/c.mp3",
      "Disco/d.mp3",
    ]);
    const rule = m.selectionRule()!;
    expect(rule.value).toBe("Disco, House +2 more");
    expect(rule.title?.split("\n")).toEqual([
      "Disco",
      "House",
      "Techno",
      "Trance",
    ]);
    expect(rule.colors).toHaveLength(0);
  });
});

describe("Model eval-mode persistence", () => {
  beforeEach(() => localStorage.clear());

  it("writes nothing to localStorage while eval mode is on", () => {
    const m = new Model();
    m.hoverPreview = true;
    m.showExternal = true;
    m.setEvalMode(true);
    m.saveLS();
    // The in-memory state still changed for the session…
    expect(m.hoverPreview).toBe(true);
    // …but a fresh model reads the untouched normal-mode storage.
    const m2 = new Model();
    m2.loadLS();
    expect(m2.hoverPreview).toBe(false);
    expect(m2.showExternal).toBe(false);
  });

  it("persists normally outside eval mode", () => {
    const m = new Model();
    m.hoverPreview = true;
    m.showExternal = true;
    m.saveLS();
    const m2 = new Model();
    m2.loadLS();
    expect(m2.hoverPreview).toBe(true);
    expect(m2.showExternal).toBe(true);
  });
});

describe("Model 3-D orbit view", () => {
  beforeEach(() => localStorage.clear());

  it("defaults to off, with the default perspective strength", () => {
    expect(new Model().view3d).toEqual({
      on: false,
      yaw: 0.6,
      pitch: 0.35,
      persp: DEFAULT_PERSPECTIVE,
    });
  });

  it("persists the orbit and the perspective strength", () => {
    const m = new Model();
    m.view3d = { on: true, yaw: 1.2, pitch: 0.4, persp: 0.2 };
    m.saveLS();
    const m2 = new Model();
    m2.loadLS();
    expect(m2.view3d).toEqual({ on: true, yaw: 1.2, pitch: 0.4, persp: 0.2 });
  });

  it("falls back to defaults for garbage persisted input", () => {
    const defaults = {
      on: false,
      yaw: 0.6,
      pitch: 0.35,
      persp: DEFAULT_PERSPECTIVE,
    };
    for (const stored of [
      { view3d: "bogus" },
      { view3d: { on: "yes", yaw: 1.2, pitch: 0.4 } },
      { view3d: { on: true } },
      { view3d: { on: true, yaw: "1.2", pitch: 0.4 } },
      { view3d: { on: false, yaw: 1.2, pitch: 0.4 } },
    ]) {
      localStorage.setItem("trackspace", JSON.stringify(stored));
      const m = new Model();
      m.loadLS();
      expect(m.view3d).toEqual(defaults);
    }
  });

  it("keeps a stored perspective with a legacy orbit, sanitised", () => {
    // A pre-slider orbit has no `persp`: the default fills it in. A junk or
    // out-of-range value is clamped without rejecting the orbit itself.
    localStorage.setItem(
      "trackspace",
      JSON.stringify({ view3d: { on: true, yaw: 0.4, pitch: 0.2 } }),
    );
    const legacy = new Model();
    legacy.loadLS();
    expect(legacy.view3d.persp).toBe(DEFAULT_PERSPECTIVE);

    localStorage.setItem(
      "trackspace",
      JSON.stringify({ view3d: { on: false, yaw: 0.4, pitch: 0.2, persp: 99 } }),
    );
    const clamped = new Model();
    clamped.loadLS();
    expect(clamped.view3d.persp).toBe(MAX_PERSPECTIVE);

    localStorage.setItem(
      "trackspace",
      JSON.stringify({ view3d: { on: false, yaw: 0.4, pitch: 0.2, persp: "x" } }),
    );
    const junk = new Model();
    junk.loadLS();
    expect(junk.view3d.persp).toBe(DEFAULT_PERSPECTIVE);
  });

  it("clamps a persisted pitch to ±MAX_PITCH", () => {
    localStorage.setItem(
      "trackspace",
      JSON.stringify({ view3d: { on: true, yaw: 0.4, pitch: 99 } }),
    );
    const m = new Model();
    m.loadLS();
    expect(m.view3d).toEqual({
      on: true,
      yaw: 0.4,
      pitch: MAX_PITCH,
      persp: DEFAULT_PERSPECTIVE,
    });

    localStorage.setItem(
      "trackspace",
      JSON.stringify({ view3d: { on: true, yaw: 0.4, pitch: -99 } }),
    );
    const m2 = new Model();
    m2.loadLS();
    expect(m2.view3d).toEqual({
      on: true,
      yaw: 0.4,
      pitch: -MAX_PITCH,
      persp: DEFAULT_PERSPECTIVE,
    });
  });

  it("is3d only for a projection lens with the view on, outside eval mode", () => {
    const m = new Model();
    expect(m.is3d).toBe(false);
    m.view3d = { on: true, yaw: 0.6, pitch: 0.35, persp: DEFAULT_PERSPECTIVE };
    // Projection lens: 3-D.
    m.lensId = "combined";
    expect(m.is3d).toBe(true);
    // Deterministic lens: stays 2-D.
    m.lensId = "camelot";
    expect(m.is3d).toBe(false);
    // Eval gallery forces 2-D even for a projection lens.
    m.lensId = "combined";
    m.setEvalMode(true);
    expect(m.is3d).toBe(false);
    m.setEvalMode(false);
    expect(m.is3d).toBe(true);
    // Toggle off.
    m.view3d = { on: false, yaw: 0.6, pitch: 0.35, persp: DEFAULT_PERSPECTIVE };
    expect(m.is3d).toBe(false);
  });

  it("shows3d follows is3d, plus the still-blending collapse state", () => {
    const m = new Model();
    m.lensId = "combined";
    // Not armed, not blending: neither renders 3-D.
    expect(m.is3d).toBe(false);
    expect(m.shows3d).toBe(false);
    // Armed (mid-entry or full): both render 3-D.
    m.view3d = { on: true, yaw: 0.6, pitch: 0.35, persp: DEFAULT_PERSPECTIVE };
    expect(m.is3d).toBe(true);
    expect(m.shows3d).toBe(true);
    // Turned off but still blending back: the collapse tween keeps rendering 3-D.
    m.view3d = { on: false, yaw: 0.6, pitch: 0.35, persp: DEFAULT_PERSPECTIVE };
    m.view3dBlend = 0.5;
    expect(m.is3d).toBe(false);
    expect(m.shows3d).toBe(true);
    // Blend reaches 0: rendering falls back to 2-D.
    m.view3dBlend = 0;
    expect(m.shows3d).toBe(false);
  });

  it("shows3d honours the lens and eval gates, not just the blend", () => {
    const m = new Model();
    m.lensId = "camelot";
    m.view3dBlend = 0.5;
    expect(m.shows3d).toBe(false);
    m.lensId = "combined";
    expect(m.shows3d).toBe(true);
    m.setEvalMode(true);
    expect(m.shows3d).toBe(false);
  });

  it("eval dims drive is3d/shows3d and reset when eval ends", () => {
    const m = new Model();
    m.view3d = { on: false, yaw: 0.6, pitch: 0.35, persp: DEFAULT_PERSPECTIVE };
    m.setEvalMode(true);
    expect(m.evalDims).toBe(2);
    expect(m.is3d).toBe(false);
    expect(m.shows3d).toBe(false);

    m.setEvalDims(3);
    expect(m.is3d).toBe(true);
    expect(m.shows3d).toBe(true);
    // The eval dimensionality does not depend on the production lens kind.
    m.lensId = "camelot";
    expect(m.is3d).toBe(true);

    m.view3dBlend = 0.4;
    m.setEvalDims(2);
    expect(m.is3d).toBe(false);
    // The collapse tween keeps rendering 3-D until the blend reaches 0.
    expect(m.shows3d).toBe(true);
    m.view3dBlend = 0;
    expect(m.shows3d).toBe(false);

    m.setEvalDims(3);
    m.setEvalMode(false);
    expect(m.evalDims).toBe(2);
    expect(m.is3d).toBe(false);
    expect(m.view3dBlend).toBe(0);
  });

  it("loadLS snaps the blend to the persisted on/off state", () => {
    localStorage.setItem(
      "trackspace",
      JSON.stringify({ view3d: { on: true, yaw: 0.6, pitch: 0.35 } }),
    );
    const m = new Model();
    m.loadLS();
    expect(m.view3dBlend).toBe(1);

    localStorage.setItem(
      "trackspace",
      JSON.stringify({ view3d: { on: false, yaw: 0.6, pitch: 0.35 } }),
    );
    const m2 = new Model();
    m2.loadLS();
    expect(m2.view3dBlend).toBe(0);
  });

  it("does not persist the blend (it is transient)", () => {
    const m = new Model();
    m.view3d = { on: true, yaw: 1.2, pitch: 0.4, persp: DEFAULT_PERSPECTIVE };
    m.view3dBlend = 0.3; // mid-tween
    m.saveLS();
    const m2 = new Model();
    m2.loadLS();
    // The reloaded view starts fully on, not frozen mid-tween.
    expect(m2.view3dBlend).toBe(1);
  });
});

describe("Model layout mode and perplexity", () => {
  beforeEach(() => localStorage.clear());

  it("defaults to hierarchical with no perplexity override and persists changes", () => {
    const m = new Model();
    expect(m.layoutModeFor()).toBe("hierarchical");
    expect(m.perplexityFor()).toBeNull();
    m.setLayoutModeForActiveView("tsne");
    m.setPerplexityForActiveView(35);
    m.saveLS();
    const m2 = new Model();
    m2.loadLS();
    expect(m2.layoutModeFor()).toBe("tsne");
    expect(m2.perplexityFor()).toBe(35);
    expect(Model.DEFAULT_PERPLEXITY).toBe(75);
    // The default 75 clears the override rather than recording it explicitly.
    m2.setPerplexityForActiveView(Model.DEFAULT_PERPLEXITY);
    expect(m2.perplexityFor()).toBeNull();
    // Invalid persisted values fall back to the defaults.
    localStorage.setItem(
      "trackspace",
      JSON.stringify({ layoutMode: "bogus", perplexity: 999 }),
    );
    const m3 = new Model();
    m3.loadLS();
    expect(m3.layoutModeFor()).toBe("hierarchical");
    expect(m3.perplexityFor()).toBeNull();
  });
});

describe("Model projection tuning persistence", () => {
  beforeEach(() => localStorage.clear());

  it("defaults to the production tuning and persists changes", () => {
    const m = new Model();
    expect(m.projectionTuning.pcaDim).toBe(50);
    expect(m.projectionTuning.folderBasisMode).toBe("centroids");
    expect(m.projectionTuning.featuresMask).toBe("111111");
    m.setProjectionTuningForActiveView({
      ...m.projectionTuning,
      pcaDim: 32,
      featuresMask: "101011",
      scaleFolders: false,
    });
    m.saveLS();
    const m2 = new Model();
    m2.loadLS();
    expect(m2.projectionTuning.pcaDim).toBe(32);
    expect(m2.projectionTuning.featuresMask).toBe("101011");
    expect(m2.projectionTuning.scaleFolders).toBe(false);
    // Invalid stored fields fall back per field, out-of-range values clamp.
    localStorage.setItem(
      "trackspace",
      JSON.stringify({
        projectionTuning: {
          pcaDim: 9999,
          folderBasisMode: "bogus",
          featuresMask: "102",
          coarseLevels: "x",
          scaleFolders: "yes",
        },
      }),
    );
    const m3 = new Model();
    m3.loadLS();
    expect(m3.projectionTuning.pcaDim).toBe(512);
    expect(m3.projectionTuning.folderBasisMode).toBe("centroids");
    expect(m3.projectionTuning.featuresMask).toBe("111111");
    expect(m3.projectionTuning.coarseLevels).toBe(16);
    expect(m3.projectionTuning.scaleFolders).toBe(true);
  });
});

describe("Model per-dimensionality t-SNE iteration budget", () => {
  beforeEach(() => localStorage.clear());

  it("shares one budget per dimensionality across every lens", () => {
    const m = new Model();
    m.genreFullEnabled = true;
    m.lensId = "genre_full";
    m.view3d = { on: false, yaw: 0.6, pitch: 0.35, persp: DEFAULT_PERSPECTIVE };
    m.setTsneIterationForActiveView(300, 150);
    m.view3d.on = true;
    m.setTsneIterationForActiveView(500, 250);
    m.saveLS();

    const m2 = new Model();
    m2.loadLS();
    m2.genreFullEnabled = true;
    m2.lensId = "genre_full";
    // 2-D and 3-D keep their own budgets.
    m2.view3d = { on: false, yaw: 0.6, pitch: 0.35, persp: DEFAULT_PERSPECTIVE };
    expect(m2.tsneIterationFor()).toEqual({ nIter: 300, early: 150 });
    m2.view3d.on = true;
    expect(m2.tsneIterationFor()).toEqual({ nIter: 500, early: 250 });
    // A different lens in the same 2-D dimension shares the 2-D budget.
    m2.view3d.on = false;
    m2.lensId = "clap";
    expect(m2.tsneIterationFor()).toEqual({ nIter: 300, early: 150 });
  });

  it("migrates a legacy global override to the active saved dimension only", () => {
    localStorage.setItem(
      "trackspace",
      JSON.stringify({
        lensId: "genre_full",
        view3d: { on: false, yaw: 0.6, pitch: 0.35 },
        // Legacy global shape: one budget for every view.
        tsneIteration: { nIter: 500, early: 250 },
      }),
    );
    const m = new Model();
    m.loadLS();
    // The legacy override lands on the active saved dimensionality (2-D)…
    m.genreFullEnabled = true;
    expect(m.tsneIterationFor()).toEqual({ nIter: 500, early: 250 });
    // …and nowhere else: 3-D keeps the default Balanced budget.
    m.view3d.on = true;
    expect(m.tsneIterationFor()).toEqual({ nIter: 250, early: 150 });
    // …but it is shared across every 2-D lens.
    m.view3d.on = false;
    m.lensId = "clap";
    expect(m.tsneIterationFor()).toEqual({ nIter: 500, early: 250 });
  });

  it("migrates a legacy per-view (lens:dims) map to per-dimensionality", () => {
    localStorage.setItem(
      "trackspace",
      JSON.stringify({
        lensId: "clap",
        view3d: { on: false, yaw: 0.6, pitch: 0.35 },
        // Old per-view shape: keyed by lens + dimensionality.
        tsneIteration: {
          "clap:d2": { nIter: 200, early: 100 },
          "genre_full:d2": { nIter: 900, early: 800 },
          "genre_full:d3": { nIter: 300, early: 150 },
          "rhythm:d3": { nIter: 400, early: 200 },
        },
      }),
    );
    const m = new Model();
    m.loadLS();
    m.genreFullEnabled = true;
    m.lensId = "clap";
    // The active dimension prefers the active saved lens (clap), not genre.
    m.view3d = { on: false, yaw: 0.6, pitch: 0.35, persp: DEFAULT_PERSPECTIVE };
    expect(m.tsneIterationFor()).toEqual({ nIter: 200, early: 100 });
    // The other dimension picks the genre entry deterministically.
    m.view3d.on = true;
    expect(m.tsneIterationFor()).toEqual({ nIter: 300, early: 150 });
  });

  it("migrates a legacy per-view map's other dimension to the first sorted valid entry", () => {
    localStorage.setItem(
      "trackspace",
      JSON.stringify({
        lensId: "clap",
        view3d: { on: false, yaw: 0.6, pitch: 0.35 },
        // No genre entry for 3-D: the non-active dimension falls back to the
        // first sorted valid entry (rhythm < tempo).
        tsneIteration: {
          "tempo:d3": { nIter: 400, early: 200 },
          "rhythm:d3": { nIter: 300, early: 150 },
          "clap:d2": { nIter: 200, early: 100 },
        },
      }),
    );
    const m = new Model();
    m.loadLS();
    m.view3d = { on: false, yaw: 0.6, pitch: 0.35, persp: DEFAULT_PERSPECTIVE };
    expect(m.tsneIterationFor()).toEqual({ nIter: 200, early: 100 });
    m.view3d.on = true;
    expect(m.tsneIterationFor()).toEqual({ nIter: 300, early: 150 });
  });

  it("defaults to Balanced 250/150 and keeps the per-dimensionality map fresh", () => {
    const m = new Model();
    m.genreFullEnabled = true;
    m.lensId = "genre_full";
    expect(m.tsneIterationFor()).toEqual({ nIter: 250, early: 150 });
    // A non-default override is stored; setting the default (or null) clears it.
    m.setTsneIterationForActiveView(500, 250);
    expect(m.tsneIterationFor()).toEqual({ nIter: 500, early: 250 });
    expect(Object.keys(m.tsneIteration)).toHaveLength(1);
    m.setTsneIterationForActiveView(250, 150);
    expect(m.tsneIterationFor()).toEqual({ nIter: 250, early: 150 });
    expect(Object.keys(m.tsneIteration)).toHaveLength(0);
    m.setTsneIterationForActiveView(500, 250);
    m.setTsneIterationForActiveView(null, null);
    expect(m.tsneIterationFor()).toEqual({ nIter: 250, early: 150 });
    expect(Object.keys(m.tsneIteration)).toHaveLength(0);
  });
});

describe("Model resetLibraryState", () => {
  beforeEach(() => localStorage.clear());

  it("clears library-scoped state in place while keeping persistent view settings", () => {
    const m = new Model();
    m.setAllTracks([track("a.mp3", "r/one"), track("b.mp3", "r/two")]);
    m.selected.add("a.mp3");
    m.folder = "r/one";
    m.embeddingPositions.set("a.mp3", { x: 0.2, y: 0.3 });
    m.scopePositions.set("a.mp3", { x: 0.4, y: 0.5 });
    m.scope = { cx: 0.5, cy: 0.5, cz: 0.5, r: 0.2 } as never;
    m.clusterAssignments.set("a.mp3", 1);
    m.clusterNames.set(1, "Techno");
    m.clusterRevision = "rev-1";
    m.clustersAvailable = true;
    m.clusterResolutions = [1, 1.5];
    m.clusterTree = [{ id: 1, children: [], size: 2 } as never];
    m.trackStructure.set("a.mp3", {} as never);
    m.searchSections.set("a.mp3", 0.5);
    m.folderPredictions.set("a.mp3", "r/one");
    m.folderPredictionsLoaded = true;
    m.hiddenPaths.add("a.mp3");
    m.hiddenFolderPrefixes.add("r/one");
    m.filterRanges = { camelot_x: [0, 0.5] };
    m.queueStatus = { kinds: {}, order: [], epoch: 1 } as never;
    m.vp = { ox: 12, oy: -4, zoom: 2 };
    // Persistent view settings must survive the switch.
    m.colorMode = "cluster";
    const weightsBefore = { ...m.clusterWeights };
    const lensBefore = m.lens().id;

    m.resetLibraryState();

    expect(m.allTracks).toEqual([]);
    expect(m.selected.size).toBe(0);
    expect(m.folder).toBe("");
    expect(m.embeddingPositions.size).toBe(0);
    expect(m.scopePositions.size).toBe(0);
    expect(m.scope).toBeNull();
    expect(m.clusterAssignments.size).toBe(0);
    expect(m.clusterNames.size).toBe(0);
    expect(m.clusterRevision).toBeNull();
    expect(m.clustersAvailable).toBe(false);
    expect(m.clusterResolutions).toEqual([]);
    expect(m.clusterTree).toEqual([]);
    expect(m.trackStructure.size).toBe(0);
    expect(m.searchSections.size).toBe(0);
    expect(m.folderPredictions.size).toBe(0);
    expect(m.folderPredictionsLoaded).toBe(false);
    expect(m.hiddenPaths.size).toBe(0);
    expect(m.hiddenFolderPrefixes.size).toBe(0);
    expect(m.filterRanges).toEqual({});
    expect(m.queueStatus).toBeNull();
    expect(m.vp).toEqual({ ox: 0, oy: 0, zoom: 1 });
    expect(m.colorMode).toBe("cluster");
    expect(m.clusterWeights).toEqual(weightsBefore);
    expect(m.lens().id).toBe(lensBefore);
  });
});
