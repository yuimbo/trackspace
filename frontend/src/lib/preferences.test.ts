import { beforeEach, describe, expect, it } from "vitest";
import {
  PREFERENCES,
  decodePreferences,
  encodePreferences,
  migrateTsneIteration,
  type Preferences,
} from "./preferences";
import { DEFAULT_PROJECTION_TUNING } from "./projection-tuning";
import { Model } from "../model";
import { DEFAULT_PERSPECTIVE } from "./camera3d";

const PREF_NAMES = Object.keys(PREFERENCES) as Array<keyof Preferences>;

describe("preferences registry", () => {
  beforeEach(() => localStorage.clear());

  it("declares key/default/parse/serialize for every entry", () => {
    for (const name of PREF_NAMES) {
      const entry = PREFERENCES[name];
      expect(entry.key).toBe(name);
      expect(typeof entry.parse).toBe("function");
      expect(typeof entry.serialize).toBe("function");
      expect(entry.default).toBeDefined();
    }
  });

  it("decodes empty and non-object input to defaults", () => {
    const defaults = decodePreferences({});
    for (const name of PREF_NAMES) {
      expect(defaults[name]).toEqual(PREFERENCES[name].default);
    }
    expect(decodePreferences(null)).toEqual(defaults);
    expect(decodePreferences("bogus")).toEqual(defaults);
    expect(decodePreferences([1, 2, 3])).toEqual(defaults);
    expect(decodePreferences(42)).toEqual(defaults);
  });

  it("round-trips encoded preferences through the registry", () => {
    const defaults = decodePreferences({});
    const custom: Preferences = {
      ...defaults,
      filterRanges: { energy: [0.2, 0.8] },
      hoverPreview: true,
      previewVolume: 0.4,
      lensId: "timbre",
      scopeLensId: "camelot",
      clusterResolution: 2.5,
      colorMode: "key",
      selectionBloom: "tempo",
      bloomRanges: { ...defaults.bloomRanges, tempo: 0.3, key: 0 },
      clusterBloomOffset: 2,
      headColorConfident: false,
      clusterWeights: { ...defaults.clusterWeights, maest: 0.15 },
      genreWeights: { ...defaults.genreWeights, maest: 0.25 },
      trainFolders: ["House", "Techno"],
      showExternal: true,
      sidebarTab: "clusters",
      view3d: { on: true, yaw: 1.2, pitch: -0.4, persp: 0.25 },
      motionExposureMs: 20,
      motionMaxPx: 96,
      externalOpacity: 0.7,
      colorContrast: 1.8,
      shading: { azimuth: 210, elevation: 30, shadowEdge: 0.4, shadowTone: 0.35 },
      layoutMode: "tsne",
      perplexity: 35,
      projectionTuning: {
        ...DEFAULT_PROJECTION_TUNING,
        pcaDim: 32,
        featuresMask: "101011",
        scaleFolders: false,
      },
      moodXAxis: "dark",
      moodYAxis: "warm",
      moodSpread: true,
    };
    const persisted = encodePreferences(custom);
    expect(persisted.lensId).toBe("timbre");
    expect(decodePreferences(JSON.parse(JSON.stringify(persisted)))).toEqual(
      custom,
    );
  });

  it("falls back to defaults for corrupt values", () => {
    const defaults = decodePreferences({});
    const decoded = decodePreferences({
      filterRanges: "nope",
      hoverPreview: "yes",
      previewVolume: 0,
      lensId: "preset:1",
      scopeLensId: 42,
      clusterResolution: -1,
      colorMode: "bogus",
      selectionBloom: "bogus",
      bloomRanges: "bad",
      clusterBloomOffset: 1.5,
      headColorConfident: "bogus",
      clusterWeights: { unknown: 2 },
      genreWeights: null,
      trainFolders: ["House", 3, null],
      showExternal: "yes",
      sidebarTab: "bogus",
      view3d: { on: true },
      motionExposureMs: "x",
      motionMaxPx: "x",
      externalOpacity: "x",
      colorContrast: "x",
      shading: "x",
      layoutMode: "bogus",
      perplexity: 999,
      projectionTuning: "x",
      moodXAxis: 7,
      moodYAxis: 7,
      moodSpread: 1,
    });
    expect(decoded).toEqual({
      ...defaults,
      trainFolders: ["House"],
    });
  });

  it("migrates legacy stored fields", () => {
    const black = decodePreferences({
      colorByCluster: true,
      bloomAmount: 0.7,
      lensId: "combined",
      scopeLensId: "supervised",
      externalOpacity: 0.5,
      filterRanges: {
        "audio:tempo": [0.2, 0.8],
        energy: [0, 1],
        old_tag: [0.1, 0.9],
      },
      clusterWeights: { maest: 2, unknown: 1 },
    });
    expect(black.colorMode).toBe("cluster");
    expect(black.bloomRanges.tempo).toBeCloseTo(0.7, 6);
    expect(black.bloomRanges.key).toBeCloseTo(0.7, 6);
    expect(black.lensId).toBe("genre_full");
    expect(black.scopeLensId).toBe("genre_full");
    expect(black.externalOpacity).toBe(0.3);
    expect(black.filterRanges).toEqual({ tempo: [0.2, 0.8] });
    expect(black.clusterWeights.maest).toBe(1);
    expect(black.clusterWeights).not.toHaveProperty("unknown");

    const legacyRange = decodePreferences({
      bloomRange: 0.25,
      bloomAmount: 0.7,
    });
    expect(legacyRange.bloomRanges.folder).toBeCloseTo(0.25, 6);
  });

  it("migrates legacy t-SNE iteration shapes", () => {
    expect(
      migrateTsneIteration(
        { nIter: 500, early: 250 },
        { threeD: false, lensId: "genre_full" },
      ),
    ).toEqual({ d2: { nIter: 500, early: 250 } });
    expect(
      migrateTsneIteration(
        {
          "clap:d2": { nIter: 200, early: 100 },
          "genre_full:d2": { nIter: 900, early: 800 },
        },
        { threeD: false, lensId: "timbre" },
      ),
    ).toEqual({ d2: { nIter: 200, early: 100 } });
    expect(
      migrateTsneIteration("junk", { threeD: true, lensId: "clap" }),
    ).toEqual({});
  });

  it("persists through Model with every registry key present", () => {
    const m = new Model();
    m.lensId = "clap";
    m.sidebarTab = "clusters";
    m.moodXAxis = "dark";
    m.moodYAxis = "warm";
    m.view3d = {
      on: true,
      yaw: 1.1,
      pitch: 0.2,
      persp: DEFAULT_PERSPECTIVE,
    };
    m.saveLS();
    const stored = JSON.parse(localStorage.getItem("trackspace")!);
    for (const name of PREF_NAMES) {
      expect(stored).toHaveProperty(PREFERENCES[name].key);
    }
    expect(stored).toHaveProperty("folder");
    expect(stored).toHaveProperty("recursive");
    expect(stored).toHaveProperty("tsneIteration");

    const m2 = new Model();
    m2.loadLS();
    expect(m2.lensId).toBe("timbre");
    expect(m2.sidebarTab).toBe("clusters");
    expect(m2.moodXAxis).toBe("dark");
    expect(m2.moodYAxis).toBe("warm");
    expect(m2.view3d).toEqual(m.view3d);
  });

  it("recovers from corrupt JSON in Model.loadLS", () => {
    localStorage.setItem("trackspace", "{not json");
    const m = new Model();
    m.loadLS();
    expect(m.lensId).toBe("genre_full");
    expect(m.previewVolume).toBe(PREFERENCES.previewVolume.default);
    expect(m.sidebarTab).toBe("folders");
  });
});
