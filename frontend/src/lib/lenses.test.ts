import { describe, expect, it } from "vitest";
import type { Track } from "../model";
import {
  BPM_HI,
  BPM_LO,
  CAMELOT_SPREAD_RADIUS,
  TEMPO_SPREAD_RADIUS,
  availableLenses,
  bpmSpiralXY,
  camelotGuide,
  camelotCode,
  camelotSpreadAnchor,
  trackKey,
  camelotPosition,
  camelotXY,
  getLens,
  lensWaitSources,
  lensWeights,
  nextLensId,
  NEIGHBOR_SPREAD_INTERPOLATION,
  prevLensId,
  embeddingSpreadOffsets,
  scopeLenses,
  spiralGuide,
  tempoSpreadAnchor,
  tempoSpiralPosition,
  trackTempoNorm,
  trackBpm,
  BUILTIN_LENSES,
  GENRE_FULL_LENS,
  GENRE_FULL_SOURCES,
  GENRE_FULL_WEIGHTS,
} from "./lenses";

function track(over: Partial<Track> = {}): Track {
  return {
    path: "a.mp3",
    filename: "a.mp3",
    folder: "",
    artist: "",
    title: "",
    ...over,
  };
}

/** Cached feature row: key is a circle-of-fifths angle mapped to [0,1). */
function feats(key: number, mode: number, tempo: number) {
  return { key, mode, tempo, energy: 0.5, danceability: 0.5 };
}

const polar = (p: { x: number; y: number }) => {
  const dx = p.x - 0.5;
  const dy = p.y - 0.5;
  return { angle: Math.atan2(dy, dx), r: Math.hypot(dx, dy) * 2 };
};

const KEY_TURNS: Record<string, number> = {
  C: 0,
  G: 1,
  D: 2,
  A: 3,
  E: 4,
  B: 5,
  "F#": 6,
  F: 11,
};

const keyTurn = (k: string) => (KEY_TURNS[k] / 12 + 0.5) % 1;

describe("track key resolution", () => {
  it("uses mapped tags before predictions, then audio, including zero turns", () => {
    const raw = track({ musical_key: "G", audio_features: feats(keyTurn("G"), 1, 0.3) });
    const model = { ...raw, predicted_key: "Am", predicted_key_turns: keyTurn("A") };
    const tag = { ...model, embedded_key: "F#", embedded_key_turns: keyTurn("F#") };
    expect(trackKey(tag).name).toBe("F#");
    expect(trackKey(model).name).toBe("Am");
    expect(trackKey(raw).name).toBe("G");
    expect(trackKey({ ...tag, embedded_key_turns: null }).name).toBe("Am");
    expect(camelotPosition(tag)).toEqual(camelotPosition(track({ audio_features: feats(0, 1, 0) })));
    expect(camelotPosition(model)).toEqual(camelotPosition(track({ audio_features: feats(keyTurn("A"), 0, 0) })));
    expect(camelotPosition(track({ embedded_key: "F#", embedded_key_turns: 0 }))).toEqual(camelotPosition(tag));
  });

  it("pairs relative keys and wraps the Camelot numbering", () => {
    expect(camelotCode(keyTurn("C"), 1)).toBe("8B");
    expect(camelotCode(keyTurn("A"), 0)).toBe("8A");
    expect(camelotCode(keyTurn("E"), 1)).toBe("12B");
    expect(camelotCode(keyTurn("B"), 1)).toBe("1B");
    expect(camelotCode(0, 0)).toBe("11A");
  });
});

describe("lens registry", () => {
  it("E cycles the built-ins and wraps", () => {
    expect(nextLensId("combined")).toBe("maest");
    expect(nextLensId("tempo")).toBe("combined");
  });

  it("Shift+E cycles backward and wraps", () => {
    expect(prevLensId("combined")).toBe("tempo");
    expect(prevLensId("timbre")).toBe("supervised");
    expect(prevLensId("tempo")).toBe("tagging");
  });

  it("scope lenses include the embedding lenses and omit the removed tag view", () => {
    const ids = scopeLenses().map((l) => l.id);
    expect(ids).not.toContain("tags");
    expect(ids).toContain("harmony");
    expect(ids).toContain("timbre");
  });

  it("falls back to the combined map for an unknown id", () => {
    expect(getLens("bogus").id).toBe("combined");
  });

  it("migrates the legacy tags lens to the genre map", () => {
    expect(getLens("tags")).toBe(GENRE_FULL_LENS);
    expect(nextLensId("tags", availableLenses(true))).toBe("timbre");
  });

  it("per-source lenses zero the other blocks", () => {
    const lens = getLens("supervised");
    const w = lensWeights(lens, {
      maest_logits: 0.45,
      maest: 0.25,
      rhythm: 0.15,
      clap: 0.1,
      supervised: 0.15,
      features: 0,
    });
    expect(w.supervised).toBe(1);
    expect(w.maest_logits).toBe(0);
    expect(w.rhythm).toBe(0);
  });

  it("the combined lens keeps the user's weights", () => {
    const w = { maest_logits: 0.45, maest: 0.25 };
    expect(lensWeights(getLens("combined"), w)).toBe(w);
  });

  it("waits on the right analysis stages per lens", () => {
    expect(getLens("clap")).toBe(getLens("timbre"));
    expect(getLens("camelot").id).toBe("camelot");
    expect(getLens("camelot").guide).toBe("camelot");
    expect(getLens("mood").musical).toBe(true);
    expect(getLens("mood").kind).toBe("projection");
    expect(getLens("mood_axes").guide).toBe("mood");
    expect(getLens("rhythm").musical).toBe(true);
    expect(getLens("harmony").musical).toBe(true);
    expect(getLens("harmony").kind).toBe("projection");
    expect(lensWaitSources(getLens("supervised"))).toEqual(["supervised"]);
    expect(lensWaitSources(getLens("camelot"))).toEqual(["features"]);
    // Multi-source lenses require only the MAEST pair; optional blocks zero-fill.
    expect(lensWaitSources(getLens("combined"))).toEqual([
      "maest_logits",
      "maest",
    ]);
    expect(lensWaitSources(GENRE_FULL_LENS)).toEqual([
      "maest_logits",
      "maest",
    ]);
  });

  it("genre_full lens is absent until the server enables it", () => {
    // With genre disabled, the legacy combined map stays as the fallback default;
    // the single-source MAEST / Folder-head probes are gone from the cycle.
    expect(availableLenses(false).map((l) => l.id)).not.toContain("genre_full");
    expect(availableLenses(false).map((l) => l.id)).toEqual([
      "combined",
      "timbre",
      "rhythm",
      "mood",
      "mood_axes",
      "harmony",
      "camelot",
      "tagging",
      "tempo",
    ]);
  });

  it("genre_full replaces the redundant map tabs when enabled, and the cycle reaches it", () => {
    // Combined / MAEST / Folder-head are gone; the genre map takes the map slot.
    const ids = availableLenses(true).map((l) => l.id);
    expect(ids).toEqual(["genre_full", "timbre", "rhythm", "mood", "mood_axes", "harmony", "camelot", "tagging", "tempo"]);
    // E from the last feature lens wraps into the genre map; back out on Shift+E.
    expect(nextLensId("tempo", availableLenses(true))).toBe("genre_full");
    expect(prevLensId("genre_full", availableLenses(true))).toBe("tempo");
    expect(nextLensId("genre_full", availableLenses(true))).toBe("timbre");
    // Cycle unchanged (no genre map) when the lens is unavailable.
    expect(nextLensId("tempo", availableLenses(false))).toBe("combined");
  });

  it("E from a hidden legacy lens resolves to the genre map", () => {
    // With genre enabled, a legacy map id that is no longer on the cycle (a saved
    // legacy lens, or a transient active id) steps from the genre map it maps to.
    const available = availableLenses(true);
    expect(nextLensId("maest", available)).toBe("timbre");
    expect(nextLensId("supervised", available)).toBe("timbre");
    expect(nextLensId("combined", available)).toBe("timbre");
  });

  it("genre_full resolves to its own lens with the unified genre analysis sources", () => {
    expect(getLens("genre_full")).toBe(GENRE_FULL_LENS);
    // Both MERT genre layers are consumed, but only the MAEST pair gates readiness;
    // layer-7/MERT are optional zero-fill blocks (see lensWaitSources).
    expect(GENRE_FULL_LENS.sources).toEqual([
      "maest_logits",
      "maest",
      "maest_layer7",
      "mert_l19",
      "mert_l23",
    ]);
    expect(lensWaitSources(GENRE_FULL_LENS)).toEqual(["maest_logits", "maest"]);
  });

  it("exposes the eight tunable genre sources and the canonical defaults", () => {
    // The weight UI and the recipe ``w=`` override iterate the 8-key list; the
    // analysis ``sources`` above stay the genre blocks the map actually requires.
    expect(GENRE_FULL_SOURCES).toEqual([
      "maest_logits",
      "maest",
      "maest_layer7",
      "mert_l19",
      "mert_l23",
      "rhythm",
      "clap",
      "supervised",
    ]);
    expect(GENRE_FULL_WEIGHTS).toMatchObject({
      maest_logits: 0.4,
      maest: 0.2,
      maest_layer7: 0.25,
      mert_l19: 0.075,
      mert_l23: 0.075,
      rhythm: 0,
      clap: 0,
      supervised: 0,
    });
  });

  it("scope lenses include the genre map when enabled and the combined fallback otherwise", () => {
    expect(scopeLenses(true).map((l) => l.id)).toContain("genre_full");
    expect(scopeLenses(false).map((l) => l.id)).toContain("combined");
    expect(scopeLenses(true).map((l) => l.id)).toContain("harmony");
  });
});

describe("camelot geometry", () => {
  it("puts C major on the +x axis of the outer ring", () => {
    const p = camelotXY(keyTurn("C"), 1);
    expect(p.x).toBeCloseTo(0.91, 6);
    expect(p.y).toBeCloseTo(0.5, 6);
  });

  it("aligns relative major/minor on the same ray", () => {
    const pairs: [string, string][] = [
      ["C", "A"],
      ["G", "E"],
      ["D", "B"],
      ["F", "D"],
    ];
    for (const [major, minor] of pairs) {
      const a = camelotXY(keyTurn(major), 1);
      const b = camelotXY(keyTurn(minor), 0);
      expect(polar(b).angle).toBeCloseTo(polar(a).angle, 6);
      expect(polar(b).r).toBeLessThan(polar(a).r);
    }
  });

  it("keeps fifth-neighbours closer than the tritone", () => {
    const c = camelotXY(keyTurn("C"), 1);
    const g = camelotXY(keyTurn("G"), 1);
    const fs = camelotXY(keyTurn("F#"), 1);
    const d = (a: { x: number; y: number }, b: { x: number; y: number }) =>
      Math.hypot(a.x - b.x, a.y - b.y);
    expect(d(c, g)).toBeLessThan(d(c, fs));
  });
});

describe("tempo spiral geometry", () => {
  it("puts half/double tempos on the same ray", () => {
    const norm = (bpm: number) => (bpm - BPM_LO) / (BPM_HI - BPM_LO);
    const a = bpmSpiralXY(norm(60));
    const b = bpmSpiralXY(norm(120));
    const c = bpmSpiralXY(norm(240));
    expect(polar(b).angle).toBeCloseTo(polar(a).angle, 6);
    expect(polar(c).angle).toBeCloseTo(polar(a).angle, 6);
    expect(polar(a).r).toBeLessThan(polar(b).r);
    expect(polar(b).r).toBeLessThan(polar(c).r);
  });

  it("clamps outside the tempo window", () => {
    expect(polar(bpmSpiralXY(-0.5)).r).toBeCloseTo(0.18, 6);
    expect(polar(bpmSpiralXY(1.5)).r).toBeCloseTo(0.86, 6);
  });
});

describe("canvas guides", () => {
  it("labels the twelve Camelot key positions on the outer ring", () => {
    const guide = camelotGuide();
    expect(guide.map((g) => g.label)).toContain("C");
    expect(guide).toHaveLength(12);
    for (const g of guide) {
      expect(Math.hypot(g.x - 0.5, g.y - 0.5)).toBeCloseTo(
        0.5 * 0.82,
        6,
      );
    }
  });

  it("samples a spiral arm inside the unit square", () => {
    const pts = spiralGuide();
    expect(pts.length).toBeGreaterThan(1);
    for (const p of pts) {
      expect(p.x).toBeGreaterThanOrEqual(0);
      expect(p.x).toBeLessThanOrEqual(1);
      expect(p.y).toBeGreaterThanOrEqual(0);
      expect(p.y).toBeLessThanOrEqual(1);
    }
  });
});

describe("embedding radial spread", () => {
  it("centres each class, projects onto the radial axis, and normalises each class range", () => {
    const anchors = [
      { path: "a", cls: "C", angle: 0 },
      { path: "b", cls: "C", angle: 0 },
      { path: "c", cls: "G", angle: Math.PI / 2 },
      { path: "d", cls: "G", angle: Math.PI / 2 },
    ];
    const embedding = new Map([
      ["a", { x: 0.2, y: 0.5 }],
      ["b", { x: 0.4, y: 0.5 }],
      ["c", { x: 0.5, y: 0.6 }],
      ["d", { x: 0.5, y: 0.7 }],
    ]);
    const offsets = embeddingSpreadOffsets(anchors, embedding, 0.05);
    // Each class uses the full radial range; an outlier class cannot shrink the rest.
    expect(offsets.get("a")!.dx).toBeCloseTo(-0.05, 12);
    expect(offsets.get("a")!.dy).toBe(0);
    expect(offsets.get("b")!.dx).toBeCloseTo(0.05, 12);
    expect(offsets.get("b")!.dy).toBe(0);
    expect(offsets.get("c")!.dx).toBeCloseTo(0, 12);
    expect(offsets.get("c")!.dy).toBeCloseTo(-0.05, 12);
    expect(offsets.get("d")!.dx).toBeCloseTo(0, 12);
    expect(offsets.get("d")!.dy).toBeCloseTo(0.05, 12);
  });

  it("projects only along the radial direction", () => {
    const anchors = [
      { path: "a", cls: "C", angle: 0 },
      { path: "b", cls: "C", angle: 0 },
    ];
    const embedding = new Map([
      ["a", { x: 0.2, y: 0.1 }],
      ["b", { x: 0.4, y: 0.9 }],
    ]);
    const offsets = embeddingSpreadOffsets(anchors, embedding, 0.05);
    expect(offsets.get("a")!.dy).toBe(0);
    expect(offsets.get("b")!.dy).toBe(0);
  });

  it("leaves a singleton class at zero offset", () => {
    const offsets = embeddingSpreadOffsets(
      [{ path: "a", cls: "C", angle: 0 }],
      new Map([["a", { x: 0.3, y: 0.7 }]]),
      0.05,
    );
    expect(offsets.get("a")).toEqual({ dx: 0, dy: 0 });
  });

  it("keeps the Camelot key angle while spreading along its radius", () => {
    const a = track({ path: "a.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const b = track({ path: "b.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const anchors = [a, b].map((t) => {
      const anchor = camelotSpreadAnchor(t)!;
      return { path: t.path, ...anchor };
    });
    const spread = embeddingSpreadOffsets(
      anchors,
      new Map([
        [a.path, { x: 0.2, y: 0.3 }],
        [b.path, { x: 0.4, y: 0.3 }],
      ]),
      CAMELOT_SPREAD_RADIUS,
    );
    const base = camelotXY(keyTurn("C"), 1);
    const pa = camelotPosition(a, spread)!;
    const pb = camelotPosition(b, spread)!;
    expect(polar(pa).angle).toBeCloseTo(polar(base).angle, 6);
    expect(polar(pb).angle).toBeCloseTo(polar(base).angle, 6);
    expect(Math.hypot(pa.x - base.x, pa.y - base.y)).toBeCloseTo(
      CAMELOT_SPREAD_RADIUS,
      6,
    );
    expect(pa.x).toBeLessThan(base.x);
    expect(pb.x).toBeGreaterThan(base.x);
  });

  it("keeps the tempo angle while spreading along the spiral radius", () => {
    const a = track({ path: "a.mp3", audio_features: feats(0, 1, 0.5) });
    const b = track({ path: "b.mp3", audio_features: feats(0, 1, 0.5) });
    const anchors = [a, b].map((t) => {
      const anchor = tempoSpreadAnchor(t)!;
      return { path: t.path, ...anchor };
    });
    const spread = embeddingSpreadOffsets(
      anchors,
      new Map([
        [a.path, { x: 0.4, y: 0.5 }],
        [b.path, { x: 0.2, y: 0.5 }],
      ]),
      TEMPO_SPREAD_RADIUS,
    );
    const base = bpmSpiralXY(0.5);
    const pa = tempoSpiralPosition(a, spread)!;
    const pb = tempoSpiralPosition(b, spread)!;
    expect(polar(pa).angle).toBeCloseTo(polar(base).angle, 6);
    expect(polar(pb).angle).toBeCloseTo(polar(base).angle, 6);
    expect(Math.hypot(pa.x - base.x, pa.y - base.y)).toBeCloseTo(
      TEMPO_SPREAD_RADIUS,
      6,
    );
    expect(pa).not.toEqual(pb);
  });

  it("interpolates slightly toward neighbouring keys along their contrastive axis", () => {
    const prev = track({ path: "f.mp3", audio_features: feats(keyTurn("F"), 1, 0.5) });
    const a = track({ path: "ca.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const b = track({ path: "cb.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const next = track({ path: "g.mp3", audio_features: feats(keyTurn("G"), 1, 0.5) });
    const anchors = [prev, a, b, next].map((t) => ({
      path: t.path,
      ...camelotSpreadAnchor(t)!,
    }));
    const spread = embeddingSpreadOffsets(
      anchors,
      new Map([
        [prev.path, { x: 0, y: 0.5 }],
        [a.path, { x: 0.3, y: 0.5 }],
        [b.path, { x: 0.5, y: 0.5 }],
        [next.path, { x: 0.8, y: 0.5 }],
      ]),
      0,
      NEIGHBOR_SPREAD_INTERPOLATION,
    );
    const base = camelotXY(keyTurn("C"), 1);
    const baseAngle = polar(base).angle;
    const pa = camelotPosition(a, spread)!;
    const pb = camelotPosition(b, spread)!;
    // a leans toward F (prev), b toward G (next); neither crosses the marker.
    expect(polar(pa).angle).toBeLessThan(baseAngle);
    expect(polar(pb).angle).toBeGreaterThan(baseAngle);
    expect(polar(pa).angle - baseAngle).toBeGreaterThan(-(2 * Math.PI) / 12);
    expect(polar(pb).angle - baseAngle).toBeLessThan((2 * Math.PI) / 12);
    expect(spread.get(prev.path)).toEqual({ dx: 0, dy: 0 });
  });

  it("rank-normalises lateral interpolation even when embedding projections bunch up", () => {
    const prev = track({ path: "f.mp3", audio_features: feats(keyTurn("F"), 1, 0.5) });
    const a = track({ path: "ca.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const b = track({ path: "cb.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const c = track({ path: "cc.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const next = track({ path: "g.mp3", audio_features: feats(keyTurn("G"), 1, 0.5) });
    const anchors = [prev, a, b, c, next].map((t) => ({
      path: t.path,
      ...camelotSpreadAnchor(t)!,
    }));
    // The three C tracks are almost identical in the embedding map.
    const spread = embeddingSpreadOffsets(
      anchors,
      new Map([
        [prev.path, { x: 0, y: 0.5 }],
        [a.path, { x: 0.399, y: 0.5 }],
        [b.path, { x: 0.4, y: 0.5 }],
        [c.path, { x: 0.401, y: 0.5 }],
        [next.path, { x: 0.8, y: 0.5 }],
      ]),
      0,
      NEIGHBOR_SPREAD_INTERPOLATION,
    );
    const base = camelotXY(keyTurn("C"), 1);
    const pa = camelotPosition(a, spread)!;
    const pb = camelotPosition(b, spread)!;
    const pc = camelotPosition(c, spread)!;
    // Middle rank stays centred; the two extremes spread evenly to both sides.
    expect(pb.x).toBeCloseTo(base.x, 12);
    expect(pb.y).toBeCloseTo(base.y, 12);
    expect(pa.x).toBeCloseTo(pc.x, 12);
    expect(pb.y - pa.y).toBeCloseTo(pc.y - pb.y, 12);
    expect(pa.y).toBeLessThan(base.y);
    expect(pc.y).toBeGreaterThan(base.y);
  });

  it("fills the local class cell in 2D with orthogonal rank-spread axes", () => {
    const prev = track({ path: "f.mp3", audio_features: feats(keyTurn("F"), 1, 0.5) });
    const lo = track({ path: "lo.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const hi = track({ path: "hi.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const a = track({ path: "a.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const b = track({ path: "b.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const next = track({ path: "g.mp3", audio_features: feats(keyTurn("G"), 1, 0.5) });
    const anchors = [prev, lo, hi, a, b, next].map((t) => ({
      path: t.path,
      ...camelotSpreadAnchor(t)!,
    }));
    const spread = embeddingSpreadOffsets(
      anchors,
      new Map([
        [prev.path, { x: 0, y: 0.5 }],
        [next.path, { x: 0.8, y: 0.5 }],
        // Four current-class points spanning both lateral (x) and orthogonal (y) axes.
        [lo.path, { x: 0.3, y: 0.2 }],
        [hi.path, { x: 0.3, y: 0.8 }],
        [a.path, { x: 0.5, y: 0.2 }],
        [b.path, { x: 0.5, y: 0.8 }],
      ]),
      CAMELOT_SPREAD_RADIUS,
      NEIGHBOR_SPREAD_INTERPOLATION,
    );
    const base = camelotXY(keyTurn("C"), 1);
    const pa = camelotPosition(a, spread)!;
    const pb = camelotPosition(b, spread)!;
    const plo = camelotPosition(lo, spread)!;
    const phi = camelotPosition(hi, spread)!;
    // Orthogonal rank controls radial direction; lateral rank controls angle.
    expect(plo.x).toBeLessThan(base.x);
    expect(phi.x).toBeGreaterThan(base.x);
    expect(pa.x).toBeLessThan(base.x);
    expect(pb.x).toBeGreaterThan(base.x);
    expect(plo.y).toBeLessThan(base.y);
    expect(phi.y).toBeLessThan(base.y);
    expect(pa.y).toBeGreaterThan(base.y);
    expect(pb.y).toBeGreaterThan(base.y);
  });

  it("interpolates tempo toward the nearest populated neighbouring BPM classes", () => {
    const tempoNorm = 0.5;
    const step = 1 / (BPM_HI - BPM_LO);
    const a = track({ path: "ta.mp3", audio_features: feats(0, 1, tempoNorm) });
    const b = track({ path: "tb.mp3", audio_features: feats(0, 1, tempoNorm) });
    const far = track({
      path: "far.mp3",
      audio_features: feats(0, 1, tempoNorm + 3 * step),
    });
    const anchors = [a, b, far].map((t) => ({
      path: t.path,
      ...tempoSpreadAnchor(t)!,
    }));
    const spread = embeddingSpreadOffsets(
      anchors,
      new Map([
        [a.path, { x: 0.3, y: 0.5 }],
        [b.path, { x: 0.5, y: 0.5 }],
        [far.path, { x: 0.8, y: 0.5 }],
      ]),
      0,
      NEIGHBOR_SPREAD_INTERPOLATION,
    );
    const base = bpmSpiralXY(tempoNorm);
    const pb = tempoSpiralPosition(b, spread)!;
    expect(pb).not.toEqual(base);
    const farBase = bpmSpiralXY(tempoNorm + 3 * step);
    expect(Math.hypot(pb.x - base.x, pb.y - base.y)).toBeLessThan(
      Math.hypot(farBase.x - base.x, farBase.y - base.y),
    );
  });

  it("interpolates tempo toward neighbouring BPM classes", () => {
    const tempoNorm = 0.5;
    const bpm = tempoNorm * (BPM_HI - BPM_LO) + BPM_LO;
    const step = 1 / (BPM_HI - BPM_LO);
    const low = track({
      path: "low.mp3",
      audio_features: feats(0, 1, tempoNorm - step),
    });
    const a = track({ path: "ta.mp3", audio_features: feats(0, 1, tempoNorm) });
    const b = track({ path: "tb.mp3", audio_features: feats(0, 1, tempoNorm) });
    const high = track({
      path: "high.mp3",
      audio_features: feats(0, 1, tempoNorm + step),
    });
    const anchors = [low, a, b, high].map((t) => ({
      path: t.path,
      ...tempoSpreadAnchor(t)!,
    }));
    const spread = embeddingSpreadOffsets(
      anchors,
      new Map([
        [low.path, { x: 0, y: 0.5 }],
        [a.path, { x: 0.3, y: 0.5 }],
        [b.path, { x: 0.5, y: 0.5 }],
        [high.path, { x: 0.8, y: 0.5 }],
      ]),
      0,
      NEIGHBOR_SPREAD_INTERPOLATION,
    );
    const base = bpmSpiralXY(tempoNorm);
    const pa = tempoSpiralPosition(a, spread)!;
    const pb = tempoSpiralPosition(b, spread)!;
    expect(pa).not.toEqual(base);
    expect(pb).not.toEqual(base);
    expect(pa).not.toEqual(pb);
    // Shift magnitude stays a small fraction of one BPM step along the spiral.
    const oneBpm = bpmSpiralXY(tempoNorm + step);
    const stepDist = Math.hypot(oneBpm.x - base.x, oneBpm.y - base.y);
    expect(Math.hypot(pa.x - base.x, pa.y - base.y)).toBeLessThan(stepDist);
    expect(Math.hypot(pb.x - base.x, pb.y - base.y)).toBeLessThan(stepDist);
    expect(Math.round(bpm)).toBeGreaterThan(0);
  });

  it("spreads a shared class deterministically when the source map is empty", () => {
    const anchors = [
      { path: "b", cls: "C", angle: 0 },
      { path: "a", cls: "C", angle: 0 },
    ];
    const empty = new Map<string, { x: number; y: number }>();
    const spread = embeddingSpreadOffsets(anchors, empty, 0.05);
    // Sorted path order gives the two endpoints of the radial range.
    expect(spread.get("a")!.dx).toBeCloseTo(-0.05, 12);
    expect(spread.get("b")!.dx).toBeCloseTo(0.05, 12);
    expect(spread.get("a")!.dy).toBe(0);
    expect(spread.get("b")!.dy).toBe(0);
    const reversed = embeddingSpreadOffsets([...anchors].reverse(), empty, 0.05);
    expect(reversed.get("a")).toEqual(spread.get("a"));
    expect(reversed.get("b")).toEqual(spread.get("b"));
  });

  it("keeps the key angle and tempo spiral on the empty-map fallback", () => {
    const ka = track({ path: "a.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const kb = track({ path: "b.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const keySpread = embeddingSpreadOffsets(
      [ka, kb].map((t) => ({ path: t.path, ...camelotSpreadAnchor(t)! })),
      new Map(),
      CAMELOT_SPREAD_RADIUS,
    );
    const keyBase = camelotXY(keyTurn("C"), 1);
    const pa = camelotPosition(ka, keySpread)!;
    const pb = camelotPosition(kb, keySpread)!;
    expect(polar(pa).angle).toBeCloseTo(polar(keyBase).angle, 6);
    expect(polar(pb).angle).toBeCloseTo(polar(keyBase).angle, 6);
    expect(Math.hypot(pa.x - keyBase.x, pa.y - keyBase.y)).toBeCloseTo(
      CAMELOT_SPREAD_RADIUS,
      6,
    );
    expect(pa).not.toEqual(pb);

    const ta = track({ path: "ta.mp3", audio_features: feats(0, 1, 0.5) });
    const tb = track({ path: "tb.mp3", audio_features: feats(0, 1, 0.5) });
    const tempoSpread = embeddingSpreadOffsets(
      [ta, tb].map((t) => ({ path: t.path, ...tempoSpreadAnchor(t)! })),
      new Map(),
      TEMPO_SPREAD_RADIUS,
    );
    const tempoBase = bpmSpiralXY(0.5);
    const pta = tempoSpiralPosition(ta, tempoSpread)!;
    const ptb = tempoSpiralPosition(tb, tempoSpread)!;
    expect(polar(pta).angle).toBeCloseTo(polar(tempoBase).angle, 6);
    expect(polar(ptb).angle).toBeCloseTo(polar(tempoBase).angle, 6);
    expect(Math.hypot(pta.x - tempoBase.x, pta.y - tempoBase.y)).toBeCloseTo(
      TEMPO_SPREAD_RADIUS,
      6,
    );
    expect(pta).not.toEqual(ptb);
  });

  it("uses an orbit and neighbours without map positions", () => {
    const prev = track({ path: "f.mp3", audio_features: feats(keyTurn("F"), 1, 0.5) });
    const a = track({ path: "ca.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const b = track({ path: "cb.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const c = track({ path: "cc.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const next = track({ path: "g.mp3", audio_features: feats(keyTurn("G"), 1, 0.5) });
    const anchors = [prev, a, b, c, next].map((t) => ({
      path: t.path,
      ...camelotSpreadAnchor(t)!,
    }));
    const spread = embeddingSpreadOffsets(
      anchors,
      new Map(),
      CAMELOT_SPREAD_RADIUS,
      NEIGHBOR_SPREAD_INTERPOLATION,
    );
    const offsets = [a, b, c].map((t) => spread.get(t.path)!);
    for (const o of offsets) {
      expect(Math.hypot(o.dx, o.dy)).toBeGreaterThan(0);
    }
    expect(offsets[0]).not.toEqual(offsets[1]);
    expect(offsets[1]).not.toEqual(offsets[2]);
    expect(spread.get(prev.path)).toEqual({ dx: 0, dy: 0 });
  });

  it("interpolates neighbours on the empty-map lateral fallback", () => {
    const prev = track({ path: "f.mp3", audio_features: feats(keyTurn("F"), 1, 0.5) });
    const a = track({ path: "ca.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const b = track({ path: "cb.mp3", audio_features: feats(keyTurn("C"), 1, 0.5) });
    const next = track({ path: "g.mp3", audio_features: feats(keyTurn("G"), 1, 0.5) });
    const anchors = [prev, a, b, next].map((t) => ({
      path: t.path,
      ...camelotSpreadAnchor(t)!,
    }));
    const spread = embeddingSpreadOffsets(
      anchors,
      new Map(),
      0,
      NEIGHBOR_SPREAD_INTERPOLATION,
    );
    const base = camelotXY(keyTurn("C"), 1);
    const baseAngle = polar(base).angle;
    const pa = camelotPosition(a, spread)!;
    const pb = camelotPosition(b, spread)!;
    expect(polar(pa).angle).toBeLessThan(baseAngle);
    expect(polar(pb).angle).toBeGreaterThan(baseAngle);
    expect(polar(pa).angle - baseAngle).toBeGreaterThan(-(2 * Math.PI) / 12);
    expect(polar(pb).angle - baseAngle).toBeLessThan((2 * Math.PI) / 12);
  });
});

describe("deterministic positions", () => {
  it("uses resolved BPM for the spiral and its spread class, even before analysis", () => {
    const t = track({ bpm: 64, resolved_bpm: 128.25, audio_features: feats(0, 0, 0.02) });
    const norm = (128.25 - BPM_LO) / (BPM_HI - BPM_LO);
    expect(trackTempoNorm(t)).toBe(norm);
    expect(trackBpm(t)).toBe(128.25);
    expect(tempoSpiralPosition(t)).toEqual(bpmSpiralXY(norm));
    expect(tempoSpreadAnchor(t)?.cls).toBe("128");
    expect(tempoSpiralPosition(track({ resolved_bpm: 128.25 }))).toEqual(bpmSpiralXY(norm));
    expect(trackTempoNorm({ ...t, resolved_bpm: NaN })).toBe(0.02);
    expect(trackBpm({ ...t, resolved_bpm: -1 })).toBe(64);
  });

  it("returns null without cached features", () => {
    expect(camelotPosition(track())).toBeNull();
    expect(tempoSpiralPosition(track())).toBeNull();
  });

  it("is stable across calls", () => {
    const t = track({ audio_features: feats(0.5, 1, 0.5) });
    expect(camelotPosition(t)).toEqual(camelotPosition(t));
    expect(tempoSpiralPosition(t)).toEqual(tempoSpiralPosition(t));
  });

  it("falls back to the display BPM when features are absent", () => {
    const t = track({ bpm: 120 });
    expect(tempoSpiralPosition(t)).not.toBeNull();
  });
});
