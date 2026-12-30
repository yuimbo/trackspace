import { afterEach, describe, expect, it } from "vitest";
import vectors from "./dir-color-vectors.json";
import {
  clusterColor,
  dirColor,
  dirTagColors,
  keyColor,
  parseColor,
  setDirAnchors,
  tempoColor,
} from "./colors";

afterEach(() => setDirAnchors(null));

/** Convert a palette CSS colour back to OKLCH for perceptual assertions. */
function toOklch(color: string): { l: number; c: number; h: number } {
  const [r, g, b] = parseColor(color);
  const linear = (v: number): number =>
    v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  const lr = linear(r);
  const lg = linear(g);
  const lb = linear(b);
  const l = 0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb;
  const m = 0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb;
  const s = 0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb;
  const l_ = Math.cbrt(l);
  const m_ = Math.cbrt(m);
  const s_ = Math.cbrt(s);
  const L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
  const a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
  const bb = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;
  return {
    l: L,
    c: Math.hypot(a, bb),
    h: ((Math.atan2(bb, a) * 180) / Math.PI + 360) % 360,
  };
}

function hueDistance(a: number, b: number): number {
  const diff = Math.abs(a - b) % 360;
  return Math.min(diff, 360 - diff);
}

describe("parseColor", () => {
  it("parses 6-digit hex", () => {
    expect(parseColor("#8e9bff")).toEqual([142 / 255, 155 / 255, 1]);
  });

  it("parses 3-digit hex", () => {
    expect(parseColor("#fff")).toEqual([1, 1, 1]);
  });

  it("parses rgb()", () => {
    expect(parseColor("rgb(142,155,255)")).toEqual([142 / 255, 155 / 255, 1]);
  });

  it("parses hsl() into rgb channels", () => {
    const [r, g, b] = parseColor("hsl(0,100%,50%)");
    expect(r).toBeCloseTo(1);
    expect(g).toBeCloseTo(0);
    expect(b).toBeCloseTo(0);
  });
});

describe("dirColor", () => {
  it("matches the shared golden vectors (keep in sync with dir_colors.py)", () => {
    for (const [path, expected] of Object.entries(vectors)) {
      expect(dirColor(path), path).toBe(expected);
    }
  });

  it("emits in-gamut sRGB hex from the OKLCH palette", () => {
    for (const path of ["", "abc12345", "abc12345/GENRES/Rock/70s"]) {
      expect(dirColor(path)).toMatch(/^#[0-9a-f]{6}$/);
    }
  });

  it("gives a top-level family one shared OKLCH hue", () => {
    const family = [
      "abc12345/GENRES/Rock",
      "abc12345/GENRES/Rock/70s",
      "abc12345/GENRES/Rock/70s/Live",
      "abc12345/GENRES/Jazz",
    ];
    const hues = family.map((p) => toOklch(dirColor(p)).h);
    for (const h of hues) {
      expect(hueDistance(h, hues[0])).toBeLessThan(4);
    }
  });

  it("keeps OKLCH lightness near the base and halves the deviation per level", () => {
    const base = toOklch(dirColor("abc12345/GENRES")).l;
    const devs = [
      "abc12345/GENRES/Rock",
      "abc12345/GENRES/Rock/70s",
      "abc12345/GENRES/Rock/70s/Live",
    ].map((p) => Math.abs(toOklch(dirColor(p)).l - base));
    expect(devs[0]).toBeLessThanOrEqual(0.09);
    expect(devs[1]).toBeLessThanOrEqual(0.05);
    expect(devs[2]).toBeLessThanOrEqual(0.03);
  });

  it("gives sibling subfolders distinct tints", () => {
    expect(dirColor("abc12345/GENRES/Rock")).not.toBe(
      dirColor("abc12345/GENRES/Jazz"),
    );
  });

  it("is deterministic", () => {
    expect(dirColor("abc12345/GENRES/Rock/70s")).toBe(
      dirColor("abc12345/GENRES/Rock/70s"),
    );
  });

  it("rebases the hue family on a semantic anchor", () => {
    const structuralRock = dirColor("abc12345/GENRES/Rock");
    setDirAnchors({
      "abc12345/GENRES/Rock": "abc12345/GENRES/Rock",
      "abc12345/GENRES/Rock/70s": "abc12345/GENRES/Rock",
      "abc12345/GENRES/Jazz": "abc12345/GENRES/Jazz",
    });
    const rock = dirColor("abc12345/GENRES/Rock");
    const rock70s = dirColor("abc12345/GENRES/Rock/70s");
    const jazz = dirColor("abc12345/GENRES/Jazz");
    // Rock and Jazz start their own families; 70s tints Rock.
    expect(rock).not.toBe(jazz);
    expect(
      hueDistance(toOklch(rock).h, toOklch(rock70s).h),
    ).toBeLessThan(4);
    expect(rock).not.toBe(structuralRock);
  });

  it("falls back to the structural rule when a folder has no anchor", () => {
    const structural = dirColor("abc12345/GENRES/Rock");
    setDirAnchors({ "abc12345/GENRES/Jazz": "abc12345/GENRES/Jazz" });
    expect(dirColor("abc12345/GENRES/Rock")).toBe(structural);
  });
});

describe("clusterColor", () => {
  it("uses OKLCH golden-angle hues with consistent lightness and chroma", () => {
    const a = toOklch(clusterColor(2));
    const b = toOklch(clusterColor(4));
    expect(a.l).toBeCloseTo(b.l, 2);
    expect(a.l).toBeCloseTo(0.64, 2);
    expect(a.c).toBeGreaterThan(0.12);
    const step = hueDistance(
      toOklch(clusterColor(0)).h,
      toOklch(clusterColor(1)).h,
    );
    expect(step).toBeGreaterThan(100);
    expect(step).toBeLessThan(175);
  });

  it("renders unclustered tracks neutral grey", () => {
    const grey = toOklch(clusterColor(-1));
    expect(grey.c).toBeLessThan(0.01);
  });
});

describe("dirTagColors", () => {
  it("is solid for roots and top-level folders", () => {
    expect(dirTagColors("abc12345")).toEqual([dirColor("abc12345")]);
    expect(dirTagColors("abc12345/GENRES")).toEqual([
      dirColor("abc12345/GENRES"),
    ]);
  });

  it("runs parent→own for nested folders", () => {
    expect(dirTagColors("abc12345/GENRES/Rock")).toEqual([
      dirColor("abc12345/GENRES"),
      dirColor("abc12345/GENRES/Rock"),
    ]);
  });
});

describe("feature-lens colors", () => {
  it("gives one octave the same tempo hue, and higher BPM a brighter shade", () => {
    const lo = (60 - 60) / (250 - 60);
    const hi = (120 - 60) / (250 - 60);
    expect(
      hueDistance(toOklch(tempoColor(lo)).h, toOklch(tempoColor(hi)).h),
    ).toBeLessThan(4);
    expect(toOklch(tempoColor(hi)).l).toBeGreaterThan(
      toOklch(tempoColor(lo)).l,
    );
  });

  it("brightens a key as its Camelot radius grows: major over minor", () => {
    expect(toOklch(keyColor(0, 1)).l).toBeGreaterThan(
      toOklch(keyColor(0, 0)).l,
    );
  });

  it("spaces adjacent keys on the circle of fifths 30° apart", () => {
    const a = toOklch(keyColor(0, 1)).h;
    const b = toOklch(keyColor(1 / 12, 1)).h;
    const diff = ((b - a) % 360 + 360) % 360;
    expect(diff).toBeGreaterThan(28);
    expect(diff).toBeLessThan(32);
  });
});
