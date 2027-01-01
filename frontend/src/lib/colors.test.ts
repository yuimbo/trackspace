import { afterEach, describe, expect, it } from "vitest";
import vectors from "./dir-color-vectors.json";
import {
  DEFAULT_COLOR_CONTRAST,
  clusterColor,
  dirColor,
  dirTagColors,
  keyColor,
  shiftOklchLightness,
  oklchToHex,
  parseColor,
  setClusterTree,
  setColorContrast,
  setDirAnchors,
  tempoColor,
} from "./colors";

afterEach(() => {
  setDirAnchors(null);
  setClusterTree(null);
  setColorContrast(DEFAULT_COLOR_CONTRAST);
});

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

describe("shiftOklchLightness", () => {
  it("shifts OKLCH lightness while preserving hue", () => {
    const base = oklchToHex(0.5, 0.12, 40);
    const before = toOklch(base);
    const after = toOklch(shiftOklchLightness(base, 0.12));
    expect(after.l).toBeGreaterThan(before.l + 0.1);
    expect(hueDistance(after.h, before.h)).toBeLessThan(2);
    expect(after.c).toBeGreaterThan(0.05);
  });

  it("darkens as well as lifts", () => {
    const base = oklchToHex(0.6, 0.12, 40);
    const after = toOklch(shiftOklchLightness(base, -0.2));
    expect(after.l).toBeLessThan(0.42);
  });

  it("stops lifting below pure white", () => {
    const base = oklchToHex(0.9, 0.05, 100);
    const lifted = shiftOklchLightness(base, 0.3);
    expect(toOklch(lifted).l).toBeLessThanOrEqual(0.93);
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
      expect(hueDistance(h, hues[0])).toBeLessThan(20);
    }
  });

  it("keeps folder anchor hues fixed while boosting subfolder spread", () => {
    const path = "abc12345/GENRES/Rock/70s";
    const anchor = "abc12345/GENRES";
    const anchorDefault = dirColor(anchor);
    setColorContrast(1);
    const anchorLow = toOklch(dirColor(anchor)).h;
    const low = hueDistance(toOklch(dirColor(path)).h, anchorLow);
    // At 1× only the small base sibling wiggle (halved for depth 2) remains.
    expect(low).toBeLessThan(4);
    setColorContrast(5);
    const anchorHigh = toOklch(dirColor(anchor)).h;
    const high = hueDistance(toOklch(dirColor(path)).h, anchorHigh);
    expect(high).toBeGreaterThan(low + 5);
    // Anchor hues stay put so unrelated genre folders do not collapse together.
    expect(dirColor(anchor)).toBe(anchorDefault);
    expect(anchorHigh).toBeCloseTo(anchorLow, 1);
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

  it("gives same-depth siblings a hue wiggle even at 1× contrast", () => {
    const rock = "abc12345/GENRES/Rock";
    const techno = "abc12345/GENRES/Techno";
    setColorContrast(1);
    const unitGap = hueDistance(
      toOklch(dirColor(rock)).h,
      toOklch(dirColor(techno)).h,
    );
    expect(unitGap).toBeGreaterThan(5);
    setColorContrast(DEFAULT_COLOR_CONTRAST);
    const defaultGap = hueDistance(
      toOklch(dirColor(rock)).h,
      toOklch(dirColor(techno)).h,
    );
    expect(defaultGap).toBeGreaterThan(10);
  });

  it("halves the sibling hue wiggle per nesting level", () => {
    const anchor = "abc12345/GENRES";
    const anchorHue = toOklch(dirColor(anchor)).h;
    const names = [
      "Rock",
      "Pop",
      "Jazz",
      "Blues",
      "Folk",
      "Metal",
      "House",
      "Techno",
      "Ambient",
      "Disco",
    ];
    const maxDevs = [1, 2, 3].map((depth) => {
      const devs = names.map((name) => {
        const levels = Array.from({ length: depth - 1 }, (_, i) => `L${i + 1}`);
        const path = `${anchor}/${[name, ...levels].join("/")}`;
        return hueDistance(toOklch(dirColor(path)).h, anchorHue);
      });
      return Math.max(...devs);
    });
    expect(maxDevs[0]).toBeLessThanOrEqual(18.5);
    expect(maxDevs[1]).toBeLessThanOrEqual(9.5);
    expect(maxDevs[2]).toBeLessThanOrEqual(5.0);
    expect(maxDevs[1]).toBeLessThan(maxDevs[0]);
    expect(maxDevs[2]).toBeLessThan(maxDevs[1]);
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
    ).toBeLessThan(20);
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

  it("keeps hierarchical cluster colors near their parent and scales spread with contrast", () => {
    const tree = [
      {
        resolution: 0.4,
        cluster: 1,
        name: "Root A",
        size: 10,
        overlap: 10,
        children: [
          {
            resolution: 1.5,
            cluster: 7,
            name: "Child 1",
            size: 6,
            overlap: 6,
            children: [
              {
                resolution: 3.0,
                cluster: 9,
                name: "Leaf 1",
                size: 4,
                overlap: 4,
                children: [],
              },
            ],
          },
          {
            resolution: 1.5,
            cluster: 8,
            name: "Child 2",
            size: 4,
            overlap: 4,
            children: [],
          },
        ],
      },
      {
        resolution: 0.4,
        cluster: 2,
        name: "Root B",
        size: 10,
        overlap: 10,
        children: [],
      },
    ];
    setColorContrast(1);
    setClusterTree(tree);
    const baseRootA = toOklch(clusterColor(1, 0.4));
    const baseChild1 = toOklch(clusterColor(7, 1.5));
    const baseLeaf1 = toOklch(clusterColor(9, 3.0));
    const baseSibling = toOklch(clusterColor(8, 1.5));
    const rootB = toOklch(clusterColor(2, 0.4));
    const baseSpread = hueDistance(baseRootA.h, baseChild1.h);

    expect(baseSpread).toBeLessThanOrEqual(50);
    expect(hueDistance(baseChild1.h, baseLeaf1.h)).toBeLessThanOrEqual(15);
    expect(hueDistance(baseRootA.h, rootB.h)).toBeGreaterThan(90);
    expect(clusterColor(7, 1.5)).not.toBe(clusterColor(8, 1.5));
    expect(hueDistance(baseChild1.h, baseSibling.h)).toBeLessThan(120);

    setColorContrast(2);
    const boostedRootA = toOklch(clusterColor(1, 0.4));
    const boostedChild1 = toOklch(clusterColor(7, 1.5));
    // Roots stay fixed while within-family hue contrast roughly doubles.
    expect(boostedRootA.h).toBeCloseTo(baseRootA.h, 1);
    expect(hueDistance(boostedRootA.h, boostedChild1.h)).toBeGreaterThan(
      baseSpread * 1.5,
    );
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
