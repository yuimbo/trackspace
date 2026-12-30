import { describe, expect, it } from "vitest";
import {
  DEFAULT_SHADING,
  POINT_RADIUS,
  packPointVertices,
  sanitizeShadingTune,
  shadingBrightnessGain,
  sunDirection,
  type PointSpec,
} from "./point-layer";

describe("packPointVertices", () => {
  const point: PointSpec = {
    x: 10,
    y: 20,
    radius: POINT_RADIUS,
    color: [0.1, 0.2, 0.3],
    alpha: 0.5,
  };

  it("emits thirteen floats per vertex across six vertices", () => {
    expect(packPointVertices([point]).length).toBe(78);
  });

  it("carries the centre, radius, colour, alpha, depth and motion on every vertex", () => {
    const data = packPointVertices([
      { ...point, depth: 0.8, motion: [1.5, -2.5, 0.25] },
    ]);
    for (let v = 0; v < 6; v++) {
      const o = v * 13;
      expect([data[o], data[o + 1]]).toEqual([10, 20]);
      expect(data[o + 4]).toBe(4);
      expect(data[o + 5]).toBeCloseTo(0.1);
      expect(data[o + 6]).toBeCloseTo(0.2);
      expect(data[o + 7]).toBeCloseTo(0.3);
      expect(data[o + 8]).toBeCloseTo(0.5);
      expect(data[o + 9]).toBeCloseTo(0.8);
      expect(data[o + 10]).toBeCloseTo(1.5);
      expect(data[o + 11]).toBeCloseTo(-2.5);
      expect(data[o + 12]).toBeCloseTo(0.25);
    }
  });

  it("defaults depth to mid and motion to zero", () => {
    const data = packPointVertices([point]);
    expect(data[9]).toBe(0.5);
    expect([data[10], data[11], data[12]]).toEqual([0, 0, 0]);
  });

  it("keeps per-point depth and motion aligned when packing a mixed list", () => {
    const points: PointSpec[] = [
      { ...point, depth: 0.1, motion: [1, 0, 0] },
      point, // depth defaults to 0.5, motion to zero
      { ...point, depth: 0.9, motion: [-1, 0, 0] },
    ];
    const data = packPointVertices(points);
    const expectedDepth = [0.1, 0.5, 0.9];
    const expectedMotion = [1, 0, -1];
    for (let p = 0; p < points.length; p++) {
      for (let v = 0; v < 6; v++) {
        const o = (p * 6 + v) * 13;
        expect(data[o + 9]).toBeCloseTo(expectedDepth[p]);
        expect(data[o + 10]).toBeCloseTo(expectedMotion[p]);
      }
    }
  });

  it("expands the quad corners across both triangles", () => {
    const data = packPointVertices([point]);
    const corners = Array.from({ length: 6 }, (_, v) => [
      data[v * 13 + 2],
      data[v * 13 + 3],
    ]);
    expect(corners).toEqual([
      [-1, -1],
      [1, -1],
      [1, 1],
      [-1, -1],
      [1, 1],
      [-1, 1],
    ]);
  });

  it("packs no vertices for no points", () => {
    expect(packPointVertices([]).length).toBe(0);
  });
});

describe("cel-shading sun", () => {
  it("returns a unit vector for any azimuth/elevation", () => {
    for (const [az, el] of [
      [0, 0],
      [128, 55],
      [270, 90],
      [360, 30],
    ]) {
      const [x, y, z] = sunDirection(az, el);
      expect(Math.hypot(x, y, z)).toBeCloseTo(1, 10);
    }
  });

  it("maps the axes in view-frame terms (0° right, 90° up, elevation = z)", () => {
    const [rx, ry, rz] = sunDirection(0, 0);
    expect([rx, ry, rz]).toEqual([1, 0, 0]);
    const [ux, uy] = sunDirection(90, 0);
    expect(ux).toBeCloseTo(0, 10);
    expect(uy).toBeCloseTo(1, 10);
    const [, , hz] = sunDirection(0, 90);
    expect(hz).toBeCloseTo(1, 10);
  });

  it("puts the default sun up and to the left, in front of the screen", () => {
    const [x, y, z] = sunDirection(
      DEFAULT_SHADING.azimuth,
      DEFAULT_SHADING.elevation,
    );
    expect(x).toBeLessThan(0);
    expect(y).toBeGreaterThan(0);
    expect(z).toBeGreaterThan(0.7);
  });

  it("ships the tuned defaults", () => {
    expect(DEFAULT_SHADING).toEqual({
      azimuth: 120,
      elevation: 60,
      shadowEdge: 0.6,
      shadowTone: 0.6,
    });
  });

  it("sanitizes stored or partial shading payloads into range", () => {
    expect(sanitizeShadingTune(null)).toEqual(DEFAULT_SHADING);
    expect(
      sanitizeShadingTune({
        azimuth: 999,
        elevation: -5,
        shadowEdge: 2,
        shadowTone: 0.2,
      }),
    ).toEqual({ azimuth: 360, elevation: 0, shadowEdge: 1, shadowTone: 0.2 });
    expect(sanitizeShadingTune({ azimuth: "bad" })).toEqual(DEFAULT_SHADING);
  });

  it("brightens the shaded disc so its average matches the unlit 2-D dot", () => {
    const gain = shadingBrightnessGain(DEFAULT_SHADING);
    expect(gain).toBeGreaterThan(1.05);
    expect(gain).toBeLessThan(1.5);
    // No shadow (tone 1) needs no compensation; darker shadows need more.
    expect(
      shadingBrightnessGain({ ...DEFAULT_SHADING, shadowTone: 1 }),
    ).toBeCloseTo(1, 5);
    expect(
      shadingBrightnessGain({ ...DEFAULT_SHADING, shadowTone: 0.3 }),
    ).toBeGreaterThan(gain);
  });
});
