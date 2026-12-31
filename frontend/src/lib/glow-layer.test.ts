import { describe, expect, it } from "vitest";
import { packGlowVertices, type GlowPoint } from "./glow-layer";

describe("packGlowVertices", () => {
  const point: GlowPoint = {
    x: 10,
    y: 20,
    radius: 30,
    core: 0.4,
    color: [0.1, 0.2, 0.3],
    alpha: 0.5,
  };

  it("emits four eleven-float vertices per indexed quad", () => {
    expect(packGlowVertices([point]).length).toBe(44);
  });

  it("carries the centre, radius, core, colour and alpha in the vertex data", () => {
    const data = packGlowVertices([point]);
    expect([data[0], data[1]]).toEqual([10, 20]);
    expect(data[2]).toBe(30);
    expect(data[3]).toBeCloseTo(0.4);
    expect(data[4]).toBeCloseTo(0.1);
    expect(data[5]).toBeCloseTo(0.2);
    expect(data[6]).toBeCloseTo(0.3);
    expect(data[7]).toBeCloseTo(0.5);
    expect(data[8]).toBe(0);
    expect(data[9]).toBe(0);
    expect(data[10]).toBe(0);
  });

  it("carries static pulse parameters in the vertex buffer", () => {
    const pulsing: GlowPoint = {
      ...point,
      pulse: { radius: 18, alpha: 0.28, rate: Math.PI * 4 },
    };
    const data = packGlowVertices([pulsing]);
    const o = 0;
    expect(data[o + 8]).toBe(18);
    expect(data[o + 9]).toBeCloseTo(0.28);
    expect(data[o + 10]).toBeCloseTo(Math.PI * 4);
  });
});
