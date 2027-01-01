import { describe, expect, it } from "vitest";
import { spreadPoints, spreadRanks } from "./mood-spread";

describe("spreadRanks", () => {
  it("normalises values to even mid-ranks and averages ties", () => {
    expect(spreadRanks([0.4, 0.1, 0.2, 0.3])).toEqual([0.875, 0.125, 0.375, 0.625]);
    expect(spreadRanks([0.2, 0.2, 0.8])).toEqual([1 / 3, 1 / 3, 5 / 6]);
    expect(spreadRanks([])).toEqual([]);
  });
});

describe("spreadPoints", () => {
  it("spreads each axis evenly and keeps independent orders", () => {
    const result = spreadPoints([
      { path: "a", x: 0.1, y: 0.9 },
      { path: "b", x: 0.2, y: 0.8 },
      { path: "c", x: 0.3, y: 0.7 },
      { path: "d", x: 0.4, y: 0.6 },
    ])!;
    expect(result.positions.get("a")!.x).toBeCloseTo(0.125, 6);
    expect(result.positions.get("b")!.x).toBeCloseTo(0.375, 6);
    expect(result.positions.get("c")!.x).toBeCloseTo(0.625, 6);
    expect(result.positions.get("d")!.x).toBeCloseTo(0.875, 6);
    expect(result.positions.get("a")!.y).toBeCloseTo(0.875, 6);
    expect(result.positions.get("d")!.y).toBeCloseTo(0.125, 6);
  });

  it("keeps tied values together at their average rank", () => {
    const result = spreadPoints([
      { path: "a", x: 0.2, y: 0.1 },
      { path: "b", x: 0.2, y: 0.2 },
      { path: "c", x: 0.8, y: 0.3 },
    ])!;
    expect(result.positions.get("a")!.x).toBeCloseTo(1 / 3, 6);
    expect(result.positions.get("b")!.x).toBeCloseTo(1 / 3, 6);
    expect(result.positions.get("c")!.x).toBeCloseTo(5 / 6, 5);
  });

  it("maps reference percentiles through the visible distribution CDF", () => {
    const result = spreadPoints([
      { path: "a", x: 0.1, y: 0.1 },
      { path: "b", x: 0.2, y: 0.3 },
      { path: "c", x: 0.4, y: 0.5 },
      { path: "d", x: 0.8, y: 0.9 },
    ])!;
    // All visible tracks are below 0.5, so the upper reference half is
    // compressed into the right edge.
    expect(result.xCdf(0)).toBe(0);
    expect(result.xCdf(0.2)).toBeCloseTo(0.375, 6);
    expect(result.xCdf(0.5)).toBeCloseTo(0.75, 6);
    expect(result.xCdf(1)).toBe(1);
  });

  it("returns null when there are fewer than two points", () => {
    expect(spreadPoints([])).toBeNull();
    expect(spreadPoints([{ path: "a", x: 0.2, y: 0.8 }])).toBeNull();
  });
});
