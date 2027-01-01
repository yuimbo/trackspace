import { describe, expect, it } from "vitest";
import type { MapPos } from "../model";
import { nearestNeighborPaths } from "./neighbors";

function lookup(positions: Record<string, MapPos>) {
  return (path: string) => positions[path];
}

describe("nearestNeighborPaths", () => {
  it("returns the closest tracks nearest-first", () => {
    const positions = {
      origin: { x: 0, y: 0 },
      far: { x: 5, y: 0 },
      near: { x: 1, y: 0 },
      mid: { x: 0, y: 2 },
      missingless: { x: 100, y: 100 },
    };
    expect(
      nearestNeighborPaths(
        Object.keys(positions),
        "origin",
        lookup(positions),
        2,
      ),
    ).toEqual(["near", "mid"]);
  });

  it("uses z for 3-D maps and skips positions that do not exist", () => {
    const positions: Record<string, MapPos> = {
      origin: { x: 0, y: 0, z: 0 },
      front: { x: 0, y: 0, z: 1 },
      side: { x: 2, y: 0, z: 0 },
    };
    expect(
      nearestNeighborPaths(
        ["origin", "side", "ghost", "front"],
        "origin",
        lookup(positions),
        3,
      ),
    ).toEqual(["front", "side"]);
  });

  it("breaks distance ties by path and caps at the limit", () => {
    const positions: Record<string, MapPos> = {
      origin: { x: 0, y: 0 },
      b: { x: 1, y: 0 },
      a: { x: -1, y: 0 },
      c: { x: 0, y: 1 },
    };
    expect(
      nearestNeighborPaths(
        Object.keys(positions),
        "origin",
        lookup(positions),
        2,
      ),
    ).toEqual(["a", "b"]);
  });

  it("returns nothing when the origin has no position or limit is zero", () => {
    const positions = { origin: { x: 0, y: 0 }, other: { x: 1, y: 0 } };
    expect(
      nearestNeighborPaths(["origin", "other"], "missing", lookup(positions), 2),
    ).toEqual([]);
    expect(
      nearestNeighborPaths(["origin", "other"], "origin", lookup(positions), 0),
    ).toEqual([]);
  });
});
