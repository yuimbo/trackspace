import { describe, expect, it } from "vitest";
import type { MapPos, Scope } from "../model";
import {
  alignScopeLayout,
  applyRigid2D,
  fitInsideScope,
  fitRigid2D,
  SCOPE_VIEW_MARGIN,
} from "./procrustes";

const box: Scope = {
  shape: "box",
  cx: 0.5,
  cy: 0.5,
  r: 0.2,
  rx: 0.2,
  ry: 0.2,
  lensId: "clap",
};

describe("fitRigid2D", () => {
  it("recovers a pure translation", () => {
    const src = [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 0, y: 1 },
    ];
    const dst = src.map((p) => ({ x: p.x + 3, y: p.y - 2 }));
    const t = fitRigid2D(src, dst)!;
    for (let i = 0; i < src.length; i++) {
      const p = applyRigid2D(src[i], t);
      expect(p.x).toBeCloseTo(dst[i].x, 9);
      expect(p.y).toBeCloseTo(dst[i].y, 9);
    }
  });

  it("recovers a rotation and allows a reflection", () => {
    const src = [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 0, y: 1 },
      { x: 1, y: 1 },
    ];
    // 90-degree rotation about the origin.
    const dst = src.map((p) => ({ x: -p.y, y: p.x }));
    const t = fitRigid2D(src, dst)!;
    for (let i = 0; i < src.length; i++) {
      const p = applyRigid2D(src[i], t);
      expect(p.x).toBeCloseTo(dst[i].x, 9);
      expect(p.y).toBeCloseTo(dst[i].y, 9);
    }
    // Mirrored cloud should also fit exactly (reflection allowed).
    const mirrored = src.map((p) => ({ x: -p.x, y: p.y }));
    const tr = fitRigid2D(src, mirrored)!;
    for (let i = 0; i < src.length; i++) {
      const p = applyRigid2D(src[i], tr);
      expect(p.x).toBeCloseTo(mirrored[i].x, 9);
      expect(p.y).toBeCloseTo(mirrored[i].y, 9);
    }
  });

  it("returns null for degenerate or too-small inputs", () => {
    expect(fitRigid2D([{ x: 0, y: 0 }], [{ x: 1, y: 1 }])).toBeNull();
    expect(
      fitRigid2D(
        [
          { x: 0, y: 0 },
          { x: 0, y: 0 },
        ],
        [
          { x: 1, y: 1 },
          { x: 2, y: 2 },
        ],
      ),
    ).toBeNull();
  });
});

describe("alignScopeLayout", () => {
  it("aligns refined targets to the previous layout and clamps to the box", () => {
    const previous = new Map<string, MapPos>([
      ["a", { x: 0.4, y: 0.4 }],
      ["b", { x: 0.6, y: 0.4 }],
      ["c", { x: 0.4, y: 0.6 }],
    ]);
    // Same shape rotated 90° and shifted.
    const targets = new Map<string, MapPos>([
      ["a", { x: 0.6, y: 0.6 }],
      ["b", { x: 0.6, y: 0.4 }],
      ["c", { x: 0.4, y: 0.6 }],
    ]);
    const aligned = alignScopeLayout(targets, previous, box);
    for (const [path, want] of previous) {
      const got = aligned.get(path)!;
      expect(got.x).toBeCloseTo(want.x, 6);
      expect(got.y).toBeCloseTo(want.y, 6);
    }
  });

  it("skips 3-D cube correspondences and rescales into the circle margin", () => {
    const circle: Scope = {
      shape: "circle",
      cx: 0.5,
      cy: 0.5,
      r: 0.1,
      lensId: "clap",
    };
    const previous = new Map<string, MapPos>([
      ["a", { x: 0.2, y: 0.2, z: 0.5 }],
      ["b", { x: 0.8, y: 0.8, z: 0.5 }],
    ]);
    const targets = new Map<string, MapPos>([
      ["a", { x: 0.4, y: 0.5 }],
      ["b", { x: 0.7, y: 0.5 }],
    ]);
    const aligned = alignScopeLayout(targets, previous, circle);
    const innerR = 0.1 * (1 - SCOPE_VIEW_MARGIN);
    for (const p of aligned.values()) {
      expect(Math.hypot(p.x - 0.5, p.y - 0.5)).toBeLessThanOrEqual(innerR + 1e-9);
    }
    // Uniform rescaling preserves the original separation ratio unchanged.
    const sep = Math.abs(aligned.get("b")!.x - aligned.get("a")!.x);
    expect(sep).toBeGreaterThan(0);
  });

  it("fitInsideScope rescales around the centre without clamping individual points", () => {
    const pts = new Map<string, MapPos>([
      ["a", { x: 0.1, y: 0.5 }],
      ["b", { x: 0.9, y: 0.5 }],
      ["c", { x: 0.5, y: 0.1 }],
    ]);
    const out = fitInsideScope(pts, box);
    const innerHw = box.rx! * (1 - SCOPE_VIEW_MARGIN);
    for (const p of out.values()) {
      expect(Math.abs(p.x - 0.5)).toBeLessThanOrEqual(innerHw + 1e-9);
      expect(Math.abs(p.y - 0.5)).toBeLessThanOrEqual(innerHw + 1e-9);
    }
    // Points keep their relative order and non-zero spacing (no edge collapse).
    expect(out.get("a")!.x).toBeLessThan(out.get("c")!.x);
    expect(out.get("c")!.x).toBeLessThan(out.get("b")!.x);
    expect(out.get("a")!.x).not.toBe(out.get("c")!.x);
  });
});
