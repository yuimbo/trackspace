import { afterEach, describe, expect, it, vi } from "vitest";
import { deviceSize, webglPixelRatio } from "./webgl-layer";

describe("webgl DPR cap", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("caps the WebGL pixel ratio at 2 on DPR-3 displays", () => {
    vi.stubGlobal("devicePixelRatio", 3);
    expect(webglPixelRatio()).toBe(2);
    const ref = { clientWidth: 100, clientHeight: 50 } as HTMLCanvasElement;
    expect(deviceSize(ref)).toEqual({ cssW: 100, cssH: 50, pw: 200, ph: 100 });
  });

  it("keeps ratios below the cap unchanged", () => {
    vi.stubGlobal("devicePixelRatio", 1.5);
    expect(webglPixelRatio()).toBe(1.5);
  });
});
