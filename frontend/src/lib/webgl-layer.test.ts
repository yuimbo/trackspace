import { afterEach, describe, expect, it, vi } from "vitest";
import { QuadIndices, deviceSize, webglPixelRatio } from "./webgl-layer";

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

it("shares two vertices per quad and only uploads indices on growth", () => {
  const upload = vi.fn();
  const gl = {
    createBuffer: vi.fn(), bindBuffer: vi.fn(), bufferData: upload,
  } as unknown as WebGL2RenderingContext;
  const indices = new QuadIndices();
  indices.ensure(gl, 2);
  indices.ensure(gl, 1);
  expect(upload).toHaveBeenCalledTimes(1);
  expect(Array.from(upload.mock.calls[0][1].slice(0, 12))).toEqual([
    0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7,
  ]);
  indices.ensure(gl, 20000);
  expect(upload.mock.calls[1][1][119999]).toBe(79999);
});
