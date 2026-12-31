// ─── Shared WebGL quad-layer scaffolding ─────────────────────
//
// `PointLayer` and `GlowLayer` both draw one screen-space quad per point in a
// single draw call, so they share the same WebGL2 context setup, quad geometry,
// shader compile/link, DPR sync, and attribute binding. This module is that shared
// half: each layer keeps only its shaders, blending, and pass structure, so the two
// stay in step on the parts that are not actually different.

/** Two triangles covering the [-1, 1] quad, expanded per vertex. */
export const CORNERS: readonly [number, number][] = [
  [-1, -1],
  [1, -1],
  [1, 1],
  [-1, -1],
  [1, 1],
  [-1, 1],
];

/** Context attributes both layers want: premultiplied output, no depth/stencil. */
export const WEBGL_OPTS: WebGLContextAttributes = {
  alpha: true,
  premultipliedAlpha: true,
  antialias: false,
  depth: false,
  stencil: false,
};

/** DPR cap for WebGL targets: DPR-3 displays draw 2.25× the pixels for no
 *  visible gain in a point scatter. */
export const MAX_WEBGL_DPR = 2;

/** Effective device pixel ratio for WebGL targets. */
export function webglPixelRatio(): number {
  return Math.min(devicePixelRatio || 1, MAX_WEBGL_DPR);
}

/** CSS size and DPR-pixel size of *reference*, each floored at 1 px. */
export function deviceSize(reference: HTMLCanvasElement): {
  cssW: number;
  cssH: number;
  pw: number;
  ph: number;
} {
  const cssW = reference.clientWidth;
  const cssH = reference.clientHeight;
  const dpr = webglPixelRatio();
  return {
    cssW,
    cssH,
    pw: Math.max(1, Math.round(cssW * dpr)),
    ph: Math.max(1, Math.round(cssH * dpr)),
  };
}

/** Compile one shader, or ``null`` when it does not compile. */
export function compile(
  gl: WebGL2RenderingContext,
  type: number,
  src: string,
): WebGLShader | null {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, src);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

/** Link a vertex/fragment pair into a program, or ``null`` when linking fails. */
export function link(
  gl: WebGL2RenderingContext,
  vertSrc: string,
  fragSrc: string,
): WebGLProgram | null {
  const vert = compile(gl, gl.VERTEX_SHADER, vertSrc);
  const frag = compile(gl, gl.FRAGMENT_SHADER, fragSrc);
  if (!vert || !frag) return null;
  const program = gl.createProgram();
  if (!program) return null;
  gl.attachShader(program, vert);
  gl.attachShader(program, frag);
  gl.linkProgram(program);
  gl.deleteShader(vert);
  gl.deleteShader(frag);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    return null;
  }
  return program;
}

/** Bind *name* on *program* to one float attribute of the current buffer. */
export function bindAttrib(
  gl: WebGL2RenderingContext,
  program: WebGLProgram,
  name: string,
  size: number,
  stride: number,
  offset: number,
): void {
  const loc = gl.getAttribLocation(program, name);
  if (loc < 0) return;
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, offset);
}

/** One static index buffer per context. The two triangles share four vertices.
 * Each layer owns its context, so this binding survives between draws. */
export class QuadIndices {
  private capacity = 0;

  ensure(gl: WebGL2RenderingContext, count: number): void {
    if (count <= this.capacity) return;
    if (!this.capacity) gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    this.capacity = Math.max(count, this.capacity * 2, 256);
    const indices = new Uint32Array(this.capacity * 6);
    for (let i = 0, v = 0; i < indices.length; v += 4) {
      indices[i++] = v;
      indices[i++] = v + 1;
      indices[i++] = v + 2;
      indices[i++] = v;
      indices[i++] = v + 2;
      indices[i++] = v + 3;
    }
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
  }
}

/** Indexed vertices are ordered bottom-left, bottom-right, top-right, top-left. */
export const QUAD_GLSL = `
const vec2 corners[4] = vec2[4](vec2(-1,-1), vec2(1,-1), vec2(1,1), vec2(-1,1));
`;
