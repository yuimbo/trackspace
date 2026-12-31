// ─── Glow overlay ──────────────────────────────────────────
//
// Every glow on the map — the search-field splats and the navigation-target
// halos — is one WebGL pass over a transparent canvas stacked *under* the
// transparent scatter canvas, so the glow reads as light behind the dots and
// never washes them out. Each point is a screen-space quad whose fragment shader
// evaluates a radial falloff (a signed distance to the quad centre), so N
// glowing points cost one draw call instead of N `createRadialGradient` fills or
// a full-screen `ctx.filter` blur.
//
// Pulse-capable points carry a BPM rate and let the vertex shader modulate their
// radius/alpha from one uniform audio time, so a beat pulse only redraws this
// single layer instead of rebuilding the entire scatter geometry.
//
// Overlaps take the brightest coverage (`MAX`), not the sum, and the falloff is
// a gradual Gaussian, so a dense region reads as one soft zone rather than a pile
// of bright circles.
//
// The 2-D canvas stays the single source of truth for *where* things are; this
// module only turns points into light.

import {
  CORNERS,
  WEBGL_OPTS,
  deviceSize,
  link,
} from "./webgl-layer";

/** One glow splat, in CSS pixels. */
export interface GlowPoint {
  x: number;
  y: number;
  /** Glow extent from the centre. */
  radius: number;
  /** Flat core as a fraction of `radius` (0 = pure falloff, 0.45 = disc + halo). */
  core: number;
  /** Linear RGB, each 0..1. */
  color: [number, number, number];
  /** Peak opacity 0..1. */
  alpha: number;
  /** Optional BPM pulse evaluated in the vertex shader (geometry stays static). */
  pulse?: GlowPulse;
}

/** Per-point beat pulse: additive radius/alpha at the beat peak and angular rate. */
export interface GlowPulse {
  /** Extra radius at the beat peak, CSS px. */
  radius: number;
  /** Extra alpha at the beat peak. */
  alpha: number;
  /** Angular rate in radians per second (2π · BPM / 60). */
  rate: number;
}

const FLOATS_PER_VERTEX = 13;
const VERTICES_PER_POINT = 6;

const VERT_SRC = `#version 300 es
in vec2 a_center;
in vec2 a_corner;
in float a_radius;
in float a_core;
in vec4 a_color;
in vec3 a_pulse;
uniform vec2 u_resolution;
uniform float u_audioTime;
out vec2 v_local;
out float v_radius;
out float v_core;
out vec4 v_color;
void main() {
  float beat = 0.5 + 0.5 * cos(u_audioTime * a_pulse.z);
  float radius = a_radius + a_pulse.x * beat;
  float maxRadius = a_radius + a_pulse.x;
  vec2 px = a_center + a_corner * maxRadius;
  vec2 clip = px / u_resolution * 2.0 - 1.0;
  gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
  v_local = a_corner * maxRadius;
  v_radius = radius;
  v_core = a_core;
  v_color = vec4(a_color.rgb, min(1.0, a_color.a + a_pulse.y * beat));
}`;

const FRAG_SRC = `#version 300 es
precision highp float;
in vec2 v_local;
in float v_radius;
in float v_core;
in vec4 v_color;
out vec4 outColor;
void main() {
  float d = length(v_local) / v_radius;
  // Flat core (if any), then a gradual Gaussian tail that reaches zero at the rim,
  // so nearby points merge into one soft zone instead of stacking as circles.
  float t = clamp((d - v_core) / (1.0 - v_core), 0.0, 1.0);
  float falloff = exp(-2.5 * t * t) * (1.0 - smoothstep(0.75, 1.0, t));
  float a = v_color.a * falloff;
  outColor = vec4(v_color.rgb * a, a);
}`;

/**
 * Interleave the points into the vertex buffer the shader reads.
 *
 * Pass *out* to fill a reusable buffer (it must be at least ``points.length``
 * vertices long); the returned view is the exact slice to upload.
 */
export function packGlowVertices(
  points: readonly GlowPoint[],
  out?: Float32Array,
): Float32Array {
  const need = points.length * VERTICES_PER_POINT * FLOATS_PER_VERTEX;
  const data = out ?? new Float32Array(need);
  let o = 0;
  for (const p of points) {
    for (const [cx, cy] of CORNERS) {
      data[o++] = p.x;
      data[o++] = p.y;
      data[o++] = cx;
      data[o++] = cy;
      data[o++] = p.radius;
      data[o++] = p.core;
      data[o++] = p.color[0];
      data[o++] = p.color[1];
      data[o++] = p.color[2];
      data[o++] = p.alpha;
      data[o++] = p.pulse?.radius ?? 0;
      data[o++] = p.pulse?.alpha ?? 0;
      data[o++] = p.pulse?.rate ?? 0;
    }
  }
  return data.length === need ? data : data.subarray(0, need);
}

/**
 * A transparent WebGL canvas stacked under the scatter canvas. `supported` is
 * false when WebGL or the shaders are unavailable, and `render` is then a no-op
 * so the map simply loses its glow rather than falling back to the per-point
 * 2-D path.
 */
export class GlowLayer {
  readonly supported: boolean;
  /** The visible glow canvas beneath the scatter canvas. */
  readonly canvas: HTMLCanvasElement;
  private readonly reference: HTMLCanvasElement;
  private gl: WebGL2RenderingContext | null = null;
  private program: WebGLProgram | null = null;
  private buffer: WebGLBuffer | null = null;
  private resolutionLoc: WebGLUniformLocation | null = null;
  private timeLoc: WebGLUniformLocation | null = null;
  private attribs: Record<string, number> = {};
  private width = 0;
  private height = 0;
  /** Reused vertex buffer, so a frame does not allocate one per draw. */
  private _vertexData = new Float32Array(0);
  private _audioTime = 0;
  private _drawCount = 0;
  private _hasGeometry = false;

  constructor(host: HTMLElement, reference: HTMLCanvasElement) {
    this.reference = reference;
    this.canvas = document.createElement("canvas");
    this.canvas.setAttribute("aria-hidden", "true");
    this.canvas.style.position = "absolute";
    this.canvas.style.pointerEvents = "none";
    this.canvas.style.zIndex = "0";
    host.insertBefore(this.canvas, reference);
    this.supported = this._init();
    this.canvas.style.visibility = this.supported ? "visible" : "hidden";
  }

  private _init(): boolean {
    // Premultiplied output so the blit composites the glow correctly.
    // WebGL2 is required for the non-additive MAX blend below.
    const gl = this.canvas.getContext("webgl2", WEBGL_OPTS);
    if (!gl) return false;
    const program = link(gl, VERT_SRC, FRAG_SRC);
    if (!program) return false;
    const buffer = gl.createBuffer();
    if (!buffer) return false;
    this.resolutionLoc = gl.getUniformLocation(program, "u_resolution");
    this.timeLoc = gl.getUniformLocation(program, "u_audioTime");
    this.attribs = {
      a_center: gl.getAttribLocation(program, "a_center"),
      a_corner: gl.getAttribLocation(program, "a_corner"),
      a_radius: gl.getAttribLocation(program, "a_radius"),
      a_core: gl.getAttribLocation(program, "a_core"),
      a_color: gl.getAttribLocation(program, "a_color"),
      a_pulse: gl.getAttribLocation(program, "a_pulse"),
    };
    this.gl = gl;
    this.program = program;
    this.buffer = buffer;
    gl.enable(gl.BLEND);
    // Non-additive: an overlap takes the brightest coverage, not the sum, so a
    // dense region reads as one soft zone instead of a pile of bright circles.
    gl.blendEquation(gl.MAX);
    gl.disable(gl.DEPTH_TEST);
    return true;
  }

  /** Match the overlay to the scatter canvas: position, CSS size, and DPR. */
  sync(): void {
    if (!this.supported) return;
    const { cssW, cssH, pw, ph } = deviceSize(this.reference);
    const style = this.canvas.style;
    const left = this.reference.offsetLeft + "px";
    const top = this.reference.offsetTop + "px";
    const width = cssW + "px";
    const height = cssH + "px";
    if (style.left !== left) style.left = left;
    if (style.top !== top) style.top = top;
    if (style.width !== width) style.width = width;
    if (style.height !== height) style.height = height;
    if (this.canvas.width !== pw || this.canvas.height !== ph) {
      this.canvas.width = pw;
      this.canvas.height = ph;
    }
    this.width = cssW;
    this.height = cssH;
    this.gl!.viewport(0, 0, pw, ph);
  }

  /** Audio clock (seconds) that drives per-point pulse phases. */
  setAudioTime(seconds: number): void {
    this._audioTime = seconds;
  }

  /** Clear the overlay and splat every point in one draw call. */
  render(points: readonly GlowPoint[]): void {
    const gl = this.gl;
    if (!gl || gl.isContextLost()) return;
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    this._hasGeometry = false;
    if (!points.length) return;

    gl.useProgram(this.program);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    const need = points.length * VERTICES_PER_POINT * FLOATS_PER_VERTEX;
    if (this._vertexData.length < need) this._vertexData = new Float32Array(need);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      packGlowVertices(points, this._vertexData),
      gl.DYNAMIC_DRAW,
    );
    const stride = FLOATS_PER_VERTEX * Float32Array.BYTES_PER_ELEMENT;
    this._bindAttribs(stride, {
      a_center: [2, 0],
      a_corner: [2, 2],
      a_radius: [1, 4],
      a_core: [1, 5],
      a_color: [4, 6],
      a_pulse: [3, 10],
    });
    gl.uniform2f(this.resolutionLoc, this.width, this.height);
    gl.uniform1f(this.timeLoc, this._audioTime);
    gl.drawArrays(gl.TRIANGLES, 0, points.length * VERTICES_PER_POINT);
    this._drawCount = points.length * VERTICES_PER_POINT;
    this._hasGeometry = true;
  }

  /**
   * Advance the pulse phase without re-uploading geometry: clear the layer and
   * redraw the already-uploaded buffer with the new audio-time uniform.
   */
  advanceTime(seconds: number): void {
    this._audioTime = seconds;
    const gl = this.gl;
    if (!gl || gl.isContextLost() || !this._hasGeometry) return;
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(this.program);
    gl.uniform1f(this.timeLoc, seconds);
    gl.drawArrays(gl.TRIANGLES, 0, this._drawCount);
  }

  /** Enable and point the cached attribute locations at the current buffer. */
  private _bindAttribs(
    stride: number,
    layout: Record<string, [number, number]>,
  ): void {
    const gl = this.gl!;
    const floatBytes = Float32Array.BYTES_PER_ELEMENT;
    for (const [name, [size, floatOffset]] of Object.entries(layout)) {
      const loc = this.attribs[name];
      if (loc === undefined || loc < 0) continue;
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, floatOffset * floatBytes);
    }
  }
}
