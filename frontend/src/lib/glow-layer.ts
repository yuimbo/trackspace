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
// radius/alpha from one uniform audio time and the realtime bass-flux level, so
// a beat pulse only redraws this single layer instead of rebuilding the entire
// scatter geometry. The halo radius follows the quick bass-onset envelope (a
// fast attack/decay trace), and the fragment shader renders one outward-moving
// wavefront per recorded bass impulse: a short history of onset strengths and
// ages is uploaded each frame, so rings are emergent from what was heard rather
// than sampled from a running clock.
//
// Overlaps take the brightest coverage (`MAX`), not the sum, and the falloff is
// a gradual Gaussian, so a dense region reads as one soft zone rather than a pile
// of bright circles.
//
// The 2-D canvas stays the single source of truth for *where* things are; this
// module only turns points into light.

import {
  QuadIndices,
  QUAD_GLSL,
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

const FLOATS_PER_VERTEX = 11;
/** Recent bass impulse samples uploaded to the shader (`u_impulses` size). */
const MAX_IMPULSES = 24;
/** Continuous impulse history sampling cadence (covers the ring lifetime). */
const IMPULSE_SAMPLE_MS = 16;
/** How long one impulse's wavefront takes to travel from centre to rim (4× speed). */
const IMPULSE_LIFETIME_S = 1.15 / 4;

const VERT_SRC = `#version 300 es
in vec2 a_center;
${QUAD_GLSL}
in float a_radius;
in float a_core;
in vec4 a_color;
in vec3 a_pulse;
uniform vec2 u_resolution;
uniform float u_audioTime;
uniform float u_bassFlux;
out vec2 v_local;
out float v_radius;
out float v_core;
out float v_pulse;
out vec4 v_color;
void main() {
  // A BPM-less pulse has rate 0: no beat accent, flux and wavefronts still react.
  // Quick attack/decay per beat (1 on the beat, rapidly decaying) instead of a
  // slow in/out cosine.
  float beat = 0.0;
  if (a_pulse.z > 0.0) {
    float beatPhase = fract(u_audioTime * a_pulse.z / 6.2831853);
    beat = exp(-beatPhase * 5.0);
  }
  // The halo radius traces the quick bass-onset envelope: every onset expands
  // the pulse immediately and the envelope collapses quickly afterwards.
  float flux = clamp(u_bassFlux, 0.0, 1.0);
  float react = clamp(flux * 1.15 + beat * 0.35, 0.0, 1.3);
  float radius = a_radius + a_pulse.x * react;
  float maxRadius = a_radius + a_pulse.x * 1.35;
  vec2 px = a_center + corners[gl_VertexID & 3] * maxRadius;
  vec2 clip = px / u_resolution * 2.0 - 1.0;
  gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
  v_local = corners[gl_VertexID & 3] * maxRadius;
  v_radius = radius;
  v_core = a_core;
  v_pulse = (a_pulse.x > 0.0 || a_pulse.z > 0.0) ? 1.0 : 0.0;
  v_color = vec4(a_color.rgb, min(1.0, a_color.a + a_pulse.y * react));
}`;

const FRAG_SRC = `#version 300 es
precision highp float;
in vec2 v_local;
in float v_radius;
in float v_core;
in float v_pulse;
in vec4 v_color;
uniform vec2 u_impulses[24];
out vec4 outColor;
void main() {
  float d = length(v_local) / v_radius;
  // Flat core (if any), then a gradual Gaussian tail that reaches zero at the rim,
  // so nearby points merge into one soft zone instead of stacking as circles.
  float t = clamp((d - v_core) / (1.0 - v_core), 0.0, 1.0);
  float falloff = exp(-2.5 * t * t) * (1.0 - smoothstep(0.75, 1.0, t));
  float ripple = 0.0;
  if (v_pulse > 0.5) {
    // One wavefront per recorded impulse: x = normalized age (0..1), y = strength.
    // Each ring expands from the centre to the rim over its life, with a sharp
    // outer leading edge and a short trailing tail, fading as it travels.
    float band = smoothstep(0.03, 0.13, d) * (1.0 - smoothstep(0.86, 1.0, d));
    float rings = 0.0;
    for (int i = 0; i < 24; i++) {
      vec2 impulse = u_impulses[i];
      if (impulse.y <= 0.0) continue;
      float progress = impulse.x;
      float x = d - progress * 1.1;
      float shape = x > 0.0 ? exp(-x * 65.0) : exp(x * 14.0);
      float decay = (1.0 - progress) * (1.0 - progress);
      rings += shape * impulse.y * decay;
    }
    ripple = min(1.0, rings) * band;
  }
  float a = clamp(v_color.a * (falloff + ripple * 1.6), 0.0, 1.0);
  if (v_pulse > 0.5) a *= 0.5; // pulse opacity scale
  a *= 0.4; // overall glow opacity scale
  outColor = vec4(v_color.rgb * a, a);
}`;

/**
 * Interleave the points into the vertex buffer the shader reads.
 *
 * Pass *out* to fill a reusable buffer (it must be at least ``points.length``
 * quads long); the returned view is the exact slice to upload.
 */
export function packGlowVertices(
  points: readonly GlowPoint[],
  out?: Float32Array,
): Float32Array {
  const need = points.length * 4 * FLOATS_PER_VERTEX;
  const data = out ?? new Float32Array(need);
  let o = 0;
  for (const p of points) {
    for (let v = 0; v < 4; v++) {
      data[o++] = p.x;
      data[o++] = p.y;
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
  private fluxLoc: WebGLUniformLocation | null = null;
  private impulsesLoc: WebGLUniformLocation | null = null;
  private attribs: Record<string, number> = {};
  private width = 0;
  private height = 0;
  /** Reused vertex buffer, so a frame does not allocate one per draw. */
  private indices = new QuadIndices();
  private _vertexData = new Float32Array(0);
  private _audioTime = 0;
  private _bassFlux = 0;
  /** Heard bass impulses, each spawning one outward-travelling ring. */
  private _impulses: { bornMs: number; strength: number }[] = [];
  private _impulseData = new Float32Array(MAX_IMPULSES * 2);
  private _drawCount = 0;
  private _hasGeometry = false;

  constructor(host: HTMLElement, reference: HTMLCanvasElement) {
    this.reference = reference;
    this.canvas = document.createElement("canvas");
    this.canvas.setAttribute("aria-hidden", "true");
    this.canvas.style.position = "absolute";
    this.canvas.style.pointerEvents = "none";
    // Under the scatter layer (z 1) and interaction canvas (z 2): light behind dots.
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
    this.fluxLoc = gl.getUniformLocation(program, "u_bassFlux");
    this.impulsesLoc = gl.getUniformLocation(program, "u_impulses");
    this.attribs = {
      a_center: gl.getAttribLocation(program, "a_center"),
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

  /** Realtime bass spectral-flux level (0..1) that flares the pulse. */
  setBassFlux(level: number): void {
    this._bassFlux = Math.max(0, Math.min(1, Number.isFinite(level) ? level : 0));
  }

  /**
   * Record the current continuous impulse value as a ring sample. Samples are
   * coalesced to one per IMPULSE_SAMPLE_MS (peak-held) so the history covers
   * the wavefront lifetime at any display refresh rate.
   */
  pushImpulse(strength: number, nowMs = performance.now()): void {
    const s = Math.max(0, Math.min(1, Number.isFinite(strength) ? strength : 0));
    if (s <= 0) return;
    const last = this._impulses[this._impulses.length - 1];
    if (last && nowMs - last.bornMs < IMPULSE_SAMPLE_MS) {
      if (s > last.strength) last.strength = s;
      return;
    }
    this._impulses.push({ bornMs: nowMs, strength: s });
    if (this._impulses.length > MAX_IMPULSES) this._impulses.shift();
  }

  /** Drop all history (playback stopped, seeked or switched track). */
  clearImpulses(): void {
    this._impulses.length = 0;
    this._impulseData.fill(0);
  }

  /** Pack the live impulse history into the shader's vec2(progress, strength) slots. */
  private _uploadImpulses(gl: WebGL2RenderingContext, nowMs: number): void {
    const lifetimeMs = IMPULSE_LIFETIME_S * 1000;
    this._impulses = this._impulses.filter((i) => nowMs - i.bornMs < lifetimeMs);
    const data = this._impulseData;
    data.fill(0);
    for (let i = 0; i < this._impulses.length && i < MAX_IMPULSES; i++) {
      const impulse = this._impulses[i];
      const progress = Math.max(0, (nowMs - impulse.bornMs) / lifetimeMs);
      data[i * 2] = progress;
      data[i * 2 + 1] = impulse.strength;
    }
    if (this.impulsesLoc) gl.uniform2fv(this.impulsesLoc, data);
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
    const need = points.length * 4 * FLOATS_PER_VERTEX;
    this.indices.ensure(gl, points.length);
    if (this._vertexData.length < need) {
      this._vertexData = new Float32Array(Math.max(need, this._vertexData.length * 2));
    }
    gl.bufferData(
      gl.ARRAY_BUFFER,
      packGlowVertices(points, this._vertexData),
      gl.DYNAMIC_DRAW,
    );
    const stride = FLOATS_PER_VERTEX * Float32Array.BYTES_PER_ELEMENT;
    this._bindAttribs(stride, {
      a_center: [2, 0],
      a_radius: [1, 2],
      a_core: [1, 3],
      a_color: [4, 4],
      a_pulse: [3, 8],
    });
    gl.uniform2f(this.resolutionLoc, this.width, this.height);
    gl.uniform1f(this.timeLoc, this._audioTime);
    gl.uniform1f(this.fluxLoc, this._bassFlux);
    this._uploadImpulses(gl, performance.now());
    gl.drawElements(gl.TRIANGLES, points.length * 6, gl.UNSIGNED_INT, 0);
    this._drawCount = points.length;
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
    gl.uniform1f(this.fluxLoc, this._bassFlux);
    this._uploadImpulses(gl, performance.now());
    gl.drawElements(gl.TRIANGLES, this._drawCount * 6, gl.UNSIGNED_INT, 0);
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
