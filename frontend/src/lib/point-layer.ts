// ─── WebGL point layer ──────────────────────────────────────
//
// Every scatter point is one anti-aliased screen-space disc, alpha-composited
// over the 2-D canvas. No field target and no thresholding: a point keeps its
// own crisp silhouette and colour, so overlapping dots read as individual
// tracks instead of one merged blob.
//
// Motion blur is an analytic shutter sweep. The tracker (screen-motion.ts)
// supplies one screen-space vec3 per point — trailing centre x/y plus radius
// change. The vertex shader widens the quad to cover the current and older
// discs; the fragment shader computes the exact fraction of the shutter
// interval the swept disc covers each pixel. That preserves energy: a long
// fast sweep reads as a faint streak, not a solid sausage, with no tap loop.
//
// In 3-D (`render(points, true, shade)`) a MAX-blended depth pre-pass keeps the
// depth of the nearest solid disc per pixel; the main pass fades dots behind
// that front surface so depth layers stay separate. The same disc fragment
// reads as a matte sphere cap and cel-shades it with one fixed orthogonal sun.
//
// The 2-D canvas stays the single source of truth for *where* things are: this
// module is handed the same screen positions the scatter would have drawn, and
// the caller blits the result between the grid and the overlays. Hit testing
// stays CPU-side on `CanvasView.positions`; overlapping discs never affect a
// click.

import {
  CORNERS,
  WEBGL_OPTS,
  deviceSize,
  link,
  webglPixelRatio,
} from "./webgl-layer";

/** One projected point, in CSS pixels. */
export interface PointSpec {
  x: number;
  y: number;
  /** Disc radius in CSS pixels. */
  radius: number;
  /** Linear RGB, each 0..1. */
  color: [number, number, number];
  /** Point opacity 0..1. */
  alpha: number;
  /**
   * Draw this point beneath the coloured points (2-D only): unplaceable /
   * unanalysed grey dots keep their shape without covering an informative hue.
   */
  under?: boolean;
  /**
   * External-root point. External points draw into their own opaque layer
   * (painted over one another at full coverage), which is composited behind
   * the library points at the layer opacity. In 3-D they still share the
   * depth pre-pass, so depth ordering stays real; library points win at
   * ambiguous depth because their pass composes over the external layer.
   */
  external?: boolean;
  /**
   * Depth 0..1, default 0.5: 1 = nearest the viewer (orthographic). Only read
   * when `render` is called with `depthAware`; the 2-D path ignores it.
   */
  depth?: number;
  /**
   * Trailing shutter vector `[dx, dy, dr]` in CSS pixels from screen-motion.ts.
   * Absent/zero draws the crisp single-disc path.
   */
  motion?: readonly [number, number, number];
}

/** Default disc radius, matching the crisp 2-D `_dot` radius. */
export const POINT_RADIUS = 4;
/** Half-width of the cel terminator's antialias ramp, in lambert units. */
const SHADING_SHADOW_RAMP = 0.03;
/** Extra quad margin for the antialiased silhouette, in CSS pixels. */
const AA_PAD = 2.0;
/** Occlusion slab behind the front disc in normalised depth units. */
const DEPTH_SLAB = 0.06;

/**
 * Cel-shading knobs, in view-frame terms (the frame the sphere normal is built in:
 * +x right, +y up, +z toward the viewer).
 */
export interface ShadingTune {
  /** Sun azimuth in degrees: 0 = from the right, 90 = from above. */
  azimuth: number;
  /** Sun elevation above the screen plane in degrees (90 = head-on). */
  elevation: number;
  /** Lambert below this terminator is shadow; higher = larger shadow. */
  shadowEdge: number;
  /** Shadow brightness as a fraction of the lit colour (lower = darker). */
  shadowTone: number;
}

/** A frame's complete shading state: the tunables plus the 2-D↔3-D mix. */
export interface Shading extends ShadingTune {
  /** 0..1: 0 = flat 2-D colours, 1 = full cel shading. */
  strength: number;
}

/** Shipped cel-shading defaults: the tuned sun, terminator and shadow tone. */
export const DEFAULT_SHADING: ShadingTune = {
  azimuth: 120,
  elevation: 60,
  shadowEdge: 0.6,
  shadowTone: 0.6,
};

function shadingValue(
  value: unknown,
  min: number,
  max: number,
  fallback: number,
): number {
  if (typeof value !== "number" || !Number.isFinite(value)) return fallback;
  return Math.min(max, Math.max(min, value));
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  if (edge0 === edge1) return x < edge0 ? 0 : 1;
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

let shadingGainKey = "";
let shadingGainValue = 1;

/**
 * Multiplier that brightens the cel-shaded disc just enough for its lit/shadow
 * mix to average the unlit 2-D brightness (1.0) over the visible disc. The
 * average is integrated numerically in screen-space over the sphere-cap normal
 * of the fragment shader, using the same sun/terminator/smoothstep ramp.
 */
export function shadingBrightnessGain(shading: ShadingTune): number {
  const key = [
    shading.azimuth,
    shading.elevation,
    shading.shadowEdge,
    shading.shadowTone,
  ].join("|");
  if (key === shadingGainKey) return shadingGainValue;
  const [sx, sy, sz] = sunDirection(shading.azimuth, shading.elevation);
  const edge = shading.shadowEdge;
  const tone = shading.shadowTone;
  let sum = 0;
  let count = 0;
  const N = 64;
  for (let iy = 0; iy < N; iy++) {
    for (let ix = 0; ix < N; ix++) {
      const x = ((ix + 0.5) / N) * 2 - 1;
      const y = ((iy + 0.5) / N) * 2 - 1;
      if (x * x + y * y > 1) continue;
      const z = Math.sqrt(Math.max(0, 1 - x * x - y * y));
      const lambert = Math.max(x * sx + y * sy + z * sz, 0);
      const lit = smoothstep(edge - SHADING_SHADOW_RAMP, edge + SHADING_SHADOW_RAMP, lambert);
      sum += tone + (1 - tone) * lit;
      count += 1;
    }
  }
  const average = count > 0 ? sum / count : 1;
  // Keep extreme terminator/tone settings from blowing the lit side out.
  shadingGainValue = Math.max(1, Math.min(2.5, 1 / Math.max(0.2, average)));
  shadingGainKey = key;
  return shadingGainValue;
}

/** Clamp a stored/partial shading payload into the tunable ranges. */
export function sanitizeShadingTune(value: unknown): ShadingTune {
  const s =
    value && typeof value === "object"
      ? (value as Record<string, unknown>)
      : {};
  return {
    azimuth: shadingValue(
      s.azimuth,
      0,
      360,
      DEFAULT_SHADING.azimuth,
    ),
    elevation: shadingValue(
      s.elevation,
      0,
      90,
      DEFAULT_SHADING.elevation,
    ),
    shadowEdge: shadingValue(
      s.shadowEdge,
      0,
      1,
      DEFAULT_SHADING.shadowEdge,
    ),
    shadowTone: shadingValue(
      s.shadowTone,
      0,
      1,
      DEFAULT_SHADING.shadowTone,
    ),
  };
}

/** Unit sun direction for an azimuth/elevation pair, in view-frame terms. */
export function sunDirection(
  azimuthDeg: number,
  elevationDeg: number,
): [number, number, number] {
  const az = (azimuthDeg * Math.PI) / 180;
  const el = (elevationDeg * Math.PI) / 180;
  const flat = Math.cos(el);
  return [Math.cos(az) * flat, Math.sin(az) * flat, Math.sin(el)];
}

const FLOATS_PER_VERTEX = 13;
const VERTICES_PER_POINT = 6;

// Shared vertex shader for the depth pre-pass and the main pass: both use the
// same fixed attribute locations. The quad covers the union of the current and
// trailing discs, padded for antialiasing.
const POINT_VERT_SRC = `#version 300 es
layout(location = 0) in vec2 a_center;
layout(location = 1) in vec2 a_corner;
layout(location = 2) in float a_radius;
layout(location = 3) in vec3 a_color;
layout(location = 4) in float a_alpha;
layout(location = 5) in float a_depth;
layout(location = 6) in vec3 a_motion;
uniform vec2 u_resolution;
out vec2 v_offset;
out float v_radius;
out vec3 v_color;
out float v_alpha;
out float v_depth;
out vec3 v_motion;
void main() {
  vec2 olderCenter = -a_motion.xy;
  float olderRadius = max(a_radius - a_motion.z, 0.5);
  vec2 lower = min(vec2(-a_radius), olderCenter - vec2(olderRadius)) - vec2(${AA_PAD.toFixed(1)});
  vec2 upper = max(vec2(a_radius), olderCenter + vec2(olderRadius)) + vec2(${AA_PAD.toFixed(1)});
  vec2 rect = mix(lower, upper, a_corner * 0.5 + 0.5);
  vec2 px = a_center + rect;
  vec2 clip = px / u_resolution * 2.0 - 1.0;
  gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
  v_offset = rect;
  v_radius = a_radius;
  v_color = a_color;
  v_alpha = a_alpha;
  v_depth = a_depth;
  v_motion = a_motion;
}`;

// Exact fractional shutter coverage of a linearly moving disc. For centre
// c(t) = current - v*t and radius r(t) = r0 - dr*t, a pixel offset q is covered
// when |q + v*t| <= r(t), a quadratic inequality in t in [0,1]. Its solution
// interval length is the fraction of the shutter the disc spends over the
// pixel; a derivative edge ramp antialiases the silhouette.
const SWEPT_DISC_GLSL = `
// Length of t in [0,1] satisfying a*t^2 + b*t + c <= 0.
float sweptInterval(float a, float b, float c) {
  if (abs(a) < 1e-6) {
    if (abs(b) < 1e-6) return c <= 0.0 ? 1.0 : 0.0;
    float t = -c / b;
    if (b > 0.0) return clamp(t, 0.0, 1.0);
    return clamp(1.0 - t, 0.0, 1.0);
  }
  float disc = b * b - 4.0 * a * c;
  if (disc <= 0.0) return a < 0.0 ? 1.0 : 0.0;
  float root = sqrt(disc);
  float r1 = (-b - root) / (2.0 * a);
  float r2 = (-b + root) / (2.0 * a);
  float lo = min(r1, r2);
  float hi = max(r1, r2);
  if (a > 0.0) return max(0.0, min(hi, 1.0) - max(lo, 0.0));
  float below = clamp(min(lo, 1.0), 0.0, 1.0);
  float above = 1.0 - clamp(max(hi, 0.0), 0.0, 1.0);
  return below + above;
}

float sweptDiscFraction(vec2 q, vec2 v, float radius, float olderRadius) {
  float dr = radius - olderRadius;
  float a = dot(v, v) - dr * dr;
  float b = 2.0 * (dot(q, v) + radius * dr);
  float c = dot(q, q) - radius * radius;
  return clamp(sweptInterval(a, b, c), 0.0, 1.0);
}

float sweptDiscCoverage(vec2 q, float radius, vec3 motion, float aa) {
  vec2 v = motion.xy;
  // Stationary points (the common frame) take the crisp circle path.
  if (dot(v, v) < 1e-8 && abs(motion.z) < 1e-6) {
    return 1.0 - smoothstep(-aa, aa, length(q) - radius);
  }
  float olderRadius = max(radius - motion.z, 0.5);
  float denom = max(dot(v, v), 1e-6);
  float t = clamp(-dot(q, v) / denom, 0.0, 1.0);
  vec2 local = q + v * t;
  float localRadius = max(mix(radius, olderRadius, t), 0.5);
  float edge = 1.0 - smoothstep(-aa, aa, length(local) - localRadius);
  float fraction = sweptDiscFraction(q, v, radius + aa, olderRadius + aa);
  return edge * fraction;
}
`;

const DEPTH_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 v_offset;
in float v_radius;
in float v_depth;
in vec3 v_motion;
out vec4 outColor;
${SWEPT_DISC_GLSL}
void main() {
  float aa = max(fwidth(length(v_offset) - v_radius), 0.5);
  float coverage = sweptDiscCoverage(v_offset, v_radius, v_motion, aa);
  if (coverage <= 0.5) discard;
  outColor = vec4(v_depth, 0.0, 0.0, 0.0);
}`;

const POINT_FRAG_SRC = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 v_offset;
in float v_radius;
in vec3 v_color;
in float v_alpha;
in float v_depth;
in vec3 v_motion;
uniform sampler2D u_front;
uniform float u_slab;
uniform float u_depthAware;
uniform float u_shade;
uniform vec3 u_sun;
uniform float u_shadowEdge;
uniform float u_shadowTone;
uniform float u_shadowGain;
out vec4 outColor;
${SWEPT_DISC_GLSL}
void main() {
  float aa = max(fwidth(length(v_offset) - v_radius), 0.5);
  float coverage = sweptDiscCoverage(v_offset, v_radius, v_motion, aa);
  if (coverage <= 0.001) discard;

  // Local disc frame at the closest point of the sweep: the sphere-cap normal
  // stays attached to the dot instead of sliding along a long trail.
  vec2 v = v_motion.xy;
  vec2 local;
  float localRadius;
  if (dot(v, v) < 1e-8 && abs(v_motion.z) < 1e-6) {
    local = v_offset;
    localRadius = v_radius;
  } else {
    float olderRadius = max(v_radius - v_motion.z, 0.5);
    float denom = max(dot(v, v), 1e-6);
    float t = clamp(-dot(v_offset, v) / denom, 0.0, 1.0);
    local = v_offset + v * t;
    localRadius = max(mix(v_radius, olderRadius, t), 0.5);
  }
  vec2 nxy = local / localRadius;
  float nlen = length(nxy);
  if (nlen > 1.0) nxy /= nlen;
  vec3 n = vec3(nxy.x, -nxy.y, sqrt(max(1.0 - dot(nxy, nxy), 0.0)));
  float lambert = max(dot(n, u_sun), 0.0);
  float lit = smoothstep(
    u_shadowEdge - ${SHADING_SHADOW_RAMP.toFixed(3)},
    u_shadowEdge + ${SHADING_SHADOW_RAMP.toFixed(3)},
    lambert
  );
  float light = mix(
    1.0,
    mix(u_shadowTone, 1.0, lit) * u_shadowGain,
    u_shade
  );

  float alpha = coverage * v_alpha;
  if (u_depthAware > 0.5) {
    float front = texelFetch(u_front, ivec2(gl_FragCoord.xy), 0).r;
    alpha *= 1.0 - smoothstep(0.0, u_slab, front - v_depth);
  }
  if (alpha <= 0.001) discard;
  // Premultiplied output; the caller blends ONE, ONE_MINUS_SRC_ALPHA.
  outColor = vec4(v_color * light * alpha, alpha);
}`;

// Full-screen composite for the external-track layer: the layer target holds
// premultiplied colour painted at full coverage; multiplying by the layer
// opacity applies externalOpacity once for the whole layer, not per dot.
const LAYER_VERT_SRC = `#version 300 es
in vec2 a_corner;
out vec2 v_uv;
void main() {
  v_uv = a_corner * 0.5 + 0.5;
  gl_Position = vec4(a_corner, 0.0, 1.0);
}`;

const LAYER_FRAG_SRC = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 v_uv;
uniform sampler2D u_layer;
uniform float u_alpha;
out vec4 outColor;
void main() {
  outColor = texture(u_layer, v_uv) * u_alpha;
}`;

function writePointVertices(
  points: readonly PointSpec[],
  data: Float32Array,
  o: number,
): number {
  for (const p of points) {
    const m = p.motion;
    for (const [cx, cy] of CORNERS) {
      data[o++] = p.x;
      data[o++] = p.y;
      data[o++] = cx;
      data[o++] = cy;
      data[o++] = p.radius;
      data[o++] = p.color[0];
      data[o++] = p.color[1];
      data[o++] = p.color[2];
      data[o++] = p.alpha;
      data[o++] = p.depth ?? 0.5;
      data[o++] = m ? m[0] : 0;
      data[o++] = m ? m[1] : 0;
      data[o++] = m ? m[2] : 0;
    }
  }
  return o;
}

/**
 * Interleave the points into the vertex buffer the point shaders read.
 *
 * Pass *out* to fill a reusable buffer (it must be at least ``points.length``
 * vertices long); the returned view is the exact slice to upload.
 */
export function packPointVertices(
  points: readonly PointSpec[],
  out?: Float32Array,
): Float32Array {
  const need = points.length * VERTICES_PER_POINT * FLOATS_PER_VERTEX;
  const data = out ?? new Float32Array(need);
  writePointVertices(points, data, 0);
  return data.length === need ? data : data.subarray(0, need);
}

/**
 * A transparent WebGL canvas holding the individual scatter discs. `supported`
 * is false when WebGL2 or a renderable half-float depth target is unavailable;
 * `render` is then a no-op and the caller falls back to the plain 2-D dot path.
 */
export class PointLayer {
  readonly supported: boolean;
  /** Detached canvas; the caller blits it into the scatter canvas. */
  readonly canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext | null = null;
  private program: WebGLProgram | null = null;
  private depthProgram: WebGLProgram | null = null;
  private layerProgram: WebGLProgram | null = null;
  private buffer: WebGLBuffer | null = null;
  private layerQuad: WebGLBuffer | null = null;
  private depthTexture: WebGLTexture | null = null;
  private depthFramebuffer: WebGLFramebuffer | null = null;
  private layerTexture: WebGLTexture | null = null;
  private layerFramebuffer: WebGLFramebuffer | null = null;
  private resolutionLoc: WebGLUniformLocation | null = null;
  private frontLoc: WebGLUniformLocation | null = null;
  private slabLoc: WebGLUniformLocation | null = null;
  private depthAwareLoc: WebGLUniformLocation | null = null;
  private shadeLoc: WebGLUniformLocation | null = null;
  private sunLoc: WebGLUniformLocation | null = null;
  private shadowEdgeLoc: WebGLUniformLocation | null = null;
  private shadowToneLoc: WebGLUniformLocation | null = null;
  private shadowGainLoc: WebGLUniformLocation | null = null;
  private depthResolutionLoc: WebGLUniformLocation | null = null;
  private layerSamplerLoc: WebGLUniformLocation | null = null;
  private layerAlphaLoc: WebGLUniformLocation | null = null;
  private layerCornerLoc = -1;
  private width = 0;
  private height = 0;
  private depthW = 0;
  private depthH = 0;
  private layerW = 0;
  private layerH = 0;
  /** True once the depth target has storage and is a complete framebuffer. */
  private depthReady = false;
  /** True once the external-layer colour target is usable. */
  private layerReady = false;
  /** Reused vertex buffer, so a frame does not allocate one per draw. */
  private _vertexData = new Float32Array(0);
  /** Reused point groups per render call (external, under, normal). */
  private _externalGroup: PointSpec[] = [];
  private _underGroup: PointSpec[] = [];
  private _normalGroup: PointSpec[] = [];
  /** Resolved attribute locations (fixed layout, shared by both programs). */
  private attribs: Record<string, number> = {};

  constructor() {
    this.canvas = document.createElement("canvas");
    this.supported = this._init();
  }

  private _init(): boolean {
    const gl = this.canvas.getContext("webgl2", WEBGL_OPTS);
    if (!gl) return false;
    // The 3-D depth pre-pass needs a float render target; without it the layer
    // still draws, with depth occlusion off.
    const depthExt =
      !!gl.getExtension("EXT_color_buffer_float") ||
      !!gl.getExtension("EXT_color_buffer_half_float");
    const program = link(gl, POINT_VERT_SRC, POINT_FRAG_SRC);
    const depthProgram = link(gl, POINT_VERT_SRC, DEPTH_FRAG_SRC);
    const layerProgram = link(gl, LAYER_VERT_SRC, LAYER_FRAG_SRC);
    const buffer = gl.createBuffer();
    const layerQuad = gl.createBuffer();
    const layerTexture = gl.createTexture();
    const layerFramebuffer = gl.createFramebuffer();
    if (
      !program ||
      !depthProgram ||
      !layerProgram ||
      !buffer ||
      !layerQuad ||
      !layerTexture ||
      !layerFramebuffer
    ) {
      return false;
    }

    this.gl = gl;
    this.program = program;
    this.depthProgram = depthProgram;
    this.layerProgram = layerProgram;
    this.buffer = buffer;
    this.layerQuad = layerQuad;
    this.layerTexture = layerTexture;
    this.layerFramebuffer = layerFramebuffer;
    this.layerSamplerLoc = gl.getUniformLocation(layerProgram, "u_layer");
    this.layerAlphaLoc = gl.getUniformLocation(layerProgram, "u_alpha");
    this.layerCornerLoc = gl.getAttribLocation(layerProgram, "a_corner");
    gl.bindBuffer(gl.ARRAY_BUFFER, layerQuad);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array(CORNERS.flat()),
      gl.STATIC_DRAW,
    );
    gl.bindTexture(gl.TEXTURE_2D, layerTexture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_2D, null);
    this.resolutionLoc = gl.getUniformLocation(program, "u_resolution");
    this.frontLoc = gl.getUniformLocation(program, "u_front");
    this.slabLoc = gl.getUniformLocation(program, "u_slab");
    this.depthAwareLoc = gl.getUniformLocation(program, "u_depthAware");
    this.shadeLoc = gl.getUniformLocation(program, "u_shade");
    this.sunLoc = gl.getUniformLocation(program, "u_sun");
    this.shadowEdgeLoc = gl.getUniformLocation(program, "u_shadowEdge");
    this.shadowToneLoc = gl.getUniformLocation(program, "u_shadowTone");
    this.shadowGainLoc = gl.getUniformLocation(program, "u_shadowGain");
    this.depthResolutionLoc = gl.getUniformLocation(depthProgram, "u_resolution");
    this.attribs = {
      a_center: gl.getAttribLocation(program, "a_center"),
      a_corner: gl.getAttribLocation(program, "a_corner"),
      a_radius: gl.getAttribLocation(program, "a_radius"),
      a_color: gl.getAttribLocation(program, "a_color"),
      a_alpha: gl.getAttribLocation(program, "a_alpha"),
      a_depth: gl.getAttribLocation(program, "a_depth"),
      a_motion: gl.getAttribLocation(program, "a_motion"),
    };

    if (depthExt) {
      const texture = gl.createTexture();
      const framebuffer = gl.createFramebuffer();
      if (texture && framebuffer) {
        this.depthTexture = texture;
        this.depthFramebuffer = framebuffer;
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.bindTexture(gl.TEXTURE_2D, null);
      }
    }
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.disable(gl.DEPTH_TEST);
    return true;
  }

  /** Match the scatter canvas's CSS size and DPR, resizing both targets. */
  sync(reference: HTMLCanvasElement): void {
    if (!this.supported) return;
    const { cssW, cssH, pw, ph } = deviceSize(reference);
    this.width = cssW;
    this.height = cssH;
    if (this.canvas.width !== pw || this.canvas.height !== ph) {
      this.canvas.width = pw;
      this.canvas.height = ph;
    }
    const gl = this.gl!;
    const depthTexture = this.depthTexture;
    const depthFramebuffer = this.depthFramebuffer;
    if (
      depthTexture &&
      depthFramebuffer &&
      (this.depthW !== pw || this.depthH !== ph)
    ) {
      gl.bindTexture(gl.TEXTURE_2D, depthTexture);
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA16F,
        pw,
        ph,
        0,
        gl.RGBA,
        gl.HALF_FLOAT,
        null,
      );
      gl.bindFramebuffer(gl.FRAMEBUFFER, depthFramebuffer);
      gl.framebufferTexture2D(
        gl.FRAMEBUFFER,
        gl.COLOR_ATTACHMENT0,
        gl.TEXTURE_2D,
        depthTexture,
        0,
      );
      this.depthReady =
        gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
      this.depthW = pw;
      this.depthH = ph;
    }
    const layerTexture = this.layerTexture;
    const layerFramebuffer = this.layerFramebuffer;
    if (
      layerTexture &&
      layerFramebuffer &&
      (this.layerW !== pw || this.layerH !== ph)
    ) {
      gl.bindTexture(gl.TEXTURE_2D, layerTexture);
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA8,
        pw,
        ph,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        null,
      );
      gl.bindFramebuffer(gl.FRAMEBUFFER, layerFramebuffer);
      gl.framebufferTexture2D(
        gl.FRAMEBUFFER,
        gl.COLOR_ATTACHMENT0,
        gl.TEXTURE_2D,
        layerTexture,
        0,
      );
      this.layerReady =
        gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
      this.layerW = pw;
      this.layerH = ph;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  /**
   * Draw the points on the canvas. External points draw into an isolated opaque
   * layer composited first (behind the library points) at `externalOpacity`;
   * library under-layered grey points draw next, then coloured points over
   * them. With `depthAware`, one front-depth pre-pass runs over all points
   * first, so the external layer and the library layer share depth ordering
   * while the library keeps draw precedence at ambiguous depth. *shading*
   * supplies the 3-D cel light; ``null`` keeps the flat 2-D colours exactly.
   */
  render(
    points: readonly PointSpec[],
    depthAware = false,
    shading: Shading | null = null,
    externalOpacity = 1,
  ): void {
    const gl = this.gl;
    if (!gl || gl.isContextLost() || this.width <= 0 || this.height <= 0) return;
    if (!points.length) {
      this._clearFrame();
      return;
    }
    const external = this._externalGroup;
    const under = this._underGroup;
    const over = this._normalGroup;
    external.length = 0;
    under.length = 0;
    over.length = 0;
    for (const p of points) {
      if (p.external) external.push(p);
      else if (p.under) under.push(p);
      else over.push(p);
    }
    // Pack all three groups contiguously once and upload once: the depth
    // pre-pass draws the whole buffer, then each group draws its range.
    this._uploadGroups(external, under, over, points.length);
    const useDepth = depthAware && this.depthReady;
    if (useDepth) this._depthPrepass(points.length);
    let cleared = false;
    let startPoint = 0;
    const opacity = Math.max(0, Math.min(1, externalOpacity));
    if (external.length) {
      if (this.layerReady && opacity > 0 && this.layerProgram) {
        this._drawLayerRange(
          startPoint * VERTICES_PER_POINT,
          external.length * VERTICES_PER_POINT,
          useDepth,
          shading,
        );
        this._compositeLayer(opacity);
        cleared = true;
      }
      startPoint += external.length;
    }
    const drawGroup = (count: number): void => {
      if (!count) return;
      this._passRange(
        startPoint * VERTICES_PER_POINT,
        count * VERTICES_PER_POINT,
        !cleared,
        useDepth,
        shading,
      );
      cleared = true;
      startPoint += count;
    };
    drawGroup(under.length);
    drawGroup(over.length);
    if (!cleared) this._clearFrame();
  }

  /** Pack the ordered groups into one vertex buffer and bind its attributes. */
  private _uploadGroups(
    external: readonly PointSpec[],
    under: readonly PointSpec[],
    over: readonly PointSpec[],
    total: number,
  ): void {
    const gl = this.gl!;
    const need = total * VERTICES_PER_POINT * FLOATS_PER_VERTEX;
    if (this._vertexData.length < need) this._vertexData = new Float32Array(need);
    let offset = 0;
    offset = writePointVertices(external, this._vertexData, offset);
    offset = writePointVertices(under, this._vertexData, offset);
    offset = writePointVertices(over, this._vertexData, offset);
    const stride = FLOATS_PER_VERTEX * Float32Array.BYTES_PER_ELEMENT;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      this._vertexData.subarray(0, need),
      gl.DYNAMIC_DRAW,
    );
    this._bindPointAttribs(stride);
  }

  /** Draw a range into the external layer target at full internal coverage. */
  private _drawLayerRange(
    startVertex: number,
    count: number,
    depthAware: boolean,
    shading: Shading | null,
  ): void {
    const gl = this.gl!;
    const dpr = webglPixelRatio();
    const pw = Math.max(1, Math.round(this.width * dpr));
    const ph = Math.max(1, Math.round(this.height * dpr));
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.layerFramebuffer);
    gl.viewport(0, 0, pw, ph);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.program);
    gl.uniform2f(this.resolutionLoc, this.width, this.height);
    gl.uniform1f(this.slabLoc, DEPTH_SLAB);
    gl.uniform1f(this.depthAwareLoc, depthAware ? 1 : 0);
    this._setShadingUniforms(shading);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.depthTexture);
    gl.uniform1i(this.frontLoc, 1);
    gl.activeTexture(gl.TEXTURE0);
    gl.drawArrays(gl.TRIANGLES, startVertex, count);
  }

  /** Composite the external layer behind the library points at *opacity*. */
  private _compositeLayer(opacity: number): void {
    const gl = this.gl!;
    const dpr = webglPixelRatio();
    const pw = Math.max(1, Math.round(this.width * dpr));
    const ph = Math.max(1, Math.round(this.height * dpr));
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, pw, ph);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.layerProgram);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.layerQuad);
    if (this.layerCornerLoc >= 0) {
      gl.enableVertexAttribArray(this.layerCornerLoc);
      gl.vertexAttribPointer(this.layerCornerLoc, 2, gl.FLOAT, false, 0, 0);
    }
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.layerTexture);
    gl.uniform1i(this.layerSamplerLoc, 0);
    gl.uniform1f(this.layerAlphaLoc, opacity);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    // Restore the point buffer/attribute pointers for the library passes.
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    this._bindPointAttribs(FLOATS_PER_VERTEX * Float32Array.BYTES_PER_ELEMENT);
  }

  /** Clear the visible canvas so a frame with no points is not stale. */
  private _clearFrame(): void {
    const gl = this.gl!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  /**
   * Front-depth pre-pass: MAX-blend the solid discs' depth into the depth
   * target, so each pixel holds the depth of the nearest point (0 where none
   * is). The main passes read this to occlude points behind that front surface.
   */
  private _depthPrepass(totalPoints: number): void {
    const gl = this.gl;
    if (!gl || !this.depthProgram || !this.depthFramebuffer) return;
    const dpr = webglPixelRatio();
    const pw = Math.max(1, Math.round(this.width * dpr));
    const ph = Math.max(1, Math.round(this.height * dpr));
    const count = totalPoints * VERTICES_PER_POINT;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.depthFramebuffer);
    gl.viewport(0, 0, pw, ph);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.MAX);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.useProgram(this.depthProgram);
    gl.uniform2f(this.depthResolutionLoc, this.width, this.height);
    gl.drawArrays(gl.TRIANGLES, 0, count);
    gl.blendEquation(gl.FUNC_ADD);
  }

  /**
   * Draw a vertex range on the main canvas. With `depthAware` the caller has
   * already run `_depthPrepass`, so points behind that front surface fade.
   */
  private _passRange(
    startVertex: number,
    count: number,
    clearCanvas: boolean,
    depthAware = false,
    shading: Shading | null = null,
  ): void {
    const gl = this.gl!;
    const dpr = webglPixelRatio();
    const pw = Math.max(1, Math.round(this.width * dpr));
    const ph = Math.max(1, Math.round(this.height * dpr));
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, pw, ph);
    if (clearCanvas) {
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.program);
    gl.uniform2f(this.resolutionLoc, this.width, this.height);
    gl.uniform1f(this.slabLoc, DEPTH_SLAB);
    gl.uniform1f(this.depthAwareLoc, depthAware ? 1 : 0);
    this._setShadingUniforms(shading);
    // Always point `u_front` at the depth target on unit 1: WebGL validates
    // sampler bindings even when the dynamic branch is skipped.
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.depthTexture);
    gl.uniform1i(this.frontLoc, 1);
    gl.activeTexture(gl.TEXTURE0);
    gl.drawArrays(gl.TRIANGLES, startVertex, count);
  }

  /**
   * Upload this pass's cel-shading uniforms. A null state (2-D) sets strength 0, so
   * the shader's light term is exactly 1 and the dot keeps its flat colour.
   */
  private _setShadingUniforms(shading: Shading | null): void {
    const gl = this.gl!;
    const s = shading;
    const tune: ShadingTune = s ?? DEFAULT_SHADING;
    gl.uniform1f(this.shadeLoc, s ? Math.max(0, Math.min(1, s.strength)) : 0);
    const [x, y, z] = sunDirection(tune.azimuth, tune.elevation);
    gl.uniform3f(this.sunLoc, x, y, z);
    gl.uniform1f(this.shadowEdgeLoc, tune.shadowEdge);
    gl.uniform1f(this.shadowToneLoc, tune.shadowTone);
    gl.uniform1f(this.shadowGainLoc, shadingBrightnessGain(tune));
  }

  /** Bind every point attribute on the current program's buffer. */
  private _bindPointAttribs(stride: number): void {
    this._pointAttrib("a_center", 2, stride, 0);
    this._pointAttrib("a_corner", 2, stride, 2 * Float32Array.BYTES_PER_ELEMENT);
    this._pointAttrib("a_radius", 1, stride, 4 * Float32Array.BYTES_PER_ELEMENT);
    this._pointAttrib("a_color", 3, stride, 5 * Float32Array.BYTES_PER_ELEMENT);
    this._pointAttrib("a_alpha", 1, stride, 8 * Float32Array.BYTES_PER_ELEMENT);
    this._pointAttrib("a_depth", 1, stride, 9 * Float32Array.BYTES_PER_ELEMENT);
    this._pointAttrib("a_motion", 3, stride, 10 * Float32Array.BYTES_PER_ELEMENT);
  }

  private _pointAttrib(
    name: string,
    size: number,
    stride: number,
    offset: number,
  ): void {
    const gl = this.gl!;
    const loc = this.attribs[name];
    if (!Number.isInteger(loc) || loc < 0) return;
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, offset);
  }

}
