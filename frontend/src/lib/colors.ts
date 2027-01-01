import {
  CAMELOT_MAJOR_RADIUS,
  CAMELOT_MINOR_RADIUS,
  SPIRAL_R_MAX,
  SPIRAL_R_MIN,
  bpmSpiralPolar,
  camelotPolar,
} from "./lenses";
import { clamp } from "./util";
import type { ClusterTreeNode } from "../model";

// ─── CSS colour parsing ─────────────────────────────────────
//
// Categorical palettes are authored in OKLCH (perceptual lightness/chroma/hue)
// and emitted as sRGB hex so browser CSS, the server-rendered folder swatches
// and the WebGL/Canvas parser all share one exact colour string.

/** `hsl(h, s, l)` with `s`/`l` in 0..1 to sRGB channels, each 0..1. */
export function hslToRgb(h: number, s: number, l: number): [number, number, number] {
  const a = s * Math.min(l, 1 - l);
  const f = (n: number) => {
    const k = (n + h / 30) % 12;
    return l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1));
  };
  return [f(0), f(8), f(4)];
}

// ─── OKLCH → sRGB ────────────────────────────────────────────
//
// Standard OKLab matrices (Björn Ottosson). Chroma is reduced along the
// constant-L/H line when the requested OKLCH colour leaves the sRGB gamut, so
// every palette entry stays squarely in-gamut and deterministic across the
// TypeScript and Python implementations.

function oklabToLinear(l: number, a: number, b: number): [number, number, number] {
  const l_ = l + 0.3963377774 * a + 0.2158037573 * b;
  const m_ = l - 0.1055613458 * a - 0.0638541728 * b;
  const s_ = l - 0.0894841775 * a - 1.2914855480 * b;
  const lc = l_ ** 3;
  const mc = m_ ** 3;
  const sc = s_ ** 3;
  return [
    4.0767416621 * lc - 3.3077115913 * mc + 0.2309699292 * sc,
    -1.2684380046 * lc + 2.6097574011 * mc - 0.3413193965 * sc,
    -0.0041960863 * lc - 0.7034186147 * mc + 1.7076147010 * sc,
  ];
}

function oklchToLinear(l: number, c: number, h: number): [number, number, number] {
  const rad = (h * Math.PI) / 180;
  return oklabToLinear(l, c * Math.cos(rad), c * Math.sin(rad));
}

function inSrgbGamut(rgb: readonly [number, number, number]): boolean {
  return (
    rgb[0] >= 0 &&
    rgb[0] <= 1 &&
    rgb[1] >= 0 &&
    rgb[1] <= 1 &&
    rgb[2] >= 0 &&
    rgb[2] <= 1
  );
}

function encodeSrgb(v: number): number {
  const x = Math.max(0, Math.min(1, v));
  return x <= 0.0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - 0.055;
}

function hexByte(v: number): string {
  return Math.floor(Math.max(0, Math.min(255, v * 255 + 0.5)))
    .toString(16)
    .padStart(2, "0");
}

/** Convert an OKLCH colour (L 0..1, chroma, hue degrees) to sRGB `#rrggbb`. */
export function oklchToHex(l: number, c: number, h: number): string {
  let linear = oklchToLinear(l, c, h);
  if (!inSrgbGamut(linear)) {
    let lo = 0;
    let hi = c;
    for (let i = 0; i < 24; i++) {
      const mid = (lo + hi) / 2;
      if (inSrgbGamut(oklchToLinear(l, mid, h))) lo = mid;
      else hi = mid;
    }
    linear = oklchToLinear(l, lo, h);
  }
  return `#${hexByte(encodeSrgb(linear[0]))}${hexByte(
    encodeSrgb(linear[1]),
  )}${hexByte(encodeSrgb(linear[2]))}`;
}

const parseColorCache = new Map<string, [number, number, number]>();
const PARSE_COLOR_CACHE_MAX = 4096;
const liftColorCache = new Map<string, string>();

/** sRGB transfer function inverse (0..1 encoded → linear). */
function srgbToLinear(v: number): number {
  return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
}

/** Parse the CSS colours the palette emits (`#rgb`, `#rrggbb`, `rgb()`, `hsl()`). */
export function parseColor(css: string): [number, number, number] {
  const s = css.trim().toLowerCase();
  const cached = parseColorCache.get(s);
  if (cached) return cached;
  let rgb: [number, number, number];
  if (s.startsWith("#")) {
    let hex = s.slice(1);
    if (hex.length === 3)
      hex = hex
        .split("")
        .map((c) => c + c)
        .join("");
    const n = parseInt(hex, 16);
    rgb = [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
  } else {
    const nums = (s.match(/-?\d*\.?\d+/g) ?? []).map(Number);
    rgb = s.startsWith("hsl")
      ? hslToRgb(nums[0] ?? 0, (nums[1] ?? 0) / 100, (nums[2] ?? 0) / 100)
      : [(nums[0] ?? 0) / 255, (nums[1] ?? 0) / 255, (nums[2] ?? 0) / 255];
  }
  if (parseColorCache.size >= PARSE_COLOR_CACHE_MAX) parseColorCache.clear();
  parseColorCache.set(s, rgb);
  return rgb;
}

/**
 * Shift a CSS colour's OKLCH lightness by *deltaL*, preserving hue and chroma
 * (gamut clipping happens along the constant-L/H line). Used by selected dots
 * to brighten and by chip icon badges to darken for white-glyph contrast.
 */
export function shiftOklchLightness(css: string, deltaL: number): string {
  if (!Number.isFinite(deltaL) || deltaL === 0) return css;
  const key = `${css}\u0000${deltaL}`;
  const cached = liftColorCache.get(key);
  if (cached) return cached;
  const [r, g, b] = parseColor(css);
  const lr = srgbToLinear(r);
  const lg = srgbToLinear(g);
  const lb = srgbToLinear(b);
  const l = 0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb;
  const m = 0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb;
  const s = 0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb;
  const l_ = Math.cbrt(l);
  const m_ = Math.cbrt(m);
  const s_ = Math.cbrt(s);
  const L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
  const a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
  const bb = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;
  const chroma = Math.hypot(a, bb);
  const hue = ((Math.atan2(bb, a) * 180) / Math.PI + 360) % 360;
  // Keep a soft ceiling below pure white so bright hues do not wash out.
  const lift = Math.min(0.92, Math.max(0, L + deltaL));
  const out = oklchToHex(lift, chroma, hue);
  if (liftColorCache.size >= PARSE_COLOR_CACHE_MAX) liftColorCache.clear();
  liftColorCache.set(key, out);
  return out;
}

// ─── Folder coloring ─────────────────────────────────────────
//
// `dirColor` paints a folder as a tint of an ancestor's hue — its *anchor*. The
// default anchor is structural (a root or top-level folder is its own anchor, a
// deeper folder inherits its top-level ancestor's hue), so an unanalysed library
// keeps one vivid colour per playlist and the deviation halves with each nesting
// level. `setDirAnchors` overrides it with the semantic anchors from the backend
// (`backend/services/folder_anchors.py`), so a sub-genre tints its genre while an
// unrelated folder starts its own hue family.
//
// The algorithm is mirrored in `backend/services/dir_colors.py` (the folder-tree
// Jinja partial paints the same swatches server-side); both test suites assert the
// same golden vectors in `dir-color-vectors.json`.

const HASH_MASK = 0x3ffff;

/** Semantic folder anchors (folder path → ancestor path), set from the partial. */
let dirAnchors: Record<string, string> = {};
const dirColorCache = new Map<string, string>();

/** Replace the semantic folder anchors; an empty map restores the structural rule. */
export function setDirAnchors(anchors: Record<string, string> | null): void {
  dirAnchors = anchors ?? {};
  dirColorCache.clear();
}

/** Original 31-rolling path hash; the mult/seed args salt the offset channels. */
function hashPath(s: string, mult: number, seed: number): number {
  let h = seed & HASH_MASK;
  for (let i = 0; i < s.length; i++)
    h = (h * mult + s.charCodeAt(i)) & HASH_MASK;
  return h;
}

/** Deterministic value in [-1, 1] from a hash. */
function signedUnit(h: number): number {
  return (h % 2001) / 1000 - 1;
}

/** Folder palette in OKLCH: slightly darker and richer than the old HSL look. */
const FOLDER_L = 0.6;
const FOLDER_C = 0.19;
const FOLDER_DL = 0.08;
const FOLDER_DC = 0.04;
const FOLDER_DH = 30;
/** Always-on sibling hue wiggle (degrees at depth 1), decaying with depth. */
const FOLDER_SIBLING_DH = 6;

export const DEFAULT_COLOR_CONTRAST = 1.4;
export const COLOR_CONTRAST_MIN = 0.5;
export const COLOR_CONTRAST_MAX = 5.0;

/** Clamp the hue-contrast multiplier; invalid → default. */
export function sanitizeColorContrast(value?: number): number {
  if (value === undefined || !Number.isFinite(value)) {
    return DEFAULT_COLOR_CONTRAST;
  }
  return Math.min(COLOR_CONTRAST_MAX, Math.max(COLOR_CONTRAST_MIN, value));
}

let colorContrast = DEFAULT_COLOR_CONTRAST;

const normHue = (h: number): number => ((h % 360) + 360) % 360;

export function dirColor(folderPath: string): string {
  if (!folderPath) return oklchToHex(0.56, 0.19, 20);
  const cached = dirColorCache.get(folderPath);
  if (cached) return cached;
  const segments = folderPath.split("/");
  const depth = segments.length - 1;
  const anchor =
    dirAnchors[folderPath] ??
    (depth <= 1 ? folderPath : `${segments[0]}/${segments[1]}`);
  const below = depth - (anchor.split("/").length - 1);
  const anchorHue = hashPath(anchor, 31, 0) % 360;
  let color: string;
  if (below <= 0) {
    color = oklchToHex(FOLDER_L, FOLDER_C, anchorHue);
  } else {
    // A subtree stays in the anchor's hue region; hue, lightness and chroma
    // deviate deterministically, halving per nesting level below the anchor.
    // The sibling hue wiggle is always on so same-depth siblings separate; the
    // contrast multiplier adds hue spread on top. The anchor itself is fixed.
    const f = Math.pow(0.5, below - 1);
    const spread = Math.max(0, colorContrast - 1);
    const dh =
      signedUnit(hashPath(folderPath, 29, 5)) *
      (FOLDER_SIBLING_DH + FOLDER_DH * spread) *
      f;
    const dl = signedUnit(hashPath(folderPath, 7, 11)) * FOLDER_DL * f;
    const dc = signedUnit(hashPath(folderPath, 13, 23)) * FOLDER_DC * f;
    color = oklchToHex(
      FOLDER_L + dl,
      FOLDER_C + dc,
      normHue(anchorHue + dh),
    );
  }
  dirColorCache.set(folderPath, color);
  return color;
}

/**
 * Colour stops for a folder *tag*: a single colour for a root or top-level
 * folder, or a parent→own gradient for a nested folder, so the tag reads as a
 * deeper tint of its family (mirrors how `dirColor` shades deeper paths).
 */
export function dirTagColors(folderPath: string): string[] {
  const segments = folderPath.split("/");
  if (segments.length - 1 < 2) return [dirColor(folderPath)];
  return [dirColor(segments.slice(0, -1).join("/")), dirColor(folderPath)];
}

// ─── Cluster coloring ────────────────────────────────────────
// Clusters form a hierarchy across granularities. Like folders, a family shares
// a hue region: each parent's hue band is subdivided among its children, so
// similar clusters sit near each other on the wheel while siblings stay
// distinguishable. Without a registered tree, fall back to golden-angle ids.
const clusterTreeColors = new Map<string, string>();
const clusterColorCache = new Map<string, string>();
let lastClusterTree: ClusterTreeNode[] | null = null;

function rebuildClusterTreeColors(): void {
  clusterTreeColors.clear();
  clusterColorCache.clear();
  const tree = lastClusterTree;
  if (!tree || !tree.length) return;

  const CLUSTER_L = 0.62;
  const CLUSTER_C = 0.19;
  const rootBand = 360 / tree.length;
  const visit = (
    node: ClusterTreeNode,
    hue: number,
    band: number,
    depth: number,
    rootHue: number,
  ): void => {
    const key = `${node.resolution}:${node.cluster}`;
    const spreadHue = rootHue + (hue - rootHue) * colorContrast;
    const h = normHue(spreadHue);
    const f = depth === 0 ? 0 : Math.pow(0.5, depth - 1);
    const dl = signedUnit(hashPath(key, 7, 11)) * FOLDER_DL * f;
    const dc = signedUnit(hashPath(key, 13, 23)) * FOLDER_DC * f;
    clusterTreeColors.set(key, oklchToHex(CLUSTER_L + dl, CLUSTER_C + dc, h));
    const children = node.children ?? [];
    if (!children.length) return;
    const childBand = band / children.length;
    children.forEach((child, idx) => {
      const childHue = hue - band / 2 + childBand * (idx + 0.5);
      visit(child, childHue, childBand, depth + 1, rootHue);
    });
  };
  tree.forEach((root, idx) => {
    const rootHue = idx * rootBand;
    visit(root, rootHue, rootBand, 0, rootHue);
  });
}

/** Register the cluster hierarchy so colors mirror semantic proximity. */
export function setClusterTree(tree: ClusterTreeNode[] | null): void {
  lastClusterTree = tree;
  rebuildClusterTreeColors();
}

/** Change hue contrast within colour families (clusters and subfolders). */
export function setColorContrast(value: number): void {
  const next = sanitizeColorContrast(value);
  if (next === colorContrast) return;
  colorContrast = next;
  dirColorCache.clear();
  rebuildClusterTreeColors();
}

/**
 * Colour for cluster *id* at *resolution*. With a registered hierarchy the
 * hue follows the cluster's branch (nearby clusters → nearby hues); without
 * one, uses the original golden-angle palette. `-1` renders neutral grey.
 */
export function clusterColor(id: number, resolution?: number): string {
  if (id < 0) return oklchToHex(0.5, 0, 0);
  const cacheKey = `${resolution ?? ""}:${id}`;
  const cached = clusterColorCache.get(cacheKey);
  if (cached) return cached;
  const treeColor =
    resolution !== undefined
      ? clusterTreeColors.get(`${resolution}:${id}`)
      : undefined;
  if (treeColor) {
    clusterColorCache.set(cacheKey, treeColor);
    return treeColor;
  }
  const hue = (id * 137.508) % 360;
  // Golden-angle OKLCH hue spaces perceptually, constant chroma keeps
  // saturation consistent across the wheel; alternating L separates close hues.
  const light = id % 2 === 0 ? 0.64 : 0.56;
  const color = oklchToHex(light, 0.19, hue);
  clusterColorCache.set(cacheKey, color);
  return color;
}

// ─── Feature-lens coloring ───────────────────────────────────
//
// The tempo and key lenses lay tracks out in polar coordinates. Their colouring
// reuses that same geometry — angle → hue, radius from the centre → brightness —
// so two tracks that sit close on the map also read as close in colour. Keeping one
// polar source (the lens functions) is what makes "colour proximity = spatial
// proximity" hold instead of drifting into a second, unrelated mapping.

/** Polar colour: angle → OKLCH hue, radius (normalised over `rLo`..`rHi`) → L/chroma. */
function polarColor(angle: number, radius: number, rLo: number, rHi: number): string {
  const hue = ((((angle / (2 * Math.PI)) % 1) + 1) % 1) * 360;
  const t = rHi > rLo ? clamp((radius - rLo) / (rHi - rLo)) : 0;
  // Constant perceptual L/C ramps: near is darker and less chromatic, far is
  // brighter/more saturated, while every hue reads with the same weight.
  return oklchToHex(0.42 + t * 0.26, 0.15 + t * 0.04, hue);
}

/** Colour for a track's tempo: hue is its angle on the spiral, brightness its
 *  log-BPM radius. Mirrors `bpmSpiralXY`. */
export function tempoColor(tempoNorm: number): string {
  const { angle, radius } = bpmSpiralPolar(tempoNorm);
  return polarColor(angle, radius, SPIRAL_R_MIN, SPIRAL_R_MAX);
}

/** Colour for a track's key: hue is its Camelot angle, brightness the major
 *  (outer, bright) vs minor (inner, dark) ring. Mirrors `camelotXY`. */
export function keyColor(keyTurns: number, mode: number): string {
  const { angle, radius } = camelotPolar(keyTurns, mode);
  return polarColor(angle, radius, CAMELOT_MINOR_RADIUS, CAMELOT_MAJOR_RADIUS);
}
