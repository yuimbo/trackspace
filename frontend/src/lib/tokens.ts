// ─── CSS design tokens at runtime ────────────────────────────
//
// Canvas/WebGL code needs concrete colour strings, but colours still belong to
// the design-system tokens in theme.css. Read them once from the document, with
// the theme stylesheet itself as the fallback source (headless tests never load
// external stylesheets). No component should spell a raw colour.

import themeCss from "../theme.css?raw";
import { parseColor } from "./colors";

/** Token declarations parsed from theme.css (single fallback source of truth). */
const declared = new Map<string, string>();

function collectDeclarations(css: string, out: Map<string, string>): void {
  const re = /(--[\w-]+)\s*:\s*([^;]+);/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(css))) {
    const value = m[2].trim();
    if (value) out.set(m[1], value);
  }
}

collectDeclarations(themeCss, declared);

/** Resolve `var(--x)` chains within the declarations parsed from theme.css. */
function declaredToken(name: string, seen = new Set<string>()): string {
  if (seen.has(name)) return "";
  seen.add(name);
  const raw = declared.get(name);
  if (!raw) return "";
  return raw.replace(/var\(\s*(--[\w-]+)\s*\)/g, (_m, ref: string) =>
    declaredToken(ref, seen),
  );
}

const cache = new Map<string, string>();

/**
 * Resolve a design-system custom property to a concrete colour string.
 *
 * Checks the live document first (so runtime theme overrides work), then falls
 * back to the value declared in theme.css. Results are cached because canvas
 * drawing calls this per frame.
 */
export function cssToken(name: string): string {
  const hit = cache.get(name);
  if (hit !== undefined) return hit;
  let value = "";
  if (typeof document !== "undefined" && typeof getComputedStyle === "function") {
    value = getComputedStyle(document.documentElement)
      .getPropertyValue(name)
      .trim();
    // Unresolved var() chains are not usable as canvas fillStyle colours.
    if (value.includes("var(")) value = "";
  }
  if (!value) value = declaredToken(name);
  cache.set(name, value);
  return value;
}

/** Forget cached token values (tests / live theme switches). */
export function clearTokenCache(): void {
  cache.clear();
}

/** A token colour with an explicit alpha (token values are opaque RGB/hex). */
export function withAlpha(token: string, alpha: number): string {
  const [r, g, b] = parseColor(token);
  const a = Math.max(0, Math.min(1, alpha));
  return `rgba(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)}, ${a})`;
}

/** Convenience: resolve a token and apply alpha in one call. */
export function tokenAlpha(name: string, alpha: number): string {
  return withAlpha(cssToken(name), alpha);
}
