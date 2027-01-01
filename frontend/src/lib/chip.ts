// ─── Chip ────────────────────────────────────────────────────
//
// The one inline chip row shared by the hover card, the inspector and the
// view-modifier stack: an optional leading glyph in a coloured round badge, an
// optional caption, and a value, with no outer pill wrapper. The badge carries the
// parent→own colour (a solid hue or a folder gradient). Any elaboration — a full
// path, a weak projection, a multi-folder list — belongs in the chip ``title`` so
// the row itself stays short.

import { el, renderClusterName } from "./dom";
import { shiftOklchLightness } from "./colors";

const SVG_NS = "http://www.w3.org/2000/svg";
/** Feather-style folder / tag / metronome glyphs, stroked in the chip's contrast colour. */
const FOLDER_GLYPH = "M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z";
const TAG_GLYPH = "M20.59 13.41l-7.17 7.17a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82z";
const TEMPO_BODY_GLYPH = "M9 4h6l4.5 16h-15z";
const TEMPO_ARM_GLYPH = "M11.5 17l4-11";
/** Energy: lightning bolt. Dance: beamed notes. */
const ENERGY_GLYPH = "M13 2 3 14h9l-1 8 10-12h-9l1-8z";
const DANCE_STEM_GLYPH = "M9 18V5l12-2v13";

/** Darken badge fills in OKLCH so the pale glyph keeps strong contrast. */
export const CHIP_BADGE_LIGHTNESS = -0.22;
/** Lift the glyph to a very bright tint of the same badge hue. */
export const CHIP_ICON_LIGHTNESS = 0.38;

/**
 * A chip glyph: one of the fixed icons, or a key-signature staff for a key name
 * (`Am`, `C#m`, `Bb`, …) drawing its sharp/flat accidentals in treble-clef order.
 */
export type ChipIcon =
  | "folder"
  | "tag"
  | "tempo"
  | "energy"
  | "danceability"
  | { kind: "key"; key: string };

/** Key-signature accidentals count: positive = sharps, negative = flats. */
const MAJOR_FIFTHS: Record<string, number> = {
  C: 0, "C#": 7, Db: -5, D: 2, "D#": 9, Eb: -3, E: 4, Fb: -8, "E#": 11, F: -1,
  "F#": 6, Gb: -6, G: 1, "G#": 8, Ab: -4, A: 3, "A#": 10, Bb: -2, B: 5, Cb: -7,
};
const MINOR_FIFTHS: Record<string, number> = {
  A: 0, E: 1, B: 2, "F#": 3, "C#": 4, "G#": 5, "D#": 6, "A#": 7,
  D: -1, G: -2, C: -3, F: -4, Bb: -5, Eb: -6, Ab: -7,
};
/** Treble-clef staff rows (y in the fixed 24×24 viewBox) for sharps/flats. */
const STAFF_ROWS = [4.5, 8.5, 12.5, 16.5, 20.5];
const SHARP_ROWS = [4.5, 10.5, 2.5, 8.5, 14.5, 6.5, 12.5];
const FLAT_ROWS = [12.5, 6.5, 14.5, 8.5, 16.5, 10.5, 18.5];
const ICON_VIEWBOX = 24;
const ACCIDENTAL_SPAN = 16;

/** Signed circle-of-fifths position for a key name, or null if unparseable. */
export function keySignatureFifths(key: string): number | null {
  const trimmed = key.trim();
  if (!trimmed) return null;
  const minor = trimmed.endsWith("m");
  const root = minor ? trimmed.slice(0, -1) : trimmed;
  const table = minor ? MINOR_FIFTHS : MAJOR_FIFTHS;
  return table[root] ?? null;
}

/** Mini treble-clef staff with the key's sharps or flats, in the fixed icon box. */
function keySignatureIcon(key: string): SVGSVGElement {
  const fifths = keySignatureFifths(key) ?? 0;
  const count = Math.min(7, Math.abs(fifths));
  const sharp = fifths > 0;
  const rows = sharp ? SHARP_ROWS : FLAT_ROWS;
  // Widen the accidental spacing with the signature, shrinking for 6–7 so every
  // key stays inside the same constant-size glyph box.
  const spacing = count > 1 ? Math.min(3.2, ACCIDENTAL_SPAN / (count - 1)) : 0;
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${ICON_VIEWBOX} ${ICON_VIEWBOX}`);
  svg.setAttribute("class", "chip-icon chip-icon-key-signature");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  const staff = document.createElementNS(SVG_NS, "path");
  staff.setAttribute("d", STAFF_ROWS.map((y) => `M1 ${y}H23`).join(""));
  staff.setAttribute("stroke-width", "0.55");
  svg.appendChild(staff);
  for (let i = 0; i < count; i++) {
    const x = ICON_VIEWBOX / 2 + (i - (count - 1) / 2) * spacing;
    const y = rows[i];
    const glyph = document.createElementNS(SVG_NS, "path");
    glyph.setAttribute("stroke-width", "0.8");
    glyph.dataset.accidental = sharp ? "sharp" : "flat";
    glyph.setAttribute(
      "d",
      sharp
        ? `M${x - 0.6} ${y - 2.2}V${y + 2.2}M${x + 0.6} ${y - 2.2}V${y + 2.2}` +
            `M${x - 1.2} ${y - 0.4}L${x + 1.2} ${y - 1.2}` +
            `M${x - 1.2} ${y + 1.1}L${x + 1.2} ${y + 0.3}`
        : `M${x - 0.6} ${y - 2.8}V${y + 1.8}C${x + 1.2} ${y + 1.2} ${x + 1.2} ${y - 1.1} ${x - 0.6} ${y - 0.5}`,
    );
    svg.appendChild(glyph);
  }
  return svg;
}

export interface ChipParts {
  /** The chip's main text. */
  value: string;
  /** Leading glyph, stroked in the chip's contrast colour. */
  icon?: ChipIcon;
  /** Small uppercase caption before the value (e.g. "Tempo"). */
  label?: string;
  /** Colour stops: a solid fill or a parent→own gradient; `[]` = neutral. */
  colors?: string[];
  /** Screen-reader label when the chip drops its visible caption for an icon. */
  ariaLabel?: string;
  /** Hover elaboration, so the pill itself stays short. */
  title?: string | null;
  /** Render a slash-separated cluster term in a weaker font weight. */
  splitValue?: boolean;
  /** Host element: a clickable chip is a `button` (default `span`). */
  tag?: "span" | "button";
}

/** Folder, tag, tempo, energy, dance or key-signature glyph (24×24 box). */
export function chipIcon(kind: ChipIcon): SVGSVGElement {
  if (typeof kind === "object") return keySignatureIcon(kind.key);
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${ICON_VIEWBOX} ${ICON_VIEWBOX}`);
  svg.setAttribute("class", `chip-icon chip-icon-${kind}`);
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  const addPath = (d: string): SVGPathElement => {
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("d", d);
    svg.appendChild(path);
    return path;
  };
  const addCircle = (cx: string, cy: string, r: string, filled = false): void => {
    const dot = document.createElementNS(SVG_NS, "circle");
    dot.setAttribute("cx", cx);
    dot.setAttribute("cy", cy);
    dot.setAttribute("r", r);
    if (filled) {
      dot.setAttribute("fill", "currentColor");
      dot.setAttribute("stroke", "none");
    }
    svg.appendChild(dot);
  };
  if (kind === "folder") addPath(FOLDER_GLYPH);
  else if (kind === "tag") {
    addPath(TAG_GLYPH);
    addCircle("7", "7", "1", true);
  } else if (kind === "tempo") {
    addPath(TEMPO_BODY_GLYPH);
    addPath(TEMPO_ARM_GLYPH);
    addCircle("13.4", "11.7", "1.1", true);
  } else if (kind === "energy") addPath(ENERGY_GLYPH);
  else if (kind === "danceability") {
    addPath(DANCE_STEM_GLYPH);
    addCircle("6", "18", "3");
    addCircle("18", "16", "3");
  }
  return svg;
}

/** Tag fill: a solid colour, or a parent→own gradient for a nested folder. */
export function tagFill(colors: string[]): string | null {
  if (colors.length === 0) return null;
  if (colors.length === 1) return colors[0];
  return `linear-gradient(135deg, ${colors.join(", ")})`;
}

/** Badge fill: the tag colours darkened in OKLCH for a bright glyph. */
function badgeFill(colors: string[]): string | null {
  return tagFill(
    colors.map((color) => shiftOklchLightness(color, CHIP_BADGE_LIGHTNESS)),
  );
}

/** Glyph colour: a very bright tint of the badge's own colour, not plain white. */
function badgeTint(colors: string[]): string | null {
  if (colors.length === 0) return null;
  return shiftOklchLightness(
    colors[colors.length - 1],
    CHIP_ICON_LIGHTNESS,
  );
}

/** Build one chip. */
export function chip(parts: ChipParts): HTMLElement {
  const node = el(parts.tag ?? "span", "chip");
  const colors = parts.colors ?? [];
  if (parts.icon) {
    const icon = chipIcon(parts.icon);
    const fill = badgeFill(colors);
    if (fill) {
      const badge = el("span", "chip-icon-badge");
      badge.style.background = fill;
      const tint = badgeTint(colors);
      if (tint) badge.style.color = tint;
      badge.appendChild(icon);
      node.appendChild(badge);
    } else {
      node.appendChild(icon);
    }
  }
  if (parts.label) node.appendChild(el("span", "chip-label", parts.label));
  if (parts.ariaLabel) node.setAttribute("aria-label", parts.ariaLabel);
  const value = el("span", "chip-value");
  if (parts.splitValue) renderClusterName(value, parts.value);
  else value.textContent = parts.value;
  node.appendChild(value);
  if (parts.title) node.title = parts.title;
  return node;
}
