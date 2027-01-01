// ─── Library visual identity ────────────────────────────────
//
// Every library gets a stable, pseudo-random colour + glyph derived from its
// id, rendered as a small round badge. Deterministic so the badge survives
// reloads and all clients agree without persisting extra state.

const PALETTE = [
  "#e0685c",
  "#e59a3a",
  "#d9c04a",
  "#7fbf5a",
  "#4fb89a",
  "#4aa3d9",
  "#6c7fe0",
  "#a56be0",
  "#d86aa8",
  "#b08a6a",
];

const SVG_NS = "http://www.w3.org/2000/svg";

type ShapeKind =
  | { kind: "circle"; cx: number; cy: number; r: number }
  | { kind: "rect"; x: number; y: number; width: number; height: number; rx: number }
  | { kind: "polygon"; points: string };

const SHAPES: ShapeKind[] = [
  { kind: "circle", cx: 12, cy: 12, r: 3.6 },
  { kind: "rect", x: 8.2, y: 8.2, width: 7.6, height: 7.6, rx: 1.2 },
  { kind: "polygon", points: "12,7.4 16.4,15.4 7.6,15.4" },
  { kind: "polygon", points: "12,7 17,12 12,17 7,12" },
  { kind: "polygon", points: "12,6.8 13.9,10.4 17.9,10.8 14.9,13.6 15.7,17.6 12,15.5 8.3,17.6 9.1,13.6 6.1,10.8 10.1,10.4" },
  { kind: "polygon", points: "8,9 16,9 16,15 8,15" },
];

function hashString(text: string): number {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

export function libraryColor(id: string): string {
  return PALETTE[hashString(id) % PALETTE.length];
}

export function libraryShapeIndex(id: string): number {
  return hashString(`shape:${id}`) % SHAPES.length;
}

export interface LibraryIconOptions {
  /** Crown badge (the admin library). */
  crown?: boolean;
  /** Animated glow halo (the admin library). */
  glow?: boolean;
}

export function createLibraryIcon(
  id: string,
  opts: LibraryIconOptions = {},
): SVGSVGElement {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", `library-icon${opts.glow ? " library-icon--glow" : ""}`);
  svg.setAttribute("aria-hidden", "true");
  if (opts.glow) svg.style.setProperty("--library-glow", libraryColor(id));

  const bg = document.createElementNS(SVG_NS, "circle");
  bg.setAttribute("cx", "12");
  bg.setAttribute("cy", "12");
  bg.setAttribute("r", "12");
  bg.setAttribute("fill", libraryColor(id));
  svg.append(bg);

  const shape = SHAPES[libraryShapeIndex(id)];
  let node: SVGElement;
  if (shape.kind === "circle") {
    node = document.createElementNS(SVG_NS, "circle");
    node.setAttribute("cx", String(shape.cx));
    node.setAttribute("cy", String(shape.cy));
    node.setAttribute("r", String(shape.r));
  } else if (shape.kind === "rect") {
    node = document.createElementNS(SVG_NS, "rect");
    node.setAttribute("x", String(shape.x));
    node.setAttribute("y", String(shape.y));
    node.setAttribute("width", String(shape.width));
    node.setAttribute("height", String(shape.height));
    node.setAttribute("rx", String(shape.rx));
  } else {
    node = document.createElementNS(SVG_NS, "polygon");
    node.setAttribute("points", shape.points);
  }
  node.setAttribute("fill", "#fff");
  node.setAttribute("fill-opacity", "0.88");
  svg.append(node);
  if (opts.crown) {
    const crown = document.createElementNS(SVG_NS, "path");
    crown.setAttribute("class", "library-icon-crown");
    crown.setAttribute(
      "d",
      "M13.2 9 14 5.2 15.8 6.8 17.2 4.4 18.6 6.8 20.4 5.2 21.2 9 Z",
    );
    crown.setAttribute("fill", "#ffd76a");
    crown.setAttribute("stroke", "#2a1d00");
    crown.setAttribute("stroke-width", "0.9");
    crown.setAttribute("stroke-linejoin", "round");
    svg.append(crown);
  }
  return svg;
}
