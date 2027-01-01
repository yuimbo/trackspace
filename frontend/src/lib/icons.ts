// ─── Shared inline icons ─────────────────────────────────────
//
// Small stroke SVGs for chrome controls. Using real SVG geometry (instead of
// font glyphs like ⚙/🔒/×) keeps baselines, weight and colour consistent across
// platforms and lets icons inherit `currentColor`.

const SVG_NS = "http://www.w3.org/2000/svg";

const PATHS: Record<string, string[]> = {
  lock: [
    "M6.5 10.5h11a1.5 1.5 0 0 1 1.5 1.5v7a1.5 1.5 0 0 1-1.5 1.5h-11A1.5 1.5 0 0 1 5 19v-7a1.5 1.5 0 0 1 1.5-1.5Z",
    "M8 10.5V8a4 4 0 0 1 8 0v2.5",
  ],
  gear: [
    "M12 8.2a3.8 3.8 0 1 0 0 7.6 3.8 3.8 0 0 0 0-7.6Z",
    "M19.4 13.5a7.8 7.8 0 0 0 0-3l1.6-1.2-1.8-3.1-1.9.8a8 8 0 0 0-2.6-1.5L14.4 3h-3.6l-.3 2.5a8 8 0 0 0-2.6 1.5l-1.9-.8L4.2 9.3 5.8 10.5a7.8 7.8 0 0 0 0 3l-1.6 1.2 1.8 3.1 1.9-.8a8 8 0 0 0 2.6 1.5l.3 2.5h3.6l.3-2.5a8 8 0 0 0 2.6-1.5l1.9.8 1.8-3.1Z",
  ],
  close: ["M6 6l12 12M18 6L6 18"],
  chevronLeft: ["M14.5 6 9 12l5.5 6"],
  chevronRight: ["M9.5 6 15 12l-5.5 6"],
  upload: [
    "M12 16V4",
    "M7.5 8.5 12 4l4.5 4.5",
    "M4 15.5v3A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5v-3",
  ],
  retry: [
    "M4.5 12a7.5 7.5 0 0 1 12.8-5.3L20 9.2",
    "M20 4.5v4.7h-4.7",
    "M19.5 12a7.5 7.5 0 0 1-12.8 5.3L4 14.8",
    "M4 19.5v-4.7h4.7",
  ],
  alert: ["M12 4 2.8 20h18.4Z", "M12 10v4.5M12 17.2v.3"],
  user: [
    "M12 11.5a3.6 3.6 0 1 0 0-7.2 3.6 3.6 0 0 0 0 7.2Z",
    "M5 20.2c.9-3.9 3.7-6 7-6s6.1 2.1 7 6",
  ],
  crown: ["M4 8.5 8.2 12 12 5.5 15.8 12 20 8.5 18.4 18H5.6Z"],
};

/** Build an inline stroke icon; decorative by default (aria-hidden). */
export function icon(name: keyof typeof PATHS | string, className = ""): SVGSVGElement {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.8");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("class", className ? `ds-icon ${className}` : "ds-icon");
  for (const d of PATHS[name] ?? PATHS.alert) {
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("d", d);
    svg.append(path);
  }
  return svg;
}
