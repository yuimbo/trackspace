import { keyColor } from "../lib/colors";
import { el } from "../lib/dom";
import { camelotCode, CAMELOT_KEY_NAMES } from "../lib/lenses";
import featureGeometry from "../lib/feature-geometry.json";

/** Build the static legend once. Each column in the preview corresponds to
 * one row in the table, in Camelot order from 1 to 12. */
export function syncKeyLegend(visible: boolean): void {
  const legend = document.querySelector<HTMLDetailsElement>("#key-legend");
  if (!legend) return;
  legend.classList.toggle("hidden", !visible);
  if (!visible) {
    legend.open = false;
    return;
  }
  const palette = legend.querySelector(".key-palette");
  const body = legend.querySelector("tbody");
  if (!palette || !body || body.childElementCount) return;

  // C major is 8B, so the first pair starts five fifths ahead at B major.
  for (let i = 0; i < 12; i++) {
    const row = el("tr");
    for (const mode of [1, 0]) {
      const offset = mode ? 0 : featureGeometry.minor_fifths_offset;
      const fifth = (i + 5 + offset) % 12;
      const turns = ((fifth + 6) % 12) / 12;
      const name = CAMELOT_KEY_NAMES[fifth] + (mode ? "" : "m");
      const swatch = el("span", "key-swatch");
      swatch.setAttribute("aria-hidden", "true");
      swatch.style.backgroundColor = keyColor(turns, mode);
      palette.appendChild(swatch.cloneNode());
      const cell = el("td");
      cell.append(swatch, `${camelotCode(turns, mode)} · ${name}`);
      row.appendChild(cell);
    }
    body.appendChild(row);
  }
}
