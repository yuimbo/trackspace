import { keyColor, tempoColor } from "../lib/colors";
import { el } from "../lib/dom";
import { BPM_HI, BPM_LO, camelotCode, CAMELOT_KEY_NAMES } from "../lib/lenses";
import featureGeometry from "../lib/feature-geometry.json";

/** Show or hide a status-bar colour legend, closing it when hidden and building
 *  its swatches/table once the first time it is shown. */
function syncLegend(
  id: string,
  visible: boolean,
  build: (legend: HTMLDetailsElement) => void,
): void {
  const legend = document.querySelector<HTMLDetailsElement>(`#${id}`);
  if (!legend) return;
  legend.classList.toggle("hidden", !visible);
  if (!visible) {
    legend.open = false;
    return;
  }
  build(legend);
}

/** Build the key legend once. Each column in the preview corresponds to one row
 *  in the table, in Camelot order from 1 to 12. */
export function syncKeyLegend(visible: boolean): void {
  syncLegend("key-legend", visible, (legend) => {
    const palette = legend.querySelector(".legend-palette");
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
        const swatch = el("span", "legend-swatch");
        swatch.setAttribute("aria-hidden", "true");
        swatch.style.backgroundColor = keyColor(turns, mode);
        palette.appendChild(swatch.cloneNode());
        const cell = el("td");
        cell.append(swatch, `${camelotCode(turns, mode)} · ${name}`);
        row.appendChild(cell);
      }
      body.appendChild(row);
    }
  });
}

/** Twelve hue stations per octave, paired across a doubling of tempo. */
const TEMPO_HUE_STEPS = 12;

/** Build the tempo legend once. Rows step through one octave in hue order and
 *  columns pair each BPM with its double: same hue, brighter shade. */
export function syncTempoLegend(visible: boolean): void {
  syncLegend("tempo-legend", visible, (legend) => {
    const palette = legend.querySelector(".legend-palette");
    const body = legend.querySelector("tbody");
    if (!palette || !body || body.childElementCount) return;

    for (let i = 0; i < TEMPO_HUE_STEPS; i++) {
      const row = el("tr");
      for (const octave of [0, 1]) {
        const bpm = BPM_LO * 2 ** (i / TEMPO_HUE_STEPS + octave);
        const norm = (bpm - BPM_LO) / (BPM_HI - BPM_LO);
        const swatch = el("span", "legend-swatch");
        swatch.setAttribute("aria-hidden", "true");
        swatch.style.backgroundColor = tempoColor(norm);
        palette.appendChild(swatch.cloneNode());
        const cell = el("td");
        cell.append(swatch, `${Math.round(bpm)} BPM`);
        row.appendChild(cell);
      }
      body.appendChild(row);
    }
  });
}
