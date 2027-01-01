// ─── OptionsPanelBinder ────────────────────────────────────────
//
// Owns the hover-preview control and the View options → Rendering sliders
// (motion blur, 3-D perspective/shading, external-track opacity). The lens and
// colour-mode controls live on the persistent top tabbers.
//
// Deps are structural interfaces so the binder is unit-testable without the
// DOM-heavy component classes.

import { MAX_PERSPECTIVE } from "../lib/camera3d";
import { sanitizeColorContrast } from "../lib/colors";
import { sanitizeShadingTune } from "../lib/point-layer";
import {
  sanitizeMotionExposureMs,
  sanitizeMotionMaxPx,
} from "../lib/screen-motion";
import {
  previewGain,
  sanitizeExternalOpacity,
  type Model,
} from "../model";
import { clamp } from "../lib/util";

export interface OptionsPanelDeps {
  model: Model;
  /** Stop hover-preview playback (when the toggle is turned off). */
  stopPreview(): void;
  preparePlayback?(): void;
  /** Apply a new preview gain (already tapered) to the audio element. */
  applyPreviewGain(gain: number): void;
  /** Apply live motion-blur settings to the canvas renderer. */
  applyMotionBlur(exposureMs: number, maxPx: number): void;
  /** Apply a live 3-D perspective strength to the canvas camera. */
  applyPerspective(persp: number): void;
  /** Apply the hue-contrast multiplier used by cluster/folder colour families. */
  applyColorContrast(contrast: number): void;
  /** Redraw the canvas after a pure-model rendering-effect change. */
  redraw(): void;
}

export class OptionsPanelBinder {
  constructor(private deps: OptionsPanelDeps) {}

  bind(): void {
    const m = this.deps.model;
    const $hov = document.getElementById(
      "hover-preview-toggle",
    ) as HTMLInputElement | null;
    if ($hov) {
      $hov.checked = m.hoverPreview;
      $hov.addEventListener("change", () => {
        m.hoverPreview = $hov.checked;
        if (m.hoverPreview) this.deps.preparePlayback?.();
        else this.deps.stopPreview();
        m.saveLS();
      });
    }

    const $pv = document.getElementById("hover-preview-volume") as HTMLInputElement | null;
    if ($pv) {
      $pv.value = String(m.previewVolume);
      this.deps.applyPreviewGain(previewGain(m.previewVolume));
      this._renderPreviewVolume();
      $pv.addEventListener("input", () => {
        m.previewVolume = clamp(parseFloat($pv.value) || 0, 0, 1);
        this._renderPreviewVolume();
        this.deps.applyPreviewGain(previewGain(m.previewVolume));
      });
      $pv.addEventListener("change", () => {
        m.previewVolume = clamp(parseFloat($pv.value) || 0, 0, 1);
        m.saveLS();
      });
    }

    this._bindMotionBlur();
    this._bindRendering();
  }

  /** Sync the View options controls to match current model state. */
  sync(): void {
    const m = this.deps.model;
    const $pv = document.getElementById("hover-preview-volume") as HTMLInputElement | null;
    if ($pv) $pv.value = String(m.previewVolume);
    this._renderPreviewVolume();
    const $hov = document.getElementById("hover-preview-toggle") as HTMLInputElement | null;
    if ($hov) $hov.checked = m.hoverPreview;
    this._syncMotionBlur();
    this._syncRendering();
  }

  /** Mirror the preview volume onto the slider + readout (live M + scroll). */
  syncPreviewVolume(): void {
    const $pv = document.getElementById("hover-preview-volume") as HTMLInputElement | null;
    if ($pv) $pv.value = String(this.deps.model.previewVolume);
    this._renderPreviewVolume();
  }

  private _range(id: string): HTMLInputElement | null {
    return document.getElementById(id) as HTMLInputElement | null;
  }

  private _bindRange(id: string, apply: (save: boolean) => void): void {
    const el = this._range(id);
    if (!el) return;
    el.addEventListener("input", () => apply(false));
    el.addEventListener("change", () => apply(true));
  }

  private _bindMotionBlur(): void {
    const m = this.deps.model;
    const apply = (save: boolean) => {
      const $exp = this._range("motion-exposure-slider");
      const $max = this._range("motion-max-slider");
      if ($exp) {
        m.motionExposureMs = sanitizeMotionExposureMs(parseFloat($exp.value));
      }
      if ($max) m.motionMaxPx = sanitizeMotionMaxPx(parseFloat($max.value));
      this._renderMotionBlurReadouts();
      this.deps.applyMotionBlur(m.motionExposureMs, m.motionMaxPx);
      if (save) m.saveLS();
    };
    this._bindRange("motion-exposure-slider", apply);
    this._bindRange("motion-max-slider", apply);
    this._syncMotionBlur();
  }

  private _syncMotionBlur(): void {
    const m = this.deps.model;
    const $exp = this._range("motion-exposure-slider");
    if ($exp) $exp.value = String(m.motionExposureMs);
    const $max = this._range("motion-max-slider");
    if ($max) $max.value = String(m.motionMaxPx);
    this._renderMotionBlurReadouts();
  }

  private _bindRendering(): void {
    const m = this.deps.model;
    const applyPerspective = (save: boolean) => {
      const $persp = this._range("perspective-slider");
      if (!$persp) return;
      const value = parseFloat($persp.value);
      if (Number.isFinite(value)) {
        m.view3d.persp = Math.min(MAX_PERSPECTIVE, Math.max(0, value));
      }
      this._renderPerspectiveReadout();
      this.deps.applyPerspective(m.view3d.persp);
      if (save) m.saveLS();
    };
    const readShading = (id: string, fallback: number): number => {
      const el = this._range(id);
      if (!el) return fallback;
      const value = parseFloat(el.value);
      return Number.isFinite(value) ? value : fallback;
    };
    const applyShading = (save: boolean) => {
      m.shading = sanitizeShadingTune({
        azimuth: readShading("shading-azimuth-slider", m.shading.azimuth),
        elevation: readShading("shading-elevation-slider", m.shading.elevation),
        shadowEdge: readShading(
          "shading-shadow-edge-slider",
          m.shading.shadowEdge,
        ),
        shadowTone: readShading(
          "shading-shadow-tone-slider",
          m.shading.shadowTone,
        ),
      });
      this._renderShadingReadouts();
      this.deps.redraw();
      if (save) m.saveLS();
    };
    const applyExternalOpacity = (save: boolean) => {
      const $opacity = this._range("external-opacity-slider");
      if (!$opacity) return;
      m.externalOpacity = sanitizeExternalOpacity(parseFloat($opacity.value));
      this._renderExternalOpacityReadout();
      this.deps.redraw();
      if (save) m.saveLS();
    };
    const applyColorContrast = (save: boolean) => {
      const $contrast = this._range("color-contrast-slider");
      if (!$contrast) return;
      m.colorContrast = sanitizeColorContrast(parseFloat($contrast.value));
      this._renderColorContrastReadout();
      this.deps.applyColorContrast(m.colorContrast);
      if (save) m.saveLS();
    };
    this._bindRange("perspective-slider", applyPerspective);
    this._bindRange("color-contrast-slider", applyColorContrast);
    for (const id of [
      "shading-azimuth-slider",
      "shading-elevation-slider",
      "shading-shadow-edge-slider",
      "shading-shadow-tone-slider",
    ]) {
      this._bindRange(id, applyShading);
    }
    this._bindRange("external-opacity-slider", applyExternalOpacity);
    this._syncRendering();
  }

  private _syncRendering(): void {
    const m = this.deps.model;
    const $persp = this._range("perspective-slider");
    if ($persp) $persp.value = String(m.view3d.persp);
    const values: Record<string, number> = {
      "shading-azimuth-slider": m.shading.azimuth,
      "shading-elevation-slider": m.shading.elevation,
      "shading-shadow-edge-slider": m.shading.shadowEdge,
      "shading-shadow-tone-slider": m.shading.shadowTone,
    };
    for (const [id, value] of Object.entries(values)) {
      const el = this._range(id);
      if (el) el.value = String(value);
    }
    const $opacity = this._range("external-opacity-slider");
    if ($opacity) $opacity.value = String(m.externalOpacity);
    const $contrast = this._range("color-contrast-slider");
    if ($contrast) $contrast.value = String(m.colorContrast);
    this._renderPerspectiveReadout();
    this._renderShadingReadouts();
    this._renderExternalOpacityReadout();
    this._renderColorContrastReadout();
  }

  /** Show the slider position as a percentage. */
  private _renderPreviewVolume(): void {
    const out = document.getElementById("hover-preview-volume-value");
    if (!out) return;
    const pct = Math.round(this.deps.model.previewVolume * 100);
    out.textContent = `${pct}%`;
    const $pv = document.getElementById("hover-preview-volume");
    const wrap = $pv?.closest(".preview-volume-wrap") as HTMLElement | null;
    wrap?.style.setProperty("--vol", `${pct}%`);
  }

  /** Mirror the motion-blur slider values onto their readouts. */
  private _renderMotionBlurReadouts(): void {
    const m = this.deps.model;
    const exp = document.getElementById("motion-exposure-value");
    if (exp) {
      exp.textContent = m.motionExposureMs <= 0 ? "off" : `${m.motionExposureMs} ms`;
    }
    const max = document.getElementById("motion-max-value");
    if (max) max.textContent = `${m.motionMaxPx} px`;
  }

  private _renderPerspectiveReadout(): void {
    const out = document.getElementById("perspective-value");
    if (out) out.textContent = this.deps.model.view3d.persp.toFixed(2);
  }

  private _renderShadingReadouts(): void {
    const s = this.deps.model.shading;
    const az = document.getElementById("shading-azimuth-value");
    if (az) az.textContent = `${Math.round(s.azimuth)}°`;
    const el = document.getElementById("shading-elevation-value");
    if (el) el.textContent = `${Math.round(s.elevation)}°`;
    const edge = document.getElementById("shading-shadow-edge-value");
    if (edge) edge.textContent = s.shadowEdge.toFixed(2);
    const tone = document.getElementById("shading-shadow-tone-value");
    if (tone) tone.textContent = s.shadowTone.toFixed(2);
  }

  private _renderExternalOpacityReadout(): void {
    const out = document.getElementById("external-opacity-value");
    if (out) {
      out.textContent = `${Math.round(this.deps.model.externalOpacity * 100)}%`;
    }
  }

  private _renderColorContrastReadout(): void {
    const out = document.getElementById("color-contrast-value");
    if (out) {
      out.textContent = `${this.deps.model.colorContrast.toFixed(2)}×`;
    }
  }
}
