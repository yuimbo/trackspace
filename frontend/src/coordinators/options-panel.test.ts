import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Model, previewGain } from "../model";
import { OptionsPanelBinder } from "./options-panel";

const OPTIONS_HTML = `
  <input id="hover-preview-toggle" type="checkbox" />
  <input id="hover-preview-volume" type="range" min="0" max="1" step="0.01" />
  <span id="hover-preview-volume-value"></span>
  <input id="motion-exposure-slider" type="range" min="0" max="100" step="1" />
  <span id="motion-exposure-value"></span>
  <input id="motion-max-slider" type="range" min="0" max="256" step="4" />
  <span id="motion-max-value"></span>
  <input id="perspective-slider" type="range" min="0" max="0.6" step="0.05" />
  <span id="perspective-value"></span>
  <input id="shading-azimuth-slider" type="range" min="0" max="360" step="1" />
  <span id="shading-azimuth-value"></span>
  <input id="shading-elevation-slider" type="range" min="0" max="90" step="1" />
  <span id="shading-elevation-value"></span>
  <input id="shading-shadow-edge-slider" type="range" min="0" max="1" step="0.01" />
  <span id="shading-shadow-edge-value"></span>
  <input id="shading-shadow-tone-slider" type="range" min="0" max="1" step="0.01" />
  <span id="shading-shadow-tone-value"></span>
  <input id="external-opacity-slider" type="range" min="0.2" max="1" step="0.05" />
  <span id="external-opacity-value"></span>
  <input id="color-contrast-slider" type="range" min="0.5" max="5" step="0.05" />
  <span id="color-contrast-value"></span>
`;

interface Harness {
  model: Model;
  stopPreview: ReturnType<typeof vi.fn>;
  applyPreviewGain: ReturnType<typeof vi.fn>;
  applyMotionBlur: ReturnType<typeof vi.fn>;
  applyPerspective: ReturnType<typeof vi.fn>;
  applyColorContrast: ReturnType<typeof vi.fn>;
  redraw: ReturnType<typeof vi.fn>;
  binder: OptionsPanelBinder;
}

function makeHarness(): Harness {
  const model = new Model();
  const stopPreview = vi.fn();
  const applyPreviewGain = vi.fn();
  const applyMotionBlur = vi.fn();
  const applyPerspective = vi.fn();
  const applyColorContrast = vi.fn();
  const redraw = vi.fn();
  const binder = new OptionsPanelBinder({
    model,
    stopPreview,
    applyPreviewGain,
    applyMotionBlur,
    applyPerspective,
    applyColorContrast,
    redraw,
  });
  binder.bind();
  return {
    model,
    stopPreview,
    applyPreviewGain,
    applyMotionBlur,
    applyPerspective,
    applyColorContrast,
    redraw,
    binder,
  };
}

const el = <T extends HTMLElement>(id: string) =>
  document.getElementById(id) as T;

function change(id: string): void {
  el(id).dispatchEvent(new Event("change", { bubbles: true }));
}

function input(id: string): void {
  el(id).dispatchEvent(new Event("input", { bubbles: true }));
}

beforeEach(() => {
  document.body.innerHTML = OPTIONS_HTML;
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("OptionsPanelBinder", () => {
  it("reflects the model into the controls on bind", () => {
    const { model, applyPreviewGain } = makeHarness();
    expect(el<HTMLInputElement>("hover-preview-toggle").checked).toBe(
      model.hoverPreview,
    );
    expect(applyPreviewGain).toHaveBeenCalledWith(
      previewGain(model.previewVolume),
    );
  });

  it("toggles hover preview and stops playback when disabled", () => {
    const { model, stopPreview } = makeHarness();
    const $hov = el<HTMLInputElement>("hover-preview-toggle");
    model.hoverPreview = true;
    $hov.checked = false;
    change("hover-preview-toggle");
    expect(model.hoverPreview).toBe(false);
    expect(stopPreview).toHaveBeenCalled();
  });

  it("applies the perceptual taper of the preview volume", () => {
    const { model, applyPreviewGain } = makeHarness();
    const $pv = el<HTMLInputElement>("hover-preview-volume");
    $pv.value = "0.5";
    input("hover-preview-volume");
    expect(model.previewVolume).toBeCloseTo(0.5, 5);
    // Half the slider is a quarter of full scale.
    expect(applyPreviewGain).toHaveBeenCalledWith(0.25);
    expect(el("hover-preview-volume-value").textContent).toBe("50%");
  });

  it("mirrors a live volume change onto the slider and readout", () => {
    const { model, binder } = makeHarness();
    model.previewVolume = 0.3;
    binder.syncPreviewVolume();
    expect(el<HTMLInputElement>("hover-preview-volume").value).toBe("0.3");
    expect(el("hover-preview-volume-value").textContent).toBe("30%");
  });

  it("syncs control state from the model", () => {
    const { model, binder } = makeHarness();
    model.previewVolume = 0.3;
    model.hoverPreview = false;
    binder.sync();
    expect(el<HTMLInputElement>("hover-preview-volume").value).toBe("0.3");
    expect(el<HTMLInputElement>("hover-preview-toggle").checked).toBe(false);
  });

  it("mirrors motion-blur settings into the Rendering controls on bind", () => {
    const { model } = makeHarness();
    expect(
      el<HTMLInputElement>("motion-exposure-slider").value,
    ).toBe(String(model.motionExposureMs));
    expect(el<HTMLInputElement>("motion-max-slider").value).toBe(
      String(model.motionMaxPx),
    );
    expect(el("motion-exposure-value").textContent).toBe(
      `${model.motionExposureMs} ms`,
    );
    expect(el("motion-max-value").textContent).toBe(
      `${model.motionMaxPx} px`,
    );
  });

  it("applies motion-blur tweaks live and persists on change", () => {
    const { model, applyMotionBlur } = makeHarness();
    const save = vi.spyOn(model, "saveLS");
    const $exp = el<HTMLInputElement>("motion-exposure-slider");
    const $max = el<HTMLInputElement>("motion-max-slider");
    $exp.value = "24";
    input("motion-exposure-slider");
    expect(model.motionExposureMs).toBe(24);
    expect(el("motion-exposure-value").textContent).toBe("24 ms");
    expect(applyMotionBlur).toHaveBeenLastCalledWith(24, model.motionMaxPx);
    expect(save).not.toHaveBeenCalled();

    $max.value = "64";
    change("motion-max-slider");
    expect(model.motionMaxPx).toBe(64);
    expect(el("motion-max-value").textContent).toBe("64 px");
    expect(applyMotionBlur).toHaveBeenLastCalledWith(24, 64);
    expect(save).toHaveBeenCalledTimes(1);

    $exp.value = "0";
    input("motion-exposure-slider");
    expect(model.motionExposureMs).toBe(0);
    expect(el("motion-exposure-value").textContent).toBe("off");
  });

  it("clamps out-of-range motion values and resyncs from the model", () => {
    const { model, binder } = makeHarness();
    const $exp = el<HTMLInputElement>("motion-exposure-slider");
    $exp.value = "999";
    input("motion-exposure-slider");
    expect(model.motionExposureMs).toBe(100);
    model.motionExposureMs = 8;
    model.motionMaxPx = 40;
    binder.sync();
    expect($exp.value).toBe("8");
    expect(el<HTMLInputElement>("motion-max-slider").value).toBe("40");
  });

  it("binds and applies 3-D perspective live", () => {
    const { model, applyPerspective } = makeHarness();
    const $persp = el<HTMLInputElement>("perspective-slider");
    expect($persp.value).toBe(String(model.view3d.persp));
    expect(el("perspective-value").textContent).toBe(
      model.view3d.persp.toFixed(2),
    );
    $persp.value = "0.25";
    input("perspective-slider");
    expect(model.view3d.persp).toBe(0.25);
    expect(applyPerspective).toHaveBeenLastCalledWith(0.25);
    expect(el("perspective-value").textContent).toBe("0.25");
    $persp.value = "9";
    change("perspective-slider");
    expect(model.view3d.persp).toBe(0.6);
    expect(applyPerspective).toHaveBeenLastCalledWith(0.6);
  });

  it("binds the four cel-shading sliders, sanitizes and redraws", () => {
    const { model, redraw } = makeHarness();
    expect(el<HTMLInputElement>("shading-azimuth-slider").value).toBe(
      String(model.shading.azimuth),
    );
    expect(el<HTMLInputElement>("shading-shadow-tone-slider").value).toBe(
      String(model.shading.shadowTone),
    );
    const $az = el<HTMLInputElement>("shading-azimuth-slider");
    $az.value = "220";
    input("shading-azimuth-slider");
    expect(model.shading.azimuth).toBe(220);
    expect(el("shading-azimuth-value").textContent).toBe("220°");
    expect(redraw).toHaveBeenCalled();

    const $tone = el<HTMLInputElement>("shading-shadow-tone-slider");
    $tone.value = "0.3";
    change("shading-shadow-tone-slider");
    expect(model.shading.shadowTone).toBe(0.3);
    expect(el("shading-shadow-tone-value").textContent).toBe("0.30");

    $az.value = "999";
    input("shading-azimuth-slider");
    expect(model.shading.azimuth).toBe(360);
  });

  it("binds colour contrast live, clamps it and persists on change", () => {
    const { model, applyColorContrast } = makeHarness();
    const $contrast = el<HTMLInputElement>("color-contrast-slider");
    expect($contrast.value).toBe(String(model.colorContrast));
    expect(el("color-contrast-value").textContent).toBe(
      `${model.colorContrast.toFixed(2)}×`,
    );
    const save = vi.spyOn(model, "saveLS");
    $contrast.value = "1.8";
    input("color-contrast-slider");
    expect(model.colorContrast).toBe(1.8);
    expect(applyColorContrast).toHaveBeenLastCalledWith(1.8);
    expect(el("color-contrast-value").textContent).toBe("1.80×");
    expect(save).not.toHaveBeenCalled();
    $contrast.value = "9";
    change("color-contrast-slider");
    expect(model.colorContrast).toBe(5);
    expect(save).toHaveBeenCalledTimes(1);
  });

  it("binds external opacity and resyncs rendering sliders from the model", () => {
    const { model, redraw, binder } = makeHarness();
    const $opacity = el<HTMLInputElement>("external-opacity-slider");
    expect($opacity.value).toBe(String(model.externalOpacity));
    expect(el("external-opacity-value").textContent).toBe("30%");
    $opacity.value = "0.8";
    input("external-opacity-slider");
    expect(model.externalOpacity).toBe(0.8);
    expect(el("external-opacity-value").textContent).toBe("80%");
    expect(redraw).toHaveBeenCalled();
    $opacity.value = "0.05";
    change("external-opacity-slider");
    expect(model.externalOpacity).toBe(0.2);

    model.view3d.persp = 0.15;
    model.shading = {
      azimuth: 10,
      elevation: 20,
      shadowEdge: 0.4,
      shadowTone: 0.5,
    };
    model.externalOpacity = 0.65;
    model.colorContrast = 1.15;
    binder.sync();
    expect(el<HTMLInputElement>("color-contrast-slider").value).toBe("1.15");
    expect(el("color-contrast-value").textContent).toBe("1.15×");
    expect(el<HTMLInputElement>("perspective-slider").value).toBe("0.15");
    expect(el<HTMLInputElement>("shading-azimuth-slider").value).toBe("10");
    expect(el<HTMLInputElement>("shading-elevation-slider").value).toBe("20");
    expect(el<HTMLInputElement>("shading-shadow-edge-slider").value).toBe("0.4");
    expect(el<HTMLInputElement>("shading-shadow-tone-slider").value).toBe("0.5");
    expect(el<HTMLInputElement>("external-opacity-slider").value).toBe("0.65");
    expect(el("external-opacity-value").textContent).toBe("65%");
  });
});
