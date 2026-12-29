import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { Model } from "../model";
import { RightPanelBinder } from "./right-panel";

const PANEL_HTML = `
  <aside id="right-panel">
    <section id="properties-section"></section>
    <nav id="rp-tabs">
      <button type="button" class="rp-tab" data-rp-tab="analysis"></button>
      <button type="button" class="rp-tab" data-rp-tab="tracks"></button>
    </nav>
    <section id="analysis-section" data-rp-panel="analysis"></section>
    <section id="batch-section" data-rp-panel="tracks"></section>
  </aside>
`;

function panel(name: string): HTMLElement {
  return document.querySelector<HTMLElement>(`[data-rp-panel="${name}"]`)!;
}

function tab(name: string): HTMLElement {
  return document.querySelector<HTMLElement>(`[data-rp-tab="${name}"]`)!;
}

beforeEach(() => {
  document.body.innerHTML = PANEL_HTML;
  localStorage.clear();
});

afterEach(() => {
  localStorage.clear();
});

describe("RightPanelBinder", () => {
  it("shows the model's tab on bind and hides the others", () => {
    const model = new Model();
    model.rightPanelTab = "tracks";
    new RightPanelBinder({ model }).bind();

    expect(panel("tracks").hidden).toBe(false);
    expect(panel("analysis").hidden).toBe(true);
    expect(tab("tracks").classList.contains("active")).toBe(true);
    expect(tab("tracks").getAttribute("aria-selected")).toBe("true");
  });

  it("switches tabs on click and persists the choice", () => {
    const model = new Model();
    const binder = new RightPanelBinder({ model });
    binder.bind();

    tab("tracks").click();

    expect(model.rightPanelTab).toBe("tracks");
    expect(panel("tracks").hidden).toBe(false);
    expect(panel("analysis").hidden).toBe(true);
    expect(tab("tracks").classList.contains("active")).toBe(true);
    expect(tab("analysis").classList.contains("active")).toBe(false);

    // Persisted, so a fresh model reads the same tab back.
    const reloaded = new Model();
    reloaded.loadLS();
    expect(reloaded.rightPanelTab).toBe("tracks");
  });

  it("uses roving tabindex and arrow/Home/End navigation", () => {
    const model = new Model();
    const binder = new RightPanelBinder({ model });
    binder.bind();

    expect(tab("analysis").tabIndex).toBe(0);
    expect(tab("tracks").tabIndex).toBe(-1);

    tab("analysis").dispatchEvent(
      new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }),
    );
    expect(model.rightPanelTab).toBe("tracks");
    expect(tab("tracks").tabIndex).toBe(0);
    expect(tab("analysis").tabIndex).toBe(-1);
    expect(document.activeElement).toBe(tab("tracks"));

    tab("tracks").dispatchEvent(
      new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true }),
    );
    expect(model.rightPanelTab).toBe("analysis");

    tab("analysis").dispatchEvent(
      new KeyboardEvent("keydown", { key: "End", bubbles: true }),
    );
    expect(model.rightPanelTab).toBe("tracks");
    tab("tracks").dispatchEvent(
      new KeyboardEvent("keydown", { key: "Home", bubbles: true }),
    );
    expect(model.rightPanelTab).toBe("analysis");
  });

  it("ignores an unknown persisted tab", () => {
    localStorage.setItem(
      "trackspace",
      JSON.stringify({ rightPanelTab: "bogus" }),
    );
    const model = new Model();
    model.loadLS();
    expect(model.rightPanelTab).toBe("analysis");
  });
});
