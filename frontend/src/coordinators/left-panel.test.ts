import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { Model } from "../model";
import { LeftPanelBinder } from "./left-panel";

const PANEL_HTML = `
  <aside id="sidebar">
    <nav id="sidebar-tabs">
      <button type="button" class="panel-tab" data-sidebar-tab="search"></button>
      <button type="button" class="panel-tab" data-sidebar-tab="folders"></button>
      <button type="button" class="panel-tab" data-sidebar-tab="clusters"></button>
    </nav>
    <section id="search-panel" data-sidebar-panel="search"></section>
    <section id="folder-section" data-sidebar-panel="folders"></section>
    <section id="cluster-section" data-sidebar-panel="clusters"></section>
  </aside>
`;

function panel(name: string): HTMLElement {
  return document.querySelector<HTMLElement>(`[data-sidebar-panel="${name}"]`)!;
}

function tab(name: string): HTMLElement {
  return document.querySelector<HTMLElement>(`[data-sidebar-tab="${name}"]`)!;
}

beforeEach(() => {
  document.body.innerHTML = PANEL_HTML;
  localStorage.clear();
});

afterEach(() => {
  localStorage.clear();
});

describe("LeftPanelBinder", () => {
  it("shows Folder by default and hides the other views", () => {
    const model = new Model();
    new LeftPanelBinder({ model }).bind();

    expect(panel("folders").hidden).toBe(false);
    expect(panel("search").hidden).toBe(true);
    expect(panel("clusters").hidden).toBe(true);
    expect(tab("folders").classList.contains("active")).toBe(true);
    expect(tab("folders").getAttribute("aria-selected")).toBe("true");
  });

  it("switches views on click and persists the choice", () => {
    const model = new Model();
    const binder = new LeftPanelBinder({ model });
    binder.bind();

    tab("clusters").click();

    expect(model.sidebarTab).toBe("clusters");
    expect(panel("clusters").hidden).toBe(false);
    expect(panel("folders").hidden).toBe(true);
    expect(tab("clusters").classList.contains("active")).toBe(true);

    const reloaded = new Model();
    reloaded.loadLS();
    expect(reloaded.sidebarTab).toBe("clusters");
  });

  it("uses roving tabindex and arrow/Home/End navigation", () => {
    const model = new Model();
    const binder = new LeftPanelBinder({ model });
    binder.bind();

    expect(tab("folders").tabIndex).toBe(0);
    expect(tab("clusters").tabIndex).toBe(-1);

    tab("folders").dispatchEvent(
      new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }),
    );
    expect(model.sidebarTab).toBe("clusters");
    expect(tab("clusters").tabIndex).toBe(0);
    expect(document.activeElement).toBe(tab("clusters"));

    tab("clusters").dispatchEvent(
      new KeyboardEvent("keydown", { key: "Home", bubbles: true }),
    );
    expect(model.sidebarTab).toBe("search");

    tab("search").dispatchEvent(
      new KeyboardEvent("keydown", { key: "End", bubbles: true }),
    );
    expect(model.sidebarTab).toBe("clusters");
  });

  it("restores the previous tab when Search is dismissed", () => {
    const model = new Model();
    const binder = new LeftPanelBinder({ model });
    binder.bind();

    binder.setTab("clusters");
    binder.setTab("search");
    binder.restorePreviousTab();
    expect(model.sidebarTab).toBe("clusters");
    expect(panel("clusters").hidden).toBe(false);

    // Already away from Search: a stray restore is a no-op.
    binder.setTab("folders");
    binder.restorePreviousTab();
    expect(model.sidebarTab).toBe("folders");
  });

  it("ignores an unknown persisted tab", () => {
    localStorage.setItem(
      "trackspace",
      JSON.stringify({ sidebarTab: "bogus" }),
    );
    const model = new Model();
    model.loadLS();
    expect(model.sidebarTab).toBe("folders");
  });
});
