import { beforeEach, describe, expect, it, vi } from "vitest";
import { Model, type Track } from "../model";
import { PropertiesView } from "./properties-view";

function makeTrack(over: Partial<Track> = {}): Track {
  return {
    path: "a.mp3",
    filename: "a.mp3",
    folder: "",
    tags: {},
    artist: "",
    title: "",
    ...over,
  };
}

let container: HTMLElement;

beforeEach(() => {
  document.body.innerHTML = `<div id="props"></div>`;
  container = document.getElementById("props")!;
});

describe("PropertiesView", () => {
  it("makes track rows keyboard-operable and keeps click selection", () => {
    const model = new Model();
    model.setAllTracks([makeTrack({ path: "a.mp3", title: "A" })]);
    model.selected.add("a.mp3");
    const view = new PropertiesView(model, container);
    view.render();

    const row = container.querySelector<HTMLElement>(".props-track-row")!;
    expect(row.tabIndex).toBe(0);
    expect(row.getAttribute("role")).toBe("button");

    row.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
    );
    expect(container.querySelector(".props-track-row.list-sel")).toBeTruthy();

    const info = container.querySelector<HTMLElement>(".props-track-info")!;
    expect(info.hasAttribute("title")).toBe(false);
    info.click();
    expect(container.querySelector(".props-track-row.list-sel")).toBeTruthy();
  });

  it("offers Find similar for exactly one selected track", () => {
    const model = new Model();
    model.setAllTracks([
      makeTrack({ path: "a.mp3", title: "A" }),
      makeTrack({ path: "b.mp3", title: "B" }),
    ]);
    model.selected.add("a.mp3");
    const view = new PropertiesView(model, container);
    const onFindSimilar = vi.fn();
    view.onFindSimilar = onFindSimilar;
    view.render();

    const input = container.querySelector<HTMLInputElement>(".props-similar-k input")!;
    input.value = "40";
    const btn = [...container.querySelectorAll("button")].find(
      (b) => b.textContent === "Find similar",
    )!;
    btn.click();
    expect(onFindSimilar).toHaveBeenCalledWith("a.mp3", 40);

    model.selected.add("b.mp3");
    view.render();
    expect(
      [...container.querySelectorAll("button")].some(
        (b) => b.textContent === "Find similar",
      ),
    ).toBe(false);
  });

  it("restores a ghost row from Enter", () => {
    const model = new Model();
    model.setAllTracks([makeTrack({ path: "a.mp3", title: "A" })]);
    const view = new PropertiesView(model, container);
    const onRestore = vi.fn();
    view.onRestore = onRestore;
    view.onDeselect = (path) => {
      model.selected.delete(path);
      view.render();
    };
    model.selected.add("a.mp3");
    view.render();

    container.querySelector<HTMLButtonElement>(".props-deselect-btn")!.click();
    const ghost = container.querySelector<HTMLElement>(".props-ghost-row")!;
    expect(ghost.tabIndex).toBe(0);
    expect(ghost.getAttribute("role")).toBe("button");
    ghost.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
    );
    expect(onRestore).toHaveBeenCalledWith("a.mp3");
  });
});
