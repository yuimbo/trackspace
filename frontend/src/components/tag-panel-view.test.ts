import { beforeEach, describe, expect, it } from "vitest";
import { Model, type Track } from "../model";
import { TagPanelView } from "./tag-panel-view";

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
  document.body.innerHTML = `<ul id="tags"></ul>`;
  container = document.getElementById("tags")!;
});

describe("TagPanelView", () => {
  it("resumes rendering after pointercancel or a window pointerup", () => {
    const model = new Model();
    model.setAllTracks([
      makeTrack({ path: "a.mp3", tags: { vibe: 0.5 } }),
    ]);
    const view = new TagPanelView(model, container);
    view.render();
    expect(container.children).toHaveLength(1);

    const input = container.querySelector<HTMLInputElement>("input")!;
    input.dispatchEvent(new Event("pointerdown"));
    container.innerHTML = "";
    view.render();
    expect(container.children).toHaveLength(0);

    input.dispatchEvent(new Event("pointercancel", { bubbles: true }));
    view.render();
    expect(container.children).toHaveLength(1);

    const input2 = container.querySelector<HTMLInputElement>("input")!;
    input2.dispatchEvent(new Event("pointerdown"));
    container.innerHTML = "";
    view.render();
    expect(container.children).toHaveLength(0);

    window.dispatchEvent(new Event("pointerup"));
    view.render();
    expect(container.children).toHaveLength(1);
  });
});
