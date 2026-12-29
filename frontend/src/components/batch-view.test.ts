import { beforeEach, describe, expect, it, vi } from "vitest";
import { Model, type Track } from "../model";
import { BatchView } from "./batch-view";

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
  document.body.innerHTML = `<div id="batch"></div>`;
  container = document.getElementById("batch")!;
});

function pointerDown(el: Element): void {
  const ev = new MouseEvent("pointerdown", { bubbles: true, button: 0 });
  Object.defineProperty(ev, "pointerId", { value: 1 });
  el.dispatchEvent(ev);
}

describe("BatchView", () => {
  it("exposes a single slider with ARIA values, readout and keyboard arrows", () => {
    const model = new Model();
    model.setAllTracks([
      makeTrack({ path: "a.mp3", tags: { vibe: 0.5 } }),
    ]);
    model.selected.add("a.mp3");
    const view = new BatchView(model, container);
    const onApply = vi.fn();
    view.onApply = onApply;
    view.render();

    const slider = container.querySelector<HTMLElement>(
      '.txslider[role="slider"]',
    )!;
    expect(slider.getAttribute("aria-valuemin")).toBe("0");
    expect(slider.getAttribute("aria-valuemax")).toBe("1");
    expect(slider.getAttribute("aria-valuenow")).toBe("0.50");
    const readout = container.querySelector(".option-value");
    expect(readout?.textContent).toBe("50%");

    slider.dispatchEvent(
      new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }),
    );
    expect(slider.getAttribute("aria-valuenow")).toBe("0.51");
    expect(readout?.textContent).toBe("51%");
    expect(onApply).toHaveBeenCalled();
  });

  it("exposes dual knobs as sliders with values and keyboard support", () => {
    const model = new Model();
    model.setAllTracks([
      makeTrack({ path: "a.mp3", tags: { vibe: 0.2 } }),
      makeTrack({ path: "b.mp3", tags: { vibe: 0.8 } }),
    ]);
    model.selected.add("a.mp3");
    model.selected.add("b.mp3");
    const view = new BatchView(model, container);
    view.render();

    const knobs = [
      ...container.querySelectorAll<HTMLElement>('.txslider-knob[role="slider"]'),
    ];
    expect(knobs).toHaveLength(2);
    expect(knobs[0].getAttribute("aria-valuenow")).toBe("0.20");
    expect(knobs[1].getAttribute("aria-valuenow")).toBe("0.80");
    expect(container.querySelector(".option-value")?.textContent).toBe(
      "20–80%",
    );

    knobs[1].dispatchEvent(
      new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }),
    );
    expect(knobs[1].getAttribute("aria-valuenow")).toBe("0.81");
  });

  it("clears the dragging guard on pointercancel so render resumes", () => {
    const model = new Model();
    model.setAllTracks([
      makeTrack({ path: "a.mp3", tags: { vibe: 0.5 } }),
    ]);
    model.selected.add("a.mp3");
    const view = new BatchView(model, container);
    view.render();

    const slider = container.querySelector<HTMLElement>(".txslider")!;
    const knob = slider.querySelector<HTMLElement>(".txslider-knob")!;
    pointerDown(knob);
    container.innerHTML = "";
    view.render();
    expect(container.children).toHaveLength(0);

    knob.dispatchEvent(new Event("pointercancel", { bubbles: true }));
    view.render();
    expect(container.querySelector(".txslider")).toBeTruthy();
  });
});
