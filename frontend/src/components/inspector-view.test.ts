import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Model, type Track } from "../model";
import { InspectorView } from "./inspector-view";

function makeTrack(over: Partial<Track> = {}): Track {
  return {
    path: "a.mp3",
    filename: "a.mp3",
    folder: "",
    artist: "",
    title: "",
    ...over,
  };
}

let host: HTMLElement;
let model: Model;
let view: InspectorView;

beforeEach(() => {
  document.body.innerHTML = '<section id="inspector-section"></section>';
  host = document.getElementById("inspector-section")!;
  model = new Model();
  model.setAllTracks([
    makeTrack({ path: "a.mp3", title: "Song", artist: "Artist", folder: "House" }),
    makeTrack({ path: "b.mp3", title: "Other", artist: "Band" }),
  ]);
  view = new InspectorView(model, host);
  view.startInspect("a.mp3");
});

afterEach(() => {
  document.body.innerHTML = "";
});

describe("InspectorView", () => {
  it("renders the selected track's details and exploration, and clears on deselect", () => {
    expect(host.classList.contains("hidden")).toBe(false);
    expect(host.querySelector(".tt-title")?.textContent).toBe("Song");
    expect(host.querySelector(".tt-head-meta .chip")).not.toBeNull();
    expect(host.querySelector("[data-inspect-proximity]")).toBeNull();

    view.clearInspect();
    expect(host.classList.contains("hidden")).toBe(true);
    expect(host.children.length).toBe(0);
  });

  it("flattens navigation, describe and coordinates into one view", () => {
    view.setInspect({
      describe: {
        path: "a.mp3",
        busy: false,
        message: null,
        results: [{ text: "a techno track", facet: "Genre", score: 0.31 }],
        coordinates: [],
      },
    });
    expect(host.querySelector(".tt-tabs")).toBeNull();
    expect(host.querySelector(".tt-proximity")).toBeNull();
    expect(host.querySelector(".tt-describe-row")?.textContent).toBe("techno");
    expect(host.querySelector("[data-describe-phrase-input]")).toBeNull();
  });

  it("routes close, focus and describe-term actions", () => {
    const onAction = vi.fn();
    const onTerm = vi.fn();
    view.onInspectAction = onAction;
    view.onSearchTerm = onTerm;

    host.querySelector<HTMLElement>("[data-inspect-close]")!.click();
    expect(onAction).toHaveBeenCalledWith("close", "a.mp3");

    view.setInspect({
      describe: {
        path: "a.mp3",
        busy: false,
        message: null,
        results: [{ text: "a techno track", facet: "Genre", score: 0.31 }],
        coordinates: [],
      },
    });
    host.querySelector<HTMLElement>(".tt-describe-row")!.click();
    expect(onTerm).toHaveBeenCalledWith("a techno track");
  });

  it("selects the target of a clicked header category chip", () => {
    const onAction = vi.fn();
    view.onInspectAction = onAction;
    host.querySelector<HTMLElement>(".tt-head-meta .chip")!.click();
    expect(onAction).toHaveBeenCalledWith("select-target", "a.mp3", undefined, {
      kind: "folder",
      prefix: "House",
    });
  });

  it("shows ranked rows and routes focus, preview hover and hover targets", () => {
    const onAction = vi.fn();
    const onHoverTarget = vi.fn();
    view.onInspectAction = onAction;
    view.onHoverTarget = onHoverTarget;
    view.setInspect({
      busy: false,
      mode: "near",
      results: [{ path: "b.mp3", score: 0.81 }],
    });

    const row = host.querySelector<HTMLElement>("[data-inspect-focus]")!;
    row.click();
    expect(onAction).toHaveBeenCalledWith("focus", "b.mp3");

    row.dispatchEvent(new MouseEvent("mouseover", { bubbles: true }));
    expect(onAction).toHaveBeenCalledWith("hover", "b.mp3");
    expect(onHoverTarget).toHaveBeenCalledWith({
      kind: "track",
      path: "b.mp3",
    });

    row.dispatchEvent(
      new MouseEvent("mouseout", { bubbles: true, relatedTarget: document.body }),
    );
    expect(onHoverTarget).toHaveBeenLastCalledWith(null);
  });

  it("seeks on the inspector seekbar and resumes on drag", () => {
    const onSeek = vi.fn();
    view.onSeek = onSeek;
    const track = host.querySelector<HTMLElement>("[data-seek]")!;
    track.getBoundingClientRect = () => ({ left: 100, width: 200 }) as DOMRect;
    track.dispatchEvent(
      new MouseEvent("mousedown", { clientX: 150, bubbles: true }),
    );
    expect(onSeek).toHaveBeenCalledWith("a.mp3", 0.25);
    document.dispatchEvent(new MouseEvent("mouseup", { bubbles: true }));
  });

  it("virtualizes similar results and requests more near the end", () => {
    const onAction = vi.fn();
    view.onInspectAction = onAction;
    const results = Array.from({ length: 40 }, (_, i) => ({
      path: `r${i}.mp3`,
      score: 1 - i / 100,
    }));
    view.setInspect({ busy: false, mode: "near", results, hasMore: true });
    expect(host.querySelector("[data-inspect-k]")).toBeNull();
    const scroll = host.querySelector<HTMLElement>("[data-results-scroll]")!;
    const virtual = scroll.querySelector<HTMLElement>("[data-results-virtual]")!;
    expect(virtual.querySelectorAll("[data-inspect-focus]").length).toBe(12);

    Object.defineProperty(scroll, "clientHeight", { value: 8 * 62, configurable: true });
    Object.defineProperty(scroll, "scrollHeight", { value: 40 * 62, configurable: true });
    scroll.scrollTop = 1850;
    scroll.dispatchEvent(new Event("scroll"));
    expect(onAction).toHaveBeenCalledWith("load-more", "a.mp3");
    expect(virtual.querySelector<HTMLElement>("[data-inspect-focus]")?.dataset.inspectFocus).not.toBe("r0.mp3");
  });

  it("seeks a result row's mini waveform without focusing the row", () => {
    const onSeek = vi.fn();
    const onAction = vi.fn();
    view.onSeek = onSeek;
    view.onInspectAction = onAction;
    model.trackStructure = new Map([
      [
        "b.mp3",
        {
          intro_start: null,
          intro_end: null,
          peak_start: null,
          peak_end: null,
          break_start: null,
          break_end: null,
          duration: 200,
          waveform: [0.2, 0.8, 0.4],
        },
      ],
    ]);
    view.setInspect({
      busy: false,
      mode: "near",
      results: [{ path: "b.mp3", score: 0.81 }],
    });
    const wave = host.querySelector<HTMLElement>("[data-result-seek]")!;
    wave.getBoundingClientRect = () => ({ left: 100, width: 200 }) as DOMRect;
    wave.dispatchEvent(
      new MouseEvent("mousedown", { clientX: 150, bubbles: true }),
    );
    expect(onSeek).toHaveBeenCalledWith("b.mp3", 0.25);
    document.dispatchEvent(new MouseEvent("mouseup", { bubbles: true }));
    wave.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(onAction).not.toHaveBeenCalledWith("focus", "b.mp3");

    // Progress ticks follow the preview path into the row playhead.
    model.previewTrackPath = "b.mp3";
    model.previewTime = 50;
    model.previewDuration = 200;
    view.refreshPreviewProgress();
    expect(wave.classList.contains("active")).toBe(true);
    expect(wave.querySelector<HTMLElement>(".tt-result-wave-head")!.style.left).toBe(
      "25%",
    );
  });

  it("delegates result jump clicks", () => {
    const onAction = vi.fn();
    view.onInspectAction = onAction;
    view.setInspect({
      busy: false,
      mode: "near",
      results: [{ path: "b.mp3", score: 0.81 }],
    });

    host
      .querySelector<HTMLElement>("[data-inspect-jump='select-folder']")!
      .click();
    expect(onAction).toHaveBeenCalledWith("select-folder", "b.mp3");
  });

  it("renders steering controls and delegates suggestions, text, Enter and strength", () => {
    const onSteer = vi.fn();
    view.onSteer = onSteer;
    view.patchSteer("a.mp3", {
      suggestions: [
        {
          id: "dark <-> bright",
          label: "More bright",
          toward: "bright music",
          away: "dark music",
        },
      ],
    });
    expect(host.querySelector(".tt-steer")).not.toBeNull();
    host.querySelector<HTMLElement>("[data-steer-suggestion]")!.click();
    expect(onSteer).toHaveBeenLastCalledWith(
      "a.mp3",
      "bright music",
      "dark music",
      0.5,
    );

    const input = host.querySelector<HTMLInputElement>("[data-steer-toward]")!;
    input.value = "more guitary";
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
    );
    expect(onSteer).toHaveBeenLastCalledWith(
      "a.mp3",
      "more guitary",
      null,
      0.5,
    );

    const range = host.querySelector<HTMLInputElement>("[data-steer-alpha]")!;
    range.value = "0.8";
    range.dispatchEvent(new Event("input", { bubbles: true }));
    expect(host.querySelector("[data-steer-alpha-value]")?.textContent).toBe("0.80");
    range.dispatchEvent(new Event("change", { bubbles: true }));
    expect(onSteer).toHaveBeenLastCalledWith(
      "a.mp3",
      "more guitary",
      null,
      0.8,
    );
  });

  it("resets state when another track is inspected", () => {
    view.setInspect({
      mode: "far",
      results: [{ path: "a.mp3", score: -0.4 }],
    });
    view.startInspect("b.mp3");
    expect(view.state?.path).toBe("b.mp3");
    expect(view.state?.mode).toBeNull();
    expect(host.querySelector(".tt-title")?.textContent).toBe("Other");
  });

  it("fires hover-target updates only when the target element changes", () => {
    const onHoverTarget = vi.fn();
    view.onHoverTarget = onHoverTarget;
    view.setInspect({
      busy: false,
      mode: "near",
      results: [{ path: "b.mp3", score: 0.81 }],
    });
    const row = host.querySelector<HTMLElement>("[data-inspect-focus]")!;
    row.dispatchEvent(new MouseEvent("mouseover", { bubbles: true }));
    expect(onHoverTarget).toHaveBeenCalledTimes(1);
    // Child elements bubble mouseover to the same target row.
    const child = document.createElement("span");
    row.appendChild(child);
    child.dispatchEvent(new MouseEvent("mouseover", { bubbles: true }));
    child.dispatchEvent(new MouseEvent("mouseover", { bubbles: true }));
    expect(onHoverTarget).toHaveBeenCalledTimes(1);
  });

  it("updates preview progress in place without rebuilding the card", () => {
    model.previewTrackPath = "a.mp3";
    model.previewDuration = 100;
    model.previewTime = 25;
    const title = host.querySelector(".tt-title");
    view.refreshPreviewProgress();
    expect(host.querySelector(".tt-title")).toBe(title);
    expect(
      host.querySelector<HTMLElement>(".tt-seek-fill")?.style.width,
    ).toBe("25%");
  });
});
