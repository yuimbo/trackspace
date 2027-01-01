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
    expect(host.querySelector(".tt-genres")).not.toBeNull();
    expect(host.querySelector("[data-inspect-proximity]")).not.toBeNull();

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
    expect(host.querySelector("[data-inspect-proximity]")).not.toBeNull();
    expect(host.querySelector(".tt-describe-row")?.textContent).toBe(
      "a techno track",
    );
  });

  it("adds, removes and searches custom describe phrases", () => {
    const onAdd = vi.fn();
    const onRemove = vi.fn();
    const onTerm = vi.fn();
    view.onDescribePhraseAdd = onAdd;
    view.onDescribePhraseRemove = onRemove;
    view.onSearchTerm = onTerm;

    const input = host.querySelector<HTMLInputElement>(
      "[data-describe-phrase-input]",
    )!;
    input.value = "  mysig låt ";
    host.querySelector<HTMLElement>("[data-describe-phrase-add]")!.click();
    expect(onAdd).toHaveBeenCalledWith("mysig låt");
    expect(input.value).toBe("");

    input.value = "mörk rave";
    input.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
    );
    expect(onAdd).toHaveBeenLastCalledWith("mörk rave");

    model.describePhrases = ["mysig låt"];
    view.render();
    host.querySelector<HTMLElement>(".tt-describe-phrase-text")!.click();
    expect(onTerm).toHaveBeenCalledWith("mysig låt");
    host.querySelector<HTMLElement>("[data-describe-phrase-remove]")!.click();
    expect(onRemove).toHaveBeenCalledWith("mysig låt");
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

  it("updates the proximity readout live and delegates the slider value", () => {
    const onAction = vi.fn();
    view.onInspectAction = onAction;
    const range = host.querySelector<HTMLInputElement>(
      "[data-inspect-proximity]",
    )!;
    range.value = "40";
    range.dispatchEvent(new Event("input", { bubbles: true }));
    expect(
      host.querySelector("[data-inspect-proximity-value]")?.textContent,
    ).toBe("40%");
    expect(onAction).toHaveBeenCalledWith("proximity", "a.mp3", 40);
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

  it("keeps the proximity slider and exposes the tunable k control", () => {
    expect(host.querySelector("[data-inspect-proximity]")).not.toBeNull();
    expect(host.querySelector(".tt-similar-btn")).toBeNull();
    const k = host.querySelector<HTMLInputElement>("[data-inspect-k]")!;
    expect(k).not.toBeNull();
    expect(k.value).toBe("5");
  });

  it("delegates the k control change and result jump clicks", () => {
    const onAction = vi.fn();
    view.onInspectAction = onAction;
    view.setInspect({
      busy: false,
      mode: "near",
      results: [{ path: "b.mp3", score: 0.81 }],
    });
    const k = host.querySelector<HTMLInputElement>("[data-inspect-k]")!;
    k.value = "9";
    k.dispatchEvent(new Event("change", { bubbles: true }));
    expect(onAction).toHaveBeenCalledWith("set-k", "a.mp3", 9);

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
