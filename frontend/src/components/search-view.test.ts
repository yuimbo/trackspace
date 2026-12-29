import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Model } from "../model";
import { SearchView, SEARCH_DEBOUNCE_MS } from "./search-view";

const views: SearchView[] = [];

function makeView(): { view: SearchView; input: HTMLInputElement } {
  const section = document.createElement("section");
  section.className = "search-modal hidden";
  section.innerHTML =
    '<input id="search-input" type="search" /><div id="search-results"></div>';
  document.body.appendChild(section);
  const view = new SearchView(new Model(), section);
  views.push(view);
  return {
    view,
    input: section.querySelector("#search-input") as HTMLInputElement,
  };
}

describe("SearchView live search", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => {
    vi.useRealTimers();
    for (const v of views.splice(0)) v.close();
    document.body.innerHTML = "";
  });

  it("searches while typing, not only on Enter", () => {
    const { view, input } = makeView();
    const onSearch = vi.fn();
    view.onSearch = onSearch;
    input.value = "tec";
    input.dispatchEvent(new Event("input"));
    expect(onSearch).not.toHaveBeenCalled();
    vi.advanceTimersByTime(SEARCH_DEBOUNCE_MS);
    expect(onSearch).toHaveBeenCalledWith("tec");
  });

  it("collapses a keystroke burst into one query", () => {
    const { view, input } = makeView();
    const onSearch = vi.fn();
    view.onSearch = onSearch;
    for (const value of ["t", "te", "tec", "tech"]) {
      input.value = value;
      input.dispatchEvent(new Event("input"));
      vi.advanceTimersByTime(50);
    }
    vi.advanceTimersByTime(SEARCH_DEBOUNCE_MS);
    expect(onSearch).toHaveBeenCalledTimes(1);
    expect(onSearch).toHaveBeenCalledWith("tech");
  });

  it("clears at once when the box is emptied", () => {
    const { view, input } = makeView();
    const onSearch = vi.fn();
    view.onSearch = onSearch;
    input.value = "x";
    input.dispatchEvent(new Event("input"));
    input.value = "";
    input.dispatchEvent(new Event("input"));
    expect(onSearch).toHaveBeenCalledWith("");
  });

  it("searches at once on Enter", () => {
    const { view, input } = makeView();
    const onSearch = vi.fn();
    view.onSearch = onSearch;
    input.value = "techno";
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter" }));
    expect(onSearch).toHaveBeenCalledWith("techno");
  });

  it("reports active when the popup opens and clears it on Esc", () => {
    const { view, input } = makeView();
    const onActiveChange = vi.fn();
    view.onActiveChange = onActiveChange;
    view.open();
    expect(onActiveChange).toHaveBeenLastCalledWith(true);
    input.value = "techno";
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    expect(onActiveChange).toHaveBeenLastCalledWith(false);
  });

  it("opens the popup and closes it on Esc, clearing the query", () => {
    const { view, input } = makeView();
    const onSearch = vi.fn();
    view.onSearch = onSearch;
    view.open();
    expect(view.isOpen()).toBe(true);
    input.value = "techno";
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    expect(input.value).toBe("");
    expect(onSearch).toHaveBeenLastCalledWith("");
    expect(view.isOpen()).toBe(false);
  });

  it("commits on Enter: searches and asks the popup to close", () => {
    const { view, input } = makeView();
    const onSearch = vi.fn();
    const onCommit = vi.fn();
    view.onSearch = onSearch;
    view.onCommit = onCommit;
    input.value = "techno";
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter" }));
    expect(onSearch).toHaveBeenCalledWith("techno");
    expect(onCommit).toHaveBeenCalledTimes(1);
  });

  it("commits when a result row is clicked", () => {
    const { view } = makeView();
    const onFocusResult = vi.fn();
    const onCommit = vi.fn();
    view.onFocusResult = onFocusResult;
    view.onCommit = onCommit;
    view.renderResults([{ path: "a.mp3", score: 0.5 }], {
      searched: 1,
      totalTracks: 1,
    });
    const row = document.querySelector<HTMLElement>(".search-result-row")!;
    row.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(onFocusResult).toHaveBeenCalledWith("a.mp3");
    expect(onCommit).toHaveBeenCalledTimes(1);
  });

  it("closes without clearing when the backdrop is clicked", () => {
    const { view } = makeView();
    const onCommit = vi.fn();
    view.onCommit = onCommit;
    view.open();
    view.$el.dispatchEvent(new MouseEvent("mousedown", { bubbles: true }));
    expect(onCommit).toHaveBeenCalledTimes(1);
  });

  it("keeps the busy row across a results render while still searching", () => {
    const { view } = makeView();
    view.setBusy(true);
    expect(view.$el.querySelector(".search-busy")).not.toBeNull();
    view.renderResults([{ path: "a.mp3", score: 0.5 }], {
      searched: 1,
      totalTracks: 1,
    });
    expect(view.$el.querySelector(".search-busy")?.textContent).toBe(
      "Searching…",
    );
    view.setBusy(false);
    expect(view.$el.querySelector(".search-busy")).toBeNull();
  });

  it("dismisses on document capture Esc even when focus left the input", () => {
    const { view, input } = makeView();
    const onActiveChange = vi.fn();
    const onSearch = vi.fn();
    const outside = vi.fn();
    view.onActiveChange = onActiveChange;
    view.onSearch = onSearch;
    view.open();
    input.value = "techno";
    // Another bubble-phase listener must not see Esc when the popup closes.
    document.addEventListener("keydown", outside);
    document.body.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
    );
    document.removeEventListener("keydown", outside);
    expect(view.isOpen()).toBe(false);
    expect(input.value).toBe("");
    expect(onSearch).toHaveBeenLastCalledWith("");
    expect(onActiveChange).toHaveBeenLastCalledWith(false);
    expect(outside).not.toHaveBeenCalled();
  });

  it("moves through results with arrows and commits the active one on Enter", () => {
    const { view, input } = makeView();
    const onFocusResult = vi.fn();
    const onCommit = vi.fn();
    view.onFocusResult = onFocusResult;
    view.onCommit = onCommit;
    view.open();
    view.renderResults(
      [
        { path: "a.mp3", score: 0.9 },
        { path: "b.mp3", score: 0.5 },
      ],
      { searched: 2, totalTracks: 2 },
    );
    const rows = [...document.querySelectorAll<HTMLElement>(".search-result-row")];
    expect(rows.every((r) => r.getAttribute("aria-selected") === "false")).toBe(
      true,
    );

    input.dispatchEvent(
      new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }),
    );
    expect(input.getAttribute("aria-activedescendant")).toBe(rows[0].id);
    expect(rows[0].getAttribute("aria-selected")).toBe("true");

    input.dispatchEvent(
      new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }),
    );
    expect(rows[0].getAttribute("aria-selected")).toBe("false");
    expect(rows[1].getAttribute("aria-selected")).toBe("true");

    input.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
    );
    expect(onFocusResult).toHaveBeenCalledWith("b.mp3");
    expect(onCommit).toHaveBeenCalledTimes(1);
  });
});
