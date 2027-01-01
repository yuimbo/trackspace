import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Model } from "../model";
import {
  SearchView,
  DEFAULT_SEARCH_MIN_SCORE_PCT,
  SEARCH_DEBOUNCE_MS,
  SEARCH_ROW_HEIGHT,
} from "./search-view";

const views: SearchView[] = [];

function makeView(): { view: SearchView; input: HTMLInputElement } {
  const section = document.createElement("section");
  section.id = "search-panel";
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

  it("reports an empty dismiss on Esc and on empty blur, but not with a term", () => {
    const { view, input } = makeView();
    const onEmptyDismiss = vi.fn();
    view.onEmptyDismiss = onEmptyDismiss;

    view.open();
    input.value = "techno";
    input.dispatchEvent(new FocusEvent("blur"));
    expect(onEmptyDismiss).not.toHaveBeenCalled();

    view.open();
    input.value = "";
    input.dispatchEvent(new FocusEvent("blur"));
    expect(onEmptyDismiss).toHaveBeenCalledTimes(1);

    view.open();
    input.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    expect(onEmptyDismiss).toHaveBeenCalledTimes(2);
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

  it("commits on Enter: searches and releases focus to the map", () => {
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
    view.renderResults([{ path: "a.mp3", score: 0.5 }], { total: 1 });
    const row = document.querySelector<HTMLElement>(".search-result-row")!;
    row.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(onFocusResult).toHaveBeenCalledWith("a.mp3");
    expect(onCommit).toHaveBeenCalledTimes(1);
  });

  it("clears hover when a new results render rebuilds the rows", () => {
    const { view } = makeView();
    const onHoverEnd = vi.fn();
    view.onHoverEnd = onHoverEnd;
    view.renderResults([{ path: "a.mp3", score: 0.5 }], { total: 1 });
    expect(onHoverEnd).toHaveBeenCalledTimes(1);
  });

  it("keeps the busy row across a results render while still searching", () => {
    const { view } = makeView();
    view.setBusy(true);
    expect(view.$el.querySelector(".search-busy")).not.toBeNull();
    view.renderResults([{ path: "a.mp3", score: 0.5 }], { total: 1 });
    expect(view.$el.querySelector(".search-busy")?.textContent).toBe(
      "Searching…",
    );
    view.setBusy(false);
    expect(view.$el.querySelector(".search-busy")).toBeNull();
  });

  it("stays non-modal: Esc outside the input does not clear the search", () => {
    const { view, input } = makeView();
    const onSearch = vi.fn();
    view.onSearch = onSearch;
    view.open();
    input.value = "techno";
    document.body.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
    );
    expect(view.isOpen()).toBe(true);
    expect(input.value).toBe("techno");
    expect(onSearch).not.toHaveBeenCalled();
  });

  it("does not leak Esc from the input to the map", () => {
    const { view, input } = makeView();
    const onSearch = vi.fn();
    const outside = vi.fn();
    view.onSearch = onSearch;
    view.open();
    input.value = "techno";
    document.addEventListener("keydown", outside);
    input.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
    );
    document.removeEventListener("keydown", outside);
    expect(onSearch).toHaveBeenLastCalledWith("");
    expect(outside).not.toHaveBeenCalled();
  });

  it("clears the query box when the live search is cleared", () => {
    const { view, input } = makeView();
    input.value = "techno";
    view.clear();
    expect(input.value).toBe("");
  });

  it("distinguishes text and semantic results in the source column", () => {
    const { view, input } = makeView();
    input.value = "ambient";
    view.renderResults(
      [
        { path: "a.mp3", score: 1, source: "text" },
        { path: "b.mp3", score: 0.6 },
        { path: "c.mp3", score: 0.8, source: "both" },
      ],
      { total: 3 },
    );
    const head = view.$el.querySelector(".search-results-head");
    expect(head?.textContent?.toLowerCase()).toContain("source");
    const rows = [...document.querySelectorAll<HTMLElement>(".search-result-row")];
    expect(
      rows.map((r) => r.querySelector(".search-result-source")?.textContent),
    ).toEqual(["text", "similar", "both"]);
    expect(
      rows[0].querySelector(".search-result-source")?.classList.contains("source-text"),
    ).toBe(true);
    expect(
      rows[1].querySelector(".search-result-source")?.classList.contains("source-semantic"),
    ).toBe(true);
    expect(
      rows[2].querySelector(".search-result-source")?.classList.contains("source-both"),
    ).toBe(true);
  });

  it("highlights matching metadata substrings in result rows", () => {
    const { view, input } = makeView();
    view.model.setAllTracks([
      {
        path: "a.mp3",
        filename: "a.mp3",
        folder: "GENRES/Deep House",
            artist: "The Artist",
        title: "Beyoncé Cabaret",
      },
      {
        path: "b.mp3",
        filename: "b.mp3",
        folder: "GENRES/Deep House",
            artist: "Someone",
        title: "Unrelated",
      },
    ]);
    input.value = "beyonce deep";
    view.renderResults(
      [
        {
          path: "a.mp3",
          score: 1,
          source: "text",
          match: { field: "title", value: "Beyoncé Cabaret" },
        },
        {
          path: "b.mp3",
          score: 0.6,
          source: "text",
          match: { field: "folder", value: "GENRES/Deep House" },
        },
      ],
      { total: 2 },
    );
    const rows = [...document.querySelectorAll<HTMLElement>(".search-result-row")];
    expect(rows.every((r) => r.querySelector("[title]") === null)).toBe(true);
    expect(rows[0].querySelector(".search-result-primary mark")?.textContent).toBe(
      "Beyoncé",
    );
    expect(rows[1].querySelector(".search-result-context mark")?.textContent).toBe(
      "Deep",
    );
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
      { total: 2 },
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

  it("shows only the result count in the summary", () => {
    const { view } = makeView();
    view.renderResults(
      [
        { path: "a.mp3", score: 0.9 },
        { path: "b.mp3", score: 0.5 },
      ],
      { total: 15544 },
    );
    const summary = view.$el.querySelector(".search-summary");
    expect(summary?.textContent).toBe("15544 results");
    expect(summary?.textContent).not.toContain("tracks");
    expect(summary?.textContent).not.toContain("AllMusicCaps");
  });

  it("virtualizes long lists and requests the next page near the end", () => {
    const { view } = makeView();
    const onLoadMore = vi.fn();
    view.onLoadMore = onLoadMore;
    const results = Array.from({ length: 100 }, (_, i) => ({
      path: `track-${i}.mp3`,
      score: 1 - i / 200,
    }));
    view.renderResults(results, { total: 1000 });
    const initialRows = view.$el.querySelectorAll(".search-result-row");
    expect(initialRows.length).toBeGreaterThan(0);
    expect(initialRows.length).toBeLessThan(100);
    expect(onLoadMore).not.toHaveBeenCalled();

    const list = view.$el.querySelector<HTMLElement>("#search-results")!;
    list.scrollTop = 100 * SEARCH_ROW_HEIGHT;
    list.dispatchEvent(new Event("scroll"));
    expect(onLoadMore).toHaveBeenCalledTimes(1);
    const ids = [...view.$el.querySelectorAll(".search-result-row")].map(
      (r) => r.id,
    );
    expect(ids).toContain("search-result-99");
  });

  it("shows the current folder in the scope control and emits scope changes", () => {
    const { view } = makeView();
    view.model.folder = "GENRES/Deep House";
    view.syncFolderScope();
    const path = view.$el.querySelector(".search-scope-path");
    expect(path?.textContent).toBe("GENRES/Deep House");
    const toggle = view.$el.querySelector<HTMLInputElement>(".search-scope-toggle")!;
    expect(toggle.checked).toBe(false);
    expect(toggle.getAttribute("aria-label")).toContain("GENRES/Deep House");

    const onScopeChange = vi.fn();
    view.onScopeChange = onScopeChange;
    toggle.checked = true;
    toggle.dispatchEvent(new Event("change"));
    expect(onScopeChange).toHaveBeenCalledWith(true);

    view.model.folder = "";
    view.syncFolderScope();
    expect(path?.textContent).toBe("Library root");
  });

  it("updates the minimum-score readout and emits the ratio", () => {
    const { view } = makeView();
    const range = view.$el.querySelector<HTMLInputElement>(".search-threshold-range")!;
    expect(range.value).toBe(String(DEFAULT_SEARCH_MIN_SCORE_PCT));
    expect(range.getAttribute("aria-label")).toContain("Minimum result score");
    const value = view.$el.querySelector(".search-threshold-value");
    expect(value?.textContent).toBe("80%");

    const onMinScoreChange = vi.fn();
    view.onMinScoreChange = onMinScoreChange;
    range.value = "55";
    range.dispatchEvent(new Event("input"));
    expect(value?.textContent).toBe("55%");
    expect(onMinScoreChange).toHaveBeenCalledWith(0.55);
  });

  it("offers a select-all action only while results are listed", () => {
    const { view } = makeView();
    const onSelectAll = vi.fn();
    view.onSelectAll = onSelectAll;
    const button = view.$el.querySelector<HTMLButtonElement>(".search-select-all")!;
    expect(button.disabled).toBe(true);

    view.renderResults([{ path: "a.mp3", score: 0.9 }], { total: 1 });
    expect(button.disabled).toBe(false);
    button.click();
    expect(onSelectAll).toHaveBeenCalledTimes(1);

    view.clear();
    expect(button.disabled).toBe(true);
  });

});
