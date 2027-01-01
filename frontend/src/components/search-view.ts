// ─── SearchView ─────────────────────────────────────────────
//
// The search palette folded into the left sidebar (never modal, so the map stays
// fully interactive while searching). Focused by `/` or `⌘/Ctrl+F`. It is hybrid:
// metadata text matches are computed locally and merged with server-side AllMusicCaps
// semantic similarity.
//
// The result list is virtualised: only the rows inside the scroll viewport are in
// the DOM, and nearing the end asks the coordinator to load the next page.
//
// Views never mutate the model directly — the controller implements
// `onSearch` / `onFocusResult` / `onHoverTrack` / `onHoverEnd`.

import type { Model } from "../model";
import { debounce } from "../lib/async";
import { displayFolderPath } from "../lib/path-presenter";
import { findMatchSpans, type MetadataField } from "../lib/track-search";

/** Live-search delay: a burst of keystrokes collapses into one query. */
export const SEARCH_DEBOUNCE_MS = 300;
/** Default minimum score, as a percentage of the best match's score. */
export const DEFAULT_SEARCH_MIN_SCORE_PCT = 80;
/** Fixed virtual-list row height, in CSS pixels (matches `.search-result-row`). */
export const SEARCH_ROW_HEIGHT = 44;
/** Extra rows rendered above and below the viewport. */
const VIRTUAL_OVERSCAN = 6;
/** Rows from the end of the loaded list that trigger the next page request. */
const LOAD_MORE_AHEAD = 12;
/** Fallback viewport height in rows when the panel is hidden/unmeasured. */
const FALLBACK_VIEWPORT_ROWS = 24;

export interface SearchResult {
  path: string;
  score: number;
  /**
   * Best-matching AllMusicCaps segment centre as a fraction of the track duration, or
   * ``null`` for a pooled-only hit. The hover preview seeks here.
   */
  section?: number | null;
  /** How the hit was found: metadata text, semantic similarity, or both. */
  source?: "text" | "semantic" | "both";
  /** Metadata field that matched, for text hits. */
  match?: { field: MetadataField; value: string };
}

export interface SearchMeta {
  /** Total number of ranked results across all pages. */
  total: number;
  /** Warning shown above the rows (e.g. semantic ranking unavailable). */
  note?: string | null;
}

export class SearchView {
  model: Model;
  $el: HTMLElement;
  private $input: HTMLInputElement;
  private $results: HTMLElement;
  private $summary: HTMLElement;
  private $head: HTMLElement;
  private $scopeToggle: HTMLInputElement;
  private $scopePath: HTMLElement;
  private $minScore: HTMLInputElement;
  private $minScoreValue: HTMLElement;
  private $resultsBar: HTMLElement;
  private $selectAll: HTMLButtonElement;
  /** A query is in flight; kept across renderResults so the busy row survives. */
  private _busy = false;
  /** True while the query box has keyboard focus (not a modal-open state). */
  private _open = false;
  /** Logical result index of the keyboard-active row (-1 = none). */
  private _activeIdx = -1;
  /** All loaded result rows, in ranked order. */
  private _results: SearchResult[] = [];
  private _query = "";
  private _$virtual: HTMLElement | null = null;
  private _rowByIndex = new Map<number, HTMLElement>();
  private _rangeStart = -1;
  private _rangeEnd = -1;

  onSearch: ((query: string) => void) | null = null;
  onFocusResult: ((path: string) => void) | null = null;
  onHoverTrack: ((path: string) => void) | null = null;
  onHoverEnd: (() => void) | null = null;
  /** The search box gained focus or the search was cleared. */
  onActiveChange: ((active: boolean) => void) | null = null;
  /** Enter or a result click committed: release focus back to the map. */
  onCommit: (() => void) | null = null;
  /** Esc or blur left the box empty: the Search tab can return to its origin. */
  onEmptyDismiss: (() => void) | null = null;
  /** Scrolled near the end of the loaded results: fetch the next page. */
  onLoadMore: (() => void) | null = null;
  /** The "current folder only" scope checkbox flipped. */
  onScopeChange: ((enabled: boolean) => void) | null = null;
  /** The minimum-score slider moved (ratio of the best match, 0–1). */
  onMinScoreChange: ((ratio: number) => void) | null = null;
  /** "Select all" pressed: select every currently visible result track. */
  onSelectAll: (() => void) | null = null;

  /** Pending live-search timer, so a keystroke burst collapses into one query. */
  private _searchDebounced = debounce(
    () => this.onSearch?.(this.$input.value),
    SEARCH_DEBOUNCE_MS,
  );

  constructor(model: Model, section: HTMLElement) {
    this.model = model;
    this.$el = section;
    this.$input = section.querySelector("#search-input") as HTMLInputElement;
    this.$results = section.querySelector("#search-results") as HTMLElement;

    // Compact search controls (folder scope + minimum-score band) sit between
    // the query box and the results, built here like the summary/head rows so
    // the view stays self-contained and testable in a minimal DOM fixture.
    const controls = document.createElement("div");
    controls.className = "search-controls";

    const scopeLabel = document.createElement("label");
    scopeLabel.className = "search-scope";
    scopeLabel.title = "Restrict search to the current folder";
    this.$scopeToggle = document.createElement("input");
    this.$scopeToggle.type = "checkbox";
    this.$scopeToggle.id = "search-folder-scope";
    this.$scopeToggle.className = "search-scope-toggle";
    const scopeText = document.createElement("span");
    scopeText.className = "search-scope-label";
    scopeText.textContent = "Folder";
    this.$scopePath = document.createElement("span");
    this.$scopePath.className = "search-scope-path";
    scopeLabel.append(this.$scopeToggle, scopeText, this.$scopePath);
    this.$scopeToggle.addEventListener("change", () => {
      this.onScopeChange?.(this.$scopeToggle.checked);
    });

    const thresholdLabel = document.createElement("label");
    thresholdLabel.className = "search-threshold";
    thresholdLabel.title = "Hide results scoring below this share of the best match";
    const thresholdText = document.createElement("span");
    thresholdText.className = "search-threshold-label";
    thresholdText.textContent = "Min score";
    this.$minScore = document.createElement("input");
    this.$minScore.type = "range";
    this.$minScore.id = "search-min-score";
    this.$minScore.className = "search-threshold-range";
    this.$minScore.min = "0";
    this.$minScore.max = "100";
    this.$minScore.step = "5";
    this.$minScore.value = String(DEFAULT_SEARCH_MIN_SCORE_PCT);
    this.$minScore.setAttribute(
      "aria-label",
      "Minimum result score as a percentage of the top result",
    );
    this.$minScoreValue = document.createElement("span");
    this.$minScoreValue.className = "search-threshold-value";
    this.$minScoreValue.textContent = `${DEFAULT_SEARCH_MIN_SCORE_PCT}%`;
    this.$minScore.addEventListener("input", () => {
      const pct = Number(this.$minScore.value);
      this.$minScoreValue.textContent = `${pct}%`;
      this.onMinScoreChange?.(pct / 100);
    });
    thresholdLabel.append(thresholdText, this.$minScore, this.$minScoreValue);
    controls.append(scopeLabel, thresholdLabel);

    this.$resultsBar = document.createElement("div");
    this.$resultsBar.className = "search-results-bar";
    this.$resultsBar.hidden = true;
    this.$summary = document.createElement("span");
    this.$summary.className = "search-summary";
    this.$summary.hidden = true;
    this.$selectAll = document.createElement("button");
    this.$selectAll.type = "button";
    this.$selectAll.className = "search-select-all";
    this.$selectAll.textContent = "Select all";
    this.$selectAll.title = "Select every visible search result";
    this.$selectAll.setAttribute("aria-label", "Select all visible search results");
    this.$selectAll.disabled = true;
    this.$selectAll.addEventListener("click", () => this.onSelectAll?.());
    this.$resultsBar.append(this.$summary, this.$selectAll);

    this.$head = document.createElement("div");
    this.$head.className = "search-results-head";
    this.$head.hidden = true;
    const headScore = document.createElement("span");
    headScore.className = "col-score";
    headScore.textContent = "score";
    const headTrack = document.createElement("span");
    headTrack.className = "col-track";
    headTrack.textContent = "track";
    const headSource = document.createElement("span");
    headSource.className = "col-source";
    headSource.textContent = "source";
    this.$head.append(headScore, headTrack, headSource);
    section.insertBefore(controls, this.$results);
    section.insertBefore(this.$resultsBar, this.$results);
    section.insertBefore(this.$head, this.$results);
    this.syncFolderScope();

    this.$input.setAttribute("role", "combobox");
    this.$input.setAttribute("aria-autocomplete", "list");
    this.$input.setAttribute("aria-controls", this.$results.id || "search-results");
    this.$input.setAttribute("aria-expanded", "true");

    this.$input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        const active =
          this._activeIdx >= 0
            ? this._rowByIndex.get(this._activeIdx) ?? null
            : null;
        if (active) {
          this._activateResult(active);
          return;
        }
        this._searchDebounced.cancel();
        this.onSearch?.(this.$input.value);
        // Enter commits: release focus to the map, the search stays live as a chip.
        this.onCommit?.();
      } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        const n = this._results.length;
        if (!n) return;
        e.preventDefault();
        const dir = e.key === "ArrowDown" ? 1 : -1;
        this._setActive(
          this._activeIdx < 0
            ? dir === 1 ? 0 : n - 1
            : (this._activeIdx + dir + n) % n,
        );
      } else if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        this._dismiss();
      }
    });
    // Search while typing: the box no longer waits for Enter.
    this.$input.addEventListener("input", () => {
      this._searchDebounced.cancel();
      if (!this.$input.value.trim()) {
        this.onSearch?.("");
        return;
      }
      this._searchDebounced();
    });
    this.$input.addEventListener("focus", () => {
      this._open = true;
    });
    this.$input.addEventListener("blur", () => {
      this._open = false;
      if (!this.$input.value.trim()) this.onEmptyDismiss?.();
    });
    this.$results.addEventListener("scroll", () => {
      if (!this._results.length) return;
      this._renderWindow();
      this._maybeLoadMore();
    });
    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(() => this._renderWindow()).observe(this.$results);
    }
  }

  /** Focus the sidebar query box (``/`` or ``⌘/Ctrl+F``). */
  open(): void {
    this._open = true;
    this.syncFolderScope();
    this.$input.focus();
    this.$input.select();
    this.onActiveChange?.(true);
    this._renderWindow();
  }

  /** Release focus to the map, leaving the live search active in the sidebar. */
  close(): void {
    this._open = false;
    this.$input.blur();
    this._setActive(-1);
  }

  /** True while the query box has focus. */
  isOpen(): boolean {
    return this._open;
  }

  /** Focus the query box (``/`` or ``⌘/Ctrl+F`` hotkey). */
  focusInput(): void {
    this.open();
  }

  /** Mirror the active folder (``model.folder``) onto the scope control. */
  syncFolderScope(): void {
    const folder = this.model.folder ?? "";
    const label = displayFolderPath(folder);
    this.$scopePath.textContent = label;
    this.$scopePath.title = folder
      ? `Search only in ${label}`
      : "Search the whole library";
    this.$scopeToggle.setAttribute(
      "aria-label",
      `Limit search to current folder: ${label}`,
    );
  }

  /** Esc in the box: clear the search and release focus. */
  private _dismiss(): void {
    this._searchDebounced.cancel();
    this.$input.value = "";
    this.onSearch?.("");
    this.onActiveChange?.(false);
    const focused = document.activeElement === this.$input;
    this.close();
    // Blur handles the focused case; only fire directly when the box wasn't focused.
    if (!focused) this.onEmptyDismiss?.();
  }

  /**
   * Run a query that did not come from typing (a Describe-tab term click).
   *
   * The sidebar box is filled and focused, so the applied query is visible and
   * the canvas highlights the matches.
   */
  setQuery(query: string): void {
    this._searchDebounced.cancel();
    this.$input.value = query;
    this.open();
    this.onSearch?.(query);
  }

  /** Ensure the "Searching…" row matches *_busy* without disturbing results. */
  private _syncBusyRow(): void {
    const note = this.$results.querySelector(".search-busy");
    if (this._busy && !note) {
      const el = document.createElement("div");
      el.className = "search-busy";
      el.textContent = "Searching…";
      this.$results.prepend(el);
    } else if (!this._busy && note) {
      note.remove();
    }
  }

  setBusy(busy: boolean): void {
    // The input stays editable: live search means the user keeps typing while a
    // query is in flight, and disabling/blurring it would drop the search-active
    // state (and hide the canvas field) mid-request. The coordinator drops a
    // response superseded by a newer query.
    this._busy = busy;
    this.$el.classList.toggle("searching", busy);
    // A visible "Searching…" row, so a click on a Describe term shows it is
    // working even before the ranked list arrives.
    this._syncBusyRow();
  }

  clear(): void {
    this.$input.value = "";
    this.$results.innerHTML = "";
    this._results = [];
    this._query = "";
    this._setActive(-1);
    this._$virtual = null;
    this._rowByIndex.clear();
    this._rangeStart = -1;
    this._rangeEnd = -1;
    this.$summary.hidden = true;
    this.$summary.textContent = "";
    this.$resultsBar.hidden = true;
    this.$selectAll.disabled = true;
    this.$head.hidden = true;
    // Keep the in-flight indicator visible if a newer query is still running.
    this._syncBusyRow();
  }

  showError(message: string): void {
    this.$results.innerHTML = "";
    this._results = [];
    this._query = "";
    this._setActive(-1);
    this._$virtual = null;
    this._rowByIndex.clear();
    this._rangeStart = -1;
    this._rangeEnd = -1;
    this.$summary.hidden = true;
    this.$summary.textContent = "";
    this.$resultsBar.hidden = true;
    this.$selectAll.disabled = true;
    this.$head.hidden = true;
    const err = document.createElement("div");
    err.className = "search-error";
    err.textContent = message;
    this.$results.appendChild(err);
    this._syncBusyRow();
  }

  private _setActive(idx: number): void {
    const prev = this._rowByIndex.get(this._activeIdx);
    if (prev) {
      prev.classList.remove("active");
      prev.setAttribute("aria-selected", "false");
    }
    const n = this._results.length;
    this._activeIdx = idx >= 0 && idx < n ? idx : -1;
    if (this._activeIdx >= 0) {
      const vh =
        this.$results.clientHeight || SEARCH_ROW_HEIGHT * FALLBACK_VIEWPORT_ROWS;
      const top = this._activeIdx * SEARCH_ROW_HEIGHT;
      const bottom = top + SEARCH_ROW_HEIGHT;
      if (top < this.$results.scrollTop) {
        this.$results.scrollTop = top;
      } else if (bottom > this.$results.scrollTop + vh) {
        this.$results.scrollTop = bottom - vh;
      }
      this._renderWindow();
      const row = this._rowByIndex.get(this._activeIdx);
      if (row) {
        row.classList.add("active");
        row.setAttribute("aria-selected", "true");
        this.$input.setAttribute("aria-activedescendant", row.id);
        return;
      }
    }
    this.$input.removeAttribute("aria-activedescendant");
  }

  /** Focus a result row: select+fit it and commit (close) the popup. */
  private _activateResult(row: HTMLElement): void {
    const path = row.dataset.path;
    if (!path) return;
    this.onFocusResult?.(path);
    this.onCommit?.();
  }

  /** Append *text* to *parent*, wrapping query-matched substrings in `<mark>`. */
  private _appendHighlighted(
    parent: HTMLElement,
    text: string,
    query: string,
  ): void {
    const spans = query ? findMatchSpans(text, query) : [];
    if (!spans.length) {
      parent.appendChild(document.createTextNode(text));
      return;
    }
    let pos = 0;
    for (const [start, end] of spans) {
      if (start > pos) parent.appendChild(document.createTextNode(text.slice(pos, start)));
      const mark = document.createElement("mark");
      mark.className = "search-result-mark";
      mark.textContent = text.slice(start, end);
      parent.appendChild(mark);
      pos = end;
    }
    if (pos < text.length) parent.appendChild(document.createTextNode(text.slice(pos)));
  }

  renderResults(
    results: SearchResult[],
    meta: SearchMeta,
    append = false,
  ): void {
    // Rebuilding the rows drops the hovered row without firing mouseleave, so
    // clear the canvas hover/preview here instead of letting it linger.
    this.onHoverEnd?.();
    this._results = results;
    this._query = this.$input.value.trim();
    if (!append) {
      this._setActive(-1);
      this._activeIdx = -1;
      this.$results.scrollTop = 0;
      this._rangeStart = -1;
      this._rangeEnd = -1;
    }

    if (!results.length) {
      this.$results.innerHTML = "";
      this._$virtual = null;
      this._rowByIndex.clear();
      this._rangeStart = -1;
      this._rangeEnd = -1;
      this.$summary.hidden = true;
      this.$summary.textContent = "";
      this.$resultsBar.hidden = true;
      this.$selectAll.disabled = true;
      this.$head.hidden = true;
      const empty = document.createElement("div");
      empty.className = "search-empty";
      empty.textContent = meta.note || "No matches.";
      this.$results.appendChild(empty);
      this._syncBusyRow();
      return;
    }

    this.$summary.hidden = false;
    this.$summary.textContent = `${meta.total} result${meta.total === 1 ? "" : "s"}`;
    this.$resultsBar.hidden = false;
    this.$selectAll.disabled = false;
    this.$head.hidden = false;
    this._rangeStart = -1;
    this._rangeEnd = -1;
    this.$results.querySelector(".search-empty")?.remove();
    this.$results.querySelector(".search-error")?.remove();

    if (!this._$virtual || !this._$virtual.isConnected) {
      const list = document.createElement("div");
      list.className = "search-virtual-list";
      this.$results.appendChild(list);
      this._$virtual = list;
    }
    this._$virtual.style.height = `${results.length * SEARCH_ROW_HEIGHT}px`;
    this._renderWindow();
    this._syncBusyRow();
    this._maybeLoadMore();
  }

  /** Render only the rows intersecting the scroll viewport. */
  private _renderWindow(): void {
    const list = this._$virtual;
    if (!list) return;
    const n = this._results.length;
    if (!n) return;
    const scrollTop = this.$results.scrollTop || 0;
    const viewport =
      this.$results.clientHeight || SEARCH_ROW_HEIGHT * FALLBACK_VIEWPORT_ROWS;
    const first = Math.max(
      0,
      Math.floor(scrollTop / SEARCH_ROW_HEIGHT) - VIRTUAL_OVERSCAN,
    );
    const last = Math.min(
      n,
      Math.ceil((scrollTop + viewport) / SEARCH_ROW_HEIGHT) + VIRTUAL_OVERSCAN,
    );
    if (
      first === this._rangeStart &&
      last === this._rangeEnd &&
      list.childElementCount > 0
    ) {
      return;
    }
    this._rangeStart = first;
    this._rangeEnd = last;
    list.innerHTML = "";
    this._rowByIndex.clear();
    const top = Math.max(...this._results.map((r) => r.score), 1e-6);
    for (let i = first; i < last; i++) {
      const row = this._createRow(this._results[i], i, this._query, top);
      row.style.position = "absolute";
      row.style.left = "0";
      row.style.right = "0";
      row.style.top = `${i * SEARCH_ROW_HEIGHT}px`;
      row.style.height = `${SEARCH_ROW_HEIGHT}px`;
      list.appendChild(row);
      this._rowByIndex.set(i, row);
    }
    const active = this._rowByIndex.get(this._activeIdx);
    if (active) {
      active.classList.add("active");
      active.setAttribute("aria-selected", "true");
      this.$input.setAttribute("aria-activedescendant", active.id);
    }
  }

  /** Build one result row element from *r* at logical index *i*. */
  private _createRow(
    r: SearchResult,
    i: number,
    query: string,
    top: number,
  ): HTMLElement {
    const t = this.model.trackByPath(r.path);
    const row = document.createElement("div");
    row.className = "search-result-row";
    row.id = `search-result-${i}`;
    row.dataset.path = r.path;
    row.setAttribute("role", "option");
    row.setAttribute("aria-selected", "false");
    const source = r.source ?? "semantic";

    const bar = document.createElement("div");
    bar.className = "search-score-bar";
    const fill = document.createElement("div");
    fill.className = "search-score-fill";
    fill.style.width = `${Math.max(2, Math.round((r.score / top) * 100))}%`;
    bar.appendChild(fill);
    row.appendChild(bar);

    const label = document.createElement("div");
    label.className = "search-result-label";
    const primaryText = (t?.title || t?.filename) ?? r.path;
    const primaryField = t?.title ? "title" : "filename";
    const primary = document.createElement("span");
    primary.className = "search-result-primary";
    this._appendHighlighted(primary, primaryText, query);
    label.appendChild(primary);
    if (t?.artist) {
      const secondary = document.createElement("span");
      secondary.className = "search-result-secondary";
      this._appendHighlighted(secondary, t.artist, query);
      label.appendChild(secondary);
    }
    if (
      r.match &&
      r.match.field !== primaryField &&
      r.match.field !== "artist"
    ) {
      const context = document.createElement("span");
      context.className = "search-result-context";
      const field = document.createElement("span");
      field.className = "search-result-context-field";
      field.textContent = `${r.match.field}: `;
      context.appendChild(field);
      this._appendHighlighted(context, r.match.value, query);
      label.appendChild(context);
    }
    row.appendChild(label);

    const sourceEl = document.createElement("span");
    sourceEl.className = `search-result-source source-${source}`;
    sourceEl.textContent =
      source === "both" ? "both" : source === "text" ? "text" : "similar";
    row.appendChild(sourceEl);

    row.addEventListener("mouseenter", () => this.onHoverTrack?.(r.path));
    row.addEventListener("mouseleave", () => this.onHoverEnd?.());
    row.addEventListener("click", () => {
      this.onFocusResult?.(r.path);
      // A result click commits: close the popup, keep the search as a chip.
      this.onCommit?.();
    });
    return row;
  }

  /** Ask for the next page when the rendered window nears the loaded end. */
  private _maybeLoadMore(): void {
    if (!this.onLoadMore) return;
    const n = this._results.length;
    if (!n) return;
    if (this._rangeEnd >= n - LOAD_MORE_AHEAD) this.onLoadMore();
  }
}
