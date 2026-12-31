// ─── SearchView ─────────────────────────────────────────────
//
// The search palette folded into the left sidebar (never modal, so the map stays
// fully interactive while searching). Focused by `/` or `⌘/Ctrl+F`. It is hybrid:
// metadata text matches are computed locally and merged with server-side AllMusicCaps
// semantic similarity.
//
// Views never mutate the model directly — the controller implements
// `onSearch` / `onFocusResult` / `onHoverTrack` / `onHoverEnd`.

import type { Model } from "../model";
import { debounce } from "../lib/async";
import { findMatchSpans, type MetadataField } from "../lib/track-search";

/** Live-search delay: a burst of keystrokes collapses into one query. */
export const SEARCH_DEBOUNCE_MS = 300;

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
  searched: number;
  totalTracks: number;
  /** Warning shown above the rows (e.g. semantic ranking unavailable). */
  note?: string | null;
}

export class SearchView {
  model: Model;
  $el: HTMLElement;
  private $input: HTMLInputElement;
  private $results: HTMLElement;
  /** A query is in flight; kept across renderResults so the busy row survives. */
  private _busy = false;
  /** True while the query box has keyboard focus (not a modal-open state). */
  private _open = false;
  /** Keyboard-active result rows, in rendered order. */
  private _rows: HTMLElement[] = [];
  private _activeIdx = -1;

  onSearch: ((query: string) => void) | null = null;
  onFocusResult: ((path: string) => void) | null = null;
  onHoverTrack: ((path: string) => void) | null = null;
  onHoverEnd: (() => void) | null = null;
  /** The search box gained focus or the search was cleared. */
  onActiveChange: ((active: boolean) => void) | null = null;
  /** Enter or a result click committed: release focus back to the map. */
  onCommit: (() => void) | null = null;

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

    this.$input.setAttribute("role", "combobox");
    this.$input.setAttribute("aria-autocomplete", "list");
    this.$input.setAttribute("aria-controls", this.$results.id || "search-results");
    this.$input.setAttribute("aria-expanded", "true");

    this.$input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        const active = this._activeIdx >= 0 ? this._rows[this._activeIdx] : null;
        if (active) {
          this._activateResult(active);
          return;
        }
        this._searchDebounced.cancel();
        this.onSearch?.(this.$input.value);
        // Enter commits: release focus to the map, the search stays live as a chip.
        this.onCommit?.();
      } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        if (!this._rows.length) return;
        e.preventDefault();
        const dir = e.key === "ArrowDown" ? 1 : -1;
        const n = this._rows.length;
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
    });
  }

  /** Focus the sidebar query box (``/`` or ``⌘/Ctrl+F``). */
  open(): void {
    this._open = true;
    this.$input.focus();
    this.$input.select();
    this.onActiveChange?.(true);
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

  /** Esc in the box: clear the search and release focus. */
  private _dismiss(): void {
    this._searchDebounced.cancel();
    this.$input.value = "";
    this.onSearch?.("");
    this.onActiveChange?.(false);
    this.close();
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
    this._rows = [];
    this._setActive(-1);
    // Keep the in-flight indicator visible if a newer query is still running.
    this._syncBusyRow();
  }

  showError(message: string): void {
    this.$results.innerHTML = "";
    this._rows = [];
    this._setActive(-1);
    const err = document.createElement("div");
    err.className = "search-error";
    err.textContent = message;
    this.$results.appendChild(err);
    this._syncBusyRow();
  }

  private _setActive(idx: number): void {
    const prev = this._rows[this._activeIdx];
    if (prev) {
      prev.classList.remove("active");
      prev.setAttribute("aria-selected", "false");
    }
    this._activeIdx = idx;
    const row = this._rows[idx];
    if (row) {
      row.classList.add("active");
      row.setAttribute("aria-selected", "true");
      this.$input.setAttribute("aria-activedescendant", row.id);
      row.scrollIntoView?.({ block: "nearest" });
    } else {
      this.$input.removeAttribute("aria-activedescendant");
    }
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

  renderResults(results: SearchResult[], meta: SearchMeta): void {
    // Rebuilding the rows drops the hovered row without firing mouseleave, so
    // clear the canvas hover/preview here instead of letting it linger.
    this.onHoverEnd?.();
    this.$results.innerHTML = "";
    this._rows = [];
    this._activeIdx = -1;
    this.$input.removeAttribute("aria-activedescendant");
    // Re-add the busy row first; a render while a newer query is in flight
    // must not wipe the only "Searching…" feedback.
    this._syncBusyRow();

    if (!results.length) {
      const empty = document.createElement("div");
      empty.className = "search-empty";
      empty.textContent = meta.note || "No matches.";
      this.$results.appendChild(empty);
      return;
    }

    const summary = document.createElement("div");
    summary.className = "search-summary";
    summary.textContent =
      `${results.length} result${results.length === 1 ? "" : "s"}` +
      (meta.totalTracks > 0 ? ` · ${meta.totalTracks} tracks` : "") +
      (meta.searched > 0 ? ` · ${meta.searched} AllMusicCaps-indexed` : "") +
      (meta.note ? ` · ${meta.note}` : "");
    this.$results.appendChild(summary);

    const head = document.createElement("div");
    head.className = "search-results-head";
    const headScore = document.createElement("span");
    headScore.className = "col-score";
    headScore.textContent = "score";
    const headTrack = document.createElement("span");
    headTrack.className = "col-track";
    headTrack.textContent = "track";
    const headSource = document.createElement("span");
    headSource.className = "col-source";
    headSource.textContent = "source";
    head.append(headScore, headTrack, headSource);
    this.$results.appendChild(head);

    const query = this.$input.value.trim();
    const top = Math.max(...results.map((r) => r.score), 1e-6);

    results.forEach((r, i) => {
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
      this._rows.push(row);
      this.$results.appendChild(row);
    });
  }
}
