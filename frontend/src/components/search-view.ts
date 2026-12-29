// ─── SearchView ─────────────────────────────────────────────
//
// The search popup: a query box plus a ranked result list, opened over the map
// by `/` or `⌘/Ctrl+F`. The query is encoded server-side with CLAP's text tower
// and matched against the cached audio embeddings.
//
// Views never mutate the model directly — the controller implements
// `onSearch` / `onFocusResult` / `onHoverTrack` / `onHoverEnd`.

import type { Model } from "../model";
import { debounce } from "../lib/async";

/** Live-search delay: a burst of keystrokes collapses into one query. */
export const SEARCH_DEBOUNCE_MS = 300;

export interface SearchResult {
  path: string;
  score: number;
  /**
   * Best-matching CLAP segment centre as a fraction of the track duration, or
   * ``null`` for a pooled-only hit. The hover preview seeks here.
   */
  section?: number | null;
}

export interface SearchMeta {
  searched: number;
  totalTracks: number;
}

export class SearchView {
  model: Model;
  $el: HTMLElement;
  private $input: HTMLInputElement;
  private $results: HTMLElement;
  /** A query is in flight; kept across renderResults so the busy row survives. */
  private _busy = false;
  /** Keyboard-active result rows, in rendered order. */
  private _rows: HTMLElement[] = [];
  private _activeIdx = -1;

  onSearch: ((query: string) => void) | null = null;
  onFocusResult: ((path: string) => void) | null = null;
  onHoverTrack: ((path: string) => void) | null = null;
  onHoverEnd: (() => void) | null = null;
  /** The search became active (popup opened) or was cleared. */
  onActiveChange: ((active: boolean) => void) | null = null;
  /** The popup should close (Enter, a result click, or a backdrop click). */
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
        // Enter commits: the popup closes, the search stays live as a chip.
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
    // A click on the dimmed backdrop closes the popup without clearing.
    this.$el.addEventListener("mousedown", (e) => {
      if (e.target === this.$el) this.onCommit?.();
    });
    // Document-level capture Esc closes the popup even when focus moved off the
    // query box (e.g. onto a result row) and stops it reaching the canvas.
    document.addEventListener(
      "keydown",
      (e) => {
        if (e.key !== "Escape" || !this.isOpen()) return;
        e.preventDefault();
        e.stopImmediatePropagation();
        this._dismiss();
      },
      true,
    );
  }

  /** Open the centered popup and focus the query box (``/`` or ``⌘/Ctrl+F``). */
  open(): void {
    this.$el.classList.remove("hidden");
    this.$input.focus();
    this.$input.select();
    this.onActiveChange?.(true);
  }

  /** Close the popup, leaving the live search active as a chip. */
  close(): void {
    this.$el.classList.add("hidden");
    this.$input.blur();
    this._setActive(-1);
  }

  /** True while the popup is shown (Esc closes it before it pops a modifier). */
  isOpen(): boolean {
    return !this.$el.classList.contains("hidden");
  }

  /** Focus the query box (``/`` or ``⌘/Ctrl+F`` hotkey). */
  focusInput(): void {
    this.open();
  }

  /** Esc in the box: clear the search and close the popup. */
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
   * The popup opens and the box is filled, so the applied query is visible and
   * the canvas shows the search field.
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

  renderResults(results: SearchResult[], meta: SearchMeta): void {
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
      empty.textContent =
        meta.searched === 0
          ? "No CLAP embeddings yet — analyse the library first."
          : "No matches.";
      this.$results.appendChild(empty);
      return;
    }

    const summary = document.createElement("div");
    summary.className = "search-summary";
    summary.textContent =
      `${results.length} of ${meta.searched} analysed` +
      (meta.totalTracks > meta.searched ? ` · ${meta.totalTracks} tracks` : "");
    this.$results.appendChild(summary);

    const top = Math.max(...results.map((r) => r.score), 1e-6);

    results.forEach((r, i) => {
      const t = this.model.trackByPath(r.path);
      const row = document.createElement("div");
      row.className = "search-result-row";
      row.id = `search-result-${i}`;
      row.dataset.path = r.path;
      row.setAttribute("role", "option");
      row.setAttribute("aria-selected", "false");
      row.title = `${r.path}\nscore ${r.score.toFixed(3)}`;

      const bar = document.createElement("div");
      bar.className = "search-score-bar";
      const fill = document.createElement("div");
      fill.className = "search-score-fill";
      fill.style.width = `${Math.max(2, Math.round((r.score / top) * 100))}%`;
      bar.appendChild(fill);
      row.appendChild(bar);

      const label = document.createElement("div");
      label.className = "search-result-label";
      const primary = document.createElement("span");
      primary.className = "search-result-primary";
      primary.textContent = (t?.title || t?.filename) ?? r.path;
      label.appendChild(primary);
      if (t?.artist) {
        const secondary = document.createElement("span");
        secondary.className = "search-result-secondary";
        secondary.textContent = t.artist;
        label.appendChild(secondary);
      }
      row.appendChild(label);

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
