import type { Model, Track } from "../model";
import { actionButton } from "../lib/dom";
import { sortedSelectedTracks } from "../lib/selected-tracks";


export class PropertiesView {
  model: Model;
  $el: HTMLElement;
  private _pendingRestore = new Map<
    string,
    { timerId: number; track: Track | undefined }
  >();
  private _rangeAnchor: string | null = null;
  private _sortedPaths: string[] = [];
  private _listSel = new Set<string>();
  private _selHash = "";

  onDeselect: ((path: string) => void) | null = null;
  onRestore: ((path: string) => void) | null = null;
  onFocusRange: ((paths: Set<string>) => void) | null = null;
  onHoverTrack: ((path: string) => void) | null = null;
  onHoverEnd: (() => void) | null = null;
  onFindSimilar: ((path: string, k?: number) => void) | null = null;

  constructor(model: Model, container: HTMLElement) {
    this.model = model;
    this.$el = container;
  }

  /* ── Sort helpers ───────────────────────────────────────── */

  private _sortedSelected(): string[] {
    return sortedSelectedTracks(this.model).map((t) => t.path);
  }

  /* ── Render ─────────────────────────────────────────────── */

  render(): void {
    this.$el.innerHTML = "";
    const m = this.model;
    const sorted = this._sortedSelected();
    this._sortedPaths = sorted;

    const hash = [...m.selected].sort().join("|");
    if (hash !== this._selHash) {
      this._selHash = hash;
      this._listSel.clear();
      this._rangeAnchor = null;
    }

    const ghosts = [...this._pendingRestore.entries()].filter(
      ([p]) => !m.selected.has(p),
    );

    if (sorted.length === 0 && ghosts.length === 0) {
      const empty = document.createElement("div");
      empty.className = "props-empty";
      empty.textContent = "No selection";
      this.$el.appendChild(empty);
      return;
    }

    // ── Active selection ────────────────────────────────────
    for (const path of sorted) {
      const track = m.trackByPath(path);
      const isListSel = this._listSel.has(path);
      const row = document.createElement("div");
      row.className =
        "props-track-row" + (isListSel ? " list-sel" : "");
      row.tabIndex = 0;
      row.setAttribute("role", "button");

      const info = document.createElement("div");
      info.className = "props-track-info";

      const primary = document.createElement("span");
      primary.className = "props-track-primary";
      primary.textContent = (track?.title || track?.filename) ?? path;
      info.appendChild(primary);

      if (track?.artist) {
        const secondary = document.createElement("span");
        secondary.className = "props-track-secondary";
        secondary.textContent = track.artist;
        info.appendChild(secondary);
      }

      info.addEventListener("mouseenter", () =>
        this.onHoverTrack?.(path),
      );
      info.addEventListener("mouseleave", () => this.onHoverEnd?.());

      const selectTrack = (e: MouseEvent | KeyboardEvent) => {
        if (e.shiftKey && this._rangeAnchor && this._sortedPaths.length) {
          const ai = this._sortedPaths.indexOf(this._rangeAnchor);
          const bi = this._sortedPaths.indexOf(path);
          if (ai >= 0 && bi >= 0) {
            const lo = Math.min(ai, bi),
              hi = Math.max(ai, bi);
            for (const p of this._sortedPaths.slice(lo, hi + 1))
              this._listSel.add(p);
          }
        } else if (e.ctrlKey || e.metaKey) {
          if (this._listSel.has(path)) this._listSel.delete(path);
          else {
            this._listSel.add(path);
            this._rangeAnchor = path;
          }
        } else {
          this._listSel.clear();
          this._listSel.add(path);
          this._rangeAnchor = path;
        }
        this.render();
        e.stopPropagation();
      };

      info.addEventListener("click", selectTrack);
      row.addEventListener("keydown", (e) => {
        if (e.target !== row) return;
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          selectTrack(e);
        }
      });

      row.appendChild(info);

      const focusBtn = document.createElement("button");
      focusBtn.className = "props-focus-btn";
      focusBtn.textContent = "⊙";
      focusBtn.title =
        "Focus select — keep only list-selected (or this track)";
      focusBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const targets =
          this._listSel.size > 0
            ? new Set(this._listSel)
            : new Set([path]);
        this._rangeAnchor = path;
        this.onFocusRange?.(targets);
      });
      row.appendChild(focusBtn);

      const delBtn = document.createElement("button");
      delBtn.className = "props-deselect-btn";
      delBtn.textContent = "×";
      delBtn.title = "Deselect (click ↩ ghost to restore)";
      delBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const t = m.trackByPath(path);
        const timerId = setTimeout(() => {
          this._pendingRestore.delete(path);
          this.render();
        }, 3000) as unknown as number;
        this._pendingRestore.set(path, { timerId, track: t });
        if (this._rangeAnchor === path) this._rangeAnchor = null;
        this._listSel.delete(path);
        this.onDeselect?.(path);
      });
      row.appendChild(delBtn);

      this.$el.appendChild(row);
    }

    // A single selected track is the anchor for neighbour discovery: one click
    // selects its nearest tracks so the DJ / related-tracks workflow starts in
    // the Selection panel instead of requiring Shift-pin on the canvas.
    if (sorted.length === 1) {
      const actions = document.createElement("div");
      actions.className = "props-actions ds-actions";
      const kLabel = document.createElement("label");
      kLabel.className = "props-similar-k";
      kLabel.textContent = "k";
      const kInput = document.createElement("input");
      kInput.type = "number";
      kInput.min = "1";
      kInput.max = "200";
      kInput.step = "1";
      kInput.value = "25";
      kInput.title = "Number of nearest neighbours to select";
      kInput.setAttribute("aria-label", "Neighbours to select");
      kLabel.appendChild(kInput);
      actions.appendChild(kLabel);
      actions.appendChild(
        actionButton("Find similar", {
          title: "Select the tracks nearest to this one in the embedding space",
          onClick: () => {
            const k = Number.parseInt(kInput.value, 10);
            this.onFindSimilar?.(
              sorted[0],
              Number.isFinite(k) ? k : undefined,
            );
          },
        }),
      );
      this.$el.appendChild(actions);
    }

    // ── Ghost entries ────────────────────────────────────────
    if (ghosts.length > 0) {
      const sep = document.createElement("div");
      sep.className = "props-sep";
      this.$el.appendChild(sep);

      for (const [path, { track }] of ghosts) {
        const row = document.createElement("div");
        row.className = "props-ghost-row";
        row.title = "Click to restore to selection";
        row.tabIndex = 0;
        row.setAttribute("role", "button");

        const icon = document.createElement("span");
        icon.className = "props-ghost-icon";
        icon.textContent = "↩";
        row.appendChild(icon);

        const info = document.createElement("div");
        info.className = "props-ghost-info";

        const primary = document.createElement("span");
        primary.className = "props-track-primary";
        primary.textContent = (track?.title || track?.filename) ?? path;
        info.appendChild(primary);

        if (track?.artist) {
          const secondary = document.createElement("span");
          secondary.className = "props-track-secondary";
          secondary.textContent = track.artist;
          info.appendChild(secondary);
        }

        row.appendChild(info);
        const restore = () => {
          const entry = this._pendingRestore.get(path);
          if (entry) {
            clearTimeout(entry.timerId);
            this._pendingRestore.delete(path);
          }
          this.onRestore?.(path);
        };
        row.addEventListener("click", restore);
        row.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            restore();
          }
        });
        this.$el.appendChild(row);
      }
    }
  }
}
