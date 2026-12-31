// ─── PlaylistCoordinator ────────────────────────────────────
//
// Owns the selection playlist nested to the right of the selected-tracks panel.
// Lists the selected tracks in display order and drives sequential playback
// through the shared AudioPreviewContext (never its own audio element), so
// playlist playback can never overlap a hover audition or selected preview.

import type { Model, PreviewSection, Track } from "../model";
import { sortedSelectedTracks } from "../lib/selected-tracks";
import type { AudioPreviewState } from "./audio-preview-context";

/** The shared playback surface the playlist needs; keeps unit tests audio-free. */
export interface PlaylistPlayback {
  readonly state: AudioPreviewState;
  playPlaylist(
    path: string,
    opts?: { resume?: { time: number; section: PreviewSection | null } },
  ): void;
  pause(): void;
  toggle(): void;
  stopPlaylist(): void;
  subscribe(listener: (state: AudioPreviewState) => void): () => void;
  onEnded(listener: (state: AudioPreviewState) => void): () => void;
}

export interface PlaylistDeps {
  model: Model;
  panel: HTMLElement;
  list: HTMLElement;
  playBtn: HTMLButtonElement;
  playback: PlaylistPlayback;
  /** The docked hover card, so the hover survives the move from row to card. */
  card?: HTMLElement;
  /** Current map colour for a track (follows the active colour mode). */
  trackColor(track: Track): string;
  /** Full for the specifically hovered track, weak for a category/bloom match. */
  highlightLevel(track: Track): "full" | "weak" | null;
  /** Bulk hover membership sets, so large lists patch only changed rows. */
  hoverHighlightSets?(): {
    fullPath: string | null;
    weakPaths: Set<string> | null;
  };
  /** Deep-embedding centroid order for the current selection, when resolved. */
  selectionOrder?(): readonly string[] | null;
}

export class PlaylistCoordinator {
  /** Current display order; drives next-track lookup on `ended`. */
  private _paths: string[] = [];
  private _activePath: string | null = null;
  /** Last playback position of the active playlist track (for resume after preemption). */
  private _resume: { time: number; section: PreviewSection | null } = {
    time: 0,
    section: null,
  };
  private _hoverPath: string | null = null;
  /** Last hovered playlist row scrolled into view (avoid repeat layout reads). */
  private _scrolledHoverPath: string | null = null;
  /** Rendered row + track per path, so hover/state sweeps skip DOM queries. */
  private _rowByPath = new Map<string, { row: HTMLElement; track: Track }>();
  /** Active-path + playing signature; skips row sweeps on playback time ticks. */
  private _syncSig = "";
  private _syncActivePath: string | null = null;
  private _syncPlaying = false;
  /** Rows currently carrying the two hover classes, for delta updates. */
  private _hoverMatchedRows = new Set<HTMLElement>();
  private _hoverTargetRow: HTMLElement | null = null;
  // Large selections keep the full playback order but mount only a viewport
  // plus overscan. Pitch includes the 1px flex gap.
  private static readonly PITCH = 34;
  private _tracks: Track[] = [];
  private _first = -1;
  private _indices = new Map<string, number>();

  /** Row hover drives the map highlight and the docked hover card. */
  onHoverTrack: ((path: string) => void) | null = null;
  onHoverEnd: (() => void) | null = null;
  /** A row was clicked / became the playing track: make it the inspector's primary track. */
  onPrimaryTrack: ((path: string) => void) | null = null;

  constructor(private deps: PlaylistDeps) {}

  bind(): void {
    const { list } = this.deps;
    const updateWindow = () => {
      if (this._indices.size && this._mount(list.scrollTop)) this.syncHover();
    };
    list.addEventListener("scroll", updateWindow);
    if (typeof ResizeObserver !== "undefined") new ResizeObserver(updateWindow).observe(list);
    this.deps.panel.addEventListener("mouseleave", (e) => {
      const to = e.relatedTarget as Node | null;
      if (to && (this.deps.panel.contains(to) || this.deps.card?.contains(to)))
        return;
      this._clearHover();
    });
    this.deps.card?.addEventListener("mouseleave", (e) => {
      const to = e.relatedTarget as Node | null;
      if (
        to &&
        (this.deps.panel.contains(to) || this.deps.card?.contains(to))
      )
        return;
      this._clearHover();
    });

    this.deps.playBtn.addEventListener("click", () => {
      if (!this._paths.length) return;
      if (this._playing()) {
        this.deps.playback.pause();
        return;
      }
      if (this._activePath) {
        this.deps.playback.playPlaylist(this._activePath, {
          resume: this._resume,
        });
      } else {
        this._play(this._paths[0]);
      }
    });

    this.deps.list.addEventListener("click", (e) => {
      const row = (e.target as HTMLElement | null)?.closest<HTMLElement>(
        "[data-playlist-path]",
      );
      const path = row?.dataset.playlistPath;
      if (!path) return;
      if (path === this._activePath) {
        const state = this.deps.playback.state;
        if (state.owner === "playlist" && state.path === path) {
          this.deps.playback.toggle();
        } else {
          this.deps.playback.playPlaylist(path, { resume: this._resume });
        }
        this.onPrimaryTrack?.(path);
      } else {
        this._play(path);
      }
    });

    this.deps.playback.subscribe((state) => this._onPlaybackState(state));
    this.deps.playback.onEnded((state) => this._onEnded(state));
  }

  /** Rebuild the list from the current selection, preserving active playback. */
  render(): void {
    const { list, model, panel } = this.deps;
    const tracks = sortedSelectedTracks(model, this.deps.selectionOrder?.() ?? null);
    const paths = tracks.map(t => t.path);
    this._tracks = tracks;
    this._paths = paths;
    this._indices.clear();
    if (paths.length > 80) {
      paths.forEach((path, i) => this._indices.set(path, i));
    }
    const contains = (path: string) => this._indices.size ? this._indices.has(path) : paths.includes(path);
    if (this._activePath && !contains(this._activePath)) this._stop();
    if (this._hoverPath && !contains(this._hoverPath)) this._clearHover();
    const top = paths.length && list.childElementCount ? list.scrollTop : 0;
    panel.classList.toggle("hidden", !paths.length);
    this._first = -1;
    this._scrolledHoverPath = null;
    this._mount(top);
    if (top) list.scrollTop = top;
    if (paths.length) this.syncHover();
  }

  private _mount(top: number): boolean {
    const { list } = this.deps;
    const pitch = PlaylistCoordinator.PITCH;
    const n = this._tracks.length;
    const virtual = this._indices.size > 0;
    const count = virtual ? Math.ceil((list.clientHeight || 800) / pitch) + 24 : n;
    const first = Math.max(0, Math.min(n - count, Math.floor(top / pitch / 8) * 8 - 8));
    if (first === this._first && this._rowByPath.size === Math.min(n, count)) return false;
    this._first = first;
    const end = Math.min(n, first + count);
    const focused = list.contains(document.activeElement)
      ? (document.activeElement as HTMLElement).dataset.playlistPath : undefined;
    this._rowByPath.clear();
    this._hoverMatchedRows.clear();
    this._hoverTargetRow = null;
    this._syncSig = "";
    this._syncActivePath = null;
    const rows = this._buildRows(this._tracks, first, end);
    const spacer = (length: number) => {
      const div = document.createElement("div");
      div.style.flex = `0 0 ${length * pitch - 1}px`;
      return div;
    };
    if (first) rows.prepend(spacer(first));
    if (end < n) rows.append(spacer(n - end));
    list.replaceChildren(rows);
    if (focused) this._rowByPath.get(focused)?.row.focus({ preventScroll: true });
    this._sync();
    return true;
  }

  /** Build playlist rows for tracks[start..end) and register them by path. */
  private _buildRows(tracks: Track[], start: number, end: number): DocumentFragment {
    const fragment = document.createDocumentFragment();
    for (let i = start; i < end; i++) {
      const track = tracks[i];
      const row = document.createElement("button");
      row.type = "button";
      if (this._indices.size) row.style.flex = `0 0 ${PlaylistCoordinator.PITCH - 1}px`;
      row.className = "playlist-row";
      row.dataset.playlistPath = track.path;
      row.addEventListener("mouseenter", () => {
        this._hoverPath = track.path;
        this.onHoverTrack?.(track.path);
      });
      this._rowByPath.set(track.path, { row, track });

      const swatch = document.createElement("span");
      swatch.className = "playlist-row-swatch";
      swatch.setAttribute("aria-hidden", "true");
      row.appendChild(swatch);
      this._paintRow(row, track);

      const text = document.createElement("span");
      text.className = "playlist-row-text";
      const primary = document.createElement("span");
      primary.className = "playlist-row-primary";
      primary.textContent = (track.title || track.filename) ?? track.path;
      text.appendChild(primary);
      if (track.artist) {
        const secondary = document.createElement("span");
        secondary.className = "playlist-row-secondary";
        secondary.textContent = track.artist;
        text.appendChild(secondary);
      }
      row.appendChild(text);
      fragment.appendChild(row);
    }
    return fragment;
  }

  /** Mirror the map's hover highlight onto the matching playlist rows. */
  syncHover(): void {
    let targetRow: HTMLElement | null = null;
    if (this.deps.hoverHighlightSets) {
      const { fullPath, weakPaths } = this.deps.hoverHighlightSets();
      if (!fullPath) this._scrolledHoverPath = null;
      if (fullPath && this._indices.size && !this._rowByPath.has(fullPath) &&
          this._scrolledHoverPath !== fullPath && !this.deps.panel.matches(":hover") &&
          !this.deps.card?.matches(":hover")) {
        const index = this._indices.get(fullPath);
        if (index !== undefined) {
          const list = this.deps.list;
          list.scrollTop = Math.max(0, index * PlaylistCoordinator.PITCH - list.clientHeight / 2);
          this._mount(list.scrollTop);
          this._scrolledHoverPath = fullPath;
        }
      }
      const next = new Set<HTMLElement>();
      // Broad blooms often contain the entire library while the dock has
      // only a handful of rows. Intersect from the smaller side.
      if (weakPaths && weakPaths.size > this._rowByPath.size) {
        for (const [path, entry] of this._rowByPath) {
          if (weakPaths.has(path)) next.add(entry.row);
        }
      } else if (weakPaths) {
        for (const path of weakPaths) {
          const entry = this._rowByPath.get(path);
          if (entry) next.add(entry.row);
        }
      }
      if (fullPath) {
        const entry = this._rowByPath.get(fullPath);
        if (entry) {
          next.add(entry.row);
          targetRow = entry.row;
        }
      }
      for (const row of this._hoverMatchedRows) {
        if (!next.has(row)) row.classList.remove("hover-match");
      }
      for (const row of next) {
        if (!this._hoverMatchedRows.has(row)) row.classList.add("hover-match");
      }
      this._hoverMatchedRows = next;
      if (
        this._hoverTargetRow &&
        this._hoverTargetRow !== targetRow
      ) {
        this._hoverTargetRow.classList.remove("hover-target");
      }
      if (targetRow && this._hoverTargetRow !== targetRow) {
        targetRow.classList.add("hover-target");
      }
      this._hoverTargetRow = targetRow;
    } else {
      for (const { row, track } of this._rowByPath.values()) {
        const level = this.deps.highlightLevel(track);
        const match = level !== null;
        const target = level === "full";
        if (row.classList.contains("hover-match") !== match) {
          row.classList.toggle("hover-match", match);
        }
        if (row.classList.contains("hover-target") !== target) {
          row.classList.toggle("hover-target", target);
        }
        if (target) targetRow = row;
      }
    }
    // Scrolling the list under a hovering pointer retriggers row mouseenter
    // and causes hover feedback flicker; only follow map/sidebar hovers and
    // only when the target row actually changes, so repeated frames over one
    // dot do not force layout with getBoundingClientRect twice per frame.
    const targetPath = targetRow?.dataset.playlistPath ?? null;
    if (!targetRow) {
      if (!this._indices.size) this._scrolledHoverPath = null;
      return;
    }
    if (targetPath !== this._scrolledHoverPath) {
      const pointerInPanel =
        this.deps.panel.matches(":hover") ||
        (this.deps.card?.matches(":hover") ?? false);
      if (pointerInPanel) {
        this._scrolledHoverPath = null;
        return;
      }
      if (this._scrollRowIntoView(targetRow)) {
        this._scrolledHoverPath = targetPath;
      }
    }
  }

  /** Scroll the playlist so *row* is fully visible; true when it moved. */
  private _scrollRowIntoView(row: HTMLElement): boolean {
    const list = this.deps.list;
    const lr = list.getBoundingClientRect();
    const rr = row.getBoundingClientRect();
    if (rr.top >= lr.top && rr.bottom <= lr.bottom) return false;
    const margin = 4;
    const delta =
      rr.top < lr.top
        ? rr.top - lr.top - margin
        : rr.bottom - lr.bottom + margin;
    const next = Math.max(0, list.scrollTop + delta);
    if (next === list.scrollTop) return false;
    list.scrollTop = next;
    return true;
  }

  /** Repaint row colours after the active colour mode changes. */
  syncColors(): void {
    for (const { row, track } of this._rowByPath.values()) {
      this._paintRow(row, track);
    }
  }

  private _paintRow(row: HTMLElement, track: Track): void {
    const color = this.deps.trackColor(track);
    if (row.style.getPropertyValue("--playlist-track-color") !== color) {
      row.style.setProperty("--playlist-track-color", color);
    }
    const swatch = row.querySelector<HTMLElement>(".playlist-row-swatch");
    if (swatch && swatch.style.background !== color) {
      swatch.style.background = color;
    }
  }

  private _playing(): boolean {
    if (!this._activePath) return false;
    const state = this.deps.playback.state;
    return (
      state.owner === "playlist" &&
      state.path === this._activePath &&
      state.playing
    );
  }

  private _onPlaybackState(state: AudioPreviewState): void {
    if (
      state.owner === "playlist" &&
      state.path === this._activePath
    ) {
      this._resume = { time: state.time, section: state.section };
    }
    this._sync();
  }

  private _play(path: string): void {
    this._activePath = path;
    this._resume = { time: 0, section: null };
    this.deps.playback.playPlaylist(path);
    this.onPrimaryTrack?.(path);
    this._sync();
  }

  private _stop(): void {
    this._activePath = null;
    this._resume = { time: 0, section: null };
    this.deps.playback.stopPlaylist();
    this._sync();
  }

  private _clearHover(): void {
    if (this._hoverPath === null) return;
    this._hoverPath = null;
    this.onHoverEnd?.();
  }

  private _onEnded(state: AudioPreviewState): void {
    if (state.owner !== "playlist" || state.path !== this._activePath) return;
    const idx = this._activePath ? this._paths.indexOf(this._activePath) : -1;
    const next = idx >= 0 ? this._paths[idx + 1] : undefined;
    if (next) this._play(next);
    else {
      this._stop();
      this._sync();
    }
  }

  private _sync(): void {
    const playing = this._playing();
    const sig = `${this._activePath ?? ""}\u0000${playing ? 1 : 0}`;
    // Playback time ticks emit on every timeupdate; only the active track and
    // playing state change the rows, so skip the sweep otherwise.
    if (sig === this._syncSig) return;
    const prevActive = this._syncActivePath;
    const prevPlaying = this._syncPlaying;
    this._syncSig = sig;
    this._syncActivePath = this._activePath;
    this._syncPlaying = playing;
    const label = playing
      ? "Pause playlist"
      : this._activePath
        ? "Resume playlist"
        : "Play selected tracks in order";
    this.deps.playBtn.textContent = playing ? "⏸" : "▶";
    this.deps.playBtn.setAttribute("aria-label", label);

    if (prevActive !== null && prevActive !== this._activePath) {
      const prev = this._rowByPath.get(prevActive)?.row;
      if (prev) {
        prev.classList.remove("active", "playing");
        prev.removeAttribute("aria-current");
      }
    }
    if (this._activePath !== null) {
      const row = this._rowByPath.get(this._activePath)?.row;
      if (row) {
        const active = true;
        if (prevActive !== this._activePath || prevPlaying !== playing) {
          row.classList.toggle("active", active);
          row.classList.toggle("playing", active && playing);
          if (active) row.setAttribute("aria-current", "true");
        }
      }
    }
  }
}
