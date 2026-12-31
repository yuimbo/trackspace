// ─── PlaylistCoordinator ────────────────────────────────────
//
// Owns the selection playlist nested to the right of the selected-tracks panel.
// Lists the selected tracks in display order and plays them sequentially through
// its own audio element, so playlist playback never fights the hover preview.

import type { Model, Track } from "../model";
import { sortedSelectedTracks } from "../lib/selected-tracks";

/** The audio element surface the playlist needs; keeps unit tests audio-free. */
export interface PlaylistAudio {
  src: string;
  currentTime: number;
  play(): Promise<void>;
  pause(): void;
  addEventListener(type: string, listener: () => void): void;
}

export interface PlaylistDeps {
  model: Model;
  panel: HTMLElement;
  list: HTMLElement;
  playBtn: HTMLButtonElement;
  audio: PlaylistAudio;
  /** The docked hover card, so the hover survives the move from row to card. */
  card?: HTMLElement;
  /** Current map colour for a track (follows the active colour mode). */
  trackColor(track: Track): string;
  /** Full for the specifically hovered track, weak for a category/bloom match. */
  highlightLevel(track: Track): "full" | "weak" | null;
}

export class PlaylistCoordinator {
  /** Current display order; drives next-track lookup on `ended`. */
  private _paths: string[] = [];
  private _activePath: string | null = null;
  private _playing = false;
  private _hoverPath: string | null = null;
  /** Full playback paused only because another track is hover-auditioned. */
  private _suspendedForPreview = false;
  /** Last hovered playlist row scrolled into view (avoid repeat layout reads). */
  private _scrolledHoverPath: string | null = null;

  /** Row hover drives the map highlight and the docked hover card. */
  onHoverTrack: ((path: string) => void) | null = null;
  onHoverEnd: (() => void) | null = null;
  /** A full playlist play/resume started: stop any hover audition. */
  onPlaybackStart: (() => void) | null = null;
  /** A row was clicked / became the playing track: make it the inspector's primary track. */
  onPrimaryTrack: ((path: string) => void) | null = null;

  constructor(private deps: PlaylistDeps) {}

  bind(): void {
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
      if (this._playing) {
        this.deps.audio.pause();
        return;
      }
      if (this._activePath) this._resume();
      else this._play(this._paths[0]);
    });

    this.deps.list.addEventListener("click", (e) => {
      const row = (e.target as HTMLElement | null)?.closest<HTMLElement>(
        "[data-playlist-path]",
      );
      const path = row?.dataset.playlistPath;
      if (!path) return;
      if (path === this._activePath) {
        this.onPrimaryTrack?.(path);
        if (this._playing) this.deps.audio.pause();
        else this._resume();
      } else {
        this._play(path);
      }
    });

    this.deps.audio.addEventListener("ended", () => this._onEnded());
    this.deps.audio.addEventListener("play", () => {
      this._playing = true;
      this._sync();
    });
    this.deps.audio.addEventListener("pause", () => {
      this._playing = false;
      this._sync();
    });
  }

  /** Rebuild the list from the current selection, preserving active playback. */
  render(): void {
    const tracks = sortedSelectedTracks(this.deps.model);
    const paths = tracks.map((t) => t.path);
    this._paths = paths;

    if (this._activePath && !paths.includes(this._activePath)) this._stop();
    if (this._hoverPath && !paths.includes(this._hoverPath)) this._clearHover();

    const hidden = paths.length === 0;
    this.deps.panel.classList.toggle("hidden", hidden);
    if (hidden) {
      this._clearHover();
      this.deps.list.innerHTML = "";
      this._sync();
      return;
    }

    const scrollTop = this.deps.list.scrollTop;
    this._scrolledHoverPath = null;
    this.deps.list.innerHTML = "";
    for (const track of tracks) {
      const row = document.createElement("button");
      row.type = "button";
      row.className = "playlist-row";
      row.dataset.playlistPath = track.path;
      row.addEventListener("mouseenter", () => {
        this._hoverPath = track.path;
        this.onHoverTrack?.(track.path);
      });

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
      this.deps.list.appendChild(row);
    }
    this.deps.list.scrollTop = scrollTop;
    this._sync();
    this.syncHover();
  }

  /** Mirror the map's hover highlight onto the matching playlist rows. */
  syncHover(): void {
    const m = this.deps.model;
    const pointerInPanel =
      this.deps.panel.matches(":hover") ||
      (this.deps.card?.matches(":hover") ?? false);
    let targetRow: HTMLElement | null = null;
    for (const row of this.deps.list.querySelectorAll<HTMLElement>(
      "[data-playlist-path]",
    )) {
      const path = row.dataset.playlistPath;
      const track = path ? m.trackByPath(path) : undefined;
      const level = track ? this.deps.highlightLevel(track) : null;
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
    // Scrolling the list under a hovering pointer retriggers row mouseenter
    // and causes hover feedback flicker; only follow map/sidebar hovers and
    // only when the target row actually changes, so repeated frames over one
    // dot do not force layout with getBoundingClientRect twice per frame.
    const targetPath = targetRow?.dataset.playlistPath ?? null;
    if (!targetRow || pointerInPanel) {
      this._scrolledHoverPath = null;
      return;
    }
    if (targetPath !== this._scrolledHoverPath) {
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
    const m = this.deps.model;
    for (const row of this.deps.list.querySelectorAll<HTMLElement>(
      "[data-playlist-path]",
    )) {
      const path = row.dataset.playlistPath;
      const track = path ? m.trackByPath(path) : undefined;
      if (track) this._paintRow(row, track);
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

  /** Pause full playback while another track is hover-auditioned, unless that
   * track is already the active one (no preview of the same song on top). */
  beginHoverPreview(path: string): boolean {
    if (this._activePath === path) return false;
    if (this._playing) {
      this._suspendedForPreview = true;
      this.deps.audio.pause();
    }
    return true;
  }

  /** True while playlist audio owns the output (playing or suspended for a hover). */
  blocksPreview(): boolean {
    return this._playing || this._suspendedForPreview;
  }

  /** Resume a playback that was only paused for hover audition. */
  endHoverPreview(): void {
    if (!this._suspendedForPreview) return;
    this._suspendedForPreview = false;
    if (this._activePath && !this._playing) this._resume();
  }

  private _play(path: string): void {
    this.onPlaybackStart?.();
    this._suspendedForPreview = false;
    this._activePath = path;
    this.deps.audio.src = `/api/audio/${encodeURIComponent(path)}`;
    this.deps.audio.currentTime = 0;
    this._playing = true;
    this.onPrimaryTrack?.(path);
    this._sync();
    const played = this.deps.audio.play();
    if (played && typeof played.catch === "function") {
      void played.catch(() => {
        this._playing = false;
        this._sync();
      });
    }
  }

  private _resume(): void {
    this.onPlaybackStart?.();
    this._suspendedForPreview = false;
    this._playing = true;
    if (this._activePath) this.onPrimaryTrack?.(this._activePath);
    this._sync();
    const played = this.deps.audio.play();
    if (played && typeof played.catch === "function") {
      void played.catch(() => {
        this._playing = false;
        this._sync();
      });
    }
  }

  private _stop(): void {
    this._activePath = null;
    this._playing = false;
    this._suspendedForPreview = false;
    this.deps.audio.pause();
    this.deps.audio.currentTime = 0;
  }

  private _clearHover(): void {
    if (this._hoverPath === null) return;
    this._hoverPath = null;
    this.onHoverEnd?.();
  }

  private _onEnded(): void {
    const idx = this._activePath ? this._paths.indexOf(this._activePath) : -1;
    const next = idx >= 0 ? this._paths[idx + 1] : undefined;
    if (next) this._play(next);
    else {
      this._stop();
      this._sync();
    }
  }

  private _sync(): void {
    const label = this._playing
      ? "Pause playlist"
      : this._activePath
        ? "Resume playlist"
        : "Play selected tracks in order";
    this.deps.playBtn.textContent = this._playing ? "⏸" : "▶";
    this.deps.playBtn.setAttribute("aria-label", label);

    for (const row of this.deps.list.querySelectorAll<HTMLElement>(
      "[data-playlist-path]",
    )) {
      const active = row.dataset.playlistPath === this._activePath;
      row.classList.toggle("active", active);
      row.classList.toggle("playing", active && this._playing);
      if (active) row.setAttribute("aria-current", "true");
      else row.removeAttribute("aria-current");
    }
  }
}
