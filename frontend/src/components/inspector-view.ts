// ─── InspectorView ───────────────────────────────────────────
//
// Right-panel inspector for the single selected track. It owns the exploration
// state (nearest/anti-track ranking, Describe/coordinates) and renders
// the rich card via `lib/tooltip.ts`. Hover previews stay on the canvas; this view
// is interactive and selection-driven.

import type { HoverTarget, Model } from "../model";
import {
  buildTooltip,
  emptyDescribe,
  emptySteer,
  renderSimilarWindow,
  renderTooltip,
  updateResultWaveProgress,
  updateSeekProgress,
  updateSeekbar,
  SIMILAR_RESULT_ROW_HEIGHT,
  type InspectState,
  type SteerState,
  type TooltipCard,
} from "../lib/tooltip";
import { clamp01 } from "../lib/util";

export class InspectorView {
  state: InspectState | null = null;
  onInspectAction:
    | ((
        action: string,
        path: string,
        value?: number,
        target?: HoverTarget,
      ) => void)
    | null = null;
  onHoverTarget: ((target: HoverTarget | null) => void) | null = null;
  onSeek: ((path: string, fraction: number) => void) | null = null;
  onSearchTerm: ((term: string) => void) | null = null;
  onSteer:
    | ((
        path: string,
        toward: string,
        away: string | null,
        alpha: number,
      ) => void)
    | null = null;

  private _key = "";
  private _seekKey = "";
  private _previewRow: HTMLElement | null = null;
  private _hoveredTarget: HTMLElement | null = null;
  private _seekDragging = false;
  private _seekEl: HTMLElement | null = null;
  private _seekPath = "";
  private _card: TooltipCard | null = null;
  private _resultsScrollKey = "";
  private _resultsScrollTop = 0;

  constructor(
    private model: Model,
    private $el: HTMLElement,
  ) {
    this.$el.addEventListener("click", (e) => this._onClick(e));
    this.$el.addEventListener("input", (e) => this._onInput(e));
    this.$el.addEventListener("change", (e) => this._onChange(e));
    this.$el.addEventListener("keydown", (e) => this._onKeyDown(e));
    this.$el.addEventListener("mousedown", (e) => this._onSeekDown(e));
    this.$el.addEventListener("mouseover", (e) => this._onOver(e));
    this.$el.addEventListener("mouseout", (e) => this._onOut(e));
    this.$el.addEventListener("mouseleave", () => this._onLeave());
    this.$el.addEventListener("scroll", this._onScroll, true);
  }

  /** Start inspecting a newly selected track. */
  startInspect(path: string): void {
    this._previewRow = null;
    this._clearHoverTarget();
    this.state = {
      path,
      busy: false,
      message: null,
      mode: null,
      results: [],
      describe: emptyDescribe(path),
      steer: emptySteer(path),
    };
    this._key = "";
    this._seekKey = "";
    this._resultsScrollKey = "";
    this._resultsScrollTop = 0;
    this.render();
  }

  /** Merge a patch into the inspector state and refresh the DOM. */
  setInspect(patch: Partial<InspectState>): void {
    if (!this.state) return;
    this.state = { ...this.state, ...patch };
    this.render();
  }

  /** Merge a patch into the steering state for *path* (stale paths are ignored). */
  patchSteer(path: string, patch: Partial<SteerState>): void {
    const state = this.state;
    if (!state || state.path !== path || !state.steer) return;
    this.state = { ...state, steer: { ...state.steer, ...patch } };
    this.render();
  }

  /**
   * Advance the rendered seekbar on a playback tick without rebuilding the card.
   * Preview time advances far faster than any other card input changes.
   */
  refreshPreviewProgress(): void {
    const state = this.state;
    if (!state) return;
    this._syncResultWaves();
    if (this.model.previewTrackPath !== state.path) return;
    const structure = this.model.trackStructure.get(state.path);
    const structureDuration = structure?.duration ?? 0;
    const timeline =
      structureDuration > 0 ? structureDuration : this.model.previewDuration;
    if (!(timeline > 0)) return;
    updateSeekProgress(this.$el, this.model.previewTime, timeline);
  }

  /** Sync result-row mini waveform playheads from the shared preview player. */
  private _syncResultWaves(): void {
    updateResultWaveProgress(
      this.$el,
      this.model.previewTrackPath,
      this.model.previewTime,
      this.model.previewDuration,
    );
  }

  /** Hide and clear the inspector (no single selected track). */
  clearInspect(): void {
    this.state = null;
    this._card = null;
    this._key = "";
    this._seekKey = "";
    this._resultsScrollKey = "";
    this._resultsScrollTop = 0;
    this._previewRow = null;
    this._clearHoverTarget();
    this.$el.replaceChildren();
    this.$el.classList.add("hidden");
  }

  /** Rebuild from current model state (selection metadata / preview progress). */
  render(): void {
    const state = this.state;
    if (!state) {
      this.$el.classList.add("hidden");
      return;
    }
    const track = this.model.trackByPath(state.path);
    if (!track) {
      this.$el.classList.add("hidden");
      return;
    }
    this.$el.classList.remove("hidden");
    const card = buildTooltip(track, this.model, state);
    this._card = card;
    if (card.key !== this._key) {
      this._key = card.key;
      this._seekKey = card.seekKey;
      this._renderCard(card);
    } else if (card.seekKey !== this._seekKey) {
      this._seekKey = card.seekKey;
      updateSeekbar(this.$el, card.seek, card.activeSection);
    }
    if (card.seek.playing) {
      updateSeekProgress(
        this.$el,
        this.model.previewTime,
        card.seek.duration,
      );
    }
    this._syncResultWaves();
  }

  private _renderCard(card: TooltipCard): void {
    const targetKey = this._hoveredTarget?.dataset.hoverTarget ?? null;
    const previewPath = this._previewRow?.dataset.preview ?? null;
    const scrollKey = `${card.inspect?.path ?? ""}:${card.inspect?.mode ?? ""}`;
    const prevScroll = this.$el.querySelector<HTMLElement>("[data-results-scroll]");
    if (scrollKey === this._resultsScrollKey && prevScroll) {
      this._resultsScrollTop = prevScroll.scrollTop;
    } else {
      this._resultsScrollKey = scrollKey;
      this._resultsScrollTop = 0;
    }
    renderTooltip(this.$el, card);
    const scroll = this.$el.querySelector<HTMLElement>("[data-results-scroll]");
    if (scroll) {
      scroll.scrollTop = this._resultsScrollTop;
      renderSimilarWindow(scroll, card.results);
    }
    this._hoveredTarget = null;
    if (targetKey) {
      this._hoveredTarget =
        [...this.$el.querySelectorAll<HTMLElement>("[data-hover-target]")].find(
          (n) => n.dataset.hoverTarget === targetKey,
        ) ?? null;
      if (!this._hoveredTarget) this.onHoverTarget?.(null);
    }
    this._previewRow = previewPath
      ? [...this.$el.querySelectorAll<HTMLElement>("[data-preview]")].find(
          (n) => n.dataset.preview === previewPath,
        ) ?? null
      : null;
  }

  private _path(): string {
    return this.state?.path ?? "";
  }

  private _onClick(e: MouseEvent): void {
    const t = e.target as HTMLElement;
    const term = t.closest<HTMLElement>("[data-search-term]");
    if (term) {
      this.onSearchTerm?.(term.dataset.searchTerm!);
      return;
    }
    if (t.closest("[data-inspect-close]")) {
      this.onInspectAction?.("close", this._path());
      return;
    }
    const jump = t.closest<HTMLElement>("[data-inspect-jump]");
    if (jump) {
      this.onInspectAction?.(
        jump.dataset.inspectJump!,
        jump.dataset.inspectJumpPath!,
      );
      return;
    }
    // Seeking a result-row waveform must not also focus/select the row.
    if (t.closest("[data-result-seek]")) return;
    const focus = t.closest<HTMLElement>("[data-inspect-focus]");
    if (focus) {
      this.onInspectAction?.("focus", focus.dataset.inspectFocus!);
      return;
    }
    const suggestion = t.closest<HTMLElement>("[data-steer-suggestion]");
    if (suggestion && this.state?.steer) {
      this.state.steer.toward =
        suggestion.dataset.steerSuggestionToward ?? "";
      this.state.steer.away =
        suggestion.dataset.steerSuggestionAway || null;
      const input = this.$el.querySelector<HTMLInputElement>("[data-steer-toward]");
      if (input) input.value = this.state.steer.toward;
      this._runSteer();
      return;
    }
    if (t.closest("[data-steer-run]")) {
      this._runSteer();
      return;
    }
    const action = t.closest<HTMLElement>("[data-inspect-action]");
    if (action) {
      this.onInspectAction?.(action.dataset.inspectAction!, this._path());
      return;
    }
    // Category chips in the inspector header select their matching tracks.
    const target = t.closest<HTMLElement>("[data-hover-target]");
    if (target) {
      try {
        const parsed = JSON.parse(target.dataset.hoverTarget!) as HoverTarget;
        this.onInspectAction?.("select-target", this._path(), undefined, parsed);
      } catch {
        /* malformed attribute; ignore */
      }
    }
  }

  private _onInput(e: Event): void {
    const t = e.target as HTMLElement;
    if (!this.state) return;
    const toward = t.closest<HTMLInputElement>("[data-steer-toward]");
    if (toward && this.state.steer) {
      this.state.steer.toward = toward.value;
      this.state.steer.away = null;
      for (const chip of this.$el.querySelectorAll(".tt-steer-chip.active")) {
        chip.classList.remove("active");
      }
      return;
    }
    const alpha = t.closest<HTMLInputElement>("[data-steer-alpha]");
    if (alpha && this.state.steer) {
      const value = Number(alpha.value);
      if (Number.isFinite(value)) {
        this.state.steer.alpha = value;
        const readout = this.$el.querySelector<HTMLElement>(
          "[data-steer-alpha-value]",
        );
        if (readout) readout.textContent = value.toFixed(2);
      }
      return;
    }
  }

  private _onChange(e: Event): void {
    const target = e.target as HTMLElement;
    const alpha = target.closest<HTMLInputElement>("[data-steer-alpha]");
    if (!alpha || !this.state?.steer) return;
    if (this.state.steer.toward.trim()) this._runSteer();
  }

  private _onScroll = (e: Event): void => {
    const scroll = e.target as HTMLElement | null;
    if (!scroll?.matches?.("[data-results-scroll]")) return;
    const state = this.state;
    const results = this._card?.results;
    if (!state || !results) return;
    this._resultsScrollTop = scroll.scrollTop;
    renderSimilarWindow(scroll, results);
    this._syncResultWaves();
    if (
      state.loadingMore ||
      state.busy ||
      !state.hasMore ||
      scroll.clientHeight <= 0
    ) {
      return;
    }
    const nearBottom =
      scroll.scrollTop + scroll.clientHeight >=
      scroll.scrollHeight - SIMILAR_RESULT_ROW_HEIGHT * 3;
    if (!nearBottom) return;
    state.loadingMore = true;
    this.onInspectAction?.("load-more", state.path);
  };

  private _onKeyDown(e: KeyboardEvent): void {
    if (e.key !== "Enter") return;
    const target = e.target as HTMLElement;
    if (!target.closest?.("[data-steer-toward]")) return;
    e.preventDefault();
    this._runSteer();
  }

  /** Send the current steering controls to the coordinator. */
  private _runSteer(): void {
    const steer = this.state?.steer;
    if (!steer) return;
    const input = this.$el.querySelector<HTMLInputElement>("[data-steer-toward]");
    if (input) steer.toward = input.value;
    this.onSteer?.(
      this._path(),
      steer.toward.trim(),
      steer.away,
      steer.alpha,
    );
  }

  private _seekFraction(track: HTMLElement, clientX: number): number {
    const r = track.getBoundingClientRect();
    return clamp01((clientX - r.left) / Math.max(1, r.width));
  }

  private _onSeekDown(e: MouseEvent): void {
    const target = e.target as HTMLElement;
    const resultWave = target.closest<HTMLElement>("[data-result-seek]");
    const track = resultWave ?? target.closest<HTMLElement>("[data-seek]");
    if (!track || !this.state) return;
    e.preventDefault();
    this._seekDragging = true;
    this._seekEl = track;
    this._seekPath = resultWave?.dataset.resultSeek ?? this._path();
    document.addEventListener("mousemove", this._onDocSeekMove);
    document.addEventListener("mouseup", this._onDocSeekUp);
    this.onSeek?.(this._seekPath, this._seekFraction(track, e.clientX));
  }

  private _onDocSeekMove = (e: MouseEvent): void => {
    if (!this._seekDragging) return;
    const track = this._seekEl;
    if (!track?.isConnected) return;
    this.onSeek?.(this._seekPath, this._seekFraction(track, e.clientX));
  };

  private _onDocSeekUp = (): void => {
    this._seekDragging = false;
    this._seekEl = null;
    this._seekPath = "";
    document.removeEventListener("mousemove", this._onDocSeekMove);
    document.removeEventListener("mouseup", this._onDocSeekUp);
  };

  private _onOver(e: MouseEvent): void {
    const t = e.target as HTMLElement;
    const preview = t.closest<HTMLElement>("[data-preview]");
    if (preview && preview !== this._previewRow) {
      this._previewRow = preview;
      this.onInspectAction?.("hover", preview.dataset.preview!);
    }
    const el = t.closest<HTMLElement>("[data-hover-target]");
    if (!el || el === this._hoveredTarget) return;
    this._hoveredTarget = el;
    try {
      this.onHoverTarget?.(JSON.parse(el.dataset.hoverTarget!) as HoverTarget);
    } catch {
      /* malformed attribute; ignore */
    }
  }

  private _onOut(e: MouseEvent): void {
    const t = e.target as HTMLElement;
    const preview = t.closest<HTMLElement>("[data-preview]");
    const previewTo = (e.relatedTarget as HTMLElement | null)?.closest?.(
      "[data-preview]",
    );
    if (preview && previewTo !== preview) this._previewRow = null;

    const el = t.closest<HTMLElement>("[data-hover-target]");
    if (!el) return;
    const to = (e.relatedTarget as HTMLElement | null)?.closest?.(
      "[data-hover-target]",
    );
    if (to === el) return;
    if (to) return;
    this._hoveredTarget = null;
    this.onHoverTarget?.(null);
  }

  private _onLeave(): void {
    this._previewRow = null;
    this._clearHoverTarget();
    if (this.state) this.onInspectAction?.("leave", this._path());
  }

  private _clearHoverTarget(): void {
    if (!this._hoveredTarget) return;
    this._hoveredTarget = null;
    this.onHoverTarget?.(null);
  }
}
