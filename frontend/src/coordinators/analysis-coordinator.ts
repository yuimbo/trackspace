// ─── AnalysisCoordinator ──────────────────────────────────────
//
// Owns the analysis job-queue stream, authoritative status polling, and the
// microgenre cluster fetch/render/panel. Extracted from `Controller` — the queue
// and clustering are independent of view mode (analysis runs in the background
// regardless of what the user is looking at), which makes this a clean seam.
//
// Deps are minimal structural interfaces (not the concrete views) so the
// coordinator is unit-testable without the DOM-heavy component classes.

import {
  type ClusterTreeNode,
  type HoverTarget,
  type Model,
  type QueueKindStatus,
  type QueueStatus,
  type Track,
  DEFAULT_CLUSTER_WEIGHTS,
  CLUSTER_WEIGHT_LABELS,
  CLUSTER_WEIGHT_DESCRIPTIONS,
  formatSourceWeight,
} from "../model";
import { toast } from "../lib/toast";
import { clusterColor, setClusterTree } from "../lib/colors";
import { phaseLabel } from "../lib/pipeline";
import {
  stepColorMode,
  type ColorMode,
  GENRE_FULL_SOURCES,
  GENRE_FULL_WEIGHTS,
} from "../lib/lenses";
import type { ProjectionSettings } from "../lib/projection-settings";
import { DEFAULT_PROJECTION_TUNING } from "../lib/projection-tuning";
import { type ApiClient, defaultApiClient } from "../lib/api";
import { visibleClusterTree } from "../lib/cluster-tree";
import { clamp, confirmAction } from "../lib/util";
import {
  CoalescedTask,
  SseSubscription,
  clearOnNewTimer,
  throttle,
} from "../lib/async";
import {
  actionButton,
  createKbd,
  placeAt,
  renderClusterName,
  renderSelectedTotalCount,
} from "../lib/dom";
import { hotkeyLabel } from "../hotkeys";
import type { FolderCanvasAction } from "./folder-tree-coordinator";

export interface AnalysisDeps {
  model: Model;
  /** Reflect queue/cluster changes in the status bar. */
  status: { update(m: Model): void };
  /** Repaint the canvas after cluster assignments change. */
  scheduleDraw(): void;
  /** Request a glow-only hover redraw (falls back to a full draw when needed). */
  scheduleGlowDraw?(): void;
  scheduleHoverDraw?(): void;
  /** Canvas hover state — hovering a cluster row glows its member points. */
  canvas: {
    hoverTarget: HoverTarget | null;
    /** Index of the track currently hovered on the canvas. */
    hoveredIdx?: number;
    /** Clickable colour-mode tabs, for centring the head-confident fold-out. */
    colorTabs?: { id: string; x0: number; x1: number }[];
  };
  /** Resync View options after a colour/lens change (the embedding coordinator
   *  is the single owner of its folds and panel visibility). */
  syncViewOptions?(): void;
  /** Refetch the embedding layout after a weight change (optional in tests). */
  refreshProjection?(): Promise<void> | void;
  /** Approximate the layout for a live slider drag (optional in tests). */
  applyApproximateWeights?(weights: Record<string, number>): boolean;
  /** Fetch the source-weight Jacobian the approximation needs (optional). */
  fetchWeightJacobian?(): void;
  /** Drop the cached Jacobian (the applied baseline changed) (optional). */
  invalidateWeightJacobian?(): void;
  /** Restore the exact applied-baseline layout from the local cache, no HTTP
   *  round-trip (optional). Returns false on a cache miss so the caller can
   *  fall back to a refetch. */
  restoreExactWeightBaseline?(): boolean;
  /** The head panel, so the queue can disable Train while a run is queued. */
  head?: {
    syncTrainEnabled(disabled: boolean): void;
    /** Refetch the trained head's info after a supervise run drains. */
    refreshHeadInfo?(): void;
  };
  /** Select one track and fit the view to it (broken-files row click). */
  focusTrack?(path: string): void;
  /** Make *path* the explicit primary selection (cluster click → centroid). */
  onPrimaryTrack?(path: string): void;
  /**
   * Refresh the folder tree once a run drains, so the semantic colour anchors
   * the server embeds follow newly analysed tracks (optional in tests).
   */
  refreshFolderTree?(): void;
  /** Re-render the selected-tracks overlay after the cluster level changes. */
  refreshSelectionOverlay?(): void;
  /** Audition a cluster's centroid track on row hover (no-op when disabled). */
  previewTrack?(path: string): void;
  /** End a cluster-row hover audition, restoring any suspended primary. */
  endPreview?(): void;
  /** Run a hover-dependent canvas action from the cluster-row action popout. */
  runCanvasAction?(action: FolderCanvasAction): void;
  /** Ingest/transcode queue activity changed; let upload status re-check failures. */
  onIngestActivity?(): void;
  /** Injectable HTTP client (tests); defaults to the shared API client. */
  api?: ApiClient;
}

/** Shape of ``GET /api/clusters``. */
interface ClusterResponse {
  available: boolean;
  revision?: string;
  resolution?: number;
  resolutions?: number[];
  n_clusters?: number;
  assignments?: Record<string, number>;
  names?: Record<string, string>;
  sizes?: Record<string, number>;
  centroid_paths?: Record<string, string>;
  modularity?: number | null;
  /** Cross-resolution hierarchy, each finer cluster nested under max overlap. */
  tree?: ClusterTreeNode[];
  /** Per-level summaries (names/sizes/centroids) for all resolutions. */
  levels?: Array<{
    resolution: number;
    names?: Record<string, string>;
    sizes?: Record<string, number>;
    centroid_paths?: Record<string, string>;
  }>;
  /** Track path order shared by `level_labels`. */
  paths?: string[];
  /** Per-level cluster ids aligned to `paths`, for hover/selection at any depth. */
  level_labels?: Array<{ resolution: number; labels: number[] }>;
  /** Sources that actually contributed vectors (nonzero weight + cached rows). */
  sources_used?: string[];
  /**
   * The source weights the server actually clustered with. This reflects the
   * active recipe (a genre_full profile zeroes the non-genre sources), so the
   * note must trust it rather than the default slider vector.
   */
  weights?: Record<string, number>;
}

/** Shape of ``GET /api/supervised/predictions``. */
interface PredictionsResponse {
  available: boolean;
  /** path → the head's nearest learned folder (a virtual path). */
  assignments?: Record<string, string>;
  /** Paths whose winning similarity clears their class's match floor. */
  matched?: string[];
}

/** One per-source coverage row from ``GET /api/embeddings/status``. */
interface CoverageSource {
  id: string;
  label: string;
  done: number;
  pending: number;
  failed: number;
}

/** Coverage from ``GET /api/embeddings/status``. */
interface CoverageResponse {
  tracks_total?: number;
  tracks_with_fingerprint?: number;
  sources?: CoverageSource[];
  generating?: boolean;
  mert_model_ready?: boolean;
  mert_error?: string | null;
}

/** One coverage row: label, job kind to retrigger, done, pending, total. */
interface CoverageRow {
  id: string;
  label: string;
  stage: string;
  done: number;
  pending: number;
  /** Terminal failures for this stage (from the queue), so a stalled bar is explained. */
  failed: number;
  /** The canonical row for a retriggerable per-track stage, so it gets a re-run icon. */
  retrigger?: boolean;
}

/**
 * Minimum fraction of a parent cluster that must split off into non-dominant
 * children for the finer level to appear in the tree. Levels below this are
 * treated as barely distinguishing anything and skipped in the display.
 */
/** Grace before clearing a cluster-row hover so moving between rows is seamless. */
const CLUSTER_HOVER_LEAVE_GRACE_MS = 60;

/**
 * Per-source job kind to retrigger. The status payload carries the cache sources;
 * the retriggerable stage and its job kind are a UI concern, so they live here.
 */
const SOURCE_STAGE: Record<string, { stage: string; retrigger?: boolean }> = {
  features: { stage: "features", retrigger: true },
  rhythm: { stage: "features" },
  structure: { stage: "structure", retrigger: true },
  maest: { stage: "maest", retrigger: true },
  mert_l19: { stage: "mert", retrigger: true },
  clap: { stage: "clap", retrigger: true },
  supervised: { stage: "supervise" },
};

/** One track with a terminal job failure (``GET /api/analysis/problems``). */
interface ProblemFailure {
  path: string;
  kinds: string[];
  errors: string[];
}

/** Shape of ``GET /api/analysis/problems``. */
interface ProblemsResponse {
  ok: boolean;
  /** Tracks fpcalc cannot read at all, so they never enter analysis. */
  unfingerprinted?: string[];
  /** Tracks with at least one permanently-failed stage job. */
  failed?: ProblemFailure[];
}

export class AnalysisCoordinator {
  private _jobsStream = new SseSubscription();
  /** One cluster fetch at a time; a resolution change mid-fetch queues one more. */
  private _clusterFetch = new CoalescedTask(() => this._fetchClusters());
  /** One predictions fetch at a time; a head change mid-fetch queues one more. */
  private _predictionsFetch = new CoalescedTask(() => this._fetchFolderPredictions());
  /** One coverage fetch at a time; stats bursts queue at most one trailing refresh. */
  private _coverageFetch = new CoalescedTask(() => this._fetchCoverageOnce());
  /** Supervise jobs outstanding at the previous status poll, to spot a finish. */
  private _prevSuperviseOutstanding: number | null = null;
  /** Collapsed cluster-tree nodes (keyed resolution:cluster), kept across renders. */
  private _collapsedClusterNodes = new Set<string>();
  /** Nodes auto-expanded to reveal selected tracks, collapsed again when deselected. */
  private _autoExpandedClusterNodes = new Set<string>();
  /** Guard so missing-level prefetch runs once at a time. */
  private _fillingClusterLevels = false;
  /** Centroid track being auditioned by a hovered cluster row, if any. */
  private _clusterPreviewPath: string | null = null;
  /** Pending delayed clear for the hovered cluster row (cancelled on next enter). */
  private _clusterHoverLeaveTimer = 0;
  /** Cluster-row action popout state (mirrors the folder-row toolbar). */
  private _actionsEl: HTMLElement | null = null;
  private _actionsRow: HTMLElement | null = null;
  private _actionsTarget: HoverTarget | null = null;
  private _actionsKey = "";
  private _actionsKeyboard = false;
  private _actionsHide = clearOnNewTimer();
  private _actionsBound = false;
  /** Cached rendered row handles keyed by `resolution:cluster`. */
  private _clusterRows = new Map<
    string,
    {
      row: HTMLElement;
      count: HTMLElement;
      toggle: HTMLButtonElement | null;
      name: string;
    }
  >();
  /** Expandable-key cache, invalidated when the cluster tree identity changes. */
  private _expandableCache: {
    tree: ClusterTreeNode[];
    keys: Set<string>;
  } | null = null;
  /** Selection cluster-count cache, invalidated by selection/level changes. */
  private _selectedCountsCache: {
    version: number;
    levelRef: Map<number, Map<string, number>>;
    resolution: number;
    columnCount: number;
    counts: Map<string, number>;
  } | null = null;
  /** Visible cluster-track counts (and thus visible keys), cached per view/cluster state. */
  private _visibleClusterCountsCache: {
    tracks: Track[];
    levelRef: Map<number, Map<string, number>>;
    resolution: number;
    columnCount: number;
    activeRef: Map<string, number>;
    levelCount: number;
    counts: Map<string, number>;
  } | null = null;
  /** Last selection/cluster state reflected on cluster rows. */
  private _highlightKey = "";
  /** Visible track list reflected by the last full cluster highlight update. */
  private _highlightVisible: Track[] | null = null;
  /** Last hovered-track state (for delta hover-row updates). */
  private _highlightHoverKey = "";
  private _hoveredClusterKeys = new Set<string>();
  /** True while the on-screen positions are an approximate genre-draft preview.
   *  Reset/applying restores the exact baseline, clearing it. Used to keep the
   *  draft note truthful: when a preview is already held, a later failed
   *  approximation must not claim the positions are exact. */
  private _genrePreviewHeld = false;
  /** Colour mode saved before a granularity drag previews cluster colouring. */
  private _colorModeBeforeDrag: ColorMode | null = null;
  /** True while a genre Apply's cluster rebuild is in flight. Disables the genre
   *  controls for the duration so no second Apply can race it (the queue's single
   *  ``"library"`` dedupe key would coalesce, and a late response could otherwise
   *  overwrite a newer Apply's committed vector). */
  private _genreApplying = false;
  /** True when the server applied a genre vector but the exact refit failed: the
   *  applied vector is retained (never rolled back), but the map is not known to
   *  be exact until a later refresh lands. Keeps the note truthful and Apply armed
   *  for a retry. */
  private _genreRefitFailed = false;
  /** Guard against double-submitting the selection-scoped analysis action. */
  private _analyzingSelection = false;
  /** Whether the selection-change listener is currently attached. */
  private _selectionListenerBound = false;
  /** Last broken-files response, kept so a read-only flip re-renders the rows. */
  private _problems: ProblemsResponse | null = null;
  /** Whether the rendered problem rows reflect the read-only state. */
  private _problemsReadOnly = false;
  private readonly _onModelChange = () => {
    this._renderSelectionAction();
    if (
      this._problems &&
      this._problemsReadOnly !== this.deps.model.readOnly
    ) {
      this._renderProblems(this._problems);
    }
  };
  /** Coalesce per-job SSE progress into one status/DOM tick per 100 ms. */
  private _progressFlush = throttle(() => {
    const m = this.deps.model;
    this.deps.status.update(m);
    this.deps.scheduleDraw();
    this._syncApplyEnabled();
  }, 100);

  private readonly _api: ApiClient;

  constructor(private deps: AnalysisDeps) {
    this._api = deps.api ?? defaultApiClient;
  }

  /** Subscribe to the queue stream and pull the initial queue/cluster state. */
  start(): void {
    this._bindSelectionAction();
    this._listenJobStream();
    void this.refreshQueueStatus();
    void this.fetchClusters();
    void this.fetchCoverage();
    void this.fetchProblems();
  }

  stop(): void {
    this._progressFlush.cancel();
    this._closeJobStream();
    if (this._selectionListenerBound) {
      this.deps.model.off("change", this._onModelChange);
      this._selectionListenerBound = false;
    }
  }

  /** Wire the cluster panel controls (colour toggle, resolution slider) and rebuild. */
  bindPanel(): void {
    const m = this.deps.model;

    const $hc = document.getElementById(
      "head-color-confident",
    ) as HTMLInputElement | null;
    if ($hc) {
      $hc.checked = m.headColorConfident;
      $hc.addEventListener("change", () => {
        m.headColorConfident = $hc.checked;
        m.saveLS();
        this.deps.scheduleDraw();
      });
    }

    const $cr = document.getElementById(
      "cluster-resolution-range",
    ) as HTMLInputElement | null;
    if ($cr) {
      // The slider indexes the server's resolution list rather than carrying
      // raw values — the set of resolutions is a server-side decision.
      this._syncResolutionSliders();
      // `input` fires continuously while the handle moves, `change` only on release.
      // Apply live so the map recolours under the drag; coalesce overlapping fetches
      // and refetch the final position once the in-flight one settles.
      const applyResolution = () => {
        const list = m.clusterResolutions;
        if (!list.length) return;
        this.setClusterResolutionByIndex(parseInt($cr.value, 10) || 0);
      };
      $cr.addEventListener("input", applyResolution);
      $cr.addEventListener("change", () =>
        this.finishClusterResolutionDrag(),
      );
    }

    const $rebuild = document.getElementById("btn-rebuild-clusters");
    if ($rebuild) {
      $rebuild.addEventListener("click", async () => {
        try {
          await this._api.postJSON("/api/clusters/rebuild", {});
          toast("Clustering queued…", "ok");
        } catch {
          /* api() already toasted */
        }
      });
    }

    this._bindClusterActions();
    this._renderWeightSliders();
    this._renderGenreWeightSliders();
    this._bindGenreWeightActions();

    // Fetch the Jacobian when the panel is opened, not on every drag: it costs
    // one projection per source, so it must be computed once and then applied
    // linearly while a slider moves.
    const $details = document.getElementById("cluster-weights-details");
    if ($details) {
      $details.addEventListener("toggle", () => {
        if (($details as HTMLDetailsElement).open) {
          this.deps.fetchWeightJacobian?.();
        }
      });
    }

    const $apply = document.getElementById("btn-apply-weights");
    if ($apply) {
      $apply.addEventListener("click", () => void this._applyWeights());
    }

    const $reset = document.getElementById("btn-reset-weights");
    if ($reset) {
      $reset.addEventListener("click", () => {
        // Undo slider drags only: back to the *applied* vector, and restore the
        // map to the base layout the Jacobian was evaluated at (dw = 0, exact).
        // No server round-trip — the applied layout is already cached.
        this._syncWeightSliders();
        this.deps.applyApproximateWeights?.(m.clusterWeights);
      });
    }

    const $defaults = document.getElementById("btn-default-weights");
    if ($defaults) {
      $defaults.addEventListener("click", () => {
        m.clusterWeights = { ...DEFAULT_CLUSTER_WEIGHTS };
        this._syncWeightSliders();
        void this._applyWeights();
      });
    }

    this._syncApplyEnabled();
    this._bindRetrigger();
    this._bindSelectionAction();
    this._syncColorControls();
  }

  /* ── Selection-scoped analysis ───────────────────────────── */

  private _bindSelectionAction(): void {
    if (this._selectionListenerBound) return;
    this._selectionListenerBound = true;
    this.deps.model.on("change", this._onModelChange);
    this._renderSelectionAction();
  }

  /** Render the Analyse-selected action for the current selection (or hide it). */
  private _renderSelectionAction(): void {
    const host = document.getElementById("analysis-selection");
    if (!host) return;
    host.replaceChildren();
    const count = this.deps.model.selected.size;
    if (count === 0) return;
    const btn = actionButton(`Analyse selected (${count})`, {
      title:
        "Queue any missing analysis stages for the selected tracks",
      onClick: () => void this._analyzeSelected(),
    });
    btn.disabled = this._analyzingSelection;
    host.appendChild(btn);
  }

  /** Queue missing analysis stages for the currently selected tracks only. */
  private async _analyzeSelected(): Promise<void> {
    const paths = [...this.deps.model.selected];
    if (!paths.length || this._analyzingSelection) return;
    this._analyzingSelection = true;
    this._renderSelectionAction();
    try {
      await this._api.postJSON("/api/embeddings/generate", {
        folder: "",
        recursive: true,
        stages: [],
        paths,
      });
      toast("Queued analysis for selected tracks", "ok");
      await this.refreshQueueStatus();
      await this.fetchCoverage();
      await this.fetchProblems();
    } catch {
      /* api() already toasted */
    } finally {
      this._analyzingSelection = false;
      this._renderSelectionAction();
    }
  }

  /* ── Analysis coverage + per-stage retrigger ─────────────── */

  /** Wire the forced "Re-run all" button; per-stage re-runs are row hover icons. */
  private _bindRetrigger(): void {
    const host = document.getElementById("analysis-retrigger");
    if (!host) return;
    host.replaceChildren();
    const all = document.createElement("button");
    all.type = "button";
    all.className = "analysis-retrigger-all";
    all.textContent = "Re-run all";
    all.title = "Re-run every per-track analysis stage, even where cached";
    all.addEventListener("click", () => void this._retrigger(null, "all stages"));
    host.appendChild(all);
  }

  /** Queue missing (or forced) work for one stage, or all stages. */
  private async _retrigger(stage: string | null, label: string): Promise<void> {
    const message =
      stage == null
        ? "Re-run every analysis stage for all tracks, even where cached?"
        : `Re-run ${label} for every track missing it?`;
    if (!confirmAction(message)) return;
    try {
      await this._api.postJSON("/api/embeddings/generate", {
        folder: "",
        recursive: true,
        stages: stage ? [stage] : [],
        force: stage == null,
      });
      toast(`Queued ${label}`, "ok");
      await this.refreshQueueStatus();
      await this.fetchCoverage();
      await this.fetchProblems();
    } catch {
      /* api() already toasted */
    }
  }

  /** Fetch per-track analysis coverage for the coverage panel. */
  async fetchCoverage(): Promise<void> {
    await this._coverageFetch.run();
  }

  private async _fetchCoverageOnce(): Promise<void> {
    try {
      const d = await this._api.api<CoverageResponse>(
        "/api/embeddings/status?folder=&recursive=1",
      );
      this._renderCoverage(d);
      // Remember per-source coverage so the genre weight sliders can flag a
      // source the server has off (or with no cached vectors), then re-render
      // them with that availability. MERT's gate is the same row's presence.
      this.deps.model.coverageSources = (d.sources ?? []).map((s) => ({
        id: s.id,
        done: s.done,
        pending: s.pending,
      }));
      this.deps.model.mertEnabled = (d.sources ?? []).some(
        (s) => s.id === "mert_l19",
      );
      this._renderGenreWeightSliders();
      this._renderSelectionAction();
    } catch {
      /* transient; the next drain refreshes it */
    }
  }

  /** Fetch the actionable "broken files" list behind the coverage counts. */
  async fetchProblems(): Promise<void> {
    try {
      const d = await this._api.api<ProblemsResponse>("/api/analysis/problems");
      this._problems = d;
      this._renderProblems(d);
    } catch {
      /* transient; the next drain refreshes it */
    }
  }

  /** Render the collapsible broken-files list; empty when nothing is broken. */
  private _renderProblems(d: ProblemsResponse): void {
    this._problemsReadOnly = this.deps.model.readOnly;
    const host = document.getElementById("analysis-problems");
    if (!host) return;
    const unfingerprinted = d.unfingerprinted ?? [];
    const failed = d.failed ?? [];
    host.replaceChildren();
    if (unfingerprinted.length + failed.length === 0) return;

    const details = document.createElement("details");
    details.className = "analysis-problems";
    const summary = document.createElement("summary");
    summary.textContent = `Broken files (${unfingerprinted.length + failed.length})`;
    summary.title =
      "Tracks that cannot be analysed: unreadable audio, or a stage that failed. " +
      "Click a row to find it on the map.";
    details.appendChild(summary);

    const list = document.createElement("div");
    list.className = "analysis-problem-list";
    for (const path of unfingerprinted)
      list.appendChild(this._problemRow(path, "unreadable (no fingerprint)", []));
    for (const f of failed)
      list.appendChild(this._problemRow(f.path, `${f.kinds.join(", ")} failed`, f.kinds));
    details.appendChild(list);
    host.appendChild(details);
  }

  /** One broken-file row: click to locate it, reveal in Finder, or retry its stages. */
  private _problemRow(
    path: string,
    reason: string,
    kinds: string[],
  ): HTMLElement {
    const row = document.createElement("div");
    row.className = "analysis-problem";
    row.title = path;

    const track = this.deps.model.trackByPath(path);
    const text = document.createElement("div");
    text.className = "analysis-problem-text";
    const name = document.createElement("span");
    name.className = "analysis-problem-name";
    name.textContent = track?.filename || path.split("/").pop() || path;
    const where = document.createElement("span");
    where.className = "analysis-problem-folder";
    where.textContent = [track?.folder, reason].filter(Boolean).join(" · ");
    text.append(name, where);
    text.addEventListener("click", () => this.deps.focusTrack?.(path));
    row.appendChild(text);

    // Reveal and retry hit admin-only routes; the shared user port is read-only.
    if (!this.deps.model.readOnly) {
      const reveal = document.createElement("button");
      reveal.type = "button";
      reveal.className = "analysis-problem-btn";
      reveal.textContent = "↗";
      reveal.title = "Reveal in Finder";
      reveal.addEventListener("click", (e) => {
        e.stopPropagation();
        if (this.deps.model.readOnly) return;
        const folder = track?.folder ?? path.split("/").slice(0, -1).join("/");
        void this._api.postJSON("/api/folders/reveal", { path: folder });
      });
      row.appendChild(reveal);

      if (kinds.length) {
        const retry = document.createElement("button");
        retry.type = "button";
        retry.className = "analysis-problem-btn";
        retry.textContent = "↻";
        retry.title = `Retry ${kinds.join(", ")}`;
        retry.addEventListener("click", (e) => {
          e.stopPropagation();
          void this._retryTrack(path, kinds);
        });
        row.appendChild(retry);
      }
    }
    return row;
  }

  /** Re-enqueue the failed stages for one track only. */
  private async _retryTrack(path: string, kinds: string[]): Promise<void> {
    if (this.deps.model.readOnly) return;
    try {
      await this._api.postJSON("/api/embeddings/generate", {
        folder: "",
        recursive: true,
        stages: kinds,
        paths: [path],
      });
      toast("Retrying analysis…", "ok");
      await this.refreshQueueStatus();
      await this.fetchCoverage();
      await this.fetchProblems();
    } catch {
      /* api() already toasted */
    }
  }

  /** Render one row per source: done / total with a progress bar. */
  /**
   * One row for the folder colour anchors build, cleared when it finishes.
   *
   * The anchors are a background computation rather than a queued stage, so they
   * do not appear in the per-source coverage; this row says the map is still
   * settling its folder families instead of silently showing the structural ones.
   */
  private _renderColorsProgress(m: Model): void {
    const host = document.getElementById("analysis-colors");
    if (!host) return;
    host.replaceChildren();
    const c = m.colorsProgress;
    if (!c) return;
    const line = document.createElement("div");
    line.className = "analysis-coverage-row";
    const head = document.createElement("div");
    head.className = "analysis-coverage-head";
    const name = document.createElement("span");
    name.className = "analysis-coverage-name";
    name.textContent = "Folder colours";
    const count = document.createElement("span");
    count.className = "analysis-coverage-count";
    count.textContent = c.total > 0 ? `${c.done} / ${c.total}` : `${c.done}`;
    head.append(name, count);
    const bar = document.createElement("span");
    bar.className = "analysis-coverage-bar";
    const fill = document.createElement("i");
    if (c.total > 0)
      fill.style.width = `${Math.round((100 * c.done) / c.total)}%`;
    bar.appendChild(fill);
    line.append(head, bar);
    line.title = `${phaseLabel(c.phase)} — the semantic colour anchors are gathered from the cached embeddings`;
    host.appendChild(line);
  }

  private _renderCoverage(d: CoverageResponse): void {
    const host = document.getElementById("analysis-coverage");
    if (!host) return;
    const total = d.tracks_total ?? 0;
    const fingerprinted = d.tracks_with_fingerprint ?? 0;
    // Failures come from the backend, already deduped by fingerprint against the
    // cache: a stale failure for a duplicate that is actually analysed is not a gap.
    // The status payload is already one row per source, in display order.
    const rows: CoverageRow[] = (d.sources ?? []).map((s) => ({
      id: s.id,
      label: s.label,
      stage: SOURCE_STAGE[s.id]?.stage ?? s.id,
      done: s.done,
      pending: s.pending,
      failed: s.failed,
      retrigger: SOURCE_STAGE[s.id]?.retrigger,
    }));

    // Per-stage failure counts (deduped: features and rhythm share one stage, so a
    // track whose features job failed must count once, not twice).
    const failedByStage = new Map<string, number>();
    for (const row of rows)
      failedByStage.set(
        row.stage,
        Math.max(failedByStage.get(row.stage) ?? 0, row.failed),
      );
    const failedTotal = [...failedByStage.values()].reduce((a, b) => a + b, 0);

    const mertDown = d.mert_model_ready === false;
    const summary = document.createElement("div");
    summary.className = "analysis-coverage-summary";
    summary.textContent =
      total > 0
        ? `${fingerprinted} / ${total} fingerprinted${
            failedTotal > 0 ? ` · ${failedTotal} failed` : ""
          }${mertDown ? " · MERT unavailable" : ""}`
        : "No tracks in the library yet.";
    if (failedTotal > 0)
      summary.title =
        "Some tracks could not be analysed (unreadable audio). " +
        "Hover a stage row and press its reload icon to retry.";
    if (mertDown)
      summary.title = `MERT model unavailable${d.mert_error ? `: ${d.mert_error}` : ""}`;
    host.replaceChildren(summary);

    if (total === 0) return;

    for (const row of rows) {
      const line = document.createElement("div");
      line.className = "analysis-coverage-row";

      const head = document.createElement("div");
      head.className = "analysis-coverage-head";

      const name = document.createElement("span");
      name.className = "analysis-coverage-name";
      name.textContent = row.label;
      head.appendChild(name);

      // The canonical row for a stage reveals a reload icon on hover, between the
      // label and its counts. Rows sharing a stage (Rhythm → features) or without
      // a per-track stage (Supervised) stay icon-free.
      if (row.retrigger) {
        const rerun = document.createElement("button");
        rerun.type = "button";
        rerun.className = "analysis-coverage-rerun";
        rerun.textContent = "↻";
        rerun.title = `Re-run ${row.label} for every track missing it`;
        rerun.setAttribute("aria-label", `Re-run ${row.label}`);
        rerun.addEventListener("click", () =>
          void this._retrigger(row.stage, row.label),
        );
        head.appendChild(rerun);
      }

      const count = document.createElement("span");
      count.className = "analysis-coverage-count";
      count.textContent = `${row.done} / ${total}`;
      if (row.pending > 0) count.classList.add("has-pending");
      // A short bar with terminal failures is a real gap, not pending work: flag
      // it and point at the row's re-run icon.
      const failed = row.failed;
      if (failed > 0) count.classList.add("has-failed");
      head.appendChild(count);

      const bar = document.createElement("span");
      bar.className = "analysis-coverage-bar";
      const fill = document.createElement("i");
      fill.style.width = `${Math.round((row.done / total) * 100)}%`;
      if (row.pending > 0) fill.classList.add("has-pending");
      bar.appendChild(fill);

      line.append(head, bar);
      if (row.id === "mert_l19" && mertDown) {
        count.classList.add("has-failed");
        line.title = `MERT model unavailable${d.mert_error ? `: ${d.mert_error}` : ""}`;
      } else {
        line.title = `${row.done} of ${total} analysed${
          row.pending > 0 ? `, ${row.pending} pending` : ""
        }${failed > 0 ? `, ${failed} failed (retrigger to retry)` : ""}`;
      }
      host.appendChild(line);
    }
  }

  /** Build one weight row per source, from the shared default/label maps. */
  private _renderWeightSliders(): void {
    const host = document.getElementById("cluster-weights");
    if (!host) return;
    const m = this.deps.model;
    this._buildWeightSliders(host, Object.keys(DEFAULT_CLUSTER_WEIGHTS), {
      read: (source) => m.clusterWeights[source] ?? 0,
      onInput: (weights) => this.deps.applyApproximateWeights?.(weights),
    });
  }

  /**
   * Build a source-weight slider block (rows + readout + drag handler). The single
   * implementation shared by the legacy Combined-map panel (`#cluster-weights`)
   * and the Genre map preview (`#genre-weights`), so the widget logic lives once.
   * ``read`` supplies each slider's starting value; ``onInput`` receives the full
   * clamped vector whenever a handle moves.
   */
  private _buildWeightSliders(
    host: HTMLElement,
    sources: readonly string[],
    opts: {
      read(source: string): number;
      onInput(weights: Record<string, number>): void;
      /** Optional per-source availability; an unavailable source's slider is
       *  disabled (the server has its stage off, or no cached vectors yet). */
      available?(source: string): boolean;
    },
  ): void {
    host.replaceChildren();
    for (const source of sources) {
      const row = document.createElement("label");
      row.className = "cluster-weight-row";

      // Label + readout sit above the slider so the row reads as a named control
      // instead of three squeezed columns.
      const head = document.createElement("span");
      head.className = "cluster-weight-head";
      const name = document.createElement("span");
      name.className = "cluster-weight-name";
      name.textContent = CLUSTER_WEIGHT_LABELS[source] ?? source;
      const value = document.createElement("span");
      value.className = "cluster-weight-value";
      value.textContent = formatSourceWeight(opts.read(source));
      head.append(name, value);

      const input = document.createElement("input");
      input.type = "range";
      input.min = "0";
      input.max = "1";
      input.step = "0.05";
      input.dataset.source = source;
      input.value = String(opts.read(source));
      input.title =
        CLUSTER_WEIGHT_DESCRIPTIONS[source] ??
        `Relative influence of the ${source} source`;

      row.append(head, input);
      if (opts.available && !opts.available(source)) {
        // Unavailable: the source cannot contribute right now (server stage off).
        // Keep its canonical weight — never silently rewrite it — but disable the
        // slider so a drag cannot imply it works.
        input.disabled = true;
        input.title = `${name.textContent} is unavailable — its stage is off on this server`;
        row.classList.add("unavailable");
        const note = document.createElement("span");
        note.className = "cluster-weight-unavailable";
        note.textContent = "unavailable";
        row.appendChild(note);
      } else {
        input.addEventListener("input", () => {
          value.textContent = formatSourceWeight(input.valueAsNumber);
          // Approximate the layout live; the full re-cluster + refit waits for
          // Apply, so dragging never blocks on the expensive path.
          opts.onInput(this._readSliderHost(host, sources, opts));
        });
      }
      host.appendChild(row);
    }
  }

  /** Read a slider block's live values into a complete weight map. */
  private _readSliderHost(
    host: HTMLElement,
    sources: readonly string[],
    opts: { read(source: string): number },
  ): Record<string, number> {
    const weights: Record<string, number> = {};
    for (const source of sources) {
      const input = host.querySelector<HTMLInputElement>(
        `input[data-source="${source}"]`,
      );
      weights[source] = input
        ? clamp(input.valueAsNumber, 0, 1)
        : opts.read(source);
    }
    return weights;
  }

  /** Mirror a weight vector onto a slider block's inputs (e.g. after Reset). */
  private _syncSliderHost(
    host: HTMLElement | null,
    sources: readonly string[],
    vector: Record<string, number>,
  ): void {
    if (!host) return;
    for (const source of sources) {
      const input = host.querySelector<HTMLInputElement>(
        `input[data-source="${source}"]`,
      );
      if (input) input.value = String(vector[source] ?? 0);
      const readout = input?.closest(".cluster-weight-row")?.querySelector(
        ".cluster-weight-value",
      );
      if (readout) readout.textContent = formatSourceWeight(vector[source] ?? 0);
    }
  }

  /** Mirror the model's weight vector onto the sliders (e.g. after Reset). */
  private _syncWeightSliders(): void {
    this._syncSliderHost(
      document.getElementById("cluster-weights"),
      Object.keys(DEFAULT_CLUSTER_WEIGHTS),
      this.deps.model.clusterWeights,
    );
  }

  /* ── Read-only influences (View options) ───────────────────
   * The backend's projection-settings payload describes every source and the
   * fixed processing rules. Editable sources already have a slider in the
   * Common/Genre editor above, so this list only shows the remaining (fixed or
   * inactive) ones — never a duplicate second editor. */

  renderProjectionSettings(
    settings: ProjectionSettings | null,
    error?: string,
  ): void {
    const host = document.getElementById("influence-sources");
    const fixedHost = document.getElementById("influence-fixed");
    if (!host || !fixedHost) return;
    host.replaceChildren();
    fixedHost.replaceChildren();
    if (!settings) {
      if (error) {
        const note = document.createElement("p");
        note.className = "influence-empty";
        note.textContent = error;
        host.appendChild(note);
      }
      return;
    }

    // Every source with an editable row above is omitted here (its slider owns
    // it, even when disabled for an unavailable capability). What remains is the
    // fixed or absent contribution list.
    const editableKeys = new Set(settings.weights_editable_keys);
    const rows = settings.sources.filter((s) => !editableKeys.has(s.id));
    if (rows.length === 0) {
      const note = document.createElement("p");
      note.className = "influence-empty";
      note.textContent = "Every influence is editable above.";
      host.appendChild(note);
    }
    for (const source of rows) {
      const row = document.createElement("div");
      row.className = "influence-source";
      if (!source.available) row.classList.add("unavailable");

      const name = document.createElement("span");
      name.className = "influence-source-name";
      name.textContent = CLUSTER_WEIGHT_LABELS[source.id] ?? source.id;
      name.title =
        CLUSTER_WEIGHT_DESCRIPTIONS[source.id] ??
        `Relative influence of the ${source.id} source`;

      const value = document.createElement("span");
      value.className = "influence-source-weight";
      value.textContent = formatSourceWeight(source.weight);

      const reason = document.createElement("span");
      reason.className = "influence-source-reason";
      reason.textContent = this._influenceReason(source, settings);
      row.append(name, value, reason);
      host.appendChild(row);
    }

    this._renderFixedInfluences(fixedHost, settings);
  }

  /** Why a non-editable source cannot be adjusted in the active lens. */
  private _influenceReason(
    source: ProjectionSettings["sources"][number],
    settings: ProjectionSettings,
  ): string {
    if (!source.available) return "unavailable";
    if (!source.in_lens) return "not in lens";
    if (Math.abs(source.weight) < 1e-9) return "inactive";
    return settings.weights_editable ? "fixed" : "fixed by lens";
  }

  /** Render the fixed transformation rules as readouts, never fake sliders. */
  private _renderFixedInfluences(
    host: HTMLElement,
    settings: ProjectionSettings,
  ): void {
    const details = document.createElement("details");
    details.className = "influence-processing";
    const summary = document.createElement("summary");
    summary.textContent = "Processing (effective)";
    details.appendChild(summary);

    const group = (title: string, rows: [string, string][]) => {
      const heading = document.createElement("div");
      heading.className = "influence-group-heading";
      heading.textContent = title;
      details.appendChild(heading);
      for (const [label, value] of rows) {
        const row = document.createElement("div");
        row.className = "influence-fixed-row";
        const name = document.createElement("span");
        name.className = "influence-fixed-name";
        name.textContent = label;
        const val = document.createElement("span");
        val.className = "influence-fixed-value";
        val.textContent = value;
        row.append(name, val);
        details.appendChild(row);
      }
    };

    const b = settings.budget;
    const fb = settings.folder_basis;
    const cs = settings.coarse_schedule;
    const af = settings.audio_features;
    group("Projection", [
      ["Recipe", settings.recipe],
      ["Method", settings.method],
      ["Dimensions", String(settings.dims)],
      ["PCA dim", String(settings.pca_dim ?? "")],
    ]);
    group("Folder basis", [
      ["Weighting", fb.scale_folders === false ? "off" : "on"],
      ["Mode", fb.mode],
      ["Boost", formatSourceWeight(fb.boost)],
      ["Depth boost", formatSourceWeight(fb.depth_boost)],
    ]);
    group("Final fit", [
      [
        "Iterations",
        `${b.tsne_n_iter} (recipe default ${b.default_tsne_n_iter})`,
      ],
      [
        "Early exaggeration",
        `${b.tsne_early_exaggeration_iter} (recipe default ${b.default_tsne_early_exaggeration_iter})`,
      ],
      ["Final exaggeration", formatSourceWeight(b.final_exaggeration)],
    ]);
    group("Sample-init hierarchy", [
      ["Levels", String(cs.fraction_count)],
      [
        "Fraction range",
        `${this._formatFraction(cs.min_fraction)} → ${this._formatFraction(cs.max_fraction)}`,
      ],
      ["Iteration budget", String(cs.iteration_budget)],
      ["Early exaggeration", String(cs.early_exaggeration_iter)],
      ["Perplexity gamma", formatSourceWeight(cs.perplexity_gamma)],
      ["Perplexity rule", cs.perplexity_rule],
    ]);
    group("Final perplexity", [
      ["Rule", settings.final_perplexity.rule],
      [
        "Override",
        settings.final_perplexity.override == null
          ? "none (default)"
          : String(settings.final_perplexity.override),
      ],
      [
        "Resolved",
        settings.final_perplexity.resolved == null
          ? "runtime count"
          : String(settings.final_perplexity.resolved),
      ],
    ]);
    group("Audio features", [
      ["Blend", formatSourceWeight(af.blend)],
      ["Mask", this._formatMask(af.mask, af.dim)],
      ["Dimensions", String(af.dim)],
    ]);
    const note = document.createElement("p");
    note.className = "influence-fixed-note";
    note.textContent = settings.final_perplexity.note;
    details.appendChild(note);
    host.appendChild(details);
  }

  /** ``1/256`` style for power-of-two fractions, else a compact decimal. */
  private _formatFraction(v: number): string {
    if (v > 0 && v < 1) {
      const inv = 1 / v;
      if (Math.abs(inv - Math.round(inv)) < 1e-9) return `1/${Math.round(inv)}`;
    }
    return formatSourceWeight(v);
  }

  /** ``6 dims · all on`` for an all-ones mask, else the explicit on/off list. */
  private _formatMask(mask: number[], dim: number): string {
    const on = mask.filter((v) => v >= 0.5).length;
    if (on === mask.length) return `${dim} dims · all on`;
    return `${on}/${dim} on · ${mask.map((v) => (v >= 0.5 ? "1" : "0")).join("")}`;
  }

  /** Audio-feature recipe to persist alongside a rebuild when ``features`` is active.
   *
   *  The map request sends the same blend/mask from ``model.projectionTuning``;
   *  including it here (and when those sliders change) keeps the clustering
   *  space identical to the map for every slider state. Omitted when the
   *  features block carries zero weight, where the recipe cannot affect clusters.
   */
  private _featuresRecipePayload(
    weights: Record<string, number>,
  ): Record<string, number | string> {
    if ((weights.features ?? 0) <= 0) return {};
    const t = this.deps.model.projectionTuning;
    return {
      features_blend: t.featuresBlend,
      features_mask: t.featuresMask,
    };
  }

  /** Re-cluster after a projection-tuning feature blend/mask change. */
  async applyFeatureRecipe(): Promise<void> {
    const m = this.deps.model;
    const genreActive = m.lens().id === "genre_full";
    const weights = genreActive ? m.genreWeights : m.clusterWeights;
    if ((weights.features ?? 0) <= 0) return;
    const t = m.projectionTuning;
    try {
      await this._api.postJSON("/api/clusters/rebuild", {
        weights,
        features_blend: t.featuresBlend,
        features_mask: t.featuresMask,
      });
      toast("Re-clustering with updated audio features…", "ok");
    } catch {
      /* api() already toasted */
    }
  }

  /** Read the live slider values into a complete weight map. */
  private _readWeightSliders(): Record<string, number> {
    const m = this.deps.model;
    const host = document.getElementById("cluster-weights");
    return this._readSliderHost(
      host ?? document.body,
      Object.keys(DEFAULT_CLUSTER_WEIGHTS),
      { read: (s) => m.clusterWeights[s] ?? 0 },
    );
  }

  /** Restore both weight vectors to their production defaults, committing the
   *  active lens's vector server-side so clusters and the map follow. */
  async resetWeightDefaults(): Promise<void> {
    const m = this.deps.model;
    const equal = (
      a: Record<string, number>,
      b: Record<string, number>,
    ): boolean => {
      const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
      for (const k of keys) {
        if (Math.abs((a[k] ?? 0) - (b[k] ?? 0)) > 1e-9) return false;
      }
      return true;
    };
    const genreActive = m.lens().id === "genre_full";
    const clusterChanged = !equal(m.clusterWeights, DEFAULT_CLUSTER_WEIGHTS);
    const genreChanged = !equal(m.genreWeights, GENRE_FULL_WEIGHTS);
    m.genreDraft = null;
    this._genrePreviewHeld = false;
    this._genreRefitFailed = false;
    m.clusterWeights = { ...DEFAULT_CLUSTER_WEIGHTS };
    m.genreWeights = { ...GENRE_FULL_WEIGHTS };
    m.saveLS();
    this._syncWeightSliders();
    this._syncGenreSliders();
    this._syncGenreDraftUI(false);
    if (genreActive) {
      if (!genreChanged) return;
      await this._applyGenreWeights();
      return;
    }
    if (!clusterChanged) return;
    const weights = m.clusterWeights;
    try {
      await this._api.postJSON("/api/clusters/rebuild", {
        weights,
        ...this._featuresRecipePayload(weights),
      });
      toast("Re-clustering with default weights…", "ok");
      await this.deps.refreshProjection?.();
      this.deps.fetchWeightJacobian?.();
    } catch {
      /* api() already toasted */
    }
  }

  /** Read the live slider values into the model and re-cluster + re-layout. */
  private async _applyWeights(): Promise<void> {
    const m = this.deps.model;
    const weights = this._readWeightSliders();
    m.clusterWeights = weights;
    m.saveLS();
    try {
      await this._api.postJSON("/api/clusters/rebuild", {
        weights,
        ...this._featuresRecipePayload(weights),
      });
      toast("Re-clustering with new weights…", "ok");
      // The layout is re-weighted independently of the cluster job, so refresh on
      // success only — a rejected vector would fail the projection the same way.
      // Await it before the Jacobian: the base pass must land first for the map
      // to respond, and the Jacobian's S+1 fits must not contend with it.
      await this.deps.refreshProjection?.();
      // The Jacobian was evaluated at the *old* weights, so the next drag would
      // step from a stale base; refetch it at the applied weights.
      this.deps.fetchWeightJacobian?.();
    } catch {
      /* api() already toasted */
    }
  }

  /* ── Genre map weights (view-options draft/apply) ──────────
   * The genre recipe's eight tunable sources preview through the Jacobian while
   * dragging; only Apply commits the vector (persist + cluster rebuild + exact
   * refit). A draft is never written to disk and never triggers a request on its
   * own — it is a live preview anchored at the applied baseline. */

  private _genreSliderHost(): HTMLElement | null {
    return document.getElementById("genre-weights");
  }

  private _currentGenreWeights(): Record<string, number> {
    const m = this.deps.model;
    return m.genreDraft ?? m.genreWeights;
  }

  /** Build the genre weight sliders in view-options (reuses the shared builder). */
  private _renderGenreWeightSliders(): void {
    const host = this._genreSliderHost();
    if (!host) return;
    this._buildWeightSliders(host, GENRE_FULL_SOURCES, {
      read: (source) => this._currentGenreWeights()[source] ?? 0,
      onInput: (weights) => this._onGenreDraft(weights),
      available: (source) => this._genreSourceAvailable(source),
    });
  }

  /** Whether a genre contributor's slider should be enabled.
   *
   *  A slider is disabled only when the server explicitly has that source's stage
   *  off (MERT, layer-7) or there are no cached vectors for it yet — dragging an
   *  unavailable source could not change the map. A source at weight 0 is NOT
   *  disabled: with a Jacobian available it can always be dragged up.
   */
  private _genreSourceAvailable(source: string): boolean {
    const m = this.deps.model;
    const optional = source === "mert_l19" || source === "maest_layer7";
    // Before the coverage poll lands, use the capability gates the status
    // bootstrap learned; normal sources stay optimistic rather than disabled on
    // a guess.
    if (m.coverageSources.length === 0) {
      if (source === "mert_l19") return m.mertEnabled;
      if (source === "maest_layer7") return m.genreFullEnabled;
      return true;
    }
    // maest_logits and maest share one cache source ("maest"). Coverage is
    // authoritative for optional stages: their rows are only reported when the
    // server wires them, so row presence is the stage gate; ordinary sources
    // also need at least one cached vector before a drag can matter.
    const rowId = source === "maest_logits" ? "maest" : source;
    const row = m.coverageSources.find((s) => s.id === rowId);
    if (!row) return !optional;
    return optional || row.done > 0;
  }

  /** Wire the genre Apply / Reset / Defaults actions. */
  private _bindGenreWeightActions(): void {
    const $apply = document.getElementById("btn-genre-apply");
    if ($apply) {
      $apply.addEventListener("click", () => void this._applyGenreWeights());
    }
    const $reset = document.getElementById("btn-genre-reset");
    if ($reset) {
      $reset.addEventListener("click", () => this._resetGenreWeights());
    }
    const $defaults = document.getElementById("btn-genre-defaults");
    if ($defaults) {
      $defaults.addEventListener("click", () => this._defaultsGenreDraft());
    }
    this._syncGenreDraftUI(false);
  }

  /** Mirror the current applied/draft vector onto the genre sliders. */
  private _syncGenreSliders(): void {
    this._syncSliderHost(
      this._genreSliderHost(),
      GENRE_FULL_SOURCES,
      this._currentGenreWeights(),
    );
  }

  /** A genre slider moved: preview via the Jacobian, never save or request. */
  private _onGenreDraft(weights: Record<string, number>): void {
    const m = this.deps.model;
    m.genreDraft = { ...weights };
    // A fresh preview supersedes any earlier refit-failed state.
    this._genreRefitFailed = false;
    // Only a real Jacobian preview moves the dots; without one the exact applied
    // positions are held (never faked).
    const previewed = this.deps.applyApproximateWeights?.(weights) ?? false;
    // A held preview makes the on-screen positions approximate; record it so a
    // later failed approximation cannot claim the map is still exact.
    if (previewed) this._genrePreviewHeld = true;
    this._syncGenreDraftUI(previewed);
  }

  /** Commit a normalized genre vector: persist, rebuild clusters, exact refit.
   *
   *  Coherence: the cluster rebuild is awaited BEFORE anything is committed
   *  locally, so a failed post leaves the applied vector, the draft and its
   *  preview exactly as they were (nothing was applied server-side). Only a
   *  successful rebuild commits the vector, persists it, and clears the draft. If
   *  the subsequent exact refit fails, the committed vector is retained (the
   *  server did apply it) but the map is labelled refit-pending rather than
   *  claimed exact. The controls are disabled for the duration, serialising Apply
   *  against the queue's single dedupe key. */
  private async _applyGenreWeights(): Promise<void> {
    const m = this.deps.model;
    if (this._genreApplying) return;
    const applied = this._normalizeGenreWeights(this._currentGenreWeights());
    if (!applied) {
      toast("Genre weights must include a nonzero source", "warn");
      return;
    }
    this._genreApplying = true;
    this._setGenreControlsDisabled(true);
    try {
      await this._api.postJSON("/api/clusters/rebuild", {
        recipe: "genre_full",
        weights: applied,
      });
      // The server applied the vector — commit it locally now.
      m.genreWeights = { ...applied };
      m.genreDraft = null;
      this._genrePreviewHeld = false;
      this._genreRefitFailed = false;
      m.saveLS();
      // The applied baseline moved, so any cached Jacobian is stale; the exact
      // refit below then re-bases it.
      this.deps.invalidateWeightJacobian?.();
      this._syncGenreSliders();
      this._syncGenreDraftUI(false);
      toast("Re-clustering with new genre weights…", "ok");
      try {
        // Exact refit at the new vector, then re-base the Jacobian there.
        await this.deps.refreshProjection?.();
        this.deps.fetchWeightJacobian?.();
      } catch {
        // The server applied the vector but the exact refit failed: retain the
        // applied vector (never roll the server back), but never claim the map is
        // exact — label it pending and make retry actionable.
        this._genreRefitFailed = true;
        this._syncGenreSliders();
        this._syncGenreDraftUI(false);
        toast(
          "Genre weights applied, but the map refit failed — press Apply to retry",
          "error",
        );
      }
    } catch {
      // The cluster rebuild failed server-side: the applied vector, the draft and
      // its preview are left intact, and the note keeps reading "not applied".
      // postJSON already toasted the underlying error; add a clear state message
      // so it is obvious nothing was applied.
      toast("Genre weights not applied — cluster rebuild failed", "error");
    } finally {
      this._genreApplying = false;
      this._setGenreControlsDisabled(false);
      this._syncGenreDraftUI(this._genrePreviewHeld);
    }
  }

  /** Disable/enable every genre control while an Apply is in flight (serial). */
  private _setGenreControlsDisabled(disabled: boolean): void {
    for (const id of [
      "btn-genre-apply",
      "btn-genre-reset",
      "btn-genre-defaults",
    ]) {
      const el = document.getElementById(id) as HTMLButtonElement | null;
      if (el) el.disabled = disabled;
    }
    const host = this._genreSliderHost();
    if (host) {
      for (const input of host.querySelectorAll<HTMLInputElement>(
        "input[type='range']",
      )) {
        input.disabled = disabled;
      }
    }
  }

  /** Cancel a draft: snap the sliders back to the applied vector and restore the
   *  baseline exact layout. No server round-trip: the applied layout is already
   *  cached, so ``restoreExactWeightBaseline`` restores it locally; only a cache
   *  miss falls back to a refetch (still cheap). */
  private _resetGenreWeights(): void {
    const m = this.deps.model;
    m.genreDraft = null;
    this._genrePreviewHeld = false;
    this._genreRefitFailed = false;
    this._syncGenreSliders();
    const previewed = this.deps.applyApproximateWeights?.(m.genreWeights) ?? false;
    if (!previewed) {
      // No Jacobian to step back to the baseline: the exact applied positions are
      // the applied layout, cached locally (no HTTP). A cache miss refetches.
      if (!(this.deps.restoreExactWeightBaseline?.() ?? false)) {
        void this.deps.refreshProjection?.();
      }
    }
    this._syncGenreDraftUI(false);
  }

  /** Load the recipe defaults as a draft (shows as draft until Apply commits). */
  private _defaultsGenreDraft(): void {
    const m = this.deps.model;
    m.genreDraft = { ...GENRE_FULL_WEIGHTS };
    this._genreRefitFailed = false;
    this._syncGenreSliders();
    const previewed = this.deps.applyApproximateWeights?.(m.genreDraft) ?? false;
    if (previewed) this._genrePreviewHeld = true;
    this._syncGenreDraftUI(previewed);
  }

  /** Normalise a draft to a finite, nonnegative, nonzero vector (or null if all-zero). */
  private _normalizeGenreWeights(
    raw: Record<string, number>,
  ): Record<string, number> | null {
    let sum = 0;
    const out: Record<string, number> = {};
    for (const key of GENRE_FULL_SOURCES) {
      const n = Number(raw[key]);
      const v = Number.isFinite(n) ? clamp(n, 0, 1) : 0;
      out[key] = v;
      sum += v;
    }
    return sum > 1e-9 ? out : null;
  }

  /** Reflect draft state on the genre controls: draft note + Apply/Cancel enabled. */
  private _syncGenreDraftUI(previewed = true): void {
    const m = this.deps.model;
    const draft = m.genreDraft != null;
    const note = document.getElementById("genre-weights-note");
    if (note) {
      note.textContent = this._genreRefitFailed
        ? "Applied — refit pending; positions not exact yet. Press Apply to retry."
        : draft
          ? previewed
            ? "Draft — not applied yet"
            : // A preview is already held on screen: the positions are NOT exact, so
              // do not claim they are. Only say "exact positions held" when the map
              // really is still the applied baseline.
              this._genrePreviewHeld
              ? "Draft — preview unavailable"
              : "Draft — preview unavailable; exact positions held"
          : "";
    }
    const setDisabled = (id: string, disabled: boolean) => {
      const el = document.getElementById(id) as HTMLButtonElement | null;
      if (el) el.disabled = disabled;
    };
    // A pending refit keeps Apply armed so the user can retry; the vector is
    // committed (no draft to cancel), so Reset stays off.
    setDisabled("btn-genre-apply", this._genreRefitFailed ? false : !draft);
    setDisabled("btn-genre-reset", !draft);
  }

  /** Disable Apply while a cluster job is outstanding: the queue's single
   *  ``"library"`` dedupe key would coalesce the request into the running one. */
  private _syncApplyEnabled(): void {
    const $apply = document.getElementById(
      "btn-apply-weights",
    ) as HTMLButtonElement | null;
    const kinds = this.deps.model.queueStatus?.kinds;
    const clusterBusy = (kinds?.cluster?.outstanding ?? 0) > 0;
    const trainBusy = (kinds?.supervise?.outstanding ?? 0) > 0;
    if ($apply) {
      $apply.disabled = clusterBusy;
      $apply.title = clusterBusy
        ? "A cluster job is already queued — it will use the current weights"
        : "Re-cluster and re-layout with these weights";
    }
    // The head panel owns the Train button; the queue only tells it to lock.
    this.deps.head?.syncTrainEnabled(trainBusy);
  }

  /* ── Cluster panel ──────────────────────────────────────── */

  /** Cycle the dot-colouring mode; shared by the panel select and the hotkeys. */
  cycleColorMode(dir: 1 | -1 = 1): void {
    const m = this.deps.model;
    this.applyColorMode(stepColorMode(m.colorMode, dir), true);
  }

  /**
   * Set the dot-colouring mode; shared by the panel select, the top tabber and the
   * hotkeys. *warn* explains when cluster colouring cannot apply (no clusters).
   */
  applyColorMode(mode: ColorMode, warn: boolean): void {
    const m = this.deps.model;
    if (mode === "cluster" && !m.clustersAvailable) {
      // Never claim a colouring that cannot apply; say why and leave the mode be.
      if (warn) toast(this._clusterUnavailableReason(), "warn");
      this._syncColorControls();
      return;
    }
    m.colorMode = mode;
    // Leaving cluster colouring drops any bloom-level overhang back to the
    // active granularity.
    if (mode !== "cluster") m.clusterBloomOffset = 0;
    m.saveLS();
    // Predicted folders are only needed for their colour mode, so they are
    // fetched on first use rather than walking the library at every startup.
    if (mode === "head" && !m.folderPredictionsLoaded) {
      void this.fetchFolderPredictions();
    }
    this.deps.scheduleDraw();
    this._syncColorControls();
  }

  /** Step the selection-bloom cursor; shared by **D** / **Shift+D**. */
  moveSelectionBloom(dir: 1 | -1 = 1): void {
    this.applySelectionBloom(stepColorMode(this.deps.model.selectionBloom, dir));
  }

  /**
   * Point the selection-bloom cursor at *mode*. Independent of ``colorMode``, so
   * the map can be coloured by one variable and bloom by another. A colour the
   * cursor cannot place (cluster with no clusters, predicted folder with no head)
   * simply blooms nothing; the cursor still moves, so the choice is never lost.
   */
  applySelectionBloom(mode: ColorMode): void {
    const m = this.deps.model;
    m.selectionBloom = mode;
    // Moving the bloom cursor off cluster clears any finer/coarser overhang so
    // returning to cluster starts at the active granularity again.
    if (mode !== "cluster") m.clusterBloomOffset = 0;
    m.saveLS();
    if (mode === "cluster" && !m.clustersAvailable) {
      toast(this._clusterUnavailableReason(), "warn");
    }
    // Predicted folders are only needed for the head colour/bloom, so a cursor
    // move onto "head" fetches them the same way the colour mode does.
    if (mode === "head") {
      if (!m.folderPredictionsLoaded) {
        void this.fetchFolderPredictions();
      } else if (!m.folderPredictionsAvailable) {
        toast("Train the folder head to bloom by predicted folder", "warn");
      }
    }
    (this.deps.scheduleHoverDraw ?? this.deps.scheduleDraw)();
  }

  /** Invalidate the cached predictions (the head changed) and refetch if in use. */
  refreshFolderPredictions(): void {
    const m = this.deps.model;
    m.folderPredictionsLoaded = false;
    if (m.colorMode === "head") void this.fetchFolderPredictions();
  }

  /** Fetch the head's nearest learned folder per track. */
  async fetchFolderPredictions(): Promise<void> {
    return this._predictionsFetch.run();
  }

  private async _fetchFolderPredictions(): Promise<void> {
    const m = this.deps.model;
    // The fetch walks the library, so show it is working in the status bar.
    m.folderPredictionsLoading = true;
    this.deps.status.update(m);
    try {
      const d = await this._api.api<PredictionsResponse>("/api/supervised/predictions");
      m.folderPredictionsAvailable = Boolean(d.available);
      m.folderPredictions = new Map(Object.entries(d.assignments ?? {}));
      m.folderPredictionMatches = new Set(d.matched ?? []);
      m.folderPredictionsLoaded = true;
      if (!d.available && m.colorMode === "head") {
        toast("Train the folder head to colour by predicted folder", "warn");
      } else if (!d.available && m.selectionBloom === "head") {
        toast("Train the folder head to bloom by predicted folder", "warn");
      }
      this.deps.scheduleDraw();
    } catch {
      /* api() already toasted */
    } finally {
      m.folderPredictionsLoading = false;
      this.deps.status.update(m);
    }
  }

  /** Why cluster colouring cannot apply yet, for the disabled option's tooltip. */
  private _clusterUnavailableReason(): string {
    const m = this.deps.model;
    if (m.queueStatus?.models?.maest_ready === false) {
      return "Waiting for the MAEST model to load…";
    }
    const clusterKind = m.queueStatus?.kinds?.cluster;
    if (clusterKind && clusterKind.outstanding > 0) return "Clustering…";
    return "No clusters yet — rebuilding…";
  }

  /** Reflect cluster availability on the panel's own controls only.
   *
   *  This is the whole of a cluster fetch's DOM debt: it may change whether the
   *  resolution slider can be used, never the lens/colour/dimensionality/budget
   *  the View options folds derive from. */
  private _syncClusterControls(): void {
    const $cr = document.getElementById(
      "cluster-resolution-range",
    ) as HTMLInputElement | null;
    if ($cr) $cr.disabled = !this.deps.model.clustersAvailable;
    const $hc = document.getElementById(
      "head-color-confident",
    ) as HTMLInputElement | null;
    if ($hc) $hc.checked = this.deps.model.headColorConfident;
  }

  /**
   * Switch the active cluster level from cached per-resolution snapshots.
   */
  private _applyClusterLevel(resolution: number): boolean {
    const m = this.deps.model;
    const assignments = m.clusterLevelAssignments.get(resolution);
    const names = m.clusterLevelNames.get(resolution);
    const sizes = m.clusterLevelSizes.get(resolution);
    if (!assignments || !names || !sizes) return false;
    m.clusterResolution = resolution;
    m.clusterAssignments = assignments;
    m.clusterNames = names;
    m.clusterSizes = sizes;
    m.clusterCentroidPaths =
      m.clusterLevelCentroidPaths.get(resolution) ?? new Map();
    this._syncResolutionSliders();
    this._renderClusterPanel();
    this._syncClusterControls();
    this.deps.refreshSelectionOverlay?.();
    this.deps.scheduleDraw();
    return true;
  }

  /**
   * Set cluster granularity from a slider index (0-based into
   * `model.clusterResolutions`). Shared by the sidebar slider and the
   * selected-tracks overlay's Clusters tab so both drive the same level.
   * While dragging, previews cluster colouring without changing the user's
   * chosen colour mode; `finishClusterResolutionDrag` restores it on release.
   */
  setClusterResolutionByIndex(index: number): void {
    const m = this.deps.model;
    const list = m.clusterResolutions;
    if (!list.length) return;
    const target = list[clamp(index, 0, list.length - 1)];
    this._previewClusterColoring();
    if (!this._applyClusterLevel(target)) {
      m.clusterResolution = target;
      this._syncResolutionSliders();
      this.deps.refreshSelectionOverlay?.();
      void this.fetchClusters();
    }
  }

  /** Commit a granularity drag and revert any temporary cluster-colour preview. */
  finishClusterResolutionDrag(): void {
    const m = this.deps.model;
    if (this._colorModeBeforeDrag !== null) {
      m.colorMode = this._colorModeBeforeDrag;
      this._colorModeBeforeDrag = null;
      this.deps.scheduleDraw();
      this._syncColorControls();
    }
    m.saveLS();
  }

  /** Show cluster colours during a granularity drag without persisting the mode. */
  private _previewClusterColoring(): void {
    const m = this.deps.model;
    if (m.colorMode === "cluster") return;
    if (this._colorModeBeforeDrag === null) this._colorModeBeforeDrag = m.colorMode;
    m.colorMode = "cluster";
    this.deps.scheduleDraw();
    this._syncColorControls();
  }

  /** Index of the resolution in *list* closest to *resolution*. */
  private _resolutionIndex(list: number[], resolution: number): number {
    let best = 0;
    for (let i = 1; i < list.length; i++) {
      if (
        Math.abs(list[i] - resolution) <
        Math.abs(list[best] - resolution)
      ) {
        best = i;
      }
    }
    return best;
  }

  /** Nearest available resolution to *resolution* (or *resolution* if none). */
  private _nearestResolution(list: number[], resolution: number): number {
    if (!list.length) return resolution;
    return list[this._resolutionIndex(list, resolution)];
  }

  /** Mirror model.clusterResolution onto both granularity sliders. */
  private _syncResolutionSliders(): void {
    const list = this.deps.model.clusterResolutions;
    if (!list.length) return;
    const max = String(list.length - 1);
    const idx = String(
      this._resolutionIndex(list, this.deps.model.clusterResolution),
    );
    const $cr = document.getElementById(
      "cluster-resolution-range",
    ) as HTMLInputElement | null;
    if ($cr) {
      $cr.max = max;
      $cr.value = idx;
    }
    const $overlay = document.querySelector<HTMLInputElement>(
      "#selected-folders-overlay .selected-overlay-granularity input[type='range']",
    );
    if ($overlay) {
      $overlay.max = max;
      $overlay.value = idx;
    }
  }

  /** Availability plus the View options folds a *colour* change repaints.
   *
   *  Only call this where the colour mode (or the lens) really moved: View
   *  options is the single owner of its folds and panel visibility, and a full
   *  resync refetches/rebuilds the influences list. */
  private _syncColorControls(): void {
    this._syncClusterControls();
    this.deps.syncViewOptions?.();
  }

  /** Subscribe to queue progress.
   *
   * The server opens the stream with a full snapshot, so a client that
   * connects late (or reloads mid-run) immediately renders correct totals
   * rather than inferring them from subsequent events.
   */
  private _listenJobStream(): void {
    this._closeJobStream();
    const es = this._jobsStream.open("/api/jobs/stream");

    const applySnapshot = (data: QueueStatus) => {
      const m = this.deps.model;
      const prevAvailable = m.clustersAvailable;
      m.queueStatus = data;
      this.deps.status.update(m);
      this.deps.scheduleDraw();
      this._syncApplyEnabled();
      if (Boolean(data.clusters?.available) !== prevAvailable) {
        void this.fetchClusters();
      }
    };

    es.addEventListener("snapshot", ((e: MessageEvent) => {
      applySnapshot(JSON.parse(e.data) as QueueStatus);
    }) as EventListener);

    es.addEventListener("stats", ((e: MessageEvent) => {
      // The worker's per-kind totals are authoritative for that kind, so fold
      // them into the snapshot directly instead of re-fetching /api/jobs/status
      // after every batch.
      const d = JSON.parse(e.data) as Partial<QueueKindStatus> & { kind?: string };
      const m = this.deps.model;
      const q = m.queueStatus;
      if (!q || !d.kind) return;
      const k = q.kinds[d.kind];
      if (!k) return;
      for (const field of [
        "pending",
        "running",
        "done",
        "failed",
        "total",
        "finished",
        "outstanding",
      ] as const) {
        if (typeof d[field] === "number") k[field] = d[field] as number;
      }
      // A stats event marks the end of a worker batch, where the server has
      // already cleared that kind's in-flight stage. Drop any stale phase so the
      // status bar cannot keep showing the last completed step at 100 %.
      delete k.stage;
      const kinds = Object.values(q.kinds);
      q.outstanding = kinds.reduce((sum, x) => sum + x.outstanding, 0);
      q.total = kinds.reduce((sum, x) => sum + x.total, 0);
      q.finished = kinds.reduce((sum, x) => sum + x.finished, 0);
      q.active = q.outstanding > 0;
      this.deps.status.update(m);
      this.deps.scheduleDraw();
      this._syncApplyEnabled();
      // The Analysis panel's coverage rows come from cached vectors, not queue
      // counters. Refresh them as each batch lands so the panel tracks the
      // status bar's progress instead of staying at its last drain snapshot.
      if (d.kind && d.kind !== "layout") void this.fetchCoverage();
      if (d.kind === "ingest") this.deps.onIngestActivity?.();
    }) as EventListener);

    es.addEventListener("stage_progress", ((e: MessageEvent) => {
      // In-flight phase of a library-wide singleton stage (supervise/cluster):
      // update the stage in place so both the status bar and the canvas
      // indicator re-render without waiting for the next snapshot.
      const d = JSON.parse(e.data) as {
        kind: string;
        phase: string;
        done?: number;
        total?: number;
      };
      const m = this.deps.model;
      const k = m.queueStatus?.kinds[d.kind];
      if (!k) return;
      k.stage = {
        phase: d.phase,
        done: d.done ?? 0,
        total: d.total ?? 0,
        at: Date.now() / 1000,
      };
      this.deps.status.update(m);
      this.deps.scheduleDraw();
    }) as EventListener);

    es.addEventListener("layout_progress", ((e: MessageEvent) => {
      // A layout request is not a queued job, so its phase rides its own event
      // instead of `stage_progress`. The canvas pill and status bar render it
      // while the projection is pending. The event echoes its request's query, so a
      // phase from an older overlapping request is ignored.
      const d = JSON.parse(e.data) as {
        phase: string;
        done?: number;
        total?: number;
        query?: string;
      };
      const m = this.deps.model;
      if (d.query && d.query !== m.pendingProjectionQuery) return;
      m.layoutProgress = {
        phase: d.phase,
        done: d.done ?? 0,
        total: d.total ?? 0,
      };
      this.deps.status.update(m);
      this.deps.scheduleDraw();
    }) as EventListener);

    es.addEventListener("colors_progress", ((e: MessageEvent) => {
      // The folder colour anchors build is a background computation, not a
      // queued job, so it carries its own event instead of `stage_progress`.
      const d = JSON.parse(e.data) as {
        phase: string;
        done?: number;
        total?: number;
      };
      const m = this.deps.model;
      m.colorsProgress =
        d.phase === "done"
          ? null
          : { phase: d.phase, done: d.done ?? 0, total: d.total ?? 0 };
      this.deps.status.update(m);
      this._renderColorsProgress(m);
    }) as EventListener);

    es.addEventListener("progress", ((e: MessageEvent) => {
      const d = JSON.parse(e.data) as {
        kind: string;
        path?: string;
        ok?: boolean;
      };
      const m = this.deps.model;
      const q = m.queueStatus;
      if (q && q.kinds[d.kind]) {
        // Optimistic local increment keeps the counter smooth between the
        // periodic authoritative refreshes below.
        const k = q.kinds[d.kind];
        if (d.ok) k.done++;
        else k.failed++;
        if (k.pending > 0) k.pending--;
        k.finished = k.done + k.failed;
        k.outstanding = k.pending + k.running;
        k.last = {
          path: d.path ?? null,
          ok: d.ok ?? null,
          detail: {},
          at: Date.now() / 1000,
        };
        void this._progressFlush.call();
      }
      if (d.kind === "ingest" && d.ok === false) this.deps.onIngestActivity?.();
    }) as EventListener);

    es.addEventListener("drained", ((e: MessageEvent) => {
      // A background layout prefetch draining is not an analysis run finishing:
      // stay silent instead of claiming "Analysis complete".
      let drainedKind: string | undefined;
      try {
        drainedKind = (JSON.parse(e.data ?? "{}") as { kind?: string }).kind;
      } catch {
        /* malformed event: fall through to the authoritative status check */
      }
      if (drainedKind === "layout") return;
      if (drainedKind === "ingest") this.deps.onIngestActivity?.();
      // Workers drain per kind, and every per-track drain queues the next
      // library-wide stage, so only a fully idle queue ends the whole run.
      void this.refreshQueueStatus().then(() => {
        if ((this.deps.model.queueStatus?.outstanding ?? 0) === 0) {
          toast("Analysis complete", "ok");
          // Newly analysed tracks move the semantic colour anchors, which the
          // server embeds in the tree partial.
          this.deps.refreshFolderTree?.();
        }
        void this.fetchCoverage();
        void this.fetchProblems();
      });
    }) as EventListener);

    es.onerror = () => {
      // Browser auto-reconnects EventSource; nothing to do but stop shouting.
    };
  }

  private _closeJobStream(): void {
    this._jobsStream.close();
  }

  /** Pull authoritative queue counts (SQL aggregates on the server). */
  async refreshQueueStatus(): Promise<void> {
    try {
      const st = await this._api.api<QueueStatus>("/api/jobs/status");
      const m = this.deps.model;
      const prevRevision = m.clusterRevision;
      m.queueStatus = st;
      this.deps.status.update(m);
      this.deps.scheduleDraw();
      this._syncApplyEnabled();
      // Clustering finished or changed → refresh assignments.
      const rev = st.clusters?.revision ?? null;
      const available = Boolean(st.clusters?.available);
      if (
        (rev && rev !== prevRevision) ||
        available !== m.clustersAvailable
      ) {
        await this.fetchClusters();
      }
      // A supervise run just drained → a new head, so predictions are stale.
      const superviseOutstanding = st.kinds?.supervise?.outstanding ?? 0;
      const prevSupervise = this._prevSuperviseOutstanding;
      this._prevSuperviseOutstanding = superviseOutstanding;
      if (
        prevSupervise !== null &&
        prevSupervise > 0 &&
        superviseOutstanding === 0
      ) {
        this.refreshFolderPredictions();
        this.deps.head?.refreshHeadInfo?.();
      }
    } catch {
      /* transient; next tick retries */
    }
  }

  /** Fetch cluster assignments at the selected resolution. */
  async fetchClusters(): Promise<void> {
    return this._clusterFetch.run();
  }

  private async _fetchClusters(): Promise<void> {
    const m = this.deps.model;
    const requestedResolution = m.clusterResolution;
    try {
      const d = await this._api.api<ClusterResponse>(
        `/api/clusters?resolution=${requestedResolution}`,
      );

      if (!d.available) {
        m.clustersAvailable = false;
        m.clusterRevision = null;
        // A colouring that can no longer apply must not stay selected.
        const fellBack = m.colorMode === "cluster";
        if (fellBack) m.colorMode = "folder";
        m.clusterAssignments = new Map();
        m.clusterNames = new Map();
        m.clusterSizes = new Map();
        m.clusterCentroidPaths = new Map();
        m.clusterLevelAssignments = new Map();
        m.clusterLevelNames = new Map();
        m.clusterLevelSizes = new Map();
        m.clusterLevelCentroidPaths = new Map();
        m.clusterTree = [];
        setClusterTree(null);
        this._collapsedClusterNodes.clear();
        this._autoExpandedClusterNodes.clear();
        this._renderWeightsNote(null);
        this._renderClusterPanel();
        this.deps.refreshSelectionOverlay?.();
        if (fellBack) this._syncColorControls();
        else this._syncClusterControls();
        return;
      }

      m.clustersAvailable = true;
      m.clusterRevision = d.revision ?? null;
      m.clusterResolutions = d.resolutions ?? [];
      const availability = m.clusterResolutions.length
        ? m.clusterResolutions
        : typeof d.resolution === "number"
          ? [d.resolution]
          : [requestedResolution];
      const responseResolution =
        typeof d.resolution === "number" ? d.resolution : requestedResolution;
      // A late response must never snap a newer granularity choice back to
      // the level requested when it was issued.
      const desired =
        m.clusterResolution !== requestedResolution
          ? m.clusterResolution
          : responseResolution;
      const activeResolution = this._nearestResolution(availability, desired);
      m.clusterResolution = activeResolution;

      const fallbackAssignments = d.assignments
        ? new Map(
            Object.entries(d.assignments).map(([p, id]) => [p, Number(id)]),
          )
        : null;
      const responseNames = new Map(
        Object.entries(d.names ?? {}).map(([k, v]) => [Number(k), v]),
      );
      const responseSizes = new Map(
        Object.entries(d.sizes ?? {}).map(([k, v]) => [Number(k), Number(v)]),
      );
      const responseCentroids = new Map(
        Object.entries(d.centroid_paths ?? {}).map(([k, v]) => [Number(k), v]),
      );
      const levelNames = new Map<number, Map<number, string>>();
      const levelSizes = new Map<number, Map<number, number>>();
      const levelCentroids = new Map<number, Map<number, string>>();
      for (const lv of d.levels ?? []) {
        const res = Number(lv.resolution);
        levelNames.set(
          res,
          new Map(
            Object.entries(lv.names ?? {}).map(([k, v]) => [Number(k), v]),
          ),
        );
        levelSizes.set(
          res,
          new Map(
            Object.entries(lv.sizes ?? {}).map(([k, v]) => [Number(k), v]),
          ),
        );
        if (lv.centroid_paths) {
          levelCentroids.set(
            res,
            new Map(
              Object.entries(lv.centroid_paths).map(([k, v]) => [
                Number(k),
                v,
              ]),
            ),
          );
        }
      }
      if (d.names || !levelNames.has(responseResolution)) {
        levelNames.set(responseResolution, responseNames);
      }
      if (d.sizes || !levelSizes.has(responseResolution)) {
        levelSizes.set(responseResolution, responseSizes);
      }
      if (d.centroid_paths || !levelCentroids.has(responseResolution)) {
        levelCentroids.set(responseResolution, responseCentroids);
      }
      const levelAssignments = new Map<number, Map<string, number>>();
      const paths = d.paths ?? [];
      for (const lv of d.level_labels ?? []) {
        const res = Number(lv.resolution);
        const labels = lv.labels ?? [];
        const map = new Map<string, number>();
        const len = Math.min(paths.length, labels.length);
        for (let i = 0; i < len; i++) map.set(paths[i], Number(labels[i]));
        levelAssignments.set(res, map);
      }
      if (!levelAssignments.has(responseResolution) && fallbackAssignments) {
        levelAssignments.set(responseResolution, fallbackAssignments);
      }
      if (!levelAssignments.has(activeResolution)) {
        if (activeResolution !== requestedResolution) {
          // The level moved mid-flight and this response lacks its labels:
          // keep the user's choice and fetch the level they moved to.
          this._syncResolutionSliders();
          void this.fetchClusters();
          return;
        }
      }
      // The active level shares the per-level map instead of duplicating it.
      m.clusterNames = levelNames.get(activeResolution) ?? new Map();
      m.clusterSizes = levelSizes.get(activeResolution) ?? new Map();
      m.clusterCentroidPaths =
        levelCentroids.get(activeResolution) ?? new Map();
      m.clusterAssignments =
        levelAssignments.get(activeResolution) ??
        fallbackAssignments ??
        new Map();
      m.clusterLevelAssignments = levelAssignments;
      m.clusterLevelNames = levelNames;
      m.clusterLevelSizes = levelSizes;
      m.clusterLevelCentroidPaths = levelCentroids;
      m.clusterTree = d.tree?.length ? d.tree : this._fallbackClusterTree(m);
      setClusterTree(m.clusterTree);
      this._renderWeightsNote(d);
      this._syncResolutionSliders();
      this._renderClusterPanel();
      this.updateClusterHighlights();
      this._syncClusterControls();
      this.deps.refreshSelectionOverlay?.();
      this.deps.scheduleDraw();
      if (m.clusterTree.length) void this._fillMissingClusterLevels();
    } catch {
      /* api() already toasted */
    }
  }

  /**
   * Backfill per-level assignments when the tree spans resolutions the current
   * response did not include labels for (e.g. an older server). Hovering any
   * tree node then resolves its members at that depth regardless of the active
   * granularity.
   */
  private async _fillMissingClusterLevels(): Promise<void> {
    if (this._fillingClusterLevels) return;
    const m = this.deps.model;
    const missing = m.clusterResolutions.filter(
      (res) => !m.clusterLevelAssignments.has(res),
    );
    if (!missing.length) return;
    this._fillingClusterLevels = true;
    try {
      await Promise.all(
        missing.map(async (res) => {
          try {
            const d = await this._api.api<ClusterResponse>(
              `/api/clusters?resolution=${res}`,
            );
            if (!d.available) return;
            if (
              d.revision &&
              m.clusterRevision &&
              d.revision !== m.clusterRevision
            ) {
              return;
            }
            m.clusterLevelAssignments.set(
              res,
              new Map(
                Object.entries(d.assignments ?? {}).map(([p, id]) => [
                  p,
                  Number(id),
                ]),
              ),
            );
            if (d.names) {
              m.clusterLevelNames.set(
                res,
                new Map(
                  Object.entries(d.names).map(([k, v]) => [Number(k), v]),
                ),
              );
            }
            if (d.sizes) {
              m.clusterLevelSizes.set(
                res,
                new Map(
                  Object.entries(d.sizes).map(([k, v]) => [Number(k), Number(v)]),
                ),
              );
            }
            if (d.centroid_paths) {
              m.clusterLevelCentroidPaths.set(
                res,
                new Map(
                  Object.entries(d.centroid_paths).map(([k, v]) => [
                    Number(k),
                    v,
                  ]),
                ),
              );
            }
          } catch {
            /* ignored; hover simply has no membership for this level */
          }
        }),
      );
      this.deps.scheduleDraw();
    } finally {
      this._fillingClusterLevels = false;
    }
  }

  /** Flag requested-but-unavailable sources (a nonzero weight that did nothing). */
  private _renderWeightsNote(d: ClusterResponse | null): void {
    const note = document.getElementById("cluster-weights-note");
    if (!note) return;
    if (!d) {
      note.textContent = "";
      return;
    }
    const used = new Set(d.sources_used ?? []);
    // Trust the server's actual weights, falling back to the requested slider
    // vector when the payload omits them. A genre_full profile zeroes the
    // non-genre sources, so the note must not claim "Rhythm has no cached
    // vectors" for a cluster that deliberately ignored rhythm.
    const requested = d.weights ?? this.deps.model.clusterWeights;
    const dropped = Object.keys(requested).filter(
      (s) => (requested[s] ?? 0) > 0 && !used.has(s),
    );
    note.textContent = dropped.length
      ? `No cached vectors for ${dropped
          .map((s) => CLUSTER_WEIGHT_LABELS[s] ?? s)
          .join(", ")} — weight ignored`
      : "";
  }

  /** Flat fallback when the server does not return a cross-resolution tree. */
  private _fallbackClusterTree(m: Model): ClusterTreeNode[] {
    return [...m.clusterSizes.entries()]
      .sort((a, b) => b[1] - a[1])
      .map(([cid, size]) => ({
        resolution: m.clusterResolution,
        cluster: cid,
        name: m.clusterNames.get(cid) || `Cluster ${cid}`,
        size,
        overlap: size,
        children: [],
      }));
  }

  /** Re-render the panel (e.g. after the colour-contrast option changes). */
  renderClusterPanel(): void {
    this._renderClusterPanel();
  }

  /** Schedule a cluster hover redraw; glow-only when the view supports it. */
  private _scheduleClusterHoverDraw(): void {
    (this.deps.scheduleGlowDraw ?? this.deps.scheduleDraw)();
  }

  /** Render the microgenre hierarchy across every resolution. */
  private _renderClusterPanel(): void {
    const m = this.deps.model;
    const $list = document.getElementById("cluster-list");
    if (!$list) return;

    // Rows are recreated below, so no mouseleave fires for a row that was
    // hovered across a re-render; drop the stale highlight explicitly.
    this._hideClusterActions();
    if (this._clusterHoverLeaveTimer) {
      window.clearTimeout(this._clusterHoverLeaveTimer);
      this._clusterHoverLeaveTimer = 0;
    }
    if (this.deps.canvas.hoverTarget?.kind === "cluster") {
      this.deps.canvas.hoverTarget = null;
      this._scheduleClusterHoverDraw();
    }
    if (this._clusterPreviewPath) {
      this._clusterPreviewPath = null;
      this.deps.endPreview?.();
    }

    if (!m.clustersAvailable) {
      $list.replaceChildren();
      return;
    }

    $list.replaceChildren();
    this._clusterRows.clear();
    this._renderClusterNodes($list, visibleClusterTree(m));
    this._applyClusterHighlights();
  }

  /* ── Cluster-row action popout ───────────────────────────── */

  /** Same floating toolbar as folder rows: select / isolate / fit / exclude. */
  private _bindClusterActions(): void {
    if (this._actionsBound) return;
    this._actionsBound = true;
    let el = document.getElementById("cluster-actions");
    if (!el) {
      el = document.createElement("div");
      el.id = "cluster-actions";
      el.className = "folder-actions cluster-actions hidden";
      el.setAttribute("role", "menu");
      el.setAttribute("aria-label", "Cluster actions");
      document.body.appendChild(el);
    }
    this._actionsEl = el;
    el.addEventListener("mouseenter", () => {
      this._cancelClusterHideActions();
      if (this._clusterHoverLeaveTimer) {
        window.clearTimeout(this._clusterHoverLeaveTimer);
        this._clusterHoverLeaveTimer = 0;
      }
      if (this._actionsTarget) {
        if (this.deps.canvas.hoverTarget !== this._actionsTarget) {
          this.deps.canvas.hoverTarget = this._actionsTarget;
          this._scheduleClusterHoverDraw();
        }
        if (this._clusterPreviewPath) {
          this.deps.previewTrack?.(this._clusterPreviewPath);
        }
      }
    });
    el.addEventListener("mouseleave", () => {
      this._scheduleClusterHideActions();
      if (this._actionsTarget) {
        this._scheduleClusterHoverLeave(this._actionsTarget);
      }
    });
    el.addEventListener("click", (e) => this._onClusterActionClick(e));
    el.addEventListener("keydown", (e) => this._onClusterActionsKeydown(e));
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape" || !this._actionsRow) return;
      e.preventDefault();
      e.stopPropagation();
      const row = this._actionsRow;
      const restore =
        this._actionsKeyboard ||
        this._actionsEl?.contains(document.activeElement);
      this._hideClusterActions();
      if (restore) this._focusClusterLabel(row);
    });
    window.addEventListener(
      "scroll",
      (e) => {
        if (!this._actionsRow) return;
        const target = e.target;
        if (
          target === document ||
          target === window ||
          (target instanceof Node && target.contains(this._actionsRow))
        ) {
          this._hideClusterActions();
        }
      },
      true,
    );
    window.addEventListener("resize", () => this._hideClusterActions());
  }

  private _showClusterActions(
    row: HTMLElement,
    target: HoverTarget,
    opts: { focus?: boolean } = {},
  ): void {
    if (!this._actionsEl) this._bindClusterActions();
    if (!this._actionsEl) return;
    this._cancelClusterHideActions();
    if (this._actionsRow && this._actionsRow !== row) {
      this._setClusterRowMenuExpanded(this._actionsRow, false);
    }
    this._actionsRow = row;
    this._actionsTarget = target;
    this._actionsKeyboard = !!opts.focus;
    this._renderClusterActions();
    this._actionsEl.classList.remove("hidden");
    this._setClusterRowMenuExpanded(row, true);
    placeAt(this._actionsEl, row.getBoundingClientRect(), { side: "right" });
    if (opts.focus) this._focusClusterAction(0);
  }

  private _clusterActionButtons(): HTMLButtonElement[] {
    return Array.from(
      this._actionsEl?.querySelectorAll<HTMLButtonElement>(
        ".folder-action-btn:not(:disabled)",
      ) ?? [],
    );
  }

  private _focusClusterAction(index: number): void {
    const btns = this._clusterActionButtons();
    if (!btns.length) return;
    const n = btns.length;
    btns[((index % n) + n) % n].focus();
  }

  private _focusClusterLabel(row: HTMLElement | null): void {
    row?.querySelector<HTMLElement>(".folder-label")?.focus();
  }

  private _setClusterRowMenuExpanded(row: HTMLElement, expanded: boolean): void {
    row
      .querySelector<HTMLElement>(".folder-label")
      ?.setAttribute("aria-expanded", String(expanded));
  }

  private _onClusterActionsKeydown(e: KeyboardEvent): void {
    if (!this._actionsRow) return;
    const btns = this._clusterActionButtons();
    const active = document.activeElement as HTMLButtonElement | null;
    const index = active ? btns.indexOf(active) : -1;
    switch (e.key) {
      case "ArrowDown":
        e.preventDefault();
        e.stopPropagation();
        this._focusClusterAction(index < 0 ? 0 : index + 1);
        break;
      case "ArrowUp":
        e.preventDefault();
        e.stopPropagation();
        this._focusClusterAction(index < 0 ? -1 : index - 1);
        break;
      case "Home":
        e.preventDefault();
        e.stopPropagation();
        this._focusClusterAction(0);
        break;
      case "End":
        e.preventDefault();
        e.stopPropagation();
        this._focusClusterAction(-1);
        break;
      case "Escape":
      case "Tab": {
        e.preventDefault();
        e.stopPropagation();
        const row = this._actionsRow;
        this._hideClusterActions();
        this._focusClusterLabel(row);
        break;
      }
    }
  }

  private _clusterActionDefs(): Array<{
    action: FolderCanvasAction;
    glyph: string;
    label: string;
    hotkey: string;
  }> {
    return [
      {
        action: "focus-folder",
        glyph: "◆",
        label: "Select tracks",
        hotkey: hotkeyLabel("focus-folder"),
      },
      {
        action: "isolate-selection",
        glyph: "◉",
        label: "Isolate",
        hotkey: hotkeyLabel("isolate-selection"),
      },
      {
        action: "fit-view",
        glyph: "⤢",
        label: "Fit view",
        hotkey: hotkeyLabel("fit-view"),
      },
      {
        action: "exclude-selection",
        glyph: "⊘",
        label: "Exclude",
        hotkey: hotkeyLabel("exclude-selection"),
      },
    ];
  }

  private _renderClusterActions(): void {
    if (!this._actionsEl) return;
    const defs = this._clusterActionDefs();
    const key = JSON.stringify(defs);
    if (key === this._actionsKey && this._actionsEl.childElementCount > 0) {
      return;
    }
    this._actionsKey = key;
    this._actionsEl.replaceChildren();
    for (const def of defs) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "folder-action-btn";
      btn.dataset.clusterAction = def.action;
      btn.setAttribute("role", "menuitem");
      btn.setAttribute("aria-label", def.label);
      const glyph = document.createElement("span");
      glyph.className = "folder-action-glyph";
      glyph.textContent = def.glyph;
      btn.appendChild(glyph);
      const label = document.createElement("span");
      label.className = "folder-action-label";
      label.textContent = def.label;
      btn.appendChild(label);
      if (def.hotkey) btn.appendChild(createKbd(def.hotkey, "folder-action-hotkey"));
      this._actionsEl.appendChild(btn);
    }
  }

  private _onClusterActionClick(e: MouseEvent): void {
    const btn = (e.target as HTMLElement).closest<HTMLElement>(
      "[data-cluster-action]",
    );
    if (!btn || !this._actionsRow) return;
    e.stopPropagation();
    const action = btn.dataset.clusterAction as FolderCanvasAction;
    const row = this._actionsRow;
    const target = this._actionsTarget;
    const fromKeyboard =
      this._actionsKeyboard ||
      Boolean(this._actionsEl?.contains(document.activeElement));
    this._hideClusterActions();
    if (fromKeyboard) this._focusClusterLabel(row);
    if (target) this.deps.canvas.hoverTarget = target;
    this.deps.runCanvasAction?.(action);
  }

  private _scheduleClusterHideActions(): void {
    if (this._actionsKeyboard) return;
    this._actionsHide.set(() => this._hideClusterActions(), 150);
  }

  private _cancelClusterHideActions(): void {
    this._actionsHide.cancel();
  }

  private _hideClusterActions(): void {
    this._cancelClusterHideActions();
    if (this._actionsRow) {
      this._setClusterRowMenuExpanded(this._actionsRow, false);
    }
    this._actionsRow = null;
    this._actionsTarget = null;
    this._actionsKeyboard = false;
    this._actionsEl?.classList.add("hidden");
  }

  private _scheduleClusterHoverLeave(target: HoverTarget): void {
    if (this._clusterHoverLeaveTimer) {
      window.clearTimeout(this._clusterHoverLeaveTimer);
    }
    this._clusterHoverLeaveTimer = window.setTimeout(() => {
      this._clusterHoverLeaveTimer = 0;
      const latest = this.deps.canvas.hoverTarget;
      if (latest?.kind !== "cluster" || target.kind !== "cluster") return;
      if (
        latest.id !== target.id ||
        latest.resolution !== target.resolution
      ) {
        return;
      }
      this.deps.canvas.hoverTarget = null;
      this._scheduleClusterHoverDraw();
      if (this._clusterPreviewPath) {
        this._clusterPreviewPath = null;
        this.deps.endPreview?.();
      }
    }, CLUSTER_HOVER_LEAVE_GRACE_MS);
  }

  /** Counts of *paths* per tree-node key (resolution:cluster) at every level. */
  private _clusterCountsForPaths(paths: Iterable<string>): Map<string, number> {
    const m = this.deps.model;
    const levels = [...m.clusterLevelAssignments.entries()];
    if (!m.clusterLevelAssignments.has(m.clusterResolution)) {
      levels.push([m.clusterResolution, m.clusterAssignments]);
    }
    const counts = new Map<string, number>();
    // Build string DOM keys once per occupied cluster, not once per track.
    const bins = levels.map(() => new Map<number, number>());
    for (const path of paths) {
      for (let i = 0; i < levels.length; i++) {
        const id = levels[i][1].get(path);
        if (id !== undefined) bins[i].set(id, (bins[i].get(id) ?? 0) + 1);
      }
    }
    levels.forEach(([res], i) => {
      for (const [id, count] of bins[i]) counts.set(`${res}:${id}`, count);
    });
    return counts;
  }

  /** Keys of nodes that actually have children and can be expanded. */
  private _expandableClusterKeys(): Set<string> {
    const tree = this.deps.model.clusterTree;
    if (this._expandableCache?.tree === tree) {
      return this._expandableCache.keys;
    }
    const keys = new Set<string>();
    const walk = (nodes: ClusterTreeNode[]): void => {
      for (const node of nodes) {
        if (node.children.length) keys.add(`${node.resolution}:${node.cluster}`);
        walk(node.children);
      }
    };
    walk(tree);
    this._expandableCache = { tree, keys };
    return keys;
  }

  /** Write a row's selected/total count pill only when its value changed. */
  private _syncClusterRowCount(
    count: HTMLElement,
    selected: number,
    total: number,
  ): void {
    const sig = `${selected}/${total}`;
    if (count.dataset.sig !== sig) {
      count.dataset.sig = sig;
      renderSelectedTotalCount(count, selected, total);
    }
    const title = total > 0 ? `${selected} selected of ${total} tracks` : "";
    if (count.title !== title) count.title = title;
  }

  /** Cached selected-path counts over the current cluster levels. */
  private _selectedClusterCounts(): Map<string, number> {
    const m = this.deps.model;
    const cache = this._selectedCountsCache;
    if (
      cache &&
      cache.version === m.selectionVersion &&
      cache.levelRef === m.clusterLevelAssignments &&
      cache.resolution === m.clusterResolution &&
      cache.columnCount === m.clusterAssignments.size
    ) {
      return cache.counts;
    }
    const counts = this._clusterCountsForPaths(m.selected);
    this._selectedCountsCache = {
      version: m.selectionVersion,
      levelRef: m.clusterLevelAssignments,
      resolution: m.clusterResolution,
      columnCount: m.clusterAssignments.size,
      counts,
    };
    return counts;
  }

  /** Cluster row keys (`resolution:id`) containing *hovered* at every level. */
  private _clusterKeysForHovered(hovered: Track | undefined): Set<string> {
    const keys = new Set<string>();
    if (!hovered) return keys;
    const m = this.deps.model;
    for (const [res, assignments] of m.clusterLevelAssignments) {
      const id = assignments.get(hovered.path);
      if (id !== undefined) keys.add(`${res}:${id}`);
    }
    if (!m.clusterLevelAssignments.has(m.clusterResolution)) {
      const id = m.clusterAssignments.get(hovered.path);
      if (id !== undefined) keys.add(`${m.clusterResolution}:${id}`);
    }
    return keys;
  }

  /** Visible track counts per cluster key (`resolution:id`), per view. */
  private _visibleClusterCounts(): Map<string, number> {
    const m = this.deps.model;
    const tracks = m.visibleTracks;
    const cache = this._visibleClusterCountsCache;
    if (
      cache &&
      cache.tracks === tracks &&
      cache.levelRef === m.clusterLevelAssignments &&
      cache.resolution === m.clusterResolution &&
      cache.columnCount === m.clusterAssignments.size &&
      cache.activeRef === m.clusterAssignments &&
      cache.levelCount === m.clusterLevelAssignments.size
    ) {
      return cache.counts;
    }
    const levels = [...m.clusterLevelAssignments.entries()];
    if (!m.clusterLevelAssignments.has(m.clusterResolution)) {
      levels.push([m.clusterResolution, m.clusterAssignments]);
    }
    const counts = new Map<string, number>();
    for (const t of tracks) {
      for (const [res, assignments] of levels) {
        const id = assignments.get(t.path);
        if (id === undefined) continue;
        const key = `${res}:${id}`;
        counts.set(key, (counts.get(key) ?? 0) + 1);
      }
    }
    this._visibleClusterCountsCache = {
      tracks,
      levelRef: m.clusterLevelAssignments,
      resolution: m.clusterResolution,
      columnCount: m.clusterAssignments.size,
      activeRef: m.clusterAssignments,
      levelCount: m.clusterLevelAssignments.size,
      counts,
    };
    return counts;
  }

  /** Apply the folder-tree selection glow, counts and exclusion dimming to cluster rows. */
  private _applyClusterHighlights(
    selectedCounts = this._selectedClusterCounts(),
  ): void {
    const m = this.deps.model;
    const keys = new Set(selectedCounts.keys());
    const hoveredIdx = this.deps.canvas.hoveredIdx ?? -1;
    const hovered = hoveredIdx >= 0 ? m.tracks[hoveredIdx] : undefined;
    this._hoveredClusterKeys = this._clusterKeysForHovered(hovered);
    for (const key of this._hoveredClusterKeys) keys.add(key);
    const visibleCounts = this._visibleClusterCounts();
    for (const [key, { row, count }] of this._clusterRows) {
      const on = keys.has(key);
      if (row.classList.contains("folder-sel") !== on) {
        row.classList.toggle("folder-sel", on);
      }
      const fullyExcluded = m.hasExclusions && !visibleCounts.has(key);
      if (row.classList.contains("folder-fully-excluded") !== fullyExcluded) {
        row.classList.toggle("folder-fully-excluded", fullyExcluded);
      }
      const selected = selectedCounts.get(key) ?? 0;
      const total = visibleCounts.get(key) ?? 0;
      this._syncClusterRowCount(count, selected, total);
    }
  }

  /** Reflect collapse state on the existing DOM without rebuilding the tree. */
  private _syncClusterCollapseState(): void {
    for (const [key, { row, toggle, name }] of this._clusterRows) {
      if (!toggle) continue;
      const collapsed = this._collapsedClusterNodes.has(key);
      const children = row.nextElementSibling as HTMLElement | null;
      if (children?.classList.contains("cluster-children")) {
        children.hidden = collapsed;
      }
      toggle.setAttribute("aria-expanded", String(!collapsed));
      toggle.setAttribute(
        "aria-label",
        `${collapsed ? "Expand" : "Collapse"} ${name}`,
      );
    }
  }

  /**
   * Mirror the folder tree's selection behaviour: glow rows containing selected
   * or hovered tracks, and auto-expand selected branches (closing them again
   * once deselected unless the user opened them manually).
   */
  updateClusterHighlights(): void {
    const m = this.deps.model;
    const visible = m.visibleTracks;
    const key = [
      m.selectionVersion,
      m.viewVersion,
      m.clusterRevision ?? "",
      m.clusterResolution,
      m.clusterAssignments.size,
      this._collapsedClusterNodes.size,
      this._autoExpandedClusterNodes.size,
    ].join("|");
    const hoveredIdx = this.deps.canvas.hoveredIdx ?? -1;
    const hovered = hoveredIdx >= 0 ? m.tracks[hoveredIdx] : undefined;
    const hoverKey = hovered?.path ?? "";
    const same = key === this._highlightKey && visible === this._highlightVisible;
    if (same && hoverKey === this._highlightHoverKey) {
      return;
    }
    if (same) {
      // Hover-only change: patch only the rows whose hovered membership flipped.
      this._highlightHoverKey = hoverKey;
      const selectedCounts = this._selectedClusterCounts();
      const nextHover = this._clusterKeysForHovered(hovered);
      for (const clusterKey of this._hoveredClusterKeys) {
        if (nextHover.has(clusterKey) || selectedCounts.has(clusterKey)) continue;
        this._clusterRows.get(clusterKey)?.row.classList.remove("folder-sel");
      }
      for (const clusterKey of nextHover) {
        if (this._hoveredClusterKeys.has(clusterKey)) continue;
        if (selectedCounts.has(clusterKey)) continue;
        this._clusterRows.get(clusterKey)?.row.classList.add("folder-sel");
      }
      this._hoveredClusterKeys = nextHover;
      return;
    }
    this._highlightKey = key;
    this._highlightVisible = visible;
    this._highlightHoverKey = hoverKey;
    const selectedCounts = this._selectedClusterCounts();
    const selectedKeys = new Set(selectedCounts.keys());
    const expandable = this._expandableClusterKeys();
    let changed = false;
    for (const key of [...this._autoExpandedClusterNodes]) {
      if (selectedKeys.has(key)) continue;
      this._autoExpandedClusterNodes.delete(key);
      if (expandable.has(key)) this._collapsedClusterNodes.add(key);
      changed = true;
    }
    for (const key of selectedKeys) {
      if (!expandable.has(key) || !this._collapsedClusterNodes.has(key)) continue;
      this._collapsedClusterNodes.delete(key);
      this._autoExpandedClusterNodes.add(key);
      changed = true;
    }
    if (changed) this._syncClusterCollapseState();
    this._applyClusterHighlights(selectedCounts);
  }

  private _renderClusterNodes(
    parent: HTMLElement,
    nodes: ClusterTreeNode[],
  ): void {
    const m = this.deps.model;
    for (const node of nodes) {
      const li = document.createElement("li");
      li.className = "cluster-node";

      const row = document.createElement("div");
      row.className = "folder-row cluster-item";
      row.dataset.cluster = String(node.cluster);
      row.dataset.resolution = String(node.resolution);
      const color = clusterColor(node.cluster, node.resolution);
      row.style.setProperty("--folder-color", color);
      const shared =
        node.overlap < node.size
          ? ` · ${node.overlap} shared with parent`
          : "";
      row.title =
        `${node.name} · ${node.size} tracks · resolution ${node.resolution}${shared}`;

      const key = `${node.resolution}:${node.cluster}`;
      const collapsed = this._collapsedClusterNodes.has(key);
      if (node.children.length) {
        const toggle = document.createElement("button");
        toggle.type = "button";
        toggle.className = "folder-arrow cluster-toggle";
        toggle.setAttribute("aria-expanded", String(!collapsed));
        toggle.setAttribute(
          "aria-label",
          `${collapsed ? "Expand" : "Collapse"} ${node.name}`,
        );
        toggle.addEventListener("click", (e) => {
          e.stopPropagation();
          if (this._collapsedClusterNodes.has(key)) {
            this._collapsedClusterNodes.delete(key);
          } else {
            this._collapsedClusterNodes.add(key);
          }
          this._autoExpandedClusterNodes.delete(key);
          this._syncClusterCollapseState();
        });
        row.appendChild(toggle);
      } else {
        const dot = document.createElement("span");
        dot.className = "folder-dot";
        row.appendChild(dot);
      }

      const label = document.createElement("span");
      label.className = "folder-label";
      label.setAttribute("role", "button");
      label.setAttribute("aria-haspopup", "menu");
      label.setAttribute("aria-controls", "cluster-actions");
      label.tabIndex = 0;
      renderClusterName(
        label,
        node.display_name || node.name || `Cluster ${node.cluster}`,
      );
      const target: HoverTarget = {
        kind: "cluster",
        id: node.cluster,
        resolution: node.resolution,
      };
      label.addEventListener("keydown", (e) => {
        if (e.key === "ContextMenu" || (e.shiftKey && e.key === "F10")) {
          e.preventDefault();
          e.stopPropagation();
          this._showClusterActions(row, target, { focus: true });
          return;
        }
        if (e.key !== "Enter" && e.key !== " ") return;
        e.preventDefault();
        e.stopPropagation();
        this._selectCluster(node.cluster, node.resolution);
      });

      const count = document.createElement("span");
      count.className = "selected-row-count cluster-count";
      const total = this._visibleClusterCounts().get(key) ?? 0;
      count.dataset.sig = `0/${total}`;
      renderSelectedTotalCount(count, 0, total);

      row.append(label, count);
      this._clusterRows.set(key, {
        row,
        count,
        toggle: row.querySelector<HTMLButtonElement>(".cluster-toggle"),
        name: node.name,
      });

      // Hover glows this node's members at any depth; click selects its members
      // at that depth without changing the active granularity.
      row.addEventListener("mouseenter", () => {
        if (this._clusterHoverLeaveTimer) {
          window.clearTimeout(this._clusterHoverLeaveTimer);
          this._clusterHoverLeaveTimer = 0;
        }
        const current = this.deps.canvas.hoverTarget;
        if (
          !(
            current?.kind === "cluster" &&
            current.id === node.cluster &&
            current.resolution === node.resolution
          )
        ) {
          this.deps.canvas.hoverTarget = target;
          this._scheduleClusterHoverDraw();
        }
        const centroid = m.clusterCentroidPathAt(node.resolution, node.cluster);
        if (centroid) {
          this._clusterPreviewPath = centroid;
          this.deps.previewTrack?.(centroid);
        }
        this._showClusterActions(row, target);
      });
      row.addEventListener("mouseleave", (e) => {
        const current = this.deps.canvas.hoverTarget;
        const wasHovered =
          current?.kind === "cluster" &&
          current.id === node.cluster &&
          current.resolution === node.resolution;
        const to = (e as MouseEvent).relatedTarget as Node | null;
        if (to && this._actionsEl?.contains(to)) {
          // Crossing onto the action popout keeps the row's hover alive.
          this._cancelClusterHideActions();
          if (this._clusterHoverLeaveTimer) {
            window.clearTimeout(this._clusterHoverLeaveTimer);
            this._clusterHoverLeaveTimer = 0;
          }
          return;
        }
        this._scheduleClusterHideActions();
        if (!wasHovered) return;
        this._scheduleClusterHoverLeave(target);
      });
      row.addEventListener("contextmenu", (e) => {
        e.preventDefault();
        e.stopPropagation();
        this._showClusterActions(row, target);
      });
      row.addEventListener("click", () =>
        this._selectCluster(node.cluster, node.resolution),
      );
      li.appendChild(row);

      if (node.children.length) {
        const children = document.createElement("ul");
        children.className = "cluster-children";
        children.hidden = collapsed;
        this._renderClusterNodes(children, node.children);
        li.appendChild(children);
      }
      parent.appendChild(li);
    }
  }

  /** Select a cluster's members at its own resolution, leaving the active level alone. */
  private _selectCluster(cid: number, resolution: number): void {
    const m = this.deps.model;
    m.selected.clear();
    for (const [path, id] of m.clusterAssignmentsAt(resolution)) {
      if (id === cid) m.selected.add(path);
    }
    // Use the cluster's canonical centroid so the selection auditions the same
    // track that hovering the cluster row previews.
    const centroid = m.clusterCentroidPathAt(resolution, cid);
    if (centroid && m.selected.has(centroid)) {
      this.deps.onPrimaryTrack?.(centroid);
    }
    m.emit("change");
    toast(
      `Selected ${m.selected.size} tracks in ${
        m.clusterNameAt(resolution, cid) || `cluster ${cid}`
      }`,
      "ok",
    );
  }
}
