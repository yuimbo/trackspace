import {
  type ExclusionEntry,
  type HoverTarget,
  type Model,
  type PreviewSection,
  type RuleChip,
  type Track,
  type TrackStructure,
  DEFAULT_EXTERNAL_OPACITY,
  isFullFilterRange,
  previewGain,
} from "./model";
import { DEFAULT_PERSPECTIVE } from "./lib/camera3d";
import { DEFAULT_SHADING } from "./lib/point-layer";
import { DEFAULT_COLOR_CONTRAST, setColorContrast } from "./lib/colors";
import { MOTION_EXPOSURE_MS, MOTION_MAX_PX } from "./lib/screen-motion";
import type {
  CanvasView,
  InspectorView,
  StatusView,
  SearchView,
  ViewModifierView,
} from "./components";
import {
  toast,
  showLoad,
  hideLoad,
  setLoadBar,
  clearLoadBar,
  type ToastHandle,
} from "./lib/toast";
import { api, postJSON } from "./lib/api";
import { isEvalReadOnly } from "./lib/eval-readonly";
import { getActiveLibraryId, withLibraryParam } from "./lib/library";
import { sectionStartSeconds } from "./lib/structure";
import { mostCentralSelectedTrack } from "./lib/selected-tracks";
import { nearestNeighborPaths } from "./lib/neighbors";
import { cycle, clamp, clamp01 } from "./lib/util";
import { bloomRangeLabel } from "./lib/bloom";
import {
  ALL_KEYS_RANGE,
  NULL_FILTER_GRACE_MS,
  defaultFilterRange,
  filterAxisDef,
  filterAxisOptions,
  formatFilterRange,
} from "./lib/filter-axes";
import {
  CommandManager,
  RenameFolderCommand,
  MoveTracksCommand,
} from "./command";
import { HotkeyManager } from "./hotkeys";
import { AnalysisCoordinator } from "./coordinators/analysis-coordinator";
import { HeadCoordinator } from "./coordinators/head-coordinator";
import { EmbeddingCoordinator } from "./coordinators/embedding-coordinator";
import {
  FolderTreeCoordinator,
  type FolderCanvasAction,
} from "./coordinators/folder-tree-coordinator";
import { CanvasInteractionController } from "./coordinators/canvas-interaction";
import { OptionsPanelBinder } from "./coordinators/options-panel";
import { LeftPanelBinder } from "./coordinators/left-panel";
import { PlaylistCoordinator } from "./coordinators/playlist-coordinator";
import {
  AudioPreviewContext,
  type AudioPreviewState,
} from "./coordinators/audio-preview-context";
import { ViewModifierCoordinator } from "./coordinators/view-modifier-coordinator";
import {
  SearchCoordinator,
  type SearchResponse,
} from "./coordinators/search-coordinator";
import {
  InspectCoordinator,
  PROXIMITY_ALL,
  SIMILAR_GET_MAX_URL_CHARS,
  type DescribeResponse,
  type SimilarResponse,
  type SteerResponse,
} from "./coordinators/inspect-coordinator";
import { EvaluationCoordinator } from "./coordinators/evaluation-coordinator";
import { EvalToolbarView } from "./components/eval-toolbar-view";

// ─── Constants ───────────────────────────────────────────────
/** Range added per D + scroll step, at the gesture's clamped max (±0.4 → ±0.2). */
const BLOOM_RANGE_SCROLL_STEP = 0.5;

/** One active exclusion rule stored alongside its clear/target predicate. */
interface ExclusionEntryState {
  entry: ExclusionEntry;
  clear: () => void;
  active: () => boolean;
}

export { NULL_FILTER_GRACE_MS } from "./lib/filter-axes";

// ═════════════════════════════════════════════════════════════
//  Controller
// ═════════════════════════════════════════════════════════════
/** Parse a `/api/library/stream` progress payload; pins the `tracks` batch shape. */
export function parseLibraryProgressEvent(raw: string): {
  done: number;
  total: number;
  tracks: Track[];
} {
  const data = JSON.parse(raw) as {
    done: number;
    total: number;
    track?: Track;
    tracks?: Track[];
  };
  // The server sends a `tracks` batch; still accept a single `track` from an
  // older server during a rolling rebuild.
  return {
    done: data.done,
    total: data.total,
    tracks: data.tracks ?? (data.track ? [data.track] : []),
  };
}

export class Controller {
  private model: Model;
  private canvas: CanvasView;
  private inspector: InspectorView;
  private status: StatusView;
  private searchView: SearchView;
  /** Corner stack of active view modifiers (search, proximity, scope, …). */
  private viewModifiers: ViewModifierView;

  /** Single shared audio playback context (hover, selection, playlist, inspector). */
  private audio: AudioPreviewContext;
  /** Show the autoplay-blocked hint at most once per page session. */
  private _autoplayHintShown = false;
  /** Sticky hint shown while preview audio is blocked by autoplay policy. */
  private _autoplayHint: ToastHandle | null = null;
  /** Last track the playback context loaded; structure is fetched once per start. */
  private _lastPlaybackPath: string | null = null;
  /** Paths queued for one batched structure request across a hover burst. */
  private structureQueue = new Set<string>();
  /** Tracks with no cached structure yet (skip refetch churn for a short while). */
  private _structureMissing = new Map<string, number>();
  /** Bounded quick retries after prioritising a hovered track's structure job. */
  private _structureRetries = new Map<string, number>();
  private structureFlushTimer: number | null = null;
  /** Filter-tag → its chip id, so each active range filter has one chip. */
  private filterModifierIds = new Map<string, string>();
  /** Last observed external-visibility state, to refit only when it changes. */
  private _lastShowExternal = false;
  /**
   * Filters adjusted to their full/null range stay visible as a chip while the
   * pointer is on them (or for a short grace period after it leaves), so an
   * overshoot can be dragged back without the control vanishing mid-gesture.
   */
  private _nullFilters = new Map<
    string,
    { range: [number, number]; timer: number | null }
  >();
  private _hoveredFilterChipId: string | null = null;
  /** The single combined exclusions chip and the rules stacked inside it. */
  private _exclusionModifierId: string | null = null;
  private _exclusionEntries = new Map<string, ExclusionEntryState>();
  /** Keep-set per active solo rule, so removing one additive rule can re-union. */
  private _soloKeeps = new Map<string, Set<string>>();
  private cmdMgr: CommandManager;
  readonly hotkeyMgr = new HotkeyManager();

  /** Queue stream, status polling, and the microgenre cluster panel. */
  private analysis: AnalysisCoordinator;

  /** Folder-supervised head panel: train/export/import/compare, imprint, undo. */
  private head: HeadCoordinator;

  /** Embedding-space view: layout cache, generation SSE, position animations. */
  private embedding: EmbeddingCoordinator;

  /** Sidebar folder tree: HTMX refresh, roots, highlights, selected-tracks overlay. */
  private folders: FolderTreeCoordinator;

  /** Selection playlist nested right of the selected-tracks panel. */
  private playlist: PlaylistCoordinator;

  /** Canvas pointer gestures: selection, drag, transforms, pan/zoom, folder-drop. */
  private interaction: CanvasInteractionController;

  /** Right-column Options panel controls. */
  private options: OptionsPanelBinder;

  private leftPanel: LeftPanelBinder;

  /** Semantic search: query fetch, result selection, result panel. */
  private search: SearchCoordinator;

  /** The stack of active view modifiers, shown as corner chips. */
  private viewMods: ViewModifierCoordinator;

  /** Selected-track inspector: anti-track / nearest / solo-neighbourhood. */
  private inspect: InspectCoordinator;
  /** Path currently shown in the inspector. */
  private _inspectorPath: string | null = null;
  /** The primary focused selected track (playlist click or centrality fallback). */
  private _primaryPath: string | null = null;
  /** True when the primary track was explicitly chosen, not the centrality fallback. */
  private _primaryExplicit = false;
  /** Selection mutation counter, so an automatic primary recomputes on change. */
  private _selectionVersion = -1;
  /** Deep-embedding centroid ranking for the current selection, nearest first. */
  private _selectionOrder: string[] | null = null;
  /** Last visible-track array whose pointer hover was re-derived. */
  private _hoverResyncTracks: Track[] | null = null;

  /** Read-only layout-evaluation gallery toolbar + coordinator (`?layout_eval=1`). */
  private evalToolbar: EvalToolbarView;
  private eval: EvaluationCoordinator;
  private readonly _params: URLSearchParams;
  private readonly _evalOn: boolean;
  private readonly _evalSet: string | null;

  constructor(
    model: Model,
    canvasView: CanvasView,
    inspectorView: InspectorView,
    statusView: StatusView,
    searchView: SearchView,
    viewModifierView: ViewModifierView,
    onIngestActivity?: () => void,
  ) {
    this.model = model;
    this.canvas = canvasView;
    this.inspector = inspectorView;
    this.status = statusView;
    this.searchView = searchView;
    this.viewModifiers = viewModifierView;

    document
      .getElementById("library-load-retry")
      ?.addEventListener("click", () => void this._reloadLibraryAndTree());

    setColorContrast(model.colorContrast);

    this.viewMods = new ViewModifierCoordinator({
      model,
      view: viewModifierView,
    });
    this.viewModifiers.setFilterAxes?.(filterAxisOptions());

    this.cmdMgr = new CommandManager((effect) => {
      model.emit("change");
      if (effect === "change+htmx") {
        void this.folders.refresh();
      }
      model.saveLS();
    });

    this.audio = new AudioPreviewContext({
      audio: document.getElementById("preview-audio") as HTMLAudioElement,
      getStructure: (path) => this.model.trackStructure.get(path),
      getSearchSection: (path) => this.model.searchSections.get(path),
      getNeighbors: (path, limit) => {
        const m = this.model;
        const neighbors = nearestNeighborPaths(
          m.embeddingPositions.keys(),
          path,
          (candidate) => {
            const track = m.trackByPath(candidate);
            if (!track || !m.isVisible(track)) return undefined;
            return (
              m.scopePositions.get(candidate) ??
              m.embeddingPositions.get(candidate)
            );
          },
          limit,
        );
        // Warm the same neighbours' structure rows so their first audition can
        // drop straight into the detected section instead of starting at 0.
        for (const neighbor of neighbors) this._fetchStructure(neighbor);
        return neighbors;
      },
      onPlaybackBlocked: () => {
        if (this._autoplayHintShown) return;
        this._autoplayHintShown = true;
        this._autoplayHint = toast(
          "Preview audio is blocked by the browser.\n" +
            "Click or tap anywhere to enable it.\n" +
            "On Safari, allow Auto-Play for this site: Settings → Websites → Auto-Play → Allow All Auto-Play.",
          "warn",
          undefined,
          { durationMs: 0, dismissible: true },
        );
      },
      onPlaybackUnblocked: () => {
        this._autoplayHintShown = false;
        this._autoplayHint?.dismiss();
        this._autoplayHint = null;
      },
    });
    this.audio.setVolume(previewGain(this.model.previewVolume));
    this.audio.subscribe((state) => this._onPlaybackState(state));
    // The focused track's BPM pulse follows the live audio clock, so it stays
    // beat-locked to the playing preview (including seeks and section jumps).
    canvasView.previewClock = () => this.audio.currentTime;
    // The audible halo's ripples and flare follow the bass onsets of the
    // realtime preview audio, read once per glow frame (shared timestamp).
    canvasView.previewFlux = (nowMs) => this.audio.bassFlux(nowMs);
    canvasView.previewImpulse = (nowMs) => this.audio.bassImpulse(nowMs);

    this.head = new HeadCoordinator({
      model,
      // The head and its rows are a projection source, so the map must follow a
      // training run, an import, or a fan-out that moves tracks between folders.
      refreshProjection: () => this.embedding.refreshProjection(),
      refreshClusters: () => void this.analysis.fetchClusters(),
      refreshPredictions: () => this.analysis.refreshFolderPredictions(),
      // An imprint registers/removes a root, so the library and tree must
      // follow: the root set and the visible track set stay in step.
      onRootsChanged: () => this._reloadLibraryAndTree(),
    });

    this.leftPanel = new LeftPanelBinder({ model });

    this.analysis = new AnalysisCoordinator({
      model,
      status: statusView,
      canvas: canvasView,
      scheduleDraw: () => this.canvas.scheduleDraw(),
      scheduleGlowDraw: () => this.canvas.scheduleGlowDraw(),
      scheduleHoverDraw: () => this.canvas.scheduleHoverDraw(),
      // Deferred: `embedding` is constructed just below. View options folds and
      // panel visibility have one owner, the embedding coordinator.
      syncViewOptions: () => this.embedding.syncLensChrome(),
      // Applying weights re-clusters on the server *and* refits the 2-D layout.
      refreshProjection: () => this.embedding.refreshProjection(),
      // Live slider drags use the cached source-weight Jacobian; the full
      // re-cluster + refit still runs on Apply.
      applyApproximateWeights: (weights) =>
        this.embedding.applyApproximateWeights(weights),
      fetchWeightJacobian: () => void this.embedding.fetchWeightJacobian(),
      invalidateWeightJacobian: () => this.embedding.invalidateWeightJacobian(),
      restoreExactWeightBaseline: () =>
        this.embedding.restoreExactWeightBaseline(),
      // The queue owns Train's disabled state; the head panel renders it.
      head: this.head,
      // A broken-files row click selects the track and fits the view to it.
      focusTrack: (path) => {
        model.replaceSelection([path]);
        this.interaction.fitViewToPaths([path]);
      },
      // A cluster row click makes its server-side centroid the primary track,
      // matching the track hovered/auditioned for the same cluster.
      onPrimaryTrack: (path) => this._setPrimaryTrack(path),
      // A drained run adds embeddings, so the folder tree's colour anchors
      // (and the map's folder colours) must be recomputed.
      refreshFolderTree: () => void this.folders.refresh(),
      // The selected-tracks overlay's Clusters tab mirrors the active level.
      refreshSelectionOverlay: () => this.folders.refreshSelectionOverlay(),
      // Hovering a cluster row auditions its centroid track and shows the hover card.
      previewTrack: (path) => {
        this._setHoverCard(path);
        if (!model.hoverPreview) return;
        const t = model.trackByPath(path);
        if (t) this._startPreview(t);
      },
      endPreview: () => {
        this._clearHoverCard();
        if (!model.hoverPreview) return;
        this.audio.endPreview();
        this._handlePreview();
      },
      // The cluster-row action popout runs the same canvas actions as folders.
      runCanvasAction: (action) => this._runCanvasAction(action),
      ...(onIngestActivity ? { onIngestActivity } : {}),
    });

    this.embedding = new EmbeddingCoordinator({
      model,
      status: statusView,
      canvas: canvasView,
      viewMods: this.viewMods,
      // Lens switches re-sync the active view-modifier chips.
      syncViewModifiers: () => this._syncViewModifierChips(),
      // The influences panel reuses the analysis weight builder and shared
      // labels; this coordinator only supplies the backend's effective config.
      renderProjectionSettings: (settings, error) =>
        this.analysis.renderProjectionSettings(settings, error),
      // The audio-feature blend/mask sliders also shape the clustering space.
      onFeaturesRecipeChanged: () => void this.analysis.applyFeatureRecipe(),
    });

    // Read-only layout-evaluation gallery (`?layout_eval=1`). It reuses the
    // shared canvas + embedding coordinator's single apply/anim entry point and
    // never reaches the compute/analysis surface. When the query param is absent
    // the toolbar stays hidden and this coordinator is inert.
    this._params = new URLSearchParams(window.location.search);
    this._evalOn = this._params.get("layout_eval") === "1";
    // Named eval gallery set (`?set=budget`). Forwarded verbatim to the
    // layout-evaluation API; absent means the default (root) gallery.
    this._evalSet = this._params.get("set");
    this.evalToolbar = new EvalToolbarView(document.getElementById("eval-toolbar")!);
    const setQs = () => {
      const params = new URLSearchParams();
      if (this._evalSet) params.set("set", this._evalSet);
      const s = params.toString();
      return s ? `?${s}` : "";
    };
    this.eval = new EvaluationCoordinator({
      model,
      view: this.evalToolbar,
      applyPositions: (positions, dims) =>
        this.embedding.applyPrecomputedPositions(positions, dims),
      resetCamera: () => this.embedding.tweenViewport({ ox: 0, oy: 0, zoom: 1 }),
      fetchManifest: () => api<unknown>(`/api/layout-evaluation${setQs()}`),
      fetchArtifact: (id) =>
        api<unknown>(`/api/layout-evaluation/${encodeURIComponent(id)}${setQs()}`),
    });

    this.interaction = new CanvasInteractionController({
      model,
      canvas: canvasView,
      status: statusView,
      moveSelectionToFolder: (dest) => {
        // Read-only eval gallery and shared user port: never run a mutation command.
        if (isEvalReadOnly() || model.readOnly) return;
        const paths = [...model.selected];
        if (!paths.length) return;
        void this.cmdMgr.run(new MoveTracksCommand(paths, dest), model);
      },
      onPrimaryTrack: (path) => this._setPrimaryTrack(path),
      onHoverFolderChanged: () => {
        this.folders.updateHighlights();
        this.analysis.updateClusterHighlights();
      },
      onHoverPreview: () => this._handlePreview(),
      stopPreview: () => this._stopPreview(),
      togglePreview: () => this._togglePreview(),
      adjustPreviewVolume: (factor) => this._adjustPreviewVolume(factor),
      commitPreviewVolume: () => this.model.saveLS(),
      // D owns the selection-bloom cursor (bare tap moves it, hold + scroll
      // adjusts the bloom range), so it is handled here, not by HotkeyManager.
      moveSelectionBloom: (dir) => this.analysis.moveSelectionBloom(dir),
      setSelectionBloom: (mode) => this.analysis.applySelectionBloom(mode),
      adjustBloomRange: (factor) => this._adjustBloomRange(factor),
      commitBloomRange: () => this.model.saveLS(),
      adjustProximity: (factor, hoveredPath, cursor) =>
        void this.inspect.adjustProximity(factor, hoveredPath, cursor),
      // Viewport moves (focus/homing) tween on the shared canvas frame.
      tweenViewport: (target) => this.embedding.tweenViewport(target),
      // The scope's lens is switched from its on-canvas tab bar.
      openScope: (scope, lensId, allowEmpty, restoreSelection) =>
        void this.embedding.openScope(
          scope,
          lensId,
          allowEmpty,
          restoreSelection,
        ),
      setScopeLens: (lensId) => void this.embedding.setScopeLens(lensId),
      resizeScope: (factor) => void this.embedding.resizeScope(factor),
      resizeScopeBox: (bounds) => void this.embedding.resizeScopeBox(bounds),
      closeScope: () => this.embedding.closeScope(),
      // The persistent top tabbers switch the main lens / colour mode.
      switchLens: (lensId) => void this.embedding.switchToLens(lensId),
      // Clicking an on-canvas Mood axis label opens its list picker.
      openMoodAxisPicker: (which, x, y) =>
        this.embedding.openMoodAxisPicker(which, x, y),
      setColorMode: (mode) => this.analysis.applyColorMode(mode, true),
      // The on-canvas view tab flips the 3-D orbit view — the same toggle as
      // the `3` hotkey, so both route through one definition.
      toggleView3D: () => this._toggleView3D(),
    });

    this.search = new SearchCoordinator({
      model,
      view: searchView,
      viewMods: this.viewMods,
      fetchResults: (query, offset, limit) => {
        const params = new URLSearchParams({
          q: query,
          offset: String(offset),
          limit: String(limit),
        });
        return api<SearchResponse>(
          `/api/search?${params.toString()}`,
          undefined,
          true,
        );
      },
      fitToPaths: (paths) => this.interaction.fitViewToPaths(paths),
      // The matched-path highlight is purely visual: it lives on the canvas, not
      // the model. A live highlight *is* the search-active state, so clearing it
      // also hides it even when the popup has already been committed closed.
      setField: (field) => {
        this.canvas.searchField = field;
        this.canvas.searchActive = field !== null;
        this.canvas.scheduleDraw();
      },
      // The matched paths drive the fade; purely visual, so on the canvas.
      setResults: (paths) => {
        this.canvas.searchResults = paths ? new Set(paths) : null;
        this.canvas.scheduleDraw();
      },
    });

    this.inspect = new InspectCoordinator({
      model,
      view: inspectorView,
      viewMods: this.viewMods,
      mapView: this.canvas,
      fetchSimilar: (path, mode, k, paths, offset) => {
        const params = new URLSearchParams({ path, mode });
        if (k === PROXIMITY_ALL) params.set("all", "1");
        else params.set("k", String(k));
        if (offset) params.set("offset", String(offset));
        for (const selectedPath of paths ?? []) params.append("paths", selectedPath);
        const url = `/api/tracks/similar?${params.toString()}`;
        if (!paths?.length || url.length <= SIMILAR_GET_MAX_URL_CHARS) {
          return api<SimilarResponse>(url, undefined, true);
        }
        // A large selection overflows browser/proxy URL limits; send it in a
        // JSON POST body instead.
        const body: Record<string, unknown> = { mode };
        if (k === PROXIMITY_ALL) body.all = true;
        else body.k = k;
        if (offset) body.offset = offset;
        body.paths = paths;
        return postJSON<SimilarResponse>("/api/tracks/similar", body, true);
      },
      fetchDescribe: (path, limit) => {
        const params = new URLSearchParams({
          path,
          limit: String(limit),
        });
        return api<DescribeResponse>(
          `/api/tracks/describe?${params.toString()}`,
          undefined,
          true,
        );
      },
      fetchSteer: (path, toward, away, alpha) => {
        const params = new URLSearchParams({
          path,
          alpha: String(alpha),
          k: "5",
        });
        if (toward) params.set("toward", toward);
        if (away) params.set("away", away);
        return api<SteerResponse>(
          `/api/tracks/steer?${params.toString()}`,
          undefined,
          true,
        );
      },
      warmRanking: () =>
        api<{ ok: boolean }>("/api/tracks/similar/warm", undefined, true),
      fitToPaths: (paths) => this.interaction.fitViewToPaths(paths),
      preview: (path) => {
        this._setHoverCard(path);
        if (!model.hoverPreview) return;
        const t = model.trackByPath(path);
        if (t) this._startPreview(t);
      },
      stopPreview: () => {
        this._clearHoverCard();
        this._stopPreview();
      },
      warmStructures: (paths) => {
        for (const path of paths) this._fetchStructure(path);
      },
    });
    inspectorView.onInspectAction = (action, path, value, target) => {
      if (action === "close") {
        // Deselect the primary track; another selected track becomes primary,
        // or the inspector collapses when nothing remains selected.
        if (path && model.selected.delete(path)) model.emit("change");
        return;
      }
      // Leaving a result-row hover resumes the selected track's preview.
      if (action === "leave") {
        this._clearHoverCard();
        this.audio.endPreview();
        this._handlePreview();
        return;
      }
      if (action === "toggle-playback") {
        this._togglePreviewPlayback(path);
        return;
      }
      void this.inspect.action(action, path, value, target);
    };
    // Navigation targets in the inspector glow matching dots exactly like a
    // sidebar row.
    inspectorView.onHoverTarget = (target) => {
      canvasView.hoverTarget = target;
      canvasView.scheduleGlowDraw();
    };
    // A Describe-tab term is a semantic search: fill the search row and run it.
    inspectorView.onSearchTerm = (term) => {
      this.searchView.setQuery(term);
    };
    // Clicking or dragging the inspector seekbar seeks the audition and resumes it.
    inspectorView.onSeek = (path, fraction) => this._seekPreview(path, fraction);
    inspectorView.onSteer = (path, toward, away, alpha) => {
      void this.inspect.steer(path, toward, away, alpha);
    };

    this.folders = new FolderTreeCoordinator({
      model,
      canvas: canvasView,
      isPointerBusy: () => this.interaction.isPointerBusy(),
      renameFolder: (path, newName) => {
        void this.cmdMgr.run(new RenameFolderCommand(path, newName), model);
      },
      onRootsChanged: () => this._reloadLibraryAndTree(),
      refreshProjection: () => this.embedding.refreshProjection(),
      // "Imprint this root" on an external row prefills the head panel's target.
      onImprintRoot: (absPath) => this.head.prefillImprint(absPath),
      // The hover popout's buttons run the same canvas actions as the hotkeys.
      runCanvasAction: (action) => this._runCanvasAction(action),
      // Alt+click on a folder label toggles the same exclusion and chip.
      onFolderExclusionToggle: (prefix) => this._toggleFolderExclusion(prefix),
      // Selection-description rows run as semantic searches like Describe terms.
      onSearchTerm: (term) => {
        this.searchView.setQuery(term);
      },
      // The overlay's Clusters-tab slider drives the same granularity level as
      // the sidebar cluster panel.
      onClusterResolution: (index) =>
        this.analysis.setClusterResolutionByIndex(index),
      onClusterResolutionEnd: () => this.analysis.finishClusterResolutionDrag(),
    });

    this.options = new OptionsPanelBinder({
      model,
      preparePlayback: () => this.audio.preparePlayback(),
      stopPreview: () => this._stopPreview(),
      applyPreviewGain: (gain) => {
        this.audio.setVolume(gain);
      },
      applyMotionBlur: (exposureMs, maxPx) => {
        canvasView.setMotionBlur(exposureMs, maxPx);
      },
      applyPerspective: (persp) => {
        canvasView.setPerspective(persp);
      },
      applyColorContrast: (contrast) => {
        setColorContrast(contrast);
        this.folders.refreshSwatches();
        this.analysis.renderClusterPanel();
        this._refreshHoverUi();
        canvasView.scheduleDraw();
      },
      redraw: () => {
        canvasView.scheduleDraw();
      },
    });

    this.playlist = new PlaylistCoordinator({
      model,
      panel: document.getElementById("selection-playlist")!,
      list: document.getElementById("playlist-list")!,
      playBtn: document.getElementById("playlist-play") as HTMLButtonElement,
      playback: this.audio,
      trackColor: (track) => canvasView.trackColor(track, model.colorMode),
      highlightLevel: (track) => canvasView.hoverHighlightLevel(track),
      hoverHighlightSets: () =>
        canvasView.hoverHighlightSets?.() ?? {
          fullPath: null,
          weakPaths: null,
        },
      selectionOrder: () => this._selectionOrder,
    });
    canvasView.onHoverHighlightChange = () => {
      // Hover never changes colours; only mirror the highlight state. Colours
      // are repainted when the model/colour mode change rebuilds the playlist.
      this.playlist.syncHover();
    };

    this._lastShowExternal = this.model.showExternal;
    this._wireModel();
    this._wireViewCallbacks();
    this.folders.bind();
    this.interaction.bind();
    this.options.bind();
    this._bindAnalysisPopout();
    this._bindViewOptionsPopout();
    document
      .getElementById("btn-view-defaults")
      ?.addEventListener("click", () => this._loadViewDefaults());
    this.leftPanel.bind();
    this.playlist.bind();
    this.playlist.render();
    this._syncRightPanelVisibility();
    this._syncInspectorSelection();
    this.analysis.bindPanel();
    this.head.bindPanel();
    this._bindKeyboard();
    this._bindResize();
    this.options.sync();
    this.embedding.syncLensChrome();
    this.embedding.bindTsneIterationControl();
    this.embedding.bindMoodAxisControls();
    this._syncViewModifierChips();
  }

  /* ── Model events ───────────────────────────────────────── */

  private _wireModel(): void {
    this.model.on("change", () => {
      // Showing/hiding external tracks changes the fitted projection scope
      // (externals are always included when shown), so refit the map.
      if (this.model.showExternal !== this._lastShowExternal) {
        this._lastShowExternal = this.model.showExternal;
        void this.embedding.refreshProjection();
      }
      // ``m.tracks`` is rebuilt when hides/filters change; only then can the
      // pointer index change. Keep the hovered track by path before the draw,
      // then re-derive hover against the rebuilt scatter positions on the
      // *following* frame (queued after the draw rAF).
      const tracks = this.model.tracks;
      const tracksChanged = tracks !== this._hoverResyncTracks;
      if (tracksChanged) {
        const prev = this._hoverResyncTracks;
        this._hoverResyncTracks = tracks;
        if (prev) this.interaction.remapHoveredTrack(prev, tracks);
      }
      this.canvas.scheduleDraw();
      if (tracksChanged) {
        requestAnimationFrame(() => this.interaction.resyncHoverFromLastPointer());
      }
      this.status.update(this.model);
      this._syncRightPanelVisibility();
      this._syncInspectorSelection();
      this.inspector.render();
      this.options.sync();
      this.playlist.render();
      this.folders.updateHighlights();
      this.analysis.updateClusterHighlights();
      this.folders.syncActiveLabels();
      this.folders.syncExternalVisibility();
      this.folders.syncWritability();
      this.head.syncWritability();
      this._syncViewModifierChips();
    });
  }

  /* ── View callbacks ─────────────────────────────────────── */

  private _wireViewCallbacks(): void {
    const m = this.model;

    // Hovering a selected track (Properties), a search hit or a playlist row
    // behaves like a canvas hover: glow the dot, show the info card over it, and
    // audition it.
    const setHoverTrack = (path: string, audition: boolean) => {
      this._setHoverCard(path);
      if (
        this.canvas.hoverTarget?.kind !== "track" ||
        this.canvas.hoverTarget.path !== path
      ) {
        this.canvas.hoverTarget = { kind: "track", path };
        this.canvas.scheduleHoverDraw();
      }
      if (!audition || !m.hoverPreview) return;
      const t = m.trackByPath(path);
      if (t) this._startPreview(t);
    };
    const onHoverTrack = (path: string) => setHoverTrack(path, true);
    const onHoverEnd = () => {
      this._clearHoverCard();
      if (this.canvas.hoverTarget?.kind === "track") {
        this.canvas.hoverTarget = null;
      }
      this.canvas.scheduleHoverDraw();
      this._handlePreview();
    };
    this.searchView.onHoverTrack = onHoverTrack;
    this.searchView.onHoverEnd = onHoverEnd;
    this.playlist.onHoverTrack = (path) => setHoverTrack(path, true);
    this.playlist.onHoverEnd = () => onHoverEnd();
    this.playlist.onPrimaryTrack = (path) => this._setPrimaryTrack(path);

    this.searchView.onSearch = (query) => {
      void this.search.search(query);
    };
    this.searchView.onSelectAll = () => this.search.selectAllResults();
    this.searchView.onFocusResult = (path) => this.search.focusResult(path);
    // Enter or a result click commits: focus releases to the map, the search
    // stays live as a row + chip. The canvas field follows the search active state.
    this.searchView.onCommit = () => this.searchView.close();
    this.searchView.onActiveChange = (active) => {
      this.canvas.searchActive = active;
      this.canvas.scheduleDraw();
    };

    // Active-view-modifier chips: × dismisses one (the coordinator runs its
    // clear callback), the inline controls drive the same model state the panels do.
    this.viewModifiers.onDismiss = (id) => this.viewMods.dismiss(id);
    this.viewModifiers.onDismissEntry = (id, key) =>
      this._dismissExclusionEntry(id, key);
    this.viewModifiers.onProximityInput = (_id, percent) => {
      void this.inspect.setProximityFromChip(percent);
    };
    this.viewModifiers.onFilterRange = (id, range) => {
      const group = [...this.filterModifierIds].find(([, cid]) => cid === id)?.[0];
      if (!group) return;
      const lo = clamp01(range[0]);
      const hi = clamp01(range[1]);
      // Circular axes preserve the arc direction (lo > hi wraps through 0).
      const circular = filterAxisDef(group)?.kind === "circular";
      const next: [number, number] = circular
        ? [lo, hi]
        : [Math.min(lo, hi), Math.max(lo, hi)];
      if (group === "key") {
        // Key + Mode form one combined chip; only a full key circle is null
        // when no mode restriction is active.
        if (isFullFilterRange(next, "key") && !this._isModeFilterActive()) {
          this._markFilterNull("key", next);
        } else {
          this._cancelNullFilter("key");
        }
        m.setFilterRange("key", next);
      } else {
        if (isFullFilterRange(next, group)) this._markFilterNull(group, next);
        else this._cancelNullFilter(group);
        m.setFilterRange(group, next);
      }
      m.saveLS();
    };
    this.viewModifiers.onFilterModes = (id, range) => {
      const group = [...this.filterModifierIds].find(([, cid]) => cid === id)?.[0];
      if (group !== "key") return;
      const next: [number, number] = [
        Math.min(clamp01(range[0]), clamp01(range[1])),
        Math.max(clamp01(range[0]), clamp01(range[1])),
      ];
      const keyActive = Boolean(
        m.filterRanges.key && !isFullFilterRange(m.filterRanges.key, "key"),
      );
      if (isFullFilterRange(next, "mode") && !keyActive) {
        const keyRange = this._nullFilters.get("key")?.range ?? this._filterGroupRange("key");
        this._markFilterNull("key", [keyRange[0], keyRange[1]]);
      } else {
        this._cancelNullFilter("key");
      }
      m.setFilterRange("mode", next);
      m.saveLS();
    };
    this.viewModifiers.onChipHover = (id, hovered) =>
      this._onFilterChipHover(id, hovered);
    this.viewModifiers.onAddFilter = (axis) => {
      if (axis === "mode") return;
      if (m.filterRanges[axis]) return;
      m.setFilterRange(axis, defaultFilterRange(axis));
      m.saveLS();
    };
    this.viewModifiers.onExternalToggle = () => {
      m.setShowExternal(!m.showExternal);
      m.saveLS();
    };

  }

  /**
   * Mirror the visibility-filtering model state into the modifier chip stack:
   * exclusions, feature-axis range filters, and shown external tracks.
   */
  private _syncViewModifierChips(): void {
    this._syncExclusionsModifier();
    this._syncFilterModifiers();
    this._syncExternalModifier();
  }

  private _syncExclusionsModifier(): void {
    const m = this.model;
    // Drop rules whose target was revealed or whose exclusions were cleared
    // directly (a chip's ×, a replaced solo).
    if (!m.hasExclusions) this._soloKeeps.clear();
    for (const [key, state] of [...this._exclusionEntries]) {
      if (!m.hasExclusions || !state.active()) {
        this._exclusionEntries.delete(key);
        this._soloKeeps.delete(key);
      }
    }
    if (!this._exclusionEntries.size) {
      const owned = this._exclusionModifierId;
      this._exclusionModifierId = null;
      if (owned) this.viewMods.remove(owned);
      // Clean up any legacy one-chip-per-action entries too.
      for (const mod of this.viewMods.stack.filter(
        (x) => x.kind === "exclusions",
      )) {
        this.viewMods.remove(mod.id);
      }
      return;
    }
    const entries = [...this._exclusionEntries.values()].map((s) => s.entry);
    const descriptor = {
      kind: "exclusions" as const,
      label: entries.length === 1 ? entries[0].label : "Filters",
      entries,
      glyph: undefined,
      rule: undefined,
      detail: undefined,
      matches: (t: Track) => !m.isExcludedTrack(t),
    };
    const current = this._exclusionModifierId;
    if (
      current &&
      this.viewMods.stack.some((mod) => mod.id === current)
    ) {
      this.viewMods.update(current, descriptor);
    } else {
      this._exclusionModifierId = this.viewMods.push(
        descriptor,
        () => this.model.clearExclusions(),
      );
    }
  }

  /** Add or replace one rule inside the combined exclusions chip. */
  private _setExclusionEntry(
    key: string,
    entry: Omit<ExclusionEntry, "key">,
    clear: () => void,
    active: () => boolean,
  ): void {
    this._exclusionEntries.set(key, {
      entry: { ...entry, key },
      clear,
      active,
    });
    this._syncExclusionsModifier();
  }

  /** Register a solo rule and its combined-chip row. */
  private _setSoloEntry(
    key: string,
    keep: Set<string>,
    rule: RuleChip | null,
    keepCount: number,
  ): void {
    this._soloKeeps.set(key, keep);
    this._exclusionEntries.set(key, {
      entry: {
        key,
        glyph: "◉",
        label: "Solo",
        rule: rule ?? undefined,
        detail: this._countDetail(keepCount),
      },
      clear: () => this._removeSoloRule(key),
      active: () => this._soloKeeps.has(key) && this.model.hasExclusions,
    });
  }

  private _nextSoloKey(): string {
    let n = 2;
    while (this._exclusionEntries.has(`solo:${n}`)) n++;
    return `solo:${n}`;
  }

  /** Drop one solo rule: re-union the rest, or clear the filter when none remain. */
  private _removeSoloRule(key: string): void {
    this._soloKeeps.delete(key);
    const m = this.model;
    if (this._soloKeeps.size === 0) {
      m.clearExclusions();
      return;
    }
    const keep = new Set<string>();
    for (const paths of this._soloKeeps.values()) {
      for (const p of paths) keep.add(p);
    }
    m.focusPaths(keep);
    let count = 0;
    for (const t of m.allTracks) {
      if (m.trackInViewUnion(t) && !m.isTrackHidden(t)) count++;
    }
    for (const k of this._soloKeeps.keys()) {
      const state = this._exclusionEntries.get(k);
      if (state) state.entry.detail = this._countDetail(count);
    }
  }

  /** Remove one rule from the combined exclusions chip (after revealing it). */
  private _removeExclusionEntry(key: string): void {
    if (!this._exclusionEntries.delete(key)) return;
    this._syncExclusionsModifier();
  }

  /** Per-row × inside the combined exclusions chip: undo just that rule. */
  private _dismissExclusionEntry(id: string, key: string): void {
    if (id !== this._exclusionModifierId) return;
    const state = this._exclusionEntries.get(key);
    if (!state) return;
    this._exclusionEntries.delete(key);
    state.clear();
    this._syncExclusionsModifier();
  }

  private _exclusionTargetKey(target: HoverTarget): string {
    switch (target.kind) {
      case "folder":
        return `folder:${target.prefix}`;
      case "cluster":
        return `cluster:${target.resolution ?? this.model.clusterResolution}:${target.id}`;
      case "key":
        return `key:${target.value}`;
      case "bpm":
        return `bpm:${target.value}`;
      case "track":
        return `track:${target.path}`;
      case "paths":
        return `paths:${target.paths.slice().sort().join("\u0000")}`;
    }
  }

  /** True while a major/minor mode restriction is active inside the Key chip. */
  private _isModeFilterActive(): boolean {
    const r = this.model.filterRanges.mode;
    return Boolean(r && !isFullFilterRange(r, "mode"));
  }

  /** Display range for a filter group (Key gets an all-keys range when only Mode is active). */
  private _filterGroupRange(group: string): [number, number] {
    const m = this.model;
    const linger = this._nullFilters.get(group);
    if (linger) return [linger.range[0], linger.range[1]];
    if (group === "key") {
      const key = m.filterRanges.key;
      if (key && !isFullFilterRange(key, "key")) return [key[0], key[1]];
      return [ALL_KEYS_RANGE[0], ALL_KEYS_RANGE[1]];
    }
    const r = m.filterRanges[group];
    return r ? [r[0], r[1]] : [0, 1];
  }

  private _syncFilterModifiers(): void {
    const m = this.model;
    const active = Object.keys(m.filterRanges).filter(
      (tag) => tag !== "mode" && !isFullFilterRange(m.filterRanges[tag], tag),
    );
    const groups = new Set(active);
    // Key and Mode share one widget/chip; Mode alone also keeps the chip alive.
    const keyActive = Boolean(
      m.filterRanges.key && !isFullFilterRange(m.filterRanges.key, "key"),
    );
    if (keyActive || this._isModeFilterActive()) groups.add("key");
    // Full-range (null) filters stay in the stack while their chip is hovered
    // or inside the post-leave grace period.
    for (const tag of this._nullFilters.keys()) groups.add(tag);
    const tags = [...groups];
    for (const [tag, id] of [...this.filterModifierIds]) {
      if (tags.includes(tag)) continue;
      this.filterModifierIds.delete(tag);
      this._cancelNullFilter(tag);
      this.viewMods.remove(id);
    }
    for (const tag of tags) {
      const linger = this._nullFilters.get(tag);
      const range = this._filterGroupRange(tag);
      const detail = formatFilterRange(tag, range);
      const modeRange: [number, number] | undefined =
        tag === "key"
          ? (() => {
              const r = m.filterRanges.mode;
              return r && !isFullFilterRange(r, "mode")
                ? [r[0], r[1]]
                : [0, 1];
            })()
          : undefined;
      const id = this.filterModifierIds.get(tag);
      if (id) {
        this.viewMods.update(id, {
          detail,
          range,
          ...(modeRange ? { modeRange } : {}),
        });
      } else if (!linger) {
        this.filterModifierIds.set(
          tag,
          this.viewMods.push(
            {
              kind: "filters",
              axis: tag,
              label: m.axisDisplayName(tag),
              detail,
              range,
              ...(modeRange ? { modeRange } : {}),
              matches:
                tag === "key"
                  ? (t) =>
                      m.passesFilterTag(t, "key") &&
                      m.passesFilterTag(t, "mode")
                  : (t) => m.passesFilterTag(t, tag),
            },
            () => {
              if (tag === "key") {
                delete m.filterRanges.key;
                delete m.filterRanges.mode;
              } else {
                delete m.filterRanges[tag];
              }
              this._cancelNullFilter(tag);
              m.emit("change");
              m.saveLS();
            },
          ),
        );
      } else {
        this._cancelNullFilter(tag);
      }
    }
  }

  /** Remember that *tag* was adjusted to its full/null range. */
  private _markFilterNull(tag: string, range: [number, number]): void {
    let entry = this._nullFilters.get(tag);
    if (!entry) {
      entry = { range, timer: null };
      this._nullFilters.set(tag, entry);
    } else {
      entry.range = range;
    }
    const id = this.filterModifierIds.get(tag);
    if (id && this._hoveredFilterChipId === id) {
      this._pauseNullFilter(tag);
    } else if (entry.timer === null) {
      this._scheduleNullFilterRemoval(tag);
    }
  }

  private _setNullFilterFading(tag: string, fading: boolean): void {
    const id = this.filterModifierIds.get(tag);
    if (!id) return;
    const mod = this.model.viewRules.find((m) => m.id === id);
    if (!mod || Boolean(mod.fading) === fading) return;
    this.viewMods.update(id, { fading });
  }

  private _pauseNullFilter(tag: string): void {
    const entry = this._nullFilters.get(tag);
    if (!entry) return;
    if (entry.timer !== null) {
      clearTimeout(entry.timer);
      entry.timer = null;
    }
    this._setNullFilterFading(tag, false);
  }

  private _cancelNullFilter(tag: string): void {
    const entry = this._nullFilters.get(tag);
    if (!entry) return;
    if (entry.timer !== null) clearTimeout(entry.timer);
    this._setNullFilterFading(tag, false);
    this._nullFilters.delete(tag);
  }

  private _scheduleNullFilterRemoval(tag: string): void {
    const entry = this._nullFilters.get(tag);
    if (!entry || entry.timer !== null) return;
    this._setNullFilterFading(tag, true);
    entry.timer = setTimeout(() => {
      entry.timer = null;
      this._expireNullFilter(tag);
    }, NULL_FILTER_GRACE_MS);
  }

  private _expireNullFilter(tag: string): void {
    const entry = this._nullFilters.get(tag);
    if (!entry) return;
    const id = this.filterModifierIds.get(tag);
    // A hover that began before the timer fired cancels the expiry.
    if (id && this._hoveredFilterChipId === id) return;
    if (entry.timer !== null) clearTimeout(entry.timer);
    this._nullFilters.delete(tag);
    this.filterModifierIds.delete(tag);
    if (id) this.viewMods.remove(id);
  }

  private _onFilterChipHover(id: string, hovered: boolean): void {
    const tag = [...this.filterModifierIds].find(([, cid]) => cid === id)?.[0];
    if (hovered) {
      this._hoveredFilterChipId = id;
      if (tag) this._pauseNullFilter(tag);
      return;
    }
    if (this._hoveredFilterChipId === id) this._hoveredFilterChipId = null;
    if (tag && this._nullFilters.has(tag)) {
      this._scheduleNullFilterRemoval(tag);
    }
  }

  private _syncExternalModifier(): void {
    const m = this.model;
    const active = this.viewMods.find("external");
    // A permanent two-state chip — Showing External (on) or Hiding External
    // (off) — with no ×: V / clicking it toggles visibility.
    const patch = {
      label: m.showExternal ? "Showing External" : "Hiding External",
      detail: undefined,
      permanent: true,
    };
    if (active) {
      this.viewMods.update(active.id, patch);
    } else {
      this.viewMods.push({ kind: "external", ...patch }, () => {});
    }
  }

  /* ── Data loading ───────────────────────────────────────── */

  // ── Background library loading state ──────────────────────
  private _libFlushTimer = 0;
  /** Generation counter: a newer _loadLibrary cancels the previous stream. */
  private _libLoadGen = 0;
  private _libStream: EventSource | null = null;
  private _libCancel: (() => void) | null = null;

  /** Show/clear the library load failure panel (with its Retry button). */
  private _setLibraryLoadError(message: string | null): void {
    const box = document.getElementById("library-load-error");
    if (!box) return;
    if (message) {
      const text = document.getElementById("library-load-error-text");
      if (text) text.textContent = message;
      box.classList.remove("hidden");
    } else {
      box.classList.add("hidden");
    }
  }

  private _loadLibrary(): Promise<void> {
    const $progress = document.getElementById("loading-progress");
    const m = this.model;
    // Cancel any previous load first so switching libraries rapidly cannot
    // interleave tracks from two libraries or leave an old promise pending.
    this._libCancel?.();
    this._libCancel = null;
    this._libStream?.close();
    this._libStream = null;
    clearInterval(this._libFlushTimer);
    this._libFlushTimer = 0;
    this._setLibraryLoadError(null);
    const gen = ++this._libLoadGen;
    const isCurrent = () => gen === this._libLoadGen;
    m.setAllTracks([]);

    return new Promise((resolve) => {
      let firstFlushDone = false;
      let streamDone = false;
      let settled = false;
      let hadProgress = false;
      let hadDone = false;
      let timer = 0;
      let es: EventSource | null = null;
      const pending: Track[] = [];
      const done = () => {
        if (settled) return;
        settled = true;
        resolve();
      };
      const cancel = () => {
        streamDone = true;
        es?.close();
        if (es && this._libStream === es) this._libStream = null;
        if (timer) clearInterval(timer);
        if (this._libFlushTimer === timer) this._libFlushTimer = 0;
        if (this._libCancel === cancel) this._libCancel = null;
        done();
      };
      this._libCancel = cancel;

      const flush = (final = false) => {
        if (!isCurrent()) {
          done();
          return;
        }
        if (pending.length) {
          const batch = pending.splice(0);
          m.appendTracks(batch);
          this.canvas.scheduleDraw();
          this.status.update(m);
        }

        if (!firstFlushDone && (m.allTracks.length > 0 || final)) {
          firstFlushDone = true;
          if ($progress) $progress.textContent = "";
          clearLoadBar();
          done();
        }

        if (final) {
          if (timer) clearInterval(timer);
          if (this._libFlushTimer === timer) this._libFlushTimer = 0;
          m.libraryLoadProgress = null;
          clearLoadBar();
          // Eligible paths / layout_revision depend on the track set; drop layout cache
          // so we never reuse coordinates after a full library rescan.
          this.embedding.invalidateLayoutCache();
          m.emit("change");
        }
      };

      // Flush buffered tracks to the canvas every 150 ms while stream is open.
      timer = setInterval(() => {
        if (!streamDone && isCurrent()) flush();
      }, 150) as unknown as number;
      this._libFlushTimer = timer;

      es = new EventSource(
        withLibraryParam("/api/library/stream?folder=&recursive=1"),
      );
      this._libStream = es;

      es.addEventListener("progress", ((e: MessageEvent) => {
        if (!isCurrent()) return;
        hadProgress = true;
        const { done: doneCount, total, tracks: batch } = parseLibraryProgressEvent(e.data);
        for (const t of batch) pending.push(t);
        const tr = batch.length ? batch[batch.length - 1] : undefined;
        m.libraryLoadProgress = {
          done: doneCount,
          total,
          lastPath: tr?.path,
          lastTitle: tr?.title?.trim() || undefined,
        };
        if ($progress) {
          $progress.textContent = `Loading library… ${doneCount} / ${total}`;
        }
        setLoadBar(total > 0 ? doneCount / total : null);
      }) as EventListener);

      // One finish step for both endings: close the stream, flush the final
      // batch and recompute the eval universe against the full track set. The
      // stream emits paths in sorted order, so artifact tracks may not appear
      // until later batches — without this, an errored stream would leave the
      // eval view showing the whole library instead of the map's tracks.
      const finish = () => {
        if (!isCurrent()) {
          es?.close();
          done();
          return;
        }
        if (streamDone) return;
        streamDone = true;
        es?.close();
        if (es && this._libStream === es) this._libStream = null;
        if (this._libCancel === cancel) this._libCancel = null;
        flush(true);
        done();
        if (this._evalOn) this.eval.onLibraryLoaded();
        // Warm the whole-library similarity matrix in the background so the
        // first inspection does not pay the gather. Read-only eval skips it.
        else if (!isEvalReadOnly()) this.inspect.warmUp();
      };

      es.addEventListener("done", (() => {
        hadDone = true;
        finish();
        if (!isCurrent()) return;
        // The colour anchors are computed off the request thread; refetch the
        // tree once the scan is done so its swatches pick them up.
        void this.folders.refresh();
      }) as EventListener);

      es.onerror = () => {
        if (!isCurrent() || streamDone) return;
        if ($progress) $progress.textContent = "";
        // An error before the stream ever produced an event (e.g. the server
        // returned 429 because all SSE slots are busy) is a failed load, not an
        // empty library: surface it instead of an empty "No tracks loaded" map.
        const failedBeforeAnyEvent = !hadDone && !hadProgress;
        finish();
        if (failedBeforeAnyEvent) {
          this._setLibraryLoadError(
            "Could not load the library. The server may be busy or unavailable — try again in a moment.",
          );
        }
      };
    });
  }

  /**
   * Merge newly committed tracks into the active library without resetting
   * selection, layout or in-progress analysis. Used while an upload streams so
   * committed files appear as soon as they land. `final` also refreshes the
   * folder tree and re-ensures the projection after the upload ends.
   */
  async refreshTracks(opts: { final?: boolean } = {}): Promise<void> {
    if (isEvalReadOnly() || this._evalOn) return;
    const libraryId = getActiveLibraryId();
    let tracks: Track[];
    try {
      tracks = await api<Track[]>(
        "/api/tracks?folder=&recursive=1",
        undefined,
        true,
      );
    } catch {
      return;
    }
    if (getActiveLibraryId() !== libraryId) return;
    const m = this.model;
    const known = new Set(m.allTracks.map((t) => t.path));
    const added = tracks.filter((t) => !known.has(t.path));
    if (added.length) {
      m.appendTracks(added);
      this.canvas.scheduleDraw();
      this.status.update(m);
      m.emit("change");
    }
    if (opts.final) {
      void this.folders.refresh();
      void this.embedding.ensureAndProject();
    }
  }

  async init(): Promise<void> {
    showLoad();
    setLoadBar(null);

    const evalPromise = this._evalOn
      ? this.eval.start(this._params.get("layout") ?? undefined)
      : Promise.resolve();
    try {
      const loading = Promise.all([
        this._loadReadOnly(),
        this.folders.refresh(),
        this._loadLibrary(),
        evalPromise,
      ]);
      // Overlap cold device setup with the library and folder requests.
      this.audio.preparePlayback();
      await loading;
    } finally {
      hideLoad();
    }
    this.inspector.render();
    this.playlist.render();
    this.canvas.resize();
    this.canvas.scheduleDraw();
    this.status.update(this.model);

    // Read-only eval gallery: restrict the view to the artifact tracks and skip
    // every analysis/head/projection start — no generation, no SSE, no compute.
    // The eval universe is computed when the library stream actually completes
    // (see `_loadLibrary`'s "done" handler), not here on the first flush.
    if (this._evalOn) return;

    // Queue stream + clusters are independent of view mode: analysis runs in
    // the background regardless of what the user is currently looking at.
    this.analysis.start();
    // The head panel checks for an imprint a closed browser left behind.
    this.head.start();

    void this.embedding.ensureAndProject();
  }

  /** Read-only user port: load the server flag and mirror it on the status bar. */
  private async _loadReadOnly(): Promise<void> {
    try {
      const res = await api<{ ok: boolean; read_only: boolean }>(
        "/api/settings/read-only",
        undefined,
        true,
      );
      this.model.readOnly = !!res.read_only;
      this.model.emit("change");
    } catch {
      /* transient failure: keep the default (writable) state */
    }
  }

  private async _reloadLibraryAndTree(): Promise<void> {
    showLoad();
    setLoadBar(null);
    try {
      await Promise.all([this.folders.refresh(), this._loadLibrary()]);
    } finally {
      hideLoad();
    }
    this.inspector.render();
    this.playlist.render();
    this.canvas.scheduleDraw();
    this.status.update(this.model);
    void this.embedding.ensureAndProject();
  }

  /**
   * Switch the active library in place (no page reload): stop work bound to the
   * old library, clear library-scoped model state, then reload folders, tracks,
   * projection, analysis status and head info for the new scope. The active
   * library id itself is set by LibraryCoordinator before this call.
   */
  async switchLibrary(_libraryId: string): Promise<void> {
    if (isEvalReadOnly()) return;
    this.audio.endPreview();
    this._stopPreview();
    this.audio.stopPlaylist();
    this.audio.discardSuspended("selection");
    this.audio.discardSuspended("playlist");
    this.analysis.stop();
    this.embedding.stop();
    this.head.stop();
    this.head.resetForLibrary();
    this.search.clear();
    for (const tag of [...this._nullFilters.keys()]) this._cancelNullFilter(tag);
    this._hoveredFilterChipId = null;
    this._exclusionModifierId = null;
    this._exclusionEntries.clear();
    this._soloKeeps.clear();
    this.viewMods.resetForLibrary();
    this.inspect.resetForLibrary();
    this.model.resetLibraryState();
    this.embedding.invalidateLayoutCache();
    this.canvas.hoverTarget = null;
    this.canvas.hoveredPath = null;
    this.canvas.scheduleHoverDraw();
    this._primaryPath = null;
    this._primaryExplicit = false;
    this._inspectorPath = null;
    this.inspector.render();
    this.playlist.render();
    showLoad();
    setLoadBar(null);
    try {
      await Promise.all([this.folders.refresh(), this._loadLibrary()]);
    } finally {
      hideLoad();
    }
    this.inspector.render();
    this.playlist.render();
    this.canvas.resize();
    this.canvas.scheduleDraw();
    this.status.update(this.model);
    this.analysis.start();
    this.head.start();
    void this.embedding.ensureAndProject();
  }

  /* ── Hover preview ──────────────────────────────────────── */

  /**
   * Bare **M** tap: toggle hover preview. Turning it off ends any audition;
   * turning it on auditions the track already under the pointer, so **M** works
   * without moving the mouse first.
   */
  private _togglePreview(): void {
    const m = this.model;
    m.hoverPreview = !m.hoverPreview;
    if (m.hoverPreview) {
      this.audio.preparePlayback();
      this._handlePreview();
    } else this._stopPreview();
    this.options.sync();
    m.saveLS();
  }

  /** **M + scroll**: scale the preview volume and mirror it on the slider. */
  private _adjustPreviewVolume(factor: number): void {
    const m = this.model;
    m.previewVolume = clamp01(m.previewVolume * factor);
    this.audio.setVolume(previewGain(m.previewVolume));
    this.options.syncPreviewVolume();
  }

  /** Mirror the single audio context into the model and repaint the cards. */
  private _onPlaybackState(state: AudioPreviewState): void {
    const m = this.model;
    const prevPath = m.previewTrackPath;
    const prevPlaying = m.previewPlaying;
    const onlyTimeChanged =
      state.path === prevPath &&
      state.playing === m.previewPlaying &&
      state.buffering === m.previewBuffering &&
      state.section === m.previewSection &&
      state.duration === m.previewDuration;
    m.previewTrackPath = state.path;
    m.previewPlaying = state.playing;
    m.previewBuffering = state.buffering;
    m.previewSection = state.section;
    m.previewTime = state.time;
    m.previewDuration = state.duration;
    if (state.path && state.path !== this._lastPlaybackPath) {
      this._fetchStructure(state.path);
    }
    this._lastPlaybackPath = state.path;
    if (onlyTimeChanged) {
      // timeupdate fires ~4×/s while auditioning. Move the seekbars in place
      // instead of rebuilding the hover card and the whole inspector card.
      this.canvas.refreshTooltip();
      this.inspector.refreshPreviewProgress?.();
      return;
    }
    this.canvas.refreshTooltip();
    // The playback pulse follows whichever track is audible, including a
    // transient hover preview, so any path or play-state change repaints the glow.
    if (state.path !== prevPath || state.playing !== prevPlaying) {
      this.canvas.scheduleHoverDraw();
    }
    // The inspector card only depends on playback when it shows the auditioned
    // track (or just stopped showing it); hovering another row must not rebuild it.
    if (this._inspectorPath &&
        (state.path === this._inspectorPath || prevPath === this._inspectorPath)) {
      this.inspector.render();
    }
  }

  /** **D + scroll**: widen/narrow the cursor variable's bloom range and redraw. */
  private _adjustBloomRange(factor: number): void {
    const m = this.model;
    // Cluster blooms step through the available clustering levels rather than a
    // continuous range: scroll up is finer (right on the HUD meter), down coarser.
    if (m.selectionBloom === "cluster") {
      if (factor === 1) return;
      m.stepClusterBloom(factor > 1 ? 1 : -1);
      this.canvas.scheduleHoverDraw();
      return;
    }
    // A variable with no range has nothing to widen.
    if (bloomRangeLabel(m.selectionBloom, m.bloomRange()) === null) return;
    // Additive, not multiplicative: range 0 (exact class) is a real state a
    // scroll must be able to leave, unlike the volume's scaled taper.
    m.setBloomRange(
      m.bloomRange() + (factor - 1) * BLOOM_RANGE_SCROLL_STEP,
    );
    this.canvas.scheduleHoverDraw();
  }

  /** The primary selected track, which owns the default preview. */
  private _selectedPreviewTrack(): Track | null {
    const path = this._primaryPath;
    if (path && this.model.selected.has(path)) {
      const track = this.model.trackByPath(path);
      if (track) return track;
    }
    const s = this.model.selected;
    if (s.size === 1) return this.model.trackByPath([...s][0]) ?? null;
    return null;
  }

  /**
   * Pick the track to audition: an actively hovered track wins, otherwise the
   * selected track keeps playing while it is selected. Playlist playback owns
   * the audio while it is active, so the selection fallback stays silent then.
   */
  private _handlePreview(): void {
    const m = this.model;
    const cv = this.canvas;
    if (!m.hoverPreview) {
      this._stopPreview();
      return;
    }
    let target: Track | undefined;
    if (cv.hoveredPath) target = m.trackByPath(cv.hoveredPath) ?? undefined;
    if (!target && cv.hoveredIdx >= 0) target = m.tracks[cv.hoveredIdx];
    if (target) {
      this._startPreview(target);
      return;
    }
    // No hovered track: end a transient audition (restoring what it suspended),
    // then fall back to the selected track unless the playlist owns playback.
    this.audio.endPreview();
    if (this.audio.baseOwner === "playlist") return;
    const selected = this._selectedPreviewTrack();
    if (selected) this.audio.playSelection(selected.path);
    else if (this.audio.state.owner === "selection") this.audio.stopPreview();
  }

  /** Audition *track* as a transient hover preview through the shared context. */
  private _startPreview(track: Track): void {
    if (!track) return;
    this.audio.preview(track.path);
  }

  /**
   * Show the lightweight hover card for *path*, anchored at its dot on the map.
   * Every non-map hover source (search hits, Properties/playlist rows, ranked
   * inspector rows, cluster-tree rows) goes through this so the card follows
   * whichever track the pointer auditions; an off-screen dot sticks the card to
   * the canvas edge in that dot's direction.
   */
  private _setHoverCard(path: string): void {
    const cv = this.canvas;
    if (cv.hoveredPath === path) return;
    cv.hoveredPath = path;
    cv.scheduleHoverDraw();
  }

  /** Hide the hover card once no non-map hover source owns it. */
  private _clearHoverCard(): void {
    const cv = this.canvas;
    if (cv.hoveredPath === null) return;
    cv.hoveredPath = null;
    cv.scheduleHoverDraw();
  }

  /** Play/pause the preview; starts the selected track if nothing is auditioning. */
  private _togglePreviewPlayback(path?: string): void {
    const m = this.model;
    const targetPath =
      path ||
      this._selectedPreviewTrack()?.path ||
      this.audio.state.path;
    if (!targetPath) return;
    if (!m.trackByPath(targetPath)) return;
    if (!m.hoverPreview) {
      m.hoverPreview = true;
      this.options.sync();
      m.saveLS();
    }
    this.audio.toggleTrack(targetPath);
    this._refreshHoverUi();
  }

  /**
   * Seek the audition to *fraction* of the track and resume playback — a seekbar
   * click or drag. Seeking also turns the hover preview on, since the seekbar is
   * the hover-preview timeline. A different track is started first and seeks once
   * its metadata lands.
   */
  private _seekPreview(path: string, fraction: number): void {
    const m = this.model;
    if (!m.hoverPreview) {
      m.hoverPreview = true;
      this.options.sync();
      m.saveLS();
    }
    if (!m.trackByPath(path)) return;
    this.audio.seek(path, fraction);
  }

  /**
   * Cycle the hover preview between the sections the track actually has
   * (drop → break → intro) and re-seek. **W** forward, **Shift+W** backward.
   * No-op when nothing is auditioning.
   */
  private _cyclePreviewSection(dir: 1 | -1 = 1): void {
    const m = this.model;
    const state = this.audio.state;
    const path = state.path;
    if (!path) return;
    const structure = m.trackStructure.get(path);
    const order: PreviewSection[] = ["drop", "break", "intro"];
    const present = order.filter((s) => sectionStartSeconds(structure, s) != null);
    if (!present.length) {
      toast("No cached structure for this track yet", "info");
      return;
    }
    // Forward from nothing starts at the first section, backward at the last.
    const fallback = dir > 0 ? present[0] : present[present.length - 1];
    const next = cycle(present, state.section ?? fallback, dir);
    const start = sectionStartSeconds(structure, next);
    if (start == null) return;
    this.audio.seekToSection(next, start);
  }

  /**
   * Fetch one track's cached structure (intro/drop/break) and remember it.
   *
   * Silent and best-effort: the background ``structure`` stage may not have
   * reached the track yet, in which case the preview keeps its fixed position.
   * When the fetch lands while the track is still being auditioned, seek it to the
   * detected drop (unless the user already cycled to another section).
   */
  private _fetchStructure(path: string): void {
    if (this.model.trackStructure.has(path) || this.structureQueue.has(path)) {
      return;
    }
    const missedAt = this._structureMissing.get(path);
    if (missedAt !== undefined && Date.now() - missedAt < 30_000) return;
    this.structureQueue.add(path);
    if (this.structureFlushTimer !== null) return;
    this.structureFlushTimer = setTimeout(() => {
      this.structureFlushTimer = null;
      void this._flushStructureQueue();
    }, 50) as unknown as number;
  }

  /** Fetch queued structure rows in one request (backend accepts repeated paths). */
  private async _flushStructureQueue(): Promise<void> {
    const queued = [...this.structureQueue]
      .filter((p) => !this.model.trackStructure.has(p))
      .slice(0, 64);
    for (const p of queued) this.structureQueue.delete(p);
    if (this.structureQueue.size > 0 && this.structureFlushTimer === null) {
      this.structureFlushTimer = setTimeout(() => {
        this.structureFlushTimer = null;
        void this._flushStructureQueue();
      }, 50) as unknown as number;
    }
    if (!queued.length) return;
    try {
      const query = queued
        .map((p) => `paths=${encodeURIComponent(p)}`)
        .join("&");
      const res = await api<{
        tracks?: (TrackStructure & { path: string })[];
      }>(`/api/tracks/structure?${query}`, undefined, true);
      const returned = new Set<string>();
      for (const entry of res?.tracks ?? []) {
        const { path: entryPath, ...structure } = entry;
        this.model.trackStructure.set(entryPath, structure);
        returned.add(entryPath);
        this._structureMissing.delete(entryPath);
      }
      const now = Date.now();
      const missing: string[] = [];
      let refreshInspector = false;
      for (const path of queued) {
        if (!returned.has(path)) {
          this._structureMissing.set(path, now);
          missing.push(path);
        } else {
          this._structureRetries.delete(path);
        }
        this._applyStructureEffect(path);
        if (this._inspectorShowsPath(path)) refreshInspector = true;
      }
      if (refreshInspector) this.inspector.render();
      if (missing.length) this._prioritizeStructure(missing);
    } catch {
      /* A missing row is the normal "not analysed yet" case; keep the fallback. */
    }
  }

  /**
   * A hovered track's structure is not cached yet: push its pending structure
   * job to the front of the queue and refetch briefly, so the waveform and markers
   * can land while the pointer is still on the dot. Read-only ports skip this.
   */
  private _prioritizeStructure(paths: string[]): void {
    if (this.model.readOnly || isEvalReadOnly()) return;
    const wanted = paths.slice(0, 64);
    void postJSON(
      "/api/embeddings/generate",
      {
        stages: ["structure"],
        paths: wanted,
        priority_paths: wanted,
      },
      true,
    ).catch(() => {});
    for (const path of wanted) {
      const attempt = (this._structureRetries.get(path) ?? 0) + 1;
      if (attempt > 4) continue;
      this._structureRetries.set(path, attempt);
      window.setTimeout(() => {
        if (this.model.trackStructure.has(path)) return;
        this._structureMissing.delete(path);
        this._fetchStructure(path);
      }, 600 * attempt);
    }
  }

  private _applyStructureEffect(path: string): void {
    this.audio.applyStructure(path);
    // A hover audition can finish loading while another track owns the
    // inspector. Refresh only the surfaces displaying this structure.
    const hovered = this.canvas.hoveredPath ??
      this.model.tracks[this.canvas.hoveredIdx]?.path;
    if (hovered === path) this.canvas.refreshTooltip();
  }

  /** Whether the inspector currently shows *path* (main track or a result row). */
  private _inspectorShowsPath(path: string): boolean {
    const state = this.inspector.state;
    if (!state) return false;
    return (
      state.path === path ||
      state.results.some((r) => r.path === path) ||
      (state.steer?.results.some((r) => r.path === path) ?? false)
    );
  }

  private _stopPreview(): void {
    this.audio.stopPreview();
  }

  /** Refresh both the hover preview and the right-panel inspector. */
  private _refreshHoverUi(): void {
    this.canvas.refreshTooltip();
    this.inspector.render();
  }

  /** Collapse the whole right panel until at least one track is selected. */
  private _syncRightPanelVisibility(): void {
    const panel = document.getElementById("right-panel");
    if (!panel) return;
    const hidden = this.model.selected.size === 0;
    if (panel.classList.contains("hidden") === hidden) return;
    panel.classList.toggle("hidden", hidden);
    // The panel overlays the canvas (fixed), so the canvas itself never resizes;
    // only canvas-drawn chrome (top tabbers) needs to re-measure its reserve.
    this.canvas.invalidateChromeLayout();
    this.canvas.scheduleDraw();
  }

  private async _resolveSelectionPreview(version: number): Promise<void> {
    const m = this.model;
    let order: string[] | null = null;
    try {
      const result = await postJSON<{ path: string | null; order?: string[] }>(
        "/api/tracks/centroid", { paths: [...m.selected] }, true,
      );
      order = result.order ?? (result.path ? [result.path] : []);
    } catch {
      // The map still works offline or before the similarity index is ready.
    }
    if (version !== m.selectionVersion) return;
    this._selectionOrder = order?.length ? order : null;
    if (!this._primaryExplicit) {
      const path = order?.find((p) => m.selected.has(p) && m.trackByPath(p)) ?? null;
      this._primaryPath = path ?? mostCentralSelectedTrack(m)?.path ?? null;
      this._syncInspectorSelection();
    }
    this.playlist.render();
  }

  /**
   * Choose which selected track the inspector shows. An explicit choice (playlist
   * row, click inside the selection) wins while it remains selected; otherwise a
   * changed selection focuses its most central track, so batch selection opens the
   * inspector and preview on the selection centroid's nearest member.
   */
  private _syncInspectorSelection(): void {
    const m = this.model;
    const selectionChanged = m.selectionVersion !== this._selectionVersion;
    this._selectionVersion = m.selectionVersion;
    if (selectionChanged) this._selectionOrder = null;
    let path = this._primaryPath;
    if (path && (!m.selected.has(path) || !m.trackByPath(path))) {
      path = null;
      this._primaryExplicit = false;
    }
    // Keep an existing, still-selected preview while the new centroid order loads.
    // Explicit primary choices only skip the preview update, not the playlist order.
    if (selectionChanged && m.selected.size > 1) {
      void this._resolveSelectionPreview(m.selectionVersion);
    }
    if (!path && m.selected.size === 1) {
      path = mostCentralSelectedTrack(m)?.path ?? null;
    }
    this._primaryPath = path;
    if (this.canvas.focusedPath !== path) {
      this.canvas.focusedPath = path;
      this.canvas.scheduleDraw();
    }
    // Focusing/clicking the already hovered track promotes the audition to the
    // persistent selected preview, so leaving the dot continues from that spot.
    if (
      path &&
      this.audio.state.path === path &&
      this.audio.state.owner === "hover"
    ) {
      this.audio.playSelection(path);
    }
    if (path === this._inspectorPath) return;
    const prev = this._inspectorPath;
    this._inspectorPath = path;
    this.audio.discardSuspended("selection");
    if (!path) {
      if (prev) void this.inspect.action("close", prev);
      this._handlePreview();
      return;
    }
    // The inspector shows the head's projected folder, so load predictions on
    // first use rather than waiting for that colour mode. Structure bookmarks
    // name the inspector's description segments, so fetch them on selection.
    if (!m.folderPredictionsLoaded) void this.analysis.fetchFolderPredictions();
    this._fetchStructure(path);
    void this.inspect.action("open", path);
    this._handlePreview();
  }

  /** Make *path* the primary selected track and show it in the inspector. */
  private _setPrimaryTrack(path: string): void {
    if (!this.model.selected.has(path) || !this.model.trackByPath(path)) return;
    this._primaryPath = path;
    this._primaryExplicit = true;
    this._syncInspectorSelection();
  }

  /* ── Analysis popout ────────────────────────────────────── */

  /** Wire the tiny status-bar trigger + close button for the floating popout. */
  private _bindAnalysisPopout(): void {
    const btn = document.getElementById("analysis-toggle");
    if (!btn) return;
    btn.addEventListener("click", () => {
      const pop = document.getElementById("analysis-popout");
      const open = !!pop && pop.classList.contains("hidden");
      this._setAnalysisPopout(open);
    });
    document
      .getElementById("analysis-popout-close")
      ?.addEventListener("click", (e) => {
        e.stopPropagation();
        this._setAnalysisPopout(false);
      });
    // Esc closes the popout first and never leaks to the map/selection.
    document.addEventListener(
      "keydown",
      (e) => {
        if (e.key !== "Escape") return;
        const pop = document.getElementById("analysis-popout");
        if (!pop || pop.classList.contains("hidden")) return;
        e.preventDefault();
        e.stopImmediatePropagation();
        this._setAnalysisPopout(false);
      },
      true,
    );
  }

  /** Open the unified Status panel (used when an upload starts). */
  showStatusPanel(): void {
    this._setAnalysisPopout(true);
    this.status.update(this.model);
  }

  private _setAnalysisPopout(open: boolean): void {
    const pop = document.getElementById("analysis-popout");
    const btn = document.getElementById("analysis-toggle");
    if (!pop) return;
    pop.classList.toggle("hidden", !open);
    btn?.classList.toggle("active", open);
    btn?.setAttribute("aria-expanded", String(open));
  }

  /** Wire the status-bar View options trigger, close button and Esc. */
  private _bindViewOptionsPopout(): void {
    const btn = document.getElementById("view-options-toggle");
    if (!btn) return;
    btn.addEventListener("click", () => {
      const pop = document.getElementById("view-options-popout");
      const open = !!pop && pop.classList.contains("hidden");
      this._setViewOptionsPopout(open);
    });
    document
      .getElementById("view-options-popout-close")
      ?.addEventListener("click", (e) => {
        e.stopPropagation();
        this._setViewOptionsPopout(false);
      });
    document.addEventListener(
      "keydown",
      (e) => {
        if (e.key !== "Escape") return;
        const pop = document.getElementById("view-options-popout");
        if (!pop || pop.classList.contains("hidden")) return;
        e.preventDefault();
        e.stopImmediatePropagation();
        this._setViewOptionsPopout(false);
      },
      true,
    );
  }

  private _setViewOptionsPopout(open: boolean): void {
    const pop = document.getElementById("view-options-popout");
    const btn = document.getElementById("view-options-toggle");
    if (!pop) return;
    pop.classList.toggle("hidden", !open);
    btn?.classList.toggle("active", open);
    btn?.setAttribute("aria-expanded", String(open));
  }

  /* ── Keyboard shortcuts ─────────────────────────────────── */

  /** A short readout of how many tracks a set covers. */
  private _countDetail(n: number): string {
    return `${n} track${n === 1 ? "" : "s"}`;
  }

  /** F resolved a folder: make it the active folder and open it in the left browser. */
  private _openFolderInBrowser(folder: string): void {
    this.model.folder = folder;
    this.folders.revealFolder(folder);
    this.folders.syncActiveLabels();
  }

  /** Folder to reveal in Finder for a hover target, or `null` when it has no tracks. */
  private _hoverTargetFolder(target: HoverTarget | null): string | null {
    if (!target) return null;
    if (target.kind === "folder") return target.prefix;
    if (target.kind === "track") {
      const t = this.model.trackByPath(target.path);
      return t ? (t.folder ?? "") : null;
    }
    const counts = new Map<string, number>();
    for (const path of this.model.hoverTargetPaths(target)) {
      const t = this.model.trackByPath(path);
      if (!t) continue;
      const folder = t.folder ?? "";
      counts.set(folder, (counts.get(folder) ?? 0) + 1);
    }
    let best: string | null = null;
    let bestCount = 0;
    for (const [folder, count] of counts) {
      if (count > bestCount) {
        best = folder;
        bestCount = count;
      }
    }
    return best;
  }

  /** **O**: reveal the hovered target's folder, else the focused selection's. */
  private _revealInFinder(): void {
    if (this.model.readOnly || isEvalReadOnly()) return;
    const target = this.interaction.effectiveHoverTarget();
    let folder = this._hoverTargetFolder(target);
    if (folder === null) {
      const track =
        this._selectedPreviewTrack() ?? mostCentralSelectedTrack(this.model);
      folder = track ? (track.folder ?? "") : null;
    }
    if (folder !== null) this.folders.revealInFinder(folder);
  }

  private _runCanvasAction(action: FolderCanvasAction): void {
    const m = this.model;
    if (action === "fit-view") {
      this.interaction.fitView();
      return;
    }
    const target = this.interaction.effectiveHoverTarget();
    if (action === "isolate-selection" || action === "add-to-solo") {
      // S is a fresh isolate: soloing replaces the whole exclusion filter, so
      // the previous solo (or any combined filter) is invalidated and its chip
      // replaced rather than left stale. Shift+S adds to the current solo
      // filter instead; with no solo active it starts one like S.
      const additive =
        action === "add-to-solo" && this._soloKeeps.size > 0;
      const outcome = this.interaction.solo(additive);
      if (outcome && m.hasExclusions) {
        const keep = outcome.ruleKeep ?? outcome.keep;
        if (!additive) {
          this._exclusionEntries.clear();
          this._soloKeeps.clear();
          this._setSoloEntry("solo", keep, outcome.rule, outcome.keep.size);
        } else {
          this._setSoloEntry(
            this._nextSoloKey(),
            keep,
            outcome.rule,
            outcome.keep.size,
          );
          for (const key of this._soloKeeps.keys()) {
            const state = this._exclusionEntries.get(key);
            if (state) state.entry.detail = this._countDetail(outcome.keep.size);
          }
        }
      }
      this._syncExclusionsModifier();
      return;
    }
    if (action === "focus-folder") {
      // F follows S's target resolution: a hovered dot selects its bloom class
      // at the current range, else the hovered navigation element. A folder
      // resolution also opens that folder in the left browser.
      const folder = this.interaction.selectFromHover(false);
      if (folder !== null) this._openFolderInBrowser(folder);
      m.saveLS();
      return;
    }
    if (!target) return;
    // exclude-selection
    // A folder keeps its prefix-based exclusion so newly discovered files
    // under it are hidden too; the other kinds are path sets. Excluding is an
    // explicit rule toggle (not "is anything hidden"): adding an AND exclusion
    // to a category already hidden by a solo still stacks its rule in the chip.
    if (target.kind === "folder") {
      this._toggleFolderExclusion(target.prefix);
    } else {
      const paths = m.hoverTargetPaths(target);
      if (paths.size === 0) return;
      const key = this._exclusionTargetKey(target);
      const existing = this._exclusionEntries.get(key);
      if (existing) {
        this._exclusionEntries.delete(key);
        existing.clear();
        this._syncExclusionsModifier();
      } else {
        const wanted = [...paths];
        const newlyHidden = wanted.filter((p) => {
          const t = m.trackByPath(p);
          return !!t && !m.isExcludedTrack(t);
        });
        m.hidePaths(wanted);
        this._setExclusionEntry(
          key,
          {
            glyph: "⊘",
            label: "Excluded",
            rule: m.hoverTargetRule(target) ?? undefined,
            detail: this._countDetail(wanted.length),
          },
          () => {
            if (newlyHidden.length) m.revealPaths(newlyHidden);
          },
          () =>
            newlyHidden.every((p) => {
              const t = m.trackByPath(p);
              return !!t && m.isExcludedTrack(t);
            }),
        );
      }
    }
    m.saveLS();
  }

  /** Hide/reveal a folder subtree and add/remove its exclusion rule. */
  private _toggleFolderExclusion(prefix: string): void {
    const m = this.model;
    const target = { kind: "folder" as const, prefix };
    const key = `folder:${prefix}`;
    if (m.hiddenFolderPrefixes.has(prefix)) {
      m.clearFolderPrefixExclusion(prefix);
      this._removeExclusionEntry(key);
    } else {
      m.hideFolderTree(prefix);
      this._setExclusionEntry(
        key,
        {
          glyph: "⊘",
          label: "Excluded",
          rule: m.hoverTargetRule(target) ?? undefined,
          detail: this._countDetail(m.hoverTargetPaths(target).size),
        },
        () => m.clearFolderPrefixExclusion(prefix),
        () => m.hiddenFolderPrefixes.has(prefix),
      );
    }
    m.saveLS();
  }

  /** Ids of the overlay dialogs that block global hotkeys while open. */
  private static readonly MODAL_IDS = [
    "shortcuts-overlay",
    "root-add-modal",
    "head-modal",
  ];

  /** True while any overlay dialog is visible in the DOM (search is non-modal). */
  private _modalOpen(): boolean {
    return Controller.MODAL_IDS.some((id) => {
      const node = document.getElementById(id);
      return !!node && !node.classList.contains("hidden");
    });
  }

  /** Keep global hotkeys and canvas gesture keys away from open dialogs. */
  private _bindModalGuard(): void {
    const sync = () => this.hotkeyMgr.setEnabled(!this._modalOpen());
    sync();
    if (typeof MutationObserver !== "undefined") {
      const observer = new MutationObserver(sync);
      for (const id of Controller.MODAL_IDS) {
        const node = document.getElementById(id);
        if (node) {
          observer.observe(node, {
            attributes: true,
            attributeFilter: ["class"],
          });
        }
      }
    }
    const trap = (e: KeyboardEvent) => {
      if (this._modalOpen()) e.stopImmediatePropagation();
    };
    // Body bubble runs before document-level hotkey/gesture handlers, but after
    // the dialog's own input/button handlers at the target.
    document.body.addEventListener("keydown", trap);
    document.body.addEventListener("keyup", trap);
  }

  private _bindKeyboard(): void {
    const m = this.model;
    const hk = this.hotkeyMgr;

    this._bindModalGuard();

    hk.on("focus-search", () => this.searchView.focusInput());

    // M is owned by CanvasInteractionController (bare tap toggles, hold + scroll
    // adjusts the volume), so HotkeyManager lists it but does not dispatch it.

    hk.on("fit-view", () => this._runCanvasAction("fit-view"));

    hk.on("focus-folder", () => this._runCanvasAction("focus-folder"));

    hk.on("focus-folder-append", () => {
      const folder = this.interaction.selectFromHover(true);
      if (folder !== null) this._openFolderInBrowser(folder);
      this.model.saveLS();
    });

    hk.on("reveal-in-finder", () => this._revealInFinder());

    hk.on("exclude-selection", () => this._runCanvasAction("exclude-selection"));

    hk.on("isolate-selection", () => this._runCanvasAction("isolate-selection"));

    hk.on("add-to-solo", () => this._runCanvasAction("add-to-solo"));

    hk.on("cycle-preview-section", () => this._cyclePreviewSection(1));

    hk.on("cycle-preview-section-prev", () => this._cyclePreviewSection(-1));

    // D is owned by CanvasInteractionController (bare tap moves the selection-bloom
    // cursor, hold + scroll adjusts the bloom range), so HotkeyManager lists it
    // but does not dispatch it.

    hk.on("toggle-external", () => {
      // Hiding externals is a visibility filter, so the chip stack tracks it.
      m.setShowExternal(!m.showExternal);
      m.saveLS();
    });

    hk.on("select-all", () => m.selectAll());

    hk.on("undo", () => void this.cmdMgr.undo(m));

    hk.on("toggle-view", () => void this.embedding.cycleLens(1));

    hk.on("toggle-view-prev", () => void this.embedding.cycleLens(-1));

    hk.on("toggle-3d", () => this._toggleView3D());

    hk.on("toggle-clusters", () => this.analysis.cycleColorMode());

    hk.on("toggle-clusters-prev", () => this.analysis.cycleColorMode(-1));

    hk.on("deselect", () => {
      // Transient surfaces first, then the newest view modifier, then selection.
      // (Esc inside the non-modal search box is handled by the input itself.)
      if (this.interaction.cancelActiveGesture()) return;
      if (this.viewMods.popNewest()) return;
      m.clearSelection();
    });
  }

  /* ── Window resize ──────────────────────────────────────── */

  /** Flip the 3-D orbit view; shared by the `3` hotkey and the on-canvas view tab. */
  /** Restore every view option to its default: projection tuning/weights,
   *  layout/perplexity/iterations, dimensions, and rendering effects. */
  private _loadViewDefaults(): void {
    if (isEvalReadOnly()) return;
    const m = this.model;
    m.motionExposureMs = MOTION_EXPOSURE_MS;
    m.motionMaxPx = MOTION_MAX_PX;
    m.externalOpacity = DEFAULT_EXTERNAL_OPACITY;
    m.colorContrast = DEFAULT_COLOR_CONTRAST;
    setColorContrast(m.colorContrast);
    this.folders.refreshSwatches();
    this.analysis.renderClusterPanel();
    m.shading = { ...DEFAULT_SHADING };
    m.view3d.persp = DEFAULT_PERSPECTIVE;
    m.headColorConfident = true;
    const $confident = document.getElementById(
      "head-color-confident",
    ) as HTMLInputElement | null;
    if ($confident) $confident.checked = true;
    m.saveLS();
    this.options.sync();
    this.canvas.setMotionBlur(m.motionExposureMs, m.motionMaxPx);
    this.canvas.setPerspective(m.view3d.persp);
    this.canvas.scheduleDraw();
    // Reset weights first (synchronously updates the model vectors) so the
    // projection refetch below already uses the default weights.
    void this.analysis.resetWeightDefaults();
    this.embedding.resetProjectionDefaults();
  }

  private _toggleView3D(): void {
    // In the read-only eval gallery **3** switches the current group between its
    // 2-D and 3-D artifact; production keeps the lens/refetch toggle.
    if (this.model.evalMode) {
      void this.eval.toggleDims();
      return;
    }
    void this.embedding.setView3D(!this.model.view3d.on);
  }

  private _bindResize(): void {
    window.addEventListener("resize", () => {
      this.canvas.resize();
      this.canvas.scheduleDraw();
    });
    // Sidebar/panel layout changes resize the canvas without a window resize;
    // re-sync the WebGL overlays so the glow stays registered with the dots.
    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(() => {
        this.canvas.resize();
        this.canvas.scheduleDraw();
      }).observe(this.canvas.$canvas);
    }
  }
}
