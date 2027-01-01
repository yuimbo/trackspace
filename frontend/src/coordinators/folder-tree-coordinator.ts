// ─── FolderTreeCoordinator ─────────────────────────────────────
//
// Owns the sidebar folder tree (HTMX partial), root import/removal, folder-row
// interaction, the selected-tracks overlay, and folder highlight/auto-open state.
// Extracted from `Controller` — the tree is self-contained DOM UX whose only
// outward effects are model mutations, the undoable rename command, and a library
// reload after roots change.
//
// Deps are minimal structural interfaces (not the concrete views) so the
// coordinator is unit-testable without the DOM-heavy component classes.

import { type HoverTarget, type Model, type Track } from "../model";
import { toast } from "../lib/toast";
import {
  clusterColor,
  dirColor,
  keyColor,
  setDirAnchors,
  tempoColor,
} from "../lib/colors";
import { trackBpm, trackKey, trackTempoNorm } from "../lib/lenses";
import {
  clusterTracksByKey,
  clusterTracksByTempo,
  trackCamelotFifths,
} from "../lib/bloom";
import { type ApiClient, defaultApiClient } from "../lib/api";
import { visibleClusterTree } from "../lib/cluster-tree";
import { confirmAction } from "../lib/util";
import { clearOnNewTimer, latestSeq } from "../lib/async";
import type { DescribeResult } from "../lib/tooltip";
import { Modal, buildTabStrip, createKbd, placeAt, renderClusterName, renderSelectedTotalCount } from "../lib/dom";
import { displayFolderLeaf, displayFolderPath } from "../lib/path-presenter";
import { hotkeyLabel, isTextEntryTarget } from "../hotkeys";
import { withLibraryParam } from "../lib/library";
import htmx from "htmx.org";

/** Hotkey-driven canvas actions the folder popout can trigger. */
export type FolderCanvasAction =
  | "focus-folder"
  | "isolate-selection"
  | "add-to-solo"
  | "fit-view"
  | "exclude-selection";

/** One button in the folder-row action popout. */
interface FolderAction {
  action: string;
  glyph: string;
  label: string;
  hotkey?: string;
  /** Greyed out while the action cannot apply (externals off the map). */
  disabled?: boolean;
  /** Absolute path a `project-here` action projects onto. */
  path?: string;
  /** Destructive action, styled apart from ordinary row actions. */
  danger?: boolean;
  /** Draw a separator above this action. */
  separatorBefore?: boolean;
}

/**
 * Tabs of the selected-tracks overlay, in strip order: the classes the current
 * selection is broken down by, plus the async AllMusicCaps descriptions of the selection
 * centroid. Only class tabs with data are shown; folders and descriptions are
 * always present while anything is selected.
 */
export const OVERLAY_TABS = [
  "folders",
  "bpms",
  "keys",
  "clusters",
  "descriptions",
] as const;
export type OverlayTab = (typeof OVERLAY_TABS)[number];

/** Phrase count requested for the selected-tracks description tab. */
export const SELECTION_DESCRIBE_LIMIT = 8;

/** A cluster must cover at least this share of clustered selected tracks to appear. */
const SELECTION_CLUSTER_MIN_SHARE = 0.1;

/** Folder-row actions that write to disk and are admin-port only. */
const ADMIN_FOLDER_ACTIONS = new Set([
  "reveal",
  "rename",
  "add-subfolder",
  "role",
  "imprint",
  "project-here",
  "remove",
]);

interface SelectionDescribeState {
  key: string;
  status: "idle" | "loading" | "ready" | "error";
  results: DescribeResult[];
  message: string | null;
  /** Tracks that contributed a cached AllMusicCaps vector. */
  described: number;
  total: number;
}

interface SelectionDescribeResponse {
  ok: boolean;
  results?: DescribeResult[];
  error?: string;
  described?: number;
  total_tracks?: number;
}

/** One row of a selected-tracks overlay tab: a class value and its count. */
interface OverlayItem {
  /** Display text, without the count. */
  text: string;
  /** Accessible label (full path or the class's description). */
  ariaLabel: string;
  count: number;
  /** Swatch colour, or a gradient across a cluster's class colours. */
  swatch?: string;
  /** The canvas navigation element this row glows while hovered. */
  hover: HoverTarget;
  /** Folder path (folder rows only), for tree-action semantics on hover/click. */
  folderPath?: string;
  /** Nesting depth (folder rows only), for hierarchical indentation. */
  depth?: number;
}

/** One tab of the selected-tracks overlay: a class and its selected members. */
interface OverlayClass {
  id: OverlayTab;
  label: string;
  items: OverlayItem[];
}

export interface FolderTreeDeps {
  model: Model;
  canvas: {
    hoveredIdx: number;
    hoverTarget: HoverTarget | null;
    hoveredBloomTrack: Track | null;
    scheduleDraw(): void;
    scheduleGlowDraw?(): void;
  };
  /** True while a canvas drag/transform is in progress (hover clearing is suppressed). */
  isPointerBusy(): boolean;
  /** Run the undoable folder-rename command. */
  renameFolder(path: string, newName: string): void;
  /** Reload library + tree after a root was added or removed. */
  onRootsChanged(): Promise<void>;
  /** Refetch the map after the external-root layout scope changed. */
  refreshProjection?(): Promise<void> | void;
  /** Prefill the imprint target with a root's absolute path. */
  onImprintRoot?(absPath: string): void;
  /** Run a hotkey-driven canvas action on the currently hovered folder. */
  runCanvasAction?(action: FolderCanvasAction): void;
  /** Toggle a folder exclusion from the tree (Alt+click), pushing its chip. */
  onFolderExclusionToggle?(prefix: string): void;
  /** Run a description phrase as a search (selection description row click). */
  onSearchTerm?(term: string): void;
  /** Apply a cluster granularity slider index (overlay Clusters tab). */
  onClusterResolution?(index: number): void;
  /** Commit the granularity drag on slider release. */
  onClusterResolutionEnd?(): void;
  /** Injectable HTTP client (tests); defaults to the shared API client. */
  api?: ApiClient;
}

export class FolderTreeCoordinator {
  private $folderTree: HTMLElement;

  /** Passed to `/partials/folder-tree` on next HTMX refresh; cleared after swap. */
  private _pendingRenameForTree: string | null = null;
  /** Anchor path (normalised) for Shift+click folder range select. */
  private _folderShiftAnchor: string | null = null;

  /** Folders the user explicitly toggled open (never auto-closed). */
  private _manuallyOpenedFolders = new Set<string>();
  /** Folders opened automatically because they contain selected tracks. */
  private _autoOpenedFolders = new Set<string>();

  private _rootDragId: string | null = null;
  private _rootDragRow: HTMLElement | null = null;

  /** True while the one-off background heal of missing external positions runs. */
  private _externalHealInFlight = false;

  /** The row whose action popout is open, if any. */
  private _actionsRow: HTMLElement | null = null;
  private _actionsKey = "";
  private _actionsEl!: HTMLElement;
  private _actionsHide = clearOnNewTimer();
  /** True when the popout was opened from the keyboard and must not hover-close. */
  private _actionsKeyboard = false;

  /** Grace before clearing canvas hover, so crossing the gap to the popout keeps it. */
  private _hoverClear = clearOnNewTimer();
  /** Folder-row hover target this coordinator currently owns on the canvas. */
  private _folderHoverTarget: HoverTarget | null = null;
  /** Which list supplied the owned folder hover (`tree` survives rebuilds, `overlay` does not). */
  private _folderHoverSource: "tree" | "overlay" | null = null;
  /** Non-folder overlay row hover target this coordinator currently owns. */
  private _overlayHoverTarget: HoverTarget | null = null;
  /** Folder-tree row under the pointer, for ArrowLeft/ArrowRight open/close. */
  private _hoveredTreeRow: HTMLElement | null = null;

  /** Active tab of the selected-tracks overlay; falls back to folders when empty. */
  private _overlayTab: OverlayTab = "folders";
  /** Cached centroid-description state for the current selection key. */
  private _selectionDescribe: SelectionDescribeState | null = null;
  private _selectionDescribeSeq = latestSeq();
  /** True while the overlay's own granularity slider is being dragged. */
  private _overlaySliderDragging = false;
  /** Last inputs the overlay was rendered from, to skip redundant rebuilds. */
  private _overlaySyncKey = "";
  /** Last folder whose active label class was applied. */
  private _lastActiveFolder: string | null = null;
  /** Whether the active-folder highlight was shown with the last selection state. */
  private _lastActiveSelection = false;
  /** Last selection/visibility state reflected on folder rows. */
  private _highlightKey = "";
  /** Last hovered-track state; lets hover updates patch only changed rows. */
  private _highlightHoverKey = "";
  /** Visible track list reflected by the last full highlight update. */
  private _highlightVisible: Track[] | null = null;
  /** Hover-only highlighted folder paths from the last update. */
  private _hoverHighlightFolders = new Set<string>();
  private _hoverLeafPath: string | null = null;
  /** Visible track totals per folder, cached until the visible set changes. */
  private _folderTotalsCache: {
    tracks: Track[];
    totals: Map<string, number>;
  } | null = null;
  /** Selected-folder counts, cached until the selection mutates. */
  private _folderSelectedCache: {
    version: number;
    library: Track[];
    tracks: Track[];
    direct: Map<string, number>;
    selected: Map<string, number>;
    folders: Set<string>;
  } | null = null;

  private readonly _api: ApiClient;

  constructor(private deps: FolderTreeDeps) {
    this._api = deps.api ?? defaultApiClient;
    this.$folderTree = document.getElementById("folder-tree")!;
  }

  /* ── Binding ────────────────────────────────────────────── */

  bind(): void {
    this._bindFolderActions();
    this._bindFolderTree();
    this._bindRootImport();
    this._bindFolderContextMenu();
    this._bindOverlay();
  }

  /* ── Right-click (reuses the row action popout) ────────────── */

  /**
   * Right-clicking any folder row opens the ordinary row action popout (folder
   * rows inside an External root additionally carry *Project folder structure
   * onto here*). There is no separate context-menu system.
   */
  private _bindFolderContextMenu(): void {
    this.$folderTree.addEventListener("contextmenu", (e) => {
      const row = (e.target as HTMLElement).closest<HTMLElement>(".folder-row");
      if (!row || row.classList.contains("folder-row-create")) return;
      e.preventDefault();
      this._showFolderActions(row);
    });
  }

  /** Absolute path of a folder row inside an External root, or null. */
  private _externalFolderAbsPath(row: HTMLElement): string | null {
    const section = row.closest(".folder-section-external");
    if (!section) return null;
    const rootRow = section.querySelector<HTMLElement>(
      ".folder-row[data-root-id]",
    );
    const rootAbs = rootRow?.dataset.rootAbs;
    const rootId = rootRow?.dataset.rootId;
    if (!rootAbs || !rootId) return null;
    const vpath = row.dataset.folderPath ?? ".";
    const rest =
      vpath === "." || vpath === rootId
        ? ""
        : vpath.startsWith(rootId + "/")
          ? vpath.slice(rootId.length + 1)
          : "";
    return rest ? `${rootAbs}/${rest}` : rootAbs;
  }

  /* ── Row action popout ──────────────────────────────────── */

  /**
   * A single toolbar that floats to the right of whichever folder row is hovered,
   * replacing the per-row inline icons. Every action the row supports becomes a
   * button; actions that also have a global hotkey carry a `<kbd>` badge.
   */
  private _bindFolderActions(): void {
    let el = document.getElementById("folder-actions");
    if (!el) {
      el = document.createElement("div");
      el.id = "folder-actions";
      el.className = "folder-actions hidden";
      el.setAttribute("role", "menu");
      el.setAttribute("aria-label", "Folder actions");
      document.body.appendChild(el);
    }
    this._actionsEl = el;
    el.setAttribute("role", "menu");
    el.addEventListener("mouseenter", () => {
      this._cancelHideActions();
      // Moving off the row onto the toolbar must keep its canvas hover alive.
      this._setHoveredRow(this._actionsRow);
    });
    el.addEventListener("mouseleave", () => this._scheduleHideActions());
    el.addEventListener("click", (e) => this._onFolderActionClick(e));
    el.addEventListener("keydown", (e) => this._onFolderActionsKeydown(e));
    // Escape closes the popout without leaking to canvas/filter shortcuts.
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape" || !this._actionsRow) return;
      e.preventDefault();
      e.stopPropagation();
      const row = this._actionsRow;
      const restore = this._actionsKeyboard || this._actionsEl.contains(document.activeElement);
      this._hideActions();
      if (restore) this._focusFolderLabel(row);
    });
    // The toolbar is pinned to a row's viewport position; scrolling that row's
    // tree (or the page) would strand it, so hide then. Unrelated scrollers
    // (e.g. playlist auto-follow while hovering the map) must not hide it.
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
          this._hideActions();
        }
      },
      true,
    );
    window.addEventListener("resize", () => this._hideActions());
  }

  private _showFolderActions(
    row: HTMLElement,
    opts: { focus?: boolean } = {},
  ): void {
    if (row.classList.contains("folder-row-create")) return;
    if (row.dataset.folderPath == null) return;
    this._cancelHideActions();
    if (this._actionsRow && this._actionsRow !== row) {
      this._setRowMenuExpanded(this._actionsRow, false);
    }
    this._actionsRow = row;
    this._actionsKeyboard = !!opts.focus;
    this._renderFolderActions(row);
    this._actionsEl.classList.remove("hidden");
    this._setRowMenuExpanded(row, true);
    this._positionFolderActions(row);
    if (opts.focus) this._focusFolderAction(0);
  }

  private _folderActionButtons(): HTMLButtonElement[] {
    return Array.from(
      this._actionsEl.querySelectorAll<HTMLButtonElement>(
        ".folder-action-btn:not(:disabled)",
      ),
    );
  }

  private _focusFolderAction(index: number): void {
    const btns = this._folderActionButtons();
    if (!btns.length) return;
    const n = btns.length;
    btns[((index % n) + n) % n].focus();
  }

  private _focusFolderLabel(row: HTMLElement | null): void {
    row?.querySelector<HTMLElement>(".folder-label[data-path]")?.focus();
  }

  private _setRowMenuExpanded(row: HTMLElement, expanded: boolean): void {
    row
      .querySelector<HTMLElement>(".folder-label")
      ?.setAttribute("aria-expanded", String(expanded));
  }

  private _onFolderActionsKeydown(e: KeyboardEvent): void {
    if (!this._actionsRow) return;
    const btns = this._folderActionButtons();
    const active = document.activeElement as HTMLButtonElement | null;
    const index = active ? btns.indexOf(active) : -1;
    switch (e.key) {
      case "ArrowDown":
        e.preventDefault();
        e.stopPropagation();
        this._focusFolderAction(index < 0 ? 0 : index + 1);
        break;
      case "ArrowUp":
        e.preventDefault();
        e.stopPropagation();
        this._focusFolderAction(index < 0 ? -1 : index - 1);
        break;
      case "Home":
        e.preventDefault();
        e.stopPropagation();
        this._focusFolderAction(0);
        break;
      case "End":
        e.preventDefault();
        e.stopPropagation();
        this._focusFolderAction(-1);
        break;
      case "Escape":
      case "Tab": {
        e.preventDefault();
        e.stopPropagation();
        const row = this._actionsRow;
        this._hideActions();
        this._focusFolderLabel(row);
        break;
      }
    }
  }

  private _renderFolderActions(row: HTMLElement): void {
    const defs = this._folderActionDefs(row);
    const key = JSON.stringify(
      defs.map((d) => [
        d.action,
        d.label,
        d.glyph,
        d.hotkey ?? "",
        d.disabled ? 1 : 0,
        d.danger ? 1 : 0,
        d.separatorBefore ? 1 : 0,
        d.path ?? "",
      ]),
    );
    if (key === this._actionsKey && this._actionsEl.childElementCount > 0) {
      return;
    }
    this._actionsKey = key;
    this._actionsEl.innerHTML = "";
    for (const def of defs) {
      if (def.separatorBefore) {
        const sep = document.createElement("div");
        sep.className = "folder-action-sep";
        sep.setAttribute("role", "separator");
        this._actionsEl.appendChild(sep);
      }
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = def.danger
        ? "folder-action-btn danger"
        : "folder-action-btn";
      btn.dataset.folderAction = def.action;
      btn.setAttribute("role", "menuitem");
      btn.disabled = !!def.disabled;
      if (def.path) btn.dataset.folderActionPath = def.path;
      btn.setAttribute("aria-label", def.label);
      const glyph = document.createElement("span");
      glyph.className = "folder-action-glyph";
      glyph.textContent = def.glyph;
      btn.appendChild(glyph);
      const label = document.createElement("span");
      label.className = "folder-action-label";
      label.textContent = def.label;
      btn.appendChild(label);
      if (def.hotkey) {
        btn.appendChild(createKbd(def.hotkey, "folder-action-hotkey"));
      }
      this._actionsEl.appendChild(btn);
    }
  }

  /** Every action a row supports, in display order, with its hotkey badge. */
  private _folderActionDefs(row: HTMLElement): FolderAction[] {
    const path = row.dataset.folderPath ?? ".";
    const isRoot = row.dataset.rootId != null;
    const isExternal = row.dataset.rootRole === "external";
    const projectAbs = this._externalFolderAbsPath(row);
    const hidden = projectAbs != null && !this.deps.model.showExternal;
    const canManage = this._canManageFolders();

    const defs: FolderAction[] = [];
    if (hidden) {
      // Externals are off the map: offer to show them first, then grey out
      // everything below (there is nothing to act on while they are hidden).
      defs.push({
        action: "show-external",
        glyph: "👁",
        label: "Show external tracks",
        hotkey: hotkeyLabel("toggle-external"),
      });
    }
    const base: FolderAction[] = [
      { action: "focus-folder", glyph: "◆", label: "Select tracks", hotkey: hotkeyLabel("focus-folder") },
      { action: "isolate-selection", glyph: "◉", label: "Isolate", hotkey: hotkeyLabel("isolate-selection") },
      { action: "fit-view", glyph: "⤢", label: "Fit view", hotkey: hotkeyLabel("fit-view") },
      { action: "exclude-selection", glyph: "⊘", label: "Exclude", hotkey: hotkeyLabel("exclude-selection") },
    ];
    if (canManage) {
      base.push({ action: "reveal", glyph: "↗", label: "Reveal in Finder", hotkey: hotkeyLabel("reveal-in-finder") });
      if (path !== ".") base.push({ action: "rename", glyph: "✎", label: "Rename" });
      base.push({ action: "add-subfolder", glyph: "+", label: "New subfolder" });
      if (isRoot) {
        base.push({
          action: "role",
          glyph: isExternal ? "▤" : "◇",
          label: isExternal ? "Move to My library" : "Mark as External",
        });
        if (isExternal)
          base.push({ action: "imprint", glyph: "⇥", label: "Imprint structure…" });
        base.push({
          action: "remove",
          glyph: "✕",
          label: "Remove root",
          danger: true,
          separatorBefore: true,
        });
      }
      if (projectAbs) {
        // Any folder inside an External root is a projection destination.
        base.push({
          action: "project-here",
          glyph: "⇥",
          label: "Project folder structure onto here",
          path: projectAbs,
          disabled: hidden,
        });
      }
    }
    if (hidden) for (const d of base) d.disabled = true;
    defs.push(...base);
    return defs;
  }

  /** Folder mutations are admin-port only; the shared user port is read-only. */
  private _canManageFolders(): boolean {
    return !this.deps.model.readOnly;
  }

  /** Open a folder (the library root as `""`) in the OS file manager. */
  revealInFinder(folderPath: string): void {
    if (!this._canManageFolders()) return;
    const path = folderPath === "." ? "" : folderPath;
    void this._api.postJSON("/api/folders/reveal", { path });
  }

  /** Reflect read-only parity on the tree controls (create rows, root drags). */
  syncWritability(): void {
    const writable = this._canManageFolders();
    for (const row of this.$folderTree.querySelectorAll<HTMLElement>(
      ".folder-row-create",
    )) {
      row.classList.toggle("hidden", !writable);
    }
    for (const row of this.$folderTree.querySelectorAll<HTMLElement>(
      ".folder-row[data-root-id]",
    )) {
      row.draggable = writable;
    }
    if (this._actionsRow) this._renderFolderActions(this._actionsRow);
  }

  private _positionFolderActions(row: HTMLElement): void {
    placeAt(this._actionsEl, row.getBoundingClientRect(), { side: "right" });
  }

  private _onFolderActionClick(e: MouseEvent): void {
    const btn = (e.target as HTMLElement).closest<HTMLElement>("[data-folder-action]");
    if (!btn || !this._actionsRow) return;
    const action = btn.dataset.folderAction ?? "";
    if (!this._canManageFolders() && ADMIN_FOLDER_ACTIONS.has(action)) return;
    e.stopPropagation();
    const row = this._actionsRow;
    const fromKeyboard =
      this._actionsKeyboard || this._actionsEl.contains(document.activeElement);
    this._hideActions();
    // Return focus to the invoking row before a modal opens, so closing the
    // modal lands back on the folder label (the menu item is now hidden).
    if (fromKeyboard) this._focusFolderLabel(row);
    const path = row.dataset.folderPath ?? ".";
    switch (action) {
      case "focus-folder":
      case "isolate-selection":
      case "add-to-solo":
      case "fit-view":
      case "exclude-selection":
        this.deps.runCanvasAction?.(btn.dataset.folderAction as FolderCanvasAction);
        break;
      case "reveal":
        this.revealInFinder(path);
        break;
      case "rename": {
        const label = row.querySelector(".folder-label") as HTMLElement | null;
        if (label) this._beginFolderLabelRename(label);
        break;
      }
      case "add-subfolder":
        void this._createSubfolder(path === "." ? "" : path);
        break;
      case "role":
        void this._setRootRole(
          row.dataset.rootId ?? "",
          row.dataset.rootRole === "external" ? "library" : "external",
        );
        break;
      case "imprint":
        this.deps.onImprintRoot?.(row.dataset.rootAbs ?? "");
        break;
      case "project-here":
        this.deps.onImprintRoot?.(btn.dataset.folderActionPath ?? "");
        break;
      case "show-external":
        this.deps.model.setShowExternal(true);
        this.deps.model.saveLS();
        break;
      case "remove":
        this._confirmRemoveRoot(row);
        break;
    }
  }

  private _scheduleHideActions(): void {
    if (this._actionsKeyboard) return;
    this._actionsHide.set(() => this._hideActions(), 150);
  }

  private _cancelHideActions(): void {
    this._actionsHide.cancel();
  }

  private _hideActions(): void {
    this._cancelHideActions();
    if (this._actionsRow) this._setRowMenuExpanded(this._actionsRow, false);
    this._actionsRow = null;
    this._actionsKeyboard = false;
    this._actionsEl?.classList.add("hidden");
  }

  /** Redraw only the glow layer for a category-hover change when possible. */
  private _scheduleHoverDraw(): void {
    const { canvas } = this.deps;
    if (canvas.scheduleGlowDraw) canvas.scheduleGlowDraw();
    else canvas.scheduleDraw();
  }

  /** Clear the canvas hover unless a new row/surface claimed it first. */
  private _scheduleHoverClear(): void {
    const owned = this._folderHoverTarget;
    this._hoverClear.set(() => {
      this._folderHoverTarget = null;
      this._folderHoverSource = null;
      this._hoveredTreeRow = null;
      if (this.deps.isPointerBusy()) return;
      const cv = this.deps.canvas;
      if (owned === null || cv.hoverTarget !== owned) return;
      cv.hoverTarget = null;
      this._scheduleHoverDraw();
    }, 90);
  }

  /** Point the canvas hover at a folder row (or clear it when *row* is null). */
  private _setHoveredRow(
    row: HTMLElement | null,
    source: "tree" | "overlay" | null = null,
  ): void {
    const path = row?.dataset.folderPath;
    if (row == null || path == null) return;
    this._hoverClear.cancel();
    const prefix = path === "." ? "" : path;
    const current = this.deps.canvas.hoverTarget;
    this.deps.canvas.hoveredBloomTrack = null;
    this._overlayHoverTarget = null;
    if (source) this._folderHoverSource = source;
    if (source === "tree") this._hoveredTreeRow = row;
    else if (source === "overlay") this._hoveredTreeRow = null;
    if (current?.kind === "folder" && current.prefix === prefix) {
      this._folderHoverTarget = current;
      return;
    }
    const target: HoverTarget = { kind: "folder", prefix };
    this._folderHoverTarget = target;
    this.deps.canvas.hoverTarget = target;
    this._scheduleHoverDraw();
  }

  /**
   * Dim the External section while its tracks are off the map. The visibility is
   * owned by the external view-modifier chip now, so this follows every
   * "change" rather than a checkbox this panel owns.
   */
  syncExternalVisibility(): void {
    document
      .getElementById("folder-tree")
      ?.classList.toggle("externals-off", !this.deps.model.showExternal);
  }

  private _bindFolderTree(): void {
    this.$folderTree.addEventListener("dblclick", (e) => {
      if (!this._canManageFolders()) return;
      const label = (e.target as HTMLElement).closest(".folder-label");
      if (!label) return;
      e.preventDefault();
      e.stopPropagation();
      this._beginFolderLabelRename(label as HTMLElement);
    });
    this.$folderTree.addEventListener("click", (e) =>
      this._onFolderTreeClick(e),
    );
    this.$folderTree.addEventListener("keydown", (e) => {
      if (this._isContextMenuKey(e)) {
        const label = (e.target as HTMLElement).closest<HTMLElement>(
          ".folder-label[data-path]",
        );
        const row = label?.closest<HTMLElement>(".folder-row");
        if (!row) return;
        e.preventDefault();
        e.stopPropagation();
        this._showFolderActions(row, { focus: true });
        return;
      }
      if (e.key !== "Enter" && e.key !== " ") return;
      const label = (e.target as HTMLElement).closest<HTMLElement>(
        ".folder-label[data-path]",
      );
      if (!label) return;
      e.preventDefault();
      e.stopPropagation();
      this._onFolderLabelActivate(label, e);
    });
    this.$folderTree.addEventListener("mouseleave", () => {
      if (this.deps.isPointerBusy()) return;
      this._scheduleHoverClear();
    });
    document.addEventListener("keydown", (e) => this._onFolderKeydown(e));
  }

  /**
   * Keyboard tree navigation from the hovered/selected row: ArrowUp/ArrowDown
   * move a cursor across the visible rows (hover target + focus) without
   * selecting anything; Space/Enter on the focused row selects it.
   * ArrowLeft/ArrowRight close/open the current row.
   */
  private _onFolderKeydown(e: KeyboardEvent): void {
    if (
      e.key !== "ArrowLeft" &&
      e.key !== "ArrowRight" &&
      e.key !== "ArrowUp" &&
      e.key !== "ArrowDown"
    ) {
      return;
    }
    if (e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) return;
    if (isTextEntryTarget(e.target)) return;
    const row = this._hoveredTreeRow;
    if (!row || !this.$folderTree.contains(row)) return;
    if (
      this._folderHoverSource !== "tree" ||
      this.deps.canvas.hoverTarget !== this._folderHoverTarget
    ) {
      return;
    }
    if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      const rows = [
        ...this.$folderTree.querySelectorAll<HTMLElement>(
          ".folder-row[data-folder-path]",
        ),
      ].filter(
        (r) =>
          !r.classList.contains("folder-row-create") &&
          !this._isInCollapsedChildren(r),
      );
      const idx = rows.indexOf(row);
      if (idx < 0) return;
      const next = rows[idx + (e.key === "ArrowDown" ? 1 : -1)];
      if (!next) return;
      e.preventDefault();
      e.stopPropagation();
      this._setHoveredRow(next, "tree");
      const label = next.querySelector<HTMLElement>(".folder-label[data-path]");
      if (!label) return;
      label.focus({ preventScroll: true });
      next.scrollIntoView?.({ block: "nearest" });
      return;
    }
    const sib = row.nextElementSibling;
    if (!sib?.classList.contains("folder-children")) return;
    const open = sib instanceof HTMLElement && sib.style.display !== "none";
    if (e.key === "ArrowLeft" && !open) return;
    if (e.key === "ArrowRight" && open) return;
    e.preventDefault();
    e.stopPropagation();
    const folderPath = row.dataset.folderPath ?? "";
    if (e.key === "ArrowRight") {
      this._setFolderOpen(folderPath, true);
      this._manuallyOpenedFolders.add(folderPath);
      this._autoOpenedFolders.delete(folderPath);
    } else {
      this._setFolderOpen(folderPath, false);
      this._manuallyOpenedFolders.delete(folderPath);
      this._autoOpenedFolders.delete(folderPath);
    }
  }

  /** Shift+F10 and the dedicated ContextMenu key open the row action menu. */
  private _isContextMenuKey(e: KeyboardEvent): boolean {
    return e.key === "ContextMenu" || (e.shiftKey && e.key === "F10");
  }

  /** The selected-tracks overlay shares label activation and hover semantics. */
  private _bindOverlay(): void {
    const $overlay = document.getElementById("selected-folders-overlay");
    $overlay?.addEventListener("click", (e) => {
      const tab = (e.target as HTMLElement).closest<HTMLElement>(
        "[data-overlay-tab]",
      );
      if (tab) {
        e.stopPropagation();
        this._overlayTab = tab.dataset.overlayTab as OverlayTab;
        this._renderSelectionOverlay();
        return;
      }
      const desc = (e.target as HTMLElement).closest<HTMLElement>(
        "[data-overlay-description]",
      );
      if (desc) {
        e.stopPropagation();
        const term = desc.dataset.overlayDescription ?? "";
        if (term) this.deps.onSearchTerm?.(term);
        return;
      }
      const label = (e.target as HTMLElement).closest<HTMLElement>(
        ".folder-label[data-path]",
      );
      if (!label) return;
      e.stopPropagation();
      this._onFolderLabelActivate(label, e);
    });
    $overlay?.addEventListener("keydown", (e) => {
      if (this._isContextMenuKey(e)) {
        const label = (e.target as HTMLElement).closest<HTMLElement>(
          ".folder-label[data-path]",
        );
        const row = label?.closest<HTMLElement>(".folder-row");
        if (!row) return;
        e.preventDefault();
        e.stopPropagation();
        this._showFolderActions(row, { focus: true });
        return;
      }
      if (e.key !== "Enter" && e.key !== " ") return;
      const label = (e.target as HTMLElement).closest<HTMLElement>(
        ".folder-label[data-path]",
      );
      if (!label) return;
      e.preventDefault();
      e.stopPropagation();
      this._onFolderLabelActivate(label, e);
    });
    $overlay?.addEventListener("mouseleave", () => {
      if (this.deps.isPointerBusy()) return;
      this._scheduleHoverClear();
    });
  }

  private _afterFolderTreeSwap(): void {
    this._hideActions();
    // The inline "+ New folder" rows were removed; strip them from cached partials too.
    for (const create of this.$folderTree.querySelectorAll(".folder-row-create")) {
      create.remove();
    }
    // The swapped-in tree replaces every row: drop a tree-row hover target
    // instead of letting it outlive the pointer's element. Overlay-owned
    // targets are untouched because only the tree DOM was replaced.
    if (this._folderHoverSource === "tree") {
      this._hoverClear.cancel();
      if (
        this._folderHoverTarget !== null &&
        this.deps.canvas.hoverTarget === this._folderHoverTarget
      ) {
        this.deps.canvas.hoverTarget = null;
        this._scheduleHoverDraw();
      }
      this._folderHoverTarget = null;
      this._folderHoverSource = null;
      this._hoveredTreeRow = null;
    }
    for (const row of this.$folderTree.querySelectorAll(".folder-row")) {
      if (row.classList.contains("folder-row-create")) continue;
      const toggle = row.querySelector<HTMLElement>("[data-folder-toggle]");
      if (toggle) {
        const sib = row.nextElementSibling;
        const open =
          !!sib?.classList.contains("folder-children") &&
          (sib as HTMLElement).style.display !== "none";
        toggle.setAttribute("aria-expanded", String(open));
        row.querySelector(".folder-swatch")?.remove();
      } else if (!row.querySelector(".folder-dot")) {
        const swatch = row.querySelector(".folder-swatch");
        if (swatch) {
          const dot = document.createElement("span");
          dot.className = "folder-dot";
          swatch.replaceWith(dot);
          row.querySelector(".folder-arrow")?.remove();
        }
      }
      row.addEventListener("mouseenter", () => {
        this._setHoveredRow(row as HTMLElement, "tree");
        this._showFolderActions(row as HTMLElement);
      });
      row.addEventListener("mouseleave", (e) => {
        if (this.deps.isPointerBusy()) return;
        const to = (e as MouseEvent).relatedTarget as Node | null;
        if (to && this._actionsEl.contains(to)) {
          // Moving onto the popout: keep the row's canvas hover alive.
          this._cancelHideActions();
          this._hoverClear.cancel();
          return;
        }
        this._scheduleHoverClear();
        this._scheduleHideActions();
      });
    }

    const start = this.$folderTree.querySelector("[data-start-rename]");
    if (start) {
      start.removeAttribute("data-start-rename");
      this._beginFolderLabelRename(start as HTMLElement);
    }

    // Restore manually-opened folders after the DOM was replaced.
    for (const folderPath of this._manuallyOpenedFolders) {
      this._setFolderOpen(folderPath, true);
    }
    // Auto-opened state must be recomputed from scratch after a swap.
    this._autoOpenedFolders.clear();
    this._syncExternalRoots();
    this._syncDirAnchors();
    this.updateHighlights(true);
    this.syncActiveLabels(true);
    this._wireRootRowDrags();
    this.syncWritability();
  }

  /** Read root roles from the swapped-in tree and update the model. */
  private _syncExternalRoots(): void {
    const external = new Set<string>();
    for (const row of this.$folderTree.querySelectorAll<HTMLElement>(
      ".folder-row[data-root-role='external']",
    )) {
      const rid = row.dataset.rootId;
      if (rid) external.add(rid);
    }
    this.deps.model.setExternalRoots(external);
    this.syncExternalVisibility();
    this._healExternalPositions();
  }

  /**
   * Read the semantic colour anchors the server embedded in the swapped tree,
   * then repaint: the canvas colours each dot from them, so the map's folders
   * match the sidebar swatches. A missing or malformed block falls back to the
   * structural rule.
   */
  private _syncDirAnchors(): void {
    const el = this.$folderTree.querySelector("#dir-anchors");
    let anchors: Record<string, string> = {};
    if (el?.textContent) {
      try {
        anchors = JSON.parse(el.textContent) as Record<string, string>;
      } catch {
        anchors = {};
      }
    }
    setDirAnchors(anchors);
    this.refreshSwatches();
    this.deps.canvas.scheduleDraw();
  }

  /** Repaint the sidebar folder swatches from the current palette contrast. */
  refreshSwatches(): void {
    for (const row of this.$folderTree.querySelectorAll<HTMLElement>(
      ".folder-row[data-folder-path]",
    )) {
      const raw = row.dataset.folderPath ?? "";
      const path = raw === "." ? "" : raw;
      row.style.setProperty("--folder-color", dirColor(path));
      const sw = row.querySelector<HTMLElement>(".folder-swatch");
      if (sw) sw.style.background = dirColor(path);
    }
    this._renderSelectionOverlay();
  }

  /**
   * Fetch the chart once more if it was built before the tree revealed the
   * external roots: their positions ride along with every projection, so a chart
   * fetched without them has none, and the visibility toggle must not be the thing
   * that pays for them.
   */
  private _healExternalPositions(): void {
    const m = this.deps.model;
    if (this._externalHealInFlight || m.externalRootIds.size === 0) return;
    if (!m.embeddingsReady) return;
    for (const t of m.allTracks) {
      if (!m.isExternalTrack(t) || m.embeddingPositions.has(t.path)) continue;
      this._externalHealInFlight = true;
      Promise.resolve(this.deps.refreshProjection?.()).finally(() => {
        this._externalHealInFlight = false;
      });
      return;
    }
  }

  /* ── Root import / removal ──────────────────────────────── */

  private _bindRootImport(): void {
    const $section = document.getElementById("folder-section");
    const $addRoot = document.getElementById("btn-add-root");
    const $modal = new Modal("root-add-modal");
    const $input = document.getElementById("root-add-input") as HTMLInputElement | null;
    const $external = document.getElementById("root-add-external") as HTMLInputElement | null;
    const $ok = document.getElementById("root-add-ok");
    const $cancel = document.getElementById("root-add-cancel");

    const closeModal = () => {
      $modal.close();
    };
    /** Open the modal; *prefill* (a Finder drop) skips the clipboard guess. */
    const openModal = async (prefill?: string) => {
      // Adding a root by path is a local-admin operation. Shared user-port
      // callers add music through the resumable browser upload instead.
      if (this.deps.model.readOnly) return;
      $modal.open();
      if ($external) $external.checked = false;
      if ($input) {
        $input.value = prefill ?? "";
        if (prefill) {
          $input.select();
        } else {
          try {
            const clip = (await navigator.clipboard.readText()).trim();
            const firstLine = clip.split(/\r?\n/, 1)[0]?.trim() ?? "";
            const normalized = firstLine.startsWith("file://")
              ? decodeURIComponent(firstLine.replace(/^file:\/\//, ""))
              : firstLine;
            if ($input.value === "" && normalized.startsWith("/")) {
              $input.value = normalized;
              $input.select();
            }
          } catch {
            // Clipboard access may be blocked; keep the input blank.
          }
        }
        $input.focus();
      }
    };
    const submitModal = () => {
      const raw = $input?.value.trim() ?? "";
      if (!raw) return;
      const role = $external?.checked ? "external" : "library";
      closeModal();
      void this._addRootPath(raw, role);
    };

    if ($addRoot) $addRoot.addEventListener("click", () => void openModal());
    if ($ok) $ok.addEventListener("click", submitModal);
    if ($cancel) $cancel.addEventListener("click", closeModal);
    // Backdrop click-self and a document-capture Esc, so the modal always
    // closes on Esc (not only while its input holds focus).
    $modal.bind(closeModal);
    if ($input) {
      $input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          submitModal();
        }
      });
    }
    if (!$section) return;
    $section.addEventListener("dragover", (e) => {
      if (this.deps.model.readOnly) {
        e.preventDefault();
        return;
      }
      const dt = e.dataTransfer;
      if (!dt) return;
      e.preventDefault();
      $section.classList.add("root-drop-active");
    });
    $section.addEventListener("dragleave", (e) => {
      if (e.currentTarget !== e.target) return;
      $section.classList.remove("root-drop-active");
    });
    $section.addEventListener("drop", (e) => {
      e.preventDefault();
      $section.classList.remove("root-drop-active");
      if (this.deps.model.readOnly) return;
      // An internal root-row drag is not a Finder drop: releasing it in place is
      // a cancel, so it must not offer to add a root.
      if (this._rootDragId) {
        this._rootDragId = null;
        this._rootDragRow = null;
        return;
      }
      const dt = e.dataTransfer;
      if (!dt) return;
      const candidates: string[] = [];
      for (const f of Array.from(dt.files || [])) {
        const p = (f as File & { path?: string }).path;
        if (p) candidates.push(p);
      }
      const text = dt.getData("text/plain").trim();
      if (text) candidates.push(text);
      const first = candidates.find((p) => p.startsWith("/"));
      if (!first) {
        toast(
          "Drop a folder from Finder, or paste an absolute path.",
          "warn",
          { x: e.clientX, y: e.clientY },
        );
        return;
      }
      // Confirm the role in the modal rather than silently adding a library root:
      // a dropped folder may be a download/reference root the user wants External.
      void openModal(first);
    });
  }

  private async _addRootPath(path: string, role: string): Promise<void> {
    const res = await this._api.postJSON<{ ok: boolean; changed?: boolean; error?: string }>(
      "/api/roots/add",
      { path, role },
    );
    if (!res.ok) {
      toast(res.error || "Failed to add root", "error");
      return;
    }
    await this.deps.onRootsChanged();
    toast(res.changed ? "Root added" : "Root already covered", "ok");
  }

  private _wireRootRowDrags(): void {
    const writable = this._canManageFolders();
    for (const row of this.$folderTree.querySelectorAll<HTMLElement>(".folder-row[data-root-id]")) {
      row.draggable = writable;
      if (!writable) continue;
      row.addEventListener("dragstart", () => {
        const rootId = row.dataset.rootId;
        if (!rootId) return;
        this._rootDragId = rootId;
        this._rootDragRow = row;
        row.classList.add("root-dragging");
        // Reveal the drop zone to the right of the sidebar.
        document.getElementById("root-drop-zone")?.classList.remove("hidden");
      });
      row.addEventListener("dragend", (e) => {
        const rootId = this._rootDragId;
        const rowEl = this._rootDragRow;
        this._rootDragId = null;
        this._rootDragRow = null;
        rowEl?.classList.remove("root-dragging");
        const zone = document.getElementById("root-drop-zone");
        zone?.classList.add("hidden");
        if (!rootId || !rowEl) return;
        const panel = document.getElementById("folder-section");
        const inZone = zone ? this._isInside(e.clientX, e.clientY, zone) : false;
        const inPanel = panel
          ? this._isInside(e.clientX, e.clientY, panel)
          : false;
        // Dropping back in the sidebar is a no-op; the drop zone (or anywhere
        // outside the sidebar) removes the root, after a confirmation.
        if (inPanel && !inZone) return;
        this._confirmRemoveRoot(rowEl);
      });
    }
  }

  private _isInside(x: number, y: number, el: HTMLElement): boolean {
    const r = el.getBoundingClientRect();
    return x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
  }

  private async _removeRoot(rootId: string): Promise<void> {
    const res = await this._api.postJSON<{ ok: boolean; error?: string }>("/api/roots/remove", { root_id: rootId });
    if (!res.ok) {
      toast(res.error || "Failed to remove root", "error");
      return;
    }
    await this.deps.onRootsChanged();
    toast("Root removed", "ok");
  }

  /** Confirm and drop a root from trackspace (files and cache are kept). */
  private _confirmRemoveRoot(row: HTMLElement): void {
    if (!this._canManageFolders()) return;
    const rootId = row.dataset.rootId ?? "";
    if (!rootId) return;
    const label = row.dataset.rootAbs || rootId;
    if (
      !confirmAction(
        `Remove "${label}" from trackspace?\n\n` +
          "Its files stay on disk and its cached analysis is kept, so " +
          "re-adding the folder restores it instantly.",
      )
    ) {
      return;
    }
    void this._removeRoot(rootId);
  }

  /** Toggle a root between My library and External (analysed either way). */
  private async _setRootRole(rootId: string, role: string): Promise<void> {
    const res = await this._api.postJSON<{ ok: boolean; error?: string }>(
      "/api/roots/role",
      { root_id: rootId, role },
    );
    if (!res.ok) {
      toast(res.error || "Failed to change root role", "error");
      return;
    }
    await this.deps.onRootsChanged();
    toast(
      role === "external" ? "Root marked external" : "Root is in My library",
      "ok",
    );
  }

  /* ── Tree interaction ───────────────────────────────────── */

  private _onFolderTreeClick(e: MouseEvent): void {
    const t = e.target as HTMLElement;
    const toggle = t.closest("[data-folder-toggle]");
    if (toggle) {
      e.stopPropagation();
      const row = toggle.closest(".folder-row") as HTMLElement | null;
      const folderPath = row?.dataset.folderPath ?? "";
      const sib = row?.nextElementSibling;
      if (sib?.classList.contains("folder-children")) {
        const open = sib instanceof HTMLElement && sib.style.display !== "none";
        (sib as HTMLElement).style.display = open ? "none" : "block";
        toggle.setAttribute("aria-expanded", String(!open));
        if (open) {
          this._manuallyOpenedFolders.delete(folderPath);
          this._autoOpenedFolders.delete(folderPath);
        } else {
          this._manuallyOpenedFolders.add(folderPath);
          this._autoOpenedFolders.delete(folderPath);
        }
      }
      return;
    }

    const label = t.closest(".folder-label") as HTMLElement | null;
    if (!label) return;
    e.stopPropagation();
    this._onFolderLabelActivate(label as HTMLElement, e);
  }

  private _normFolderPath(dataPath: string): string {
    return dataPath === "." || dataPath === "" ? "" : dataPath;
  }

  /** True when the row sits inside a collapsed `.folder-children` branch. */
  private _isInCollapsedChildren(row: HTMLElement): boolean {
    for (let el = row.parentElement; el; el = el.parentElement) {
      if (
        el.classList.contains("folder-children") &&
        el.style.display === "none"
      ) {
        return true;
      }
    }
    return false;
  }

  private _flatFolderPathsFromDom(): string[] {
    const out: string[] = [];
    for (const row of this.$folderTree.querySelectorAll<HTMLElement>(
      ".folder-row",
    )) {
      // The inline "+ New folder" row has no path and would otherwise read as
      // "." — the entire library — in a shift-click range.
      if (row.classList.contains("folder-row-create")) continue;
      if (this._isInCollapsedChildren(row)) continue;
      out.push(row.dataset.folderPath ?? ".");
    }
    return out;
  }

  private _folderPathsInRangeFromDom(aPath: string, bPath: string): Set<string> {
    const flat = this._flatFolderPathsFromDom();
    const ia = flat.indexOf(aPath);
    const ib = flat.indexOf(bPath);
    if (ia < 0 || ib < 0) {
      return new Set([this._normFolderPath(bPath)]);
    }
    const lo = Math.min(ia, ib);
    const hi = Math.max(ia, ib);
    return new Set(
      flat.slice(lo, hi + 1).map((p) => this._normFolderPath(p)),
    );
  }

  /** Apply the `active` class to labels matching the current folder. */
  syncActiveLabels(force = false): void {
    const m = this.deps.model;
    const showActive = m.selected.size > 0;
    if (
      force ||
      m.folder !== this._lastActiveFolder ||
      showActive !== this._lastActiveSelection
    ) {
      this._lastActiveFolder = m.folder;
      this._lastActiveSelection = showActive;
      const activeNorm = m.folder;
      for (const label of document.querySelectorAll<HTMLElement>(
        "#folder-tree .folder-label[data-path], #selected-folders-overlay .folder-label[data-path]",
      )) {
        const norm = this._normFolderPath(label.dataset.path ?? ".");
        label.classList.toggle("active", showActive && norm === activeNorm);
      }
    }
    const key = this._overlayInputKey();
    if (force || key !== this._overlaySyncKey) this._renderSelectionOverlay();
  }

  /** Selection/level inputs that determine the overlay's rendered rows. */
  private _overlayInputKey(): string {
    const m = this.deps.model;
    return [
      m.selectionVersion,
      m.folder,
      m.clusterRevision ?? "",
      m.clusterResolution,
      m.clusterAssignments.size,
      m.clusterLevelAssignments.size,
      m.clusterTree.length,
      m.bloomRange("tempo"),
      m.bloomRange("key"),
    ].join("|");
  }

  private _onFolderLabelActivate(
    label: HTMLElement,
    e: MouseEvent | KeyboardEvent,
  ): void {
    // Second click of a double-click starts inline rename, not another activation.
    if ("detail" in e && e.detail > 1) return;
    const m = this.deps.model;
    // Externals off the map: their labels are inert while dimmed.
    if (!m.showExternal && label.closest(".folder-section-external")) return;
    const path = label.dataset.path ?? ".";
    const norm = this._normFolderPath(path);
    const anchorPath = this._folderShiftAnchor;

    if (e.altKey) {
      e.preventDefault();
      if (this.deps.onFolderExclusionToggle) {
        this.deps.onFolderExclusionToggle(norm);
      } else {
        if (m.folderSubtreeFullyExcluded(norm)) {
          m.revealFolderSubtree(norm);
        } else {
          m.hideFolderTree(norm);
        }
        m.saveLS();
      }
      return;
    }

    if (e.metaKey || e.ctrlKey) {
      e.preventDefault();
      m.folder = norm;
      m.selectInFolder(path);
      m.saveLS();
      this._folderShiftAnchor = norm;
      return;
    }

    if (e.shiftKey && anchorPath !== null) {
      e.preventDefault();
      const anchorData =
        anchorPath === "" ? "." : anchorPath;
      const range = this._folderPathsInRangeFromDom(anchorData, path);
      m.folder = norm;
      m.addTracksUnderFolderPrefixes(range);
      this._folderShiftAnchor = norm;
      m.saveLS();
      return;
    }

    this._folderShiftAnchor = norm;
    m.folder = norm;
    m.selectOnlyInFolder(path);
    m.saveLS();
  }

  private _beginFolderLabelRename(labelEl: HTMLElement): void {
    if (!this._canManageFolders()) return;
    const path = labelEl.dataset.path ?? ".";
    const oldName = labelEl.textContent ?? "";
    const input = document.createElement("input");
    input.type = "text";
    input.className = "folder-rename-input";
    input.value = oldName;

    let done = false;
    labelEl.replaceWith(input);
    input.select();
    input.focus();

    const commit = () => {
      if (done) return;
      done = true;
      const newName = input.value.trim();
      if (!newName || newName === oldName) {
        input.replaceWith(labelEl);
        return;
      }
      this.deps.renameFolder(path, newName);
    };
    const cancel = () => {
      if (done) return;
      done = true;
      input.replaceWith(labelEl);
    };
    input.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        commit();
      }
      if (ev.key === "Escape") {
        ev.preventDefault();
        cancel();
      }
    });
    input.addEventListener("blur", () => commit());
  }

  /* ── HTMX refresh ──────────────────────────────────────── */

  /** Re-fetch the folder-tree partial and rebind after the swap. */
  async refresh(): Promise<void> {
    const pr = this._pendingRenameForTree ?? "";
    this._pendingRenameForTree = null;
    const m = this.deps.model;
    const params = new URLSearchParams({ pending_rename: pr });
    params.set("active", m.folder === "" ? "." : m.folder);
    params.append("active_folders", m.folder === "" ? "." : m.folder);
    try {
      await htmx.ajax("get", withLibraryParam(`/partials/folder-tree?${params}`), {
        target: "#folder-tree",
        swap: "innerHTML",
      });
    } catch {
      /* network / server error */
    }
    this._afterFolderTreeSwap();
  }

  private async _createSubfolder(parentPath: string): Promise<void> {
    if (!this._canManageFolders()) return;
    let name = "New folder",
      n = 1;
    while (true) {
      try {
        const res = await this._api.postJSON<{
          ok: boolean;
          path: string;
          error?: string;
        }>("/api/folders/create", { parent: parentPath, name });
        if (res.ok) {
          this._pendingRenameForTree = res.path;
          await this.refresh();
          return;
        }
        if (res.error === "Already exists") {
          n++;
          name = `New folder ${n}`;
        } else {
          toast(res.error || "Failed to create folder", "error");
          return;
        }
      } catch {
        return;
      }
    }
  }

  /* ── Folder open/close helpers ──────────────────────────── */

  private _setFolderOpen(folderPath: string, open: boolean): void {
    const $tree = this.$folderTree;
    const row = $tree.querySelector<HTMLElement>(
      `.folder-row[data-folder-path="${CSS.escape(folderPath)}"]`,
    );
    const sib = row?.nextElementSibling;
    if (!sib?.classList.contains("folder-children")) return;
    (sib as HTMLElement).style.display = open ? "block" : "none";
    const arrow = row?.querySelector<HTMLElement>(
      "[data-folder-toggle]",
    );
    if (arrow) arrow.setAttribute("aria-expanded", String(open));
  }

  /**
   * Expand *folderPath* and its ancestors in the tree so the focused folder is
   * visible in the left browser. The rows count as manually opened, so the
   * selection-driven auto-close leaves them alone. Used by **F** when it
   * focuses a folder.
   */
  revealFolder(folderPath: string): void {
    const chain: string[] = [];
    if (folderPath) {
      const parts = folderPath.split("/");
      let acc = "";
      for (const p of parts) {
        acc = acc ? `${acc}/${p}` : p;
        chain.push(acc);
      }
    }
    for (const path of chain) {
      if (this._manuallyOpenedFolders.has(path)) continue;
      this._setFolderOpen(path, true);
      this._manuallyOpenedFolders.add(path);
      this._autoOpenedFolders.delete(path);
    }
  }

  private _addFolderAndAncestors(target: Set<string>, folder: string): void {
    target.add(".");
    if (!folder) return;
    const parts = folder.split("/");
    for (let i = 1; i <= parts.length; i++) {
      target.add(parts.slice(0, i).join("/"));
    }
  }

  /** Returns the data-folder-path values (including ancestors) of selected
   *  tracks. Root is represented as ".". */
  private _getFoldersWithSelection(): Set<string> {
    return this._selectionSummary().folders;
  }

  private _selectionSummary() {
    const m = this.deps.model;
    const cached = this._folderSelectedCache;
    if (cached?.version === m.selectionVersion && cached.library === m.tracks) return cached;
    const tracks: Track[] = [];
    const direct = new Map<string, number>();
    for (const path of m.selected) {
      const t = m.trackByPath(path);
      if (!t) continue;
      tracks.push(t);
      const folder = t.folder ?? "";
      direct.set(folder, (direct.get(folder) ?? 0) + 1);
    }
    const selected = new Map<string, number>();
    for (const [folder, count] of direct) this._addFolderCounts(selected, folder, count);
    const folders = new Set(selected.keys());
    return this._folderSelectedCache = {
      version: m.selectionVersion, library: m.tracks, tracks, direct, selected, folders,
    };
  }

  private _addFolderCounts(counts: Map<string, number>, folder: string, count = 1): void {
    counts.set(".", (counts.get(".") ?? 0) + count);
    while (folder) {
      counts.set(folder, (counts.get(folder) ?? 0) + count);
      const slash = folder.lastIndexOf("/");
      if (slash < 0) break;
      folder = folder.slice(0, slash);
    }
  }

  private readonly _originalOrder = new WeakMap<HTMLElement, number>();

  /** Keep each row paired with its following subtree, leaving roots and create controls fixed. */
  private _sortSubfolders(selected: Map<string, number>): void {
    for (const parent of this.$folderTree.querySelectorAll<HTMLElement>(".folder-children")) {
      const rows = Array.from(parent.children).filter(
        (el): el is HTMLElement => el instanceof HTMLElement && el.matches(".folder-row[data-folder-path]"),
      );
      if (rows.length < 2) continue;
      const branches = rows.map((row, index) => {
        if (!this._originalOrder.has(row)) this._originalOrder.set(row, index);
        const next = row.nextElementSibling;
        return {
          row,
          children: next?.classList.contains("folder-children") ? next : null,
          count: selected.get(row.dataset.folderPath!) ?? 0,
          order: this._originalOrder.get(row)!,
        };
      });
      branches.sort((a, b) => b.count - a.count || a.order - b.order);
      let cursor: Element | null = rows[0];
      for (const { row, children } of branches) {
        if (row !== cursor) {
          parent.insertBefore(row, cursor);
          if (children) parent.insertBefore(children, cursor);
        } else {
          cursor = (children ?? row).nextElementSibling;
        }
      }
    }
  }

  /** Show selected/visible track counts on every folder row. */
  private _updateTreeCounts(): void {
    const m = this.deps.model;
    const visible = m.visibleTracks;
    let totals: Map<string, number>;
    if (this._folderTotalsCache?.tracks === visible) {
      totals = this._folderTotalsCache.totals;
    } else {
      totals = new Map<string, number>();
      for (const t of visible) this._addFolderCounts(totals, t.folder ?? "");
      this._folderTotalsCache = { tracks: visible, totals };
    }
    const { selected } = this._selectionSummary();
    this._sortSubfolders(selected);
    for (const row of document.querySelectorAll<HTMLElement>(
      "#folder-tree .folder-row",
    )) {
      if (row.classList.contains("folder-row-create")) continue;
      const path = row.dataset.folderPath;
      if (path == null) continue;
      const key = path === "" ? "." : path;
      const total = totals.get(key) ?? 0;
      const sel = selected.get(key) ?? 0;
      let count = row.querySelector<HTMLElement>(".selected-row-count");
      if (!count) {
        count = document.createElement("span");
        count.className = "selected-row-count";
        row.appendChild(count);
      }
      const sig = `${sel}/${total}`;
      if (count.dataset.sig !== sig) {
        count.dataset.sig = sig;
        renderSelectedTotalCount(count, sel, total);
      }
      const title = total > 0 ? `${sel} selected of ${total} tracks` : "";
      if (count.title !== title) count.title = title;
    }
  }

  /** Apply glow class and auto-open / auto-close folder rows based on the
   *  current selection and hovered track. Hover only glows already-visible
   *  rows; it never opens/closes folders (which would flash the whole tree as
   *  the pointer crosses tracks in different folders). */
  updateHighlights(force = false): void {
    const m = this.deps.model;
    const visible = m.visibleTracks;
    const key = [
      m.selectionVersion,
      m.hasExclusions ? 1 : 0,
      m.hiddenPaths.size,
      m.hiddenFolderPrefixes.size,
      m.showExternal ? 1 : 0,
      m.libraryVersion,
    ].join("|");
    const hoveredTrack =
      this.deps.canvas.hoveredIdx >= 0
        ? m.tracks[this.deps.canvas.hoveredIdx]
        : null;
    const hoverKey = hoveredTrack?.path ?? "";
    const same = key === this._highlightKey && visible === this._highlightVisible;
    if (!force && same && hoverKey === this._highlightHoverKey) {
      return;
    }
    const setClass = (el: HTMLElement, name: string, on: boolean): void => {
      if (el.classList.contains(name) !== on) el.classList.toggle(name, on);
    };
    const setFolderRowsClass = (
      folderPath: string,
      inOverlay: boolean,
      name: string,
      on: boolean,
    ): void => {
      const selector = inOverlay
        ? `#selected-folders-overlay .folder-row[data-folder-path="${CSS.escape(folderPath)}"]`
        : `#folder-tree .folder-row[data-folder-path="${CSS.escape(folderPath)}"]`;
      for (const row of document.querySelectorAll<HTMLElement>(selector)) {
        if (row.classList.contains("folder-row-create")) continue;
        setClass(row, name, on);
      }
    };

    if (!force && same) {
      // Hover-only change: patch the symmetric difference of the old/new
      // hovered folder chains instead of sweeping every row in the DOM.
      this._highlightHoverKey = hoverKey;
      const foldersWithSel = this._getFoldersWithSelection();
      const nextHover = new Set<string>();
      if (hoveredTrack) {
        this._addFolderAndAncestors(nextHover, hoveredTrack.folder ?? "");
      }
      for (const folderPath of this._hoverHighlightFolders) {
        if (nextHover.has(folderPath)) continue;
        if (!foldersWithSel.has(folderPath)) {
          setFolderRowsClass(folderPath, false, "folder-sel", false);
        }
      }
      for (const folderPath of nextHover) {
        if (this._hoverHighlightFolders.has(folderPath)) continue;
        if (!foldersWithSel.has(folderPath)) {
          setFolderRowsClass(folderPath, false, "folder-sel", true);
        }
      }
      const hoveredLeafPath =
        hoveredTrack != null ? (hoveredTrack.folder || ".") : null;
      if (this._hoverLeafPath !== hoveredLeafPath) {
        if (this._hoverLeafPath !== null) {
          setFolderRowsClass(
            this._hoverLeafPath,
            true,
            "folder-hover-track",
            false,
          );
        }
        if (hoveredLeafPath !== null) {
          setFolderRowsClass(
            hoveredLeafPath,
            true,
            "folder-hover-track",
            true,
          );
        }
        this._hoverLeafPath = hoveredLeafPath;
      }
      this._hoverHighlightFolders = nextHover;
      return;
    }

    this._highlightKey = key;
    this._highlightVisible = visible;
    this._highlightHoverKey = hoverKey;
    this._updateTreeCounts();
    const foldersWithSel = this._getFoldersWithSelection();
    const hoveredLeafPath =
      hoveredTrack != null ? (hoveredTrack.folder || ".") : null;
    this._hoverLeafPath = hoveredLeafPath;
    this._hoverHighlightFolders = new Set<string>();
    if (hoveredTrack) {
      this._addFolderAndAncestors(
        this._hoverHighlightFolders,
        hoveredTrack.folder ?? "",
      );
    }
    const highlighted = new Set([
      ...foldersWithSel,
      ...this._hoverHighlightFolders,
    ]);

    const treeRows = new Map<string, HTMLElement>();
    // Update glow class on every folder row in tree and selected-folders overlay.
    for (const row of document.querySelectorAll<HTMLElement>(
      "#folder-tree .folder-row, #selected-folders-overlay .folder-row",
    )) {
      if (row.classList.contains("folder-row-create")) continue;
      const path = row.dataset.folderPath;
      if (!path) continue;
      const inOverlay = !!row.closest("#selected-folders-overlay");
      if (!inOverlay) treeRows.set(path, row);
      setClass(row, "folder-sel", !inOverlay && highlighted.has(path));
      setClass(
        row,
        "folder-hover-track",
        inOverlay && hoveredLeafPath != null && path === hoveredLeafPath,
      );
      const norm = path === "." ? "" : path;
      setClass(
        row,
        "folder-fully-excluded",
        m.hasExclusions && !m.hasVisibleTracksUnderTreePrefix(norm),
      );
    }

    // Close auto-opened folders that no longer contain selected tracks.
    for (const folderPath of [...this._autoOpenedFolders]) {
      if (!foldersWithSel.has(folderPath)) {
        this._setFolderOpen(folderPath, false);
        this._autoOpenedFolders.delete(folderPath);
      }
    }

    // Open folders that have selected tracks, haven't been manually opened,
    // and are currently closed.
    for (const folderPath of foldersWithSel) {
      if (folderPath === ".") continue; // root is always visible
      if (this._manuallyOpenedFolders.has(folderPath)) continue;
      if (this._autoOpenedFolders.has(folderPath)) continue;
      const row = treeRows.get(folderPath);
      const sib = row?.nextElementSibling;
      if (!sib?.classList.contains("folder-children")) continue;
      const isOpen = (sib as HTMLElement).style.display !== "none";
      if (!isOpen) {
        this._setFolderOpen(folderPath, true);
        this._autoOpenedFolders.add(folderPath);
      }
    }
  }

  /**
   * Render the selected-tracks overlay: a tab strip plus the active column.
   * Folders group by folder path, BPMs by rounded tempo, keys by musical key,
   * clusters by assignment, and Descriptions ranks AllMusicCaps phrases against the
   * selection centroid (lazily, over the sidecar `/api/tracks/describe` POST).
   */
  private _renderSelectionOverlay(): void {
    const host = document.getElementById("selected-folders-overlay");
    if (!host) return;
    this._overlaySyncKey = this._overlayInputKey();
    const selectedTracks = this._selectedOverlayTracks();
    const tabs = this._overlayTabs(selectedTracks);
    if (tabs.length === 0) {
      host.classList.add("hidden");
      host.innerHTML = "";
      return;
    }
    // A class can vanish when the selection changes; fall back to folders.
    if (!tabs.some((c) => c.id === this._overlayTab)) {
      this._overlayTab = "folders";
      // A selection change while another class tab was active must invalidate
      // the cached description state for the new selection.
      this._selectionDescribe = null;
    }
    const active = tabs.find((c) => c.id === this._overlayTab) ?? tabs[0];
    // Rebuilding the rows removes whichever row the pointer hovered; release
    // only an overlay-owned target so a tree-row hover stays intact.
    if (this._overlayHoverTarget !== null) {
      if (this.deps.canvas.hoverTarget === this._overlayHoverTarget) {
        this.deps.canvas.hoverTarget = null;
        this._scheduleHoverDraw();
      }
      this._overlayHoverTarget = null;
    }
    if (
      this._folderHoverSource === "overlay" &&
      this._folderHoverTarget !== null
    ) {
      if (this.deps.canvas.hoverTarget === this._folderHoverTarget) {
        this.deps.canvas.hoverTarget = null;
        this._scheduleHoverDraw();
      }
      this._folderHoverTarget = null;
      this._folderHoverSource = null;
    }
    host.innerHTML = "";
    const title = document.createElement("div");
    title.className = "selected-folders-title";
    title.textContent = "Selected tracks";
    host.appendChild(title);
    if (tabs.length > 1) {
      host.appendChild(
        this._buildOverlayTabs(
          tabs.map((c) => ({ id: c.id, label: c.label, items: [] })),
        ),
      );
    }
    if (active.id === "descriptions") {
      this._renderSelectionDescriptions(host);
    } else {
      if (active.id === "clusters") host.appendChild(this._buildOverlayGranularity());
      const rows = document.createElement("div");
      rows.className = "selected-overlay-rows";
      this._renderOverlayRows(rows, {
        ...active,
        items: this._overlayItems(active.id, selectedTracks),
      });
      host.appendChild(rows);
    }
    host.classList.remove("hidden");
  }

  /** Re-render the overlay unless its own slider is mid-drag (keep the handle alive). */
  refreshSelectionOverlay(): void {
    if (this._overlaySliderDragging) return;
    this._renderSelectionOverlay();
  }

  private _renderOverlayRows(host: HTMLElement, active: OverlayClass): void {
    host.replaceChildren();
    // Keep every label searchable and keyboard accessible, but let the
    // browser skip layout and paint for distant blocks of folder rows.
    let block = host;
    active.items.forEach((item, index) => {
      if (active.items.length > 80 && index % 24 === 0) {
        block = document.createElement("div");
        block.style.contentVisibility = "auto";
        block.style.containIntrinsicHeight = `auto ${22 * Math.min(24, active.items.length - index)}px`;
        host.appendChild(block);
      }
      block.appendChild(this._buildOverlayRow(item, active.id));
    });
  }

  /** Granularity slider on the overlay's Clusters tab; linked to the sidebar one. */
  private _buildOverlayGranularity(): HTMLElement {
    const m = this.deps.model;
    const list = m.clusterResolutions;
    const label = document.createElement("label");
    label.className = "folder-tune selected-overlay-granularity";
    const caption = document.createElement("span");
    caption.textContent = "Granularity";
    const input = document.createElement("input");
    input.type = "range";
    input.min = "0";
    input.max = String(Math.max(0, list.length - 1));
    input.step = "1";
    const idx = list.indexOf(m.clusterResolution);
    input.value = String(
      idx >= 0 ? idx : Math.max(0, Math.floor(list.length / 2)),
    );
    input.disabled = !m.clustersAvailable || list.length === 0;
    input.title = "Leiden resolution: left = broad genres, right = microgenres";
    input.addEventListener("input", () => {
      this._overlaySliderDragging = true;
      try {
        this.deps.onClusterResolution?.(parseInt(input.value, 10) || 0);
      } finally {
        this._overlaySliderDragging = false;
      }
      const rows = document.querySelector<HTMLElement>(
        "#selected-folders-overlay .selected-overlay-rows",
      );
      if (rows) {
        const tabs = this._overlayTabs(this._selectedOverlayTracks());
        const active = tabs.find((c) => c.id === "clusters");
        if (active) {
          this._renderOverlayRows(rows, {
            ...active,
            items: this._overlayItems(
              "clusters",
              this._selectedOverlayTracks(),
            ),
          });
        }
      }
    });
    input.addEventListener("change", () => {
      if (this.deps.onClusterResolutionEnd) this.deps.onClusterResolutionEnd();
      else m.saveLS();
    });
    label.append(caption, input);
    return label;
  }

  /** Lazily fetch/render top AllMusicCaps descriptions of the current selection centroid. */
  private _renderSelectionDescriptions(host: HTMLElement): void {
    const paths = [...this.deps.model.selected].sort();
    const key = paths.join("\u0000");
    let state = this._selectionDescribe;
    if (!state || state.key !== key) {
      state = {
        key,
        status: "idle",
        results: [],
        message: null,
        described: 0,
        total: paths.length,
      };
      this._selectionDescribe = state;
    }
    if (state.status === "idle") {
      state.status = "loading";
      const token = this._selectionDescribeSeq.next();
      void this._loadSelectionDescriptions(paths, key, token);
    }

    if (state.status === "loading") {
      const note = document.createElement("div");
      note.className = "selection-description-note";
      note.textContent = "Asking AllMusicCaps…";
      host.appendChild(note);
      return;
    }
    if (state.status === "error") {
      const note = document.createElement("div");
      note.className = "selection-description-note error";
      note.textContent = state.message ?? "Describe lookup failed";
      host.appendChild(note);
      return;
    }
    if (!state.results.length) {
      const note = document.createElement("div");
      note.className = "selection-description-note";
      note.textContent =
        state.described === 0
          ? "No selected tracks have a cached AllMusicCaps embedding yet."
          : "No AllMusicCaps match for this selection yet.";
      host.appendChild(note);
      return;
    }

    const summary = document.createElement("div");
    summary.className = "selection-description-summary";
    summary.textContent =
      `${state.described} of ${state.total} tracks` +
      (state.described < state.total ? " AllMusicCaps-indexed" : "");
    host.appendChild(summary);

    for (const r of state.results) {
      const row = document.createElement("button");
      row.type = "button";
      row.className = "selection-description-row";
      row.dataset.overlayDescription = r.text;
      const text = document.createElement("span");
      text.className = "selection-description-text";
      text.textContent = r.text;
      const meta = document.createElement("span");
      meta.className = "selection-description-meta";
      meta.textContent = `${r.facet} · ${r.score.toFixed(2)}`;
      row.append(text, meta);
      host.appendChild(row);
    }
  }

  private async _loadSelectionDescriptions(
    paths: string[],
    key: string,
    token: number,
  ): Promise<void> {
    let next: SelectionDescribeState;
    try {
      const res = await this._api.postJSON<SelectionDescribeResponse>(
        "/api/tracks/describe",
        { paths, limit: SELECTION_DESCRIBE_LIMIT },
        true,
      );
      if (!this._selectionDescribeSeq.isCurrent(token)) return;
      if (!this._selectionDescribe || this._selectionDescribe.key !== key) return;
      if (!res.ok) throw new Error(res.error ?? "Describe lookup failed");
      next = {
        key,
        status: "ready",
        results: res.results ?? [],
        message: null,
        described: res.described ?? paths.length,
        total: res.total_tracks ?? paths.length,
      };
    } catch (err) {
      if (!this._selectionDescribeSeq.isCurrent(token)) return;
      if (!this._selectionDescribe || this._selectionDescribe.key !== key) return;
      next = {
        key,
        status: "error",
        results: [],
        message: err instanceof Error ? err.message : "Describe lookup failed",
        described: 0,
        total: paths.length,
      };
    }
    this._selectionDescribe = next;
    this._renderSelectionOverlay();
  }

  /** Selected tracks resolved against the loaded library, in selection order. */
  private _selectedOverlayTracks(): Track[] {
    return this._selectionSummary().tracks;
  }

  /** One tab per non-empty class, checked in one cheap pass over the selection. */
  private _overlayTabs(
    selectedTracks: Track[],
  ): Array<{ id: OverlayTab; label: string }> {
    if (selectedTracks.length === 0) return [];
    const m = this.deps.model;
    let hasTempo = false;
    let hasKey = false;
    let hasCluster = false;
    for (const t of selectedTracks) {
      if (trackBpm(t) != null) hasTempo = true;
      if (trackCamelotFifths(t) !== null) hasKey = true;
      if (m.clusterAssignments.has(t.path)) hasCluster = true;
      if (hasTempo && hasKey && hasCluster) break;
    }
    const tabs: Array<{ id: OverlayTab; label: string }> = [
      { id: "folders", label: "Folders" },
    ];
    if (hasTempo) tabs.push({ id: "bpms", label: "BPMs" });
    if (hasKey) tabs.push({ id: "keys", label: "Keys" });
    if (hasCluster) tabs.push({ id: "clusters", label: "Clusters" });
    tabs.push({ id: "descriptions", label: "Descriptions" });
    return tabs;
  }

  /** Build the rows for one active overlay tab; inactive tabs stay lazy. */
  private _overlayItems(id: OverlayTab, selectedTracks: Track[]): OverlayItem[] {
    const m = this.deps.model;
    switch (id) {
      case "folders":
        return this._folderOverlayItems();
      case "bpms": {
        // BPMs and keys are clustered at the current bloom range, so their rows
        // merge the way the hover bloom would — and each row's swatch spans its
        // members' class colours.
        const tempoClusters = clusterTracksByTempo(
          selectedTracks,
          m.bloomRange("tempo"),
        );
        return this._sortedClusters(tempoClusters, (t) =>
          Math.round(trackBpm(t)!),
        ).map((cluster) => this._tempoItem(cluster));
      }
      case "keys": {
        const keyClusters = clusterTracksByKey(
          selectedTracks,
          m.bloomRange("key"),
        );
        return this._sortedClusters(
          keyClusters,
          (t) => trackCamelotFifths(t) ?? 0,
        ).map((cluster) => this._keyItem(cluster));
      }
      case "clusters":
        return this._clusterOverlayItems(selectedTracks);
      case "descriptions":
        return [];
    }
  }

  /**
   * Selected clusters in the shared nested tree shape, filtered to the current
   * granularity and to clusters covering a meaningful share of the selection.
   * Non-prevalent wrappers are skipped while their prevalent descendants lift up.
   */
  private _clusterOverlayItems(selectedTracks: Track[]): OverlayItem[] {
    const m = this.deps.model;
    const paths: string[] = [];
    for (const t of selectedTracks) {
      if (m.clusterAssignments.has(t.path)) paths.push(t.path);
    }
    if (!paths.length) return [];
    const minCount = Math.max(
      1,
      Math.ceil(paths.length * SELECTION_CLUSTER_MIN_SHARE),
    );
    const tree = visibleClusterTree(m);
    if (!tree.length) {
      const counts = new Map<number, number>();
      for (const path of paths) {
        const cid = m.clusterAssignments.get(path);
        if (cid !== undefined) counts.set(cid, (counts.get(cid) ?? 0) + 1);
      }
      return this._sortedCounts(counts)
        .filter(([, count]) => count >= minCount)
        .map(([cid, count]) => {
          const name = m.clusterNames.get(cid) || `Cluster ${cid}`;
          return {
            text: name,
            ariaLabel: name,
            count,
            swatch: clusterColor(cid, m.clusterResolution),
            hover: { kind: "cluster", id: cid },
          };
        });
    }
    const countFor = (node: { resolution: number; cluster: number }): number => {
      const assignments = m.clusterAssignmentsAt(node.resolution);
      let count = 0;
      for (const path of paths) {
        if (assignments.get(path) === node.cluster) count += 1;
      }
      return count;
    };
    const build = (nodes: typeof tree, depth: number): OverlayItem[] => {
      const ranked = nodes
        .map((node) => ({ node, count: countFor(node) }))
        .sort((a, b) =>
          b.count !== a.count
            ? b.count - a.count
            : a.node.cluster - b.node.cluster,
        );
      const out: OverlayItem[] = [];
      for (const { node, count } of ranked) {
        const childItems = build(node.children, depth + 1);
        if (count >= minCount) {
          const name =
            node.display_name || node.name || `Cluster ${node.cluster}`;
          out.push({
            text: name,
            ariaLabel: node.name || name,
            count,
            swatch: clusterColor(node.cluster, node.resolution),
            hover: {
              kind: "cluster",
              id: node.cluster,
              resolution: node.resolution,
            },
            depth,
          });
          out.push(...childItems);
        } else {
          out.push(
            ...childItems.map((item) => ({
              ...item,
              depth: Math.max(0, (item.depth ?? depth + 1) - 1),
            })),
          );
        }
      }
      return out;
    };
    return build(tree, 0);
  }

  /**
   * Folder rows in tree order: parents before children, but only folders that
   * contain selected tracks (directly or via a descendant). Siblings sort by
   * selection prevalence (count desc), so the busiest folders float up at every
   * level. Counts aggregate the folder's whole selected subtree.
   */
  private _folderOverlayItems(): OverlayItem[] {
    interface FolderNode {
      path: string;
      count: number;
      children: Map<string, FolderNode>;
    }
    const topLevel = new Map<string, FolderNode>();
    const addFolder = (folder: string, count: number) => {
      if (!folder) {
        const root: FolderNode =
          topLevel.get("") ?? { path: "", count: 0, children: new Map() };
        root.count += count;
        topLevel.set("", root);
        return;
      }
      const parts = folder.split("/");
      let siblings = topLevel;
      let path = "";
      for (const part of parts) {
        path = path ? `${path}/${part}` : part;
        let node = siblings.get(path);
        if (!node) {
          node = { path, count: 0, children: new Map() };
          siblings.set(path, node);
        }
        node.count += count;
        siblings = node.children;
      }
    };
    for (const [folder, count] of this._selectionSummary().direct) addFolder(folder, count);

    const items: OverlayItem[] = [];
    const emit = (nodes: Map<string, FolderNode>, depth: number) => {
      for (const node of this._sortedCounts(
        new Map([...nodes].map(([p, n]) => [p, n.count])),
      ).map(([p]) => nodes.get(p)!)) {
        items.push({
          text: displayFolderLeaf(node.path),
          ariaLabel: displayFolderPath(node.path),
          count: node.count,
          swatch: dirColor(node.path),
          hover: { kind: "folder", prefix: node.path },
          folderPath: node.path === "" ? "." : node.path,
          depth,
        });
        emit(node.children, depth + 1);
      }
    };
    emit(topLevel, 0);
    return items;
  }

  /** One BPM cluster row: a tempo range, a gradient swatch, and a path-set target. */
  private _tempoItem(cluster: Track[]): OverlayItem {
    const byBpm = new Map<number, string>();
    for (const t of cluster) {
      const bpm = Math.round(trackBpm(t)!);
      if (!byBpm.has(bpm)) byBpm.set(bpm, tempoColor(trackTempoNorm(t) as number));
    }
    const sorted = [...byBpm.entries()].sort((a, b) => a[0] - b[0]);
    const lo = sorted[0][0];
    const hi = sorted[sorted.length - 1][0];
    const colours = sorted.map(([, c]) => c);
    const label = lo === hi ? `${lo} BPM` : `${lo}–${hi} BPM`;
    return {
      text: label,
      ariaLabel: lo === hi ? `${lo} BPM` : `Tracks from ${lo} to ${hi} BPM`,
      count: cluster.length,
      swatch: this._classSwatch(colours),
      hover: {
        kind: "paths",
        paths: cluster.map((t) => t.path),
        color: colours[0],
        label,
      },
    };
  }

  /** One key cluster row: the commonest key, a gradient swatch, and a path set. */
  private _keyItem(cluster: Track[]): OverlayItem {
    const nameCounts = new Map<string, number>();
    const byFifth = new Map<number, string>();
    for (const t of cluster) {
      const { name, geometry: af } = trackKey(t);
      if (name) nameCounts.set(name, (nameCounts.get(name) ?? 0) + 1);
      const f = trackCamelotFifths(t);
      if (f !== null && af && !byFifth.has(f))
        byFifth.set(f, keyColor(af.key, af.mode));
    }
    const names = [...nameCounts.entries()].sort((a, b) =>
      b[1] !== a[1] ? b[1] - a[1] : a[0] < b[0] ? -1 : 1,
    );
    const colours = [...byFifth.entries()]
      .sort((a, b) => a[0] - b[0])
      .map(([, c]) => c);
    const label = names[0]?.[0] ?? "—";
    return {
      text: label,
      ariaLabel: names.map(([n]) => n).join(", ") || "No key",
      count: cluster.length,
      swatch: this._classSwatch(colours),
      hover: {
        kind: "paths",
        paths: cluster.map((t) => t.path),
        color: colours[0],
        label,
      },
    };
  }

  /** A solid colour for one class, or a gradient spanning a cluster's classes. */
  private _classSwatch(colours: string[]): string | undefined {
    if (colours.length === 0) return undefined;
    if (colours.length === 1) return colours[0];
    return `linear-gradient(90deg, ${colours.join(", ")})`;
  }

  /** Clusters sorted by size (desc), then by their lowest sort key. */
  private _sortedClusters(
    clusters: Track[][],
    key: (t: Track) => number,
  ): Track[][] {
    return [...clusters].sort((a, b) => {
      if (b.length !== a.length) return b.length - a.length;
      return Math.min(...a.map(key)) - Math.min(...b.map(key));
    });
  }

  /** Counts sorted by frequency (desc), then by key. */
  private _sortedCounts<K extends string | number>(
    counts: Map<K, number>,
  ): [K, number][] {
    return [...counts.entries()].sort((a, b) => {
      if (b[1] !== a[1]) return b[1] - a[1];
      return a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0;
    });
  }

  private _buildOverlayTabs(classes: OverlayClass[]): HTMLElement {
    return buildTabStrip(
      "overlay-tabs",
      classes.map((c) => ({ id: c.id, label: c.label })),
      this._overlayTab,
      { dataKey: "overlayTab", buttonClass: "overlay-tab" },
    ).el;
  }

  /**
   * One overlay row. Folder rows keep the tree's label semantics (folder-actions
   * popout, label activation); every other class row is a plain navigation target:
   * hover glows its class, click selects its tracks.
   */
  private _buildOverlayRow(item: OverlayItem, tab: OverlayTab): HTMLElement {
    const isFolder = tab === "folders";
    const row = document.createElement("div");
    row.className = "folder-row selected-folder-row";
    if (isFolder) row.dataset.folderPath = item.folderPath ?? ".";
    row.addEventListener("mouseenter", () => {
      row.classList.add("folder-hover");
      if (isFolder) {
        this._setHoveredRow(row, "overlay");
        this._showFolderActions(row);
        return;
      }
      this._hoverClear.cancel();
      this.deps.canvas.hoveredBloomTrack = null;
      this._folderHoverTarget = null;
      this._folderHoverSource = null;
      this._overlayHoverTarget = item.hover;
      this.deps.canvas.hoverTarget = item.hover;
      this._scheduleHoverDraw();
    });
    row.addEventListener("mouseleave", (e) => {
      row.classList.remove("folder-hover");
      if (this.deps.isPointerBusy()) return;
      const to = (e as MouseEvent).relatedTarget as Node | null;
      if (isFolder && to && this._actionsEl.contains(to)) {
        this._cancelHideActions();
        this._hoverClear.cancel();
        return;
      }
      if (isFolder) {
        this._scheduleHoverClear();
        this._scheduleHideActions();
        return;
      }
      const owned = this._overlayHoverTarget;
      this._overlayHoverTarget = null;
      if (owned !== null && this.deps.canvas.hoverTarget !== owned) return;
      this.deps.canvas.hoverTarget = null;
      this._scheduleHoverDraw();
    });
    if (!isFolder) {
      row.addEventListener("click", (e) => {
        e.stopPropagation();
        this.deps.model.selectOnlyHoverTarget(item.hover);
      });
    }
    if (item.depth) row.style.paddingLeft = `${item.depth * 10}px`;
    const arrow = document.createElement("span");
    arrow.className = "folder-arrow";
    arrow.textContent = "\u2003";
    row.appendChild(arrow);
    if (item.swatch) {
      const swatch = document.createElement("span");
      swatch.className = "folder-swatch";
      swatch.style.background = item.swatch;
      row.appendChild(swatch);
    }
    const label = document.createElement("span");
    label.className = "folder-label";
    if (isFolder) {
      const norm = this._normFolderPath(item.folderPath ?? ".");
      if (
        this.deps.model.selected.size > 0 &&
        this.deps.model.folder === norm
      ) {
        label.classList.add("active");
      }
      label.dataset.path = item.folderPath ?? ".";
      label.setAttribute("role", "button");
      label.setAttribute("aria-haspopup", "menu");
      label.setAttribute("aria-controls", "folder-actions");
      label.tabIndex = 0;
    }
    if (tab === "clusters") renderClusterName(label, item.text);
    else label.textContent = item.text;
    label.setAttribute("aria-label", `${item.ariaLabel} (${item.count})`);
    row.appendChild(label);
    const count = document.createElement("span");
    count.className = "selected-row-count";
    renderSelectedTotalCount(count, item.count);
    row.appendChild(count);
    return row;
  }
}
