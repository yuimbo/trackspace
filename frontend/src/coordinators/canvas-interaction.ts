// ─── CanvasInteractionController ──────────────────────────────
//
// Owns all canvas pointer gestures (click/box/lasso select, tag drag, transform
// handles, pan/zoom, folder-drop drag) and the scope gesture. Extracted from
// `Controller` — gestures are a self-contained input layer whose outward effects are
// model mutations, tag writes (via the controller's debounced queue), and view
// repaints.
//
// Deps are structural interfaces so the gesture state machine is unit-testable with
// a fake canvas and without the DOM-heavy component classes.

import {
  type HoverTarget,
  type Model,
  type RuleChip,
  type Scope,
  type Track,
  isAudioFeatureAxisId,
  scopeContains,
  scopeHalfExtents,
} from "../model";
import type { CanvasView, TxHandle } from "../components";
import { hotkeyCode, hotkeyKey, isTextEntryTarget } from "../hotkeys";
import { scopeLenses, type ColorMode } from "../lib/lenses";
import { orbitDrag } from "../lib/camera3d";
import { clamp } from "../lib/util";
import { bloomFolderLevels, folderAncestor } from "../lib/bloom";

/** What an **S** press isolated: the rule it filtered with and its keep-set. */
export interface SoloOutcome {
  rule: RuleChip | null;
  keep: Set<string>;
}

/** Physical keys for the gesture bindings, sourced from the hotkey config. */
const SCOPE_KEY = hotkeyCode("scope-gesture");
const PREVIEW_KEY = hotkeyCode("toggle-preview");
const BLOOM_KEY = hotkeyCode("cycle-selection-bloom");

const DRAG_THRESH = 4;
const ZOOM_FACTOR = 1.12;
/** Starting radius (screen px) for a scope opened by X + scroll. */
const SCOPE_SCROLL_START_PX = 14;
/** Screen margin (px) around a scope that still counts as "near" for X / Shift+X. */
const SCOPE_NEAR_PX = 40;
/** Smallest half-extent/radius for a scope fitted to the current selection. */
const SCOPE_SELECTION_MIN = 0.02;
/** Tiny numeric pad so a fitted boundary never excludes an extreme selected dot. */
const SCOPE_SELECTION_PAD = 1e-6;

function axisWritable(axis: string | null): boolean {
  return !!(axis && !isAudioFeatureAxisId(axis));
}

function pointInPoly(
  px: number,
  py: number,
  poly: [number, number][],
): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i],
      [xj, yj] = poly[j];
    if (
      yi > py !== yj > py &&
      px < ((xj - xi) * (py - yi)) / (yj - yi) + xi
    )
      inside = !inside;
  }
  return inside;
}

// ─── Internal types ──────────────────────────────────────────
interface DragSnap {
  track: Track;
  x: number;
  y: number;
}

interface TxFormSnap {
  wx: number;
  wy: number;
  track: Track;
}

interface TxBounds {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
}

type MouseMode =
  | "idle"
  | "pan"
  | "orbit"
  | "lasso"
  | "boxsel"
  | "pending"
  | "drag"
  | "txform"
  | "scope"
  | "scope-lasso";

interface MouseState {
  mode: MouseMode;
  sx: number;
  sy: number;
  lx: number;
  ly: number;
  hitIdx: number;
  /** Was the hit track already in the selection when mousedown fired? */
  hitWasSelected: boolean;
  /** Did mousedown land inside the selection bounding box (but not on a dot)? */
  hitInSelectionBox: boolean;
  /** What a pending dot/selection press becomes once past DRAG_THRESH. */
  pendingDrag: "box" | "lasso" | "doc";
  snap: Map<string, DragSnap> | null;
  draggingOutside: boolean;
  highlightedFolder: HTMLElement | null;
  txHandle: string | null;
  txSnap: Map<string, TxFormSnap> | null;
  txBounds: TxBounds | null;
  txStart: { wx: number; wy: number } | null;
  /** 3-D orbit pivot pin: world point near the grab, kept at its start screen px and size. */
  orbitPivot: {
    wx: number;
    wy: number;
    wz: number;
    sx: number;
    sy: number;
    /** Perspective scale at the pivot when the gesture began. */
    scale0: number;
    /** Viewport zoom when the gesture began. */
    zoom0: number;
  } | null;
}

export interface CanvasInteractionDeps {
  model: Model;
  canvas: CanvasView;
  status: { update(m: Model): void };
  /** Queue one optimistic tag write for the debounced batch flush. */
  queueTagWrite(path: string, tag: string, value: number): void;
  /** Flush queued tag writes to the server now. */
  flushTagWrites(): void;
  /** Move the current selection into a folder (undoable command). */
  moveSelectionToFolder(dest: string): void;
  /** Focus a track in the inspector without changing the selection. */
  onPrimaryTrack(path: string): void;
  /** Folder-tree glow follows the hovered track/folder. */
  onHoverFolderChanged(): void;
  /** Start/stop the hover audio preview for the hovered track. */
  onHoverPreview(): void;
  stopPreview(): void;
  /** Animate the viewport to *target* on the shared canvas animation frame. */
  tweenViewport?(target: { ox: number; oy: number; zoom: number }): void;
  /** Open a scope immediately with the given lens; *allowEmpty* opens even if it
   *  currently contains no tracks (X + scroll grows it in). When a selection is
   *  promoted to a scope, *restoreSelection* holds its paths to clear/restore. */
  openScope(
    scope: Scope,
    lensId: string,
    allowEmpty?: boolean,
    restoreSelection?: readonly string[],
  ): void;
  /** Switch the open scope to a different lens. */
  setScopeLens(lensId: string): void;
  /** Scale the open scope by *factor* (X + scroll). */
  resizeScope(factor: number): void;
  /** Close the active scope, animating its tracks back out. */
  closeScope(): void;
  /** Switch the main lens from the persistent top tabber. */
  switchLens(lensId: string): void;
  /** Open the Mood-axis list picker when its on-canvas pole label is clicked. */
  openMoodAxisPicker?(which: "x" | "y", clientX: number, clientY: number): void;
  /** Set the dot colour mode from the persistent top tabber. */
  setColorMode(mode: ColorMode): void;
  /** Move the selection-bloom cursor across the colour tabs (**D** / **Shift+D**). */
  moveSelectionBloom(dir: 1 | -1): void;
  /** Set the selection-bloom cursor from a colour-tab click. */
  setSelectionBloom(mode: ColorMode): void;
  /** Flip the 3-D orbit view (the on-canvas view tab; same toggle as the `3` hotkey). */
  toggleView3D(): void;
  /** Toggle hover preview on/off (a bare **M** tap). */
  togglePreview(): void;
  /** Scale the preview volume by *factor* (**M + scroll**). */
  adjustPreviewVolume(factor: number): void;
  /** Persist the volume after an M + scroll gesture ends. */
  commitPreviewVolume(): void;
  /** Scale the selection-bloom range by *factor* (**D + scroll**). */
  adjustBloomRange(factor: number): void;
  /** Persist the bloom range after a D + scroll gesture ends. */
  commitBloomRange(): void;
}

export class CanvasInteractionController {
  private mouse: MouseState;
  /** True while the pointer is inside the viewport canvas (for hover resync). */
  private _pointerOverCanvas = false;
  /** Short grace before clearing hover when the pointer crosses a gap between dots. */
  private _hoverClearTimer = 0;
  /** True while **X** is held: a drag/scroll draws or resizes a scope. */
  private _scopeArmed = false;
  /** Whether the current X hold produced a drag/scroll (vs a bare tap to close). */
  private _scopeGestureUsed = false;
  /** True while **M** is held: a scroll adjusts preview volume, a tap toggles. */
  private _previewArmed = false;
  /** Whether the current M hold produced a scroll (vs a bare tap to toggle). */
  private _previewGestureUsed = false;
  /** True while **D** is held: a scroll adjusts the bloom range, a tap moves. */
  private _bloomArmed = false;
  /** Whether the current D hold produced a scroll (vs a bare tap to move). */
  private _bloomGestureUsed = false;

  constructor(private deps: CanvasInteractionDeps) {
    this.mouse = {
      mode: "idle",
      sx: 0,
      sy: 0,
      lx: 0,
      ly: 0,
      hitIdx: -1,
      hitWasSelected: false,
      hitInSelectionBox: false,
      pendingDrag: "box",
      snap: null,
      draggingOutside: false,
      highlightedFolder: null,
      txHandle: null,
      txSnap: null,
      txBounds: null,
      txStart: null,
      orbitPivot: null,
    };
  }

  /** Wire canvas pointer events, the scope key, the preview key and the bloom key. */
  bind(): void {
    this._bindCanvas();
    this._bindScopeKeys();
    this._bindPreviewKeys();
    this._bindBloomKeys();
  }

  /** True while a drag/transform gesture is in progress (hover clearing is suppressed). */
  isPointerBusy(): boolean {
    return (
      this.mouse.mode === "drag" ||
      this.mouse.mode === "txform" ||
      this.mouse.mode === "scope" ||
      this.mouse.mode === "scope-lasso"
    );
  }

  /* ── Canvas mouse events ────────────────────────────────── */

  private _bindCanvas(): void {
    const $c = this.deps.canvas.$canvas;
    $c.addEventListener("mouseenter", () => {
      this._pointerOverCanvas = true;
    });
    $c.addEventListener("mousedown", (e) => this._onDown(e));
    $c.addEventListener("mousemove", (e) => this._onMove(e));
    $c.addEventListener("mouseup", (e) => this._onUp(e));
    $c.addEventListener("mouseleave", (e) => this._onLeave(e));
    $c.addEventListener("wheel", (e) => this._onWheel(e), {
      passive: false,
    });
    // M + scroll adjusts preview volume anywhere, including over the sidebar.
    document.addEventListener(
      "wheel",
      (e) => {
        if (!this._previewArmed) return;
        if (this.deps.canvas.$canvas.contains(e.target as Node)) return;
        e.preventDefault();
        this._previewGestureUsed = true;
        const norm = e.deltaMode === 1 ? 16 : 1;
        const dy = e.deltaY * norm;
        const factor = Math.exp(clamp(-dy / 600, -0.4, 0.4));
        this.deps.adjustPreviewVolume(factor);
        this.deps.canvas.showVolumeHud(e.clientX, e.clientY);
      },
      { passive: false },
    );
    $c.addEventListener("contextmenu", (e) => e.preventDefault());
  }

  private _onDown(e: MouseEvent): void {
    const m = this.deps.model;
    const cv = this.deps.canvas;
    const mouse = this.mouse;
    const sx = e.offsetX,
      sy = e.offsetY;
    mouse.sx = sx;
    mouse.sy = sy;
    mouse.lx = sx;
    mouse.ly = sy;
    mouse.hitWasSelected = false;
    mouse.hitInSelectionBox = false;
    mouse.pendingDrag = e.shiftKey
      ? "lasso"
      : e.ctrlKey || e.metaKey
        ? "doc"
        : "box";

    // In the 3-D view Alt or middle orbits the map; Alt+Shift keeps the 2-D pan
    // so the view can still be repositioned there. In 2-D nothing changes:
    // Alt and middle pan as always, so this check just yields to the pan block.
    const orbiting =
      m.is3d && (e.button === 1 || (e.button === 0 && e.altKey && !e.shiftKey));
    if (orbiting) {
      mouse.mode = "orbit";
      // Alt/middle grab on a scope member pivots around the scope centre, not
      // the clicked dot (the sphere's flat billboard dot is not a cube position).
      let pivot: typeof mouse.orbitPivot = null;
      const scope = m.scope;
      if (scope) {
        const hit = cv.hitTest(sx, sy);
        const hitPath = hit >= 0 ? m.tracks[hit]?.path : undefined;
        if (hitPath !== undefined && m.scopePositions.has(hitPath)) {
          const wx = scope.cx;
          const wy = scope.cy;
          const wz = scope.cz ?? 0.5;
          const [psx, psy, scale0] = cv.projectWorld3DWithScale(wx, wy, wz);
          pivot = {
            wx,
            wy,
            wz,
            sx: psx,
            sy: psy,
            scale0,
            zoom0: m.vp.zoom,
          };
        }
      }
      if (!pivot) {
        // Near a dot, pin that point and orbit around it; otherwise the normal
        // cube-centre orbit applies.
        const pick = cv.pickCursorWorld3D(sx, sy);
        if (pick.snapped) {
          const [, , scale0] = cv.projectWorld3DWithScale(
            pick.wx,
            pick.wy,
            pick.wz,
          );
          pivot = {
            wx: pick.wx,
            wy: pick.wy,
            wz: pick.wz,
            sx,
            sy,
            scale0,
            zoom0: m.vp.zoom,
          };
        }
      }
      mouse.orbitPivot = pivot;
      this._setCursor("grabbing");
      return;
    }
    if (e.button === 1 || (e.button === 0 && e.altKey)) {
      mouse.mode = "pan";
      this._setCursor("grabbing");
      return;
    }
    if (e.button !== 0) return;

    // The persistent top tabbers are chrome: a click switches lens / colour mode
    // and never starts a gesture.
    const lensTab = cv.topLensTabAt(sx, sy);
    if (lensTab) {
      this.deps.switchLens(lensTab);
      return;
    }
    const colorTab = cv.topColorTabAt(sx, sy);
    if (colorTab) {
      this.deps.setColorMode(colorTab as ColorMode);
      // Clicking a colour tab also parks the bloom cursor there, so a mouse user
      // can choose the bloom variable without reaching for the D key.
      this.deps.setSelectionBloom(colorTab as ColorMode);
      return;
    }
    // The 3-D view toggle is chrome too: a click flips the mode, never a gesture.
    if (cv.topViewTabAt(sx, sy)) {
      this.deps.toggleView3D();
      return;
    }
    // Mood-axis pole labels are chrome: a click opens that axis' list picker.
    const moodAxis = cv.moodAxisLabelAt(sx, sy);
    if (moodAxis) {
      this.deps.openMoodAxisPicker?.(moodAxis, e.clientX, e.clientY);
      return;
    }

    // While a lens is fitting the old lens is still on screen; acting on its
    // stale positions would select/drag the wrong tracks.
    if (m.projectionPending) return;

    // X + drag draws a scope box (or a sphere in 3-D); it takes priority over
    // dot selection so a scope can be opened anywhere, including over a dense
    // cluster. X + Shift + drag lassos tracks and turns that selection into a
    // scope fitted to its bounds.
    if (this._scopeArmed) {
      this._scopeGestureUsed = true;
      if (e.shiftKey) {
        mouse.mode = "scope-lasso";
        cv.lassoPoints = [[sx, sy]];
        cv.intersectMode = false;
      } else {
        mouse.mode = "scope";
        const pick = m.is3d ? cv.pickCursorWorld3D(sx, sy) : null;
        cv.scopeDrag = {
          x0: sx,
          y0: sy,
          x1: sx,
          y1: sy,
          sphere: pick ? { cx: pick.wx, cy: pick.wy, cz: pick.wz } : undefined,
        };
      }
      cv.scheduleDraw();
      return;
    }

    // A scope owns its region: a tab switches lens, a click outside closes it, and
    // a click inside falls through to normal selection. A sphere's membership is
    // 3-D, so "inside" is a screen-space test against its projected circle. This
    // also applies while a semantic refinement is in flight: the previous preview
    // stays visible, but an outside click always dismisses the scope.
    if (m.scope) {
      const tab = cv.scopeTabAt(sx, sy);
      if (tab) {
        if (tab !== m.scope.lensId) this.deps.setScopeLens(tab);
        return;
      }
      if (m.scope.shape === "sphere") {
        const circle = cv.scopeScreenCircle();
        if (circle && Math.hypot(sx - circle.cx, sy - circle.cy) > circle.r) {
          this.deps.closeScope();
          return;
        }
      } else {
        const [wx, wy] = cv.s2w(sx, sy);
        if (!scopeContains(m.scope, wx, wy)) {
          this.deps.closeScope();
          return;
        }
      }
    }

    // Resize handles always take priority (disabled in embedding mode).
    // A scope re-lays out its tracks, so their on-screen positions no longer
    // match tag values; tag drag/transform is disabled while one is open.
    const txh =
      m.selected.size > 0 && m.viewMode !== "embeddings" && !m.scope
        ? cv.hitTestTransform(sx, sy)
        : null;
    if (txh && txh.type !== "move") {
      this._startTxform(txh.type, sx, sy);
      return;
    }

    const tracks = m.tracks;
    // Match the sticky hover target the user sees.
    const hit = cv.hitTest(sx, sy, cv.hoveredIdx);
    mouse.hitIdx = hit;

    // A plain click on empty background ends any hover audition.
    if (hit < 0 && !e.shiftKey && !e.ctrlKey && !e.metaKey && !e.altKey) {
      this.deps.stopPreview();
    }

    // Shift on empty space (no dot, not inside selection box) → lasso.
    if (e.shiftKey && hit < 0 && !(txh?.type === "move")) {
      mouse.mode = "lasso";
      cv.lassoPoints = [[sx, sy]];
      cv.intersectMode = e.ctrlKey || e.metaKey;
      return;
    }

    const additive = e.ctrlKey || e.metaKey || e.shiftKey;

    if (hit >= 0) {
      // Clicked on a track dot. A plain drag boxes and Shift+drag lassos even from
      // on/near a dot; only the legacy Mod+drag keeps the tag/folder drag path.
      const hitPath = tracks[hit].path;
      mouse.hitWasSelected = m.selected.has(hitPath);
      if (!mouse.hitWasSelected) {
        if (!additive) m.selected.clear();
        m.selected.add(hitPath);
      }
      // In embedding mode allow pending so a threshold drag can trigger folder-drop,
      // but skip the tag-position snap (embedding positions are used for ghosts instead).
      mouse.mode = "pending";
      if (m.viewMode !== "embeddings" && mouse.pendingDrag === "doc") {
        this._fillDragSnapFromSelection();
      }
    } else if (
      txh?.type === "move" &&
      m.viewMode !== "embeddings" &&
      (axisWritable(m.axisX) || axisWritable(m.axisY))
    ) {
      // Clicked inside the selection bounding box — plain drag boxes, Shift lassos,
      // Mod drags the selection.
      mouse.hitInSelectionBox = true;
      mouse.mode = "pending";
      if (mouse.pendingDrag === "doc") this._fillDragSnapFromSelection();
    } else {
      // Clicked on empty background → box selection.
      mouse.mode = "boxsel";
      cv.boxSel = { x0: sx, y0: sy, x1: sx, y1: sy };
      cv.intersectMode = e.ctrlKey || e.metaKey;
    }

    cv.scheduleDraw();
    this.deps.status.update(m);
  }

  /** Tag-drag snapshot for the current selection; used for canvas drag and folder-drop drag. */
  private _fillDragSnapFromSelection(): void {
    const m = this.deps.model;
    const mouse = this.mouse;
    mouse.snap = new Map();
    for (const path of m.selected) {
      const t = m.trackByPath(path);
      if (t)
        mouse.snap.set(path, {
          track: t,
          x: m.axisX ? m.axisScalar(t, m.axisX) : 0.5,
          y: m.axisY ? m.axisScalar(t, m.axisY) : 0.5,
        });
    }
  }

  /** Shared path: tag drag on canvas + drop on folder tree (from track pending or box-select). */
  private _startDocDragFromSelection(): void {
    const m = this.deps.model;
    const cv = this.deps.canvas;
    const mouse = this.mouse;
    this._fillDragSnapFromSelection();
    mouse.mode = "drag";
    this._setCursor("move");
    const ghosts = new Map<
      string,
      { wx: number; wy: number; wz?: number; folder: string }
    >();
    for (const [path, snap] of mouse.snap!) {
      // In embedding mode use the embedding position for the ghost dot so it sits
      // on top of the dot the user clicked rather than at the (invisible) tag position.
      const ep = m.viewMode === "embeddings" ? m.embeddingPositions.get(path) : null;
      ghosts.set(path, {
        wx: ep ? ep.x : snap.x,
        wy: ep ? ep.y : snap.y,
        wz: ep?.z,
        folder: snap.track.folder ?? "",
      });
    }
    cv.dragGhosts = ghosts;
    document.addEventListener("mousemove", this._onDocDragMove);
    document.addEventListener("mouseup", this._onDocDragUp);
  }

  private _startTxform(
    handleType: string,
    sx: number,
    sy: number,
  ): void {
    const m = this.deps.model;
    const cv = this.deps.canvas;
    const mouse = this.mouse;
    const [wx, wy] = cv.s2w(sx, sy);

    mouse.mode = "txform";
    mouse.txHandle = handleType;
    mouse.txStart = { wx, wy };
    mouse.txBounds = cv._txWorld
      ? { ...cv._txWorld }
      : { minX: 0, maxX: 1, minY: 0, maxY: 1 };
    mouse.txSnap = new Map();

    for (const path of m.selected) {
      const t = m.trackByPath(path);
      if (t)
        mouse.txSnap.set(path, {
          wx: m.axisX ? m.axisScalar(t, m.axisX) : 0.5,
          wy: m.axisY ? m.axisScalar(t, m.axisY) : 0.5,
          track: t,
        });
    }

    const cursor =
      handleType === "move"
        ? "move"
        : handleType === "n" || handleType === "s"
          ? "ns-resize"
          : handleType === "e" || handleType === "w"
            ? "ew-resize"
            : handleType === "nw" || handleType === "se"
              ? "nwse-resize"
              : "nesw-resize";
    this._setCursor(cursor);
  }

  private _applyTxform(wx: number, wy: number): void {
    const m = this.deps.model;
    const mouse = this.mouse;
    const h = mouse.txHandle!;
    const { minX, maxX, minY, maxY } = mouse.txBounds!;

    if (h === "move") {
      const dx = wx - mouse.txStart!.wx;
      const dy = wy - mouse.txStart!.wy;
      for (const [, snap] of mouse.txSnap!) {
        if (axisWritable(m.axisX))
          snap.track.tags[m.axisX!] = clamp(snap.wx + dx);
        if (axisWritable(m.axisY))
          snap.track.tags[m.axisY!] = clamp(snap.wy + dy);
      }
      m.emit("tags-dirty");
      return;
    }

    const affectsX = m.axisX && /e|w/.test(h);
    const affectsY = m.axisY && /n|s/.test(h);

    let scaleX = 1,
      axAnchor = minX;
    if (affectsX) {
      const isLeft = /w/.test(h);
      axAnchor = isLeft ? maxX : minX;
      const origEdge = isLeft ? minX : maxX;
      const edgeDist = origEdge - axAnchor;
      scaleX = edgeDist !== 0 ? (wx - axAnchor) / edgeDist : 1;
    }

    let scaleY = 1,
      ayAnchor = minY;
    if (affectsY) {
      const isTop = /n/.test(h);
      ayAnchor = isTop ? minY : maxY;
      const origEdge = isTop ? maxY : minY;
      const edgeDist = origEdge - ayAnchor;
      scaleY = edgeDist !== 0 ? (wy - ayAnchor) / edgeDist : 1;
    }

    for (const [, snap] of mouse.txSnap!) {
      const t = snap.track;
      if (affectsX && axisWritable(m.axisX))
        t.tags[m.axisX!] = clamp(axAnchor + (snap.wx - axAnchor) * scaleX);
      if (affectsY && axisWritable(m.axisY))
        t.tags[m.axisY!] = clamp(ayAnchor + (snap.wy - ayAnchor) * scaleY);
    }
    m.emit("tags-dirty");
  }

  /**
   * Recompute scatter hit/hover after ``tracks`` changed (indices are not stable).
   * Runs on the frame after ``scheduleDraw`` so ``positions`` matches the new list.
   */
  resyncHoverFromLastPointer(): void {
    if (!this._pointerOverCanvas || this.mouse.mode !== "idle") return;
    this._updateCanvasHoverAt(this.mouse.lx, this.mouse.ly);
  }

  /** Assign the canvas cursor only when it actually changes. */
  private _setCursor(cursor: string): void {
    const el = this.deps.canvas.$canvas;
    if (el.style.cursor !== cursor) el.style.cursor = cursor;
  }

  /** Assign the canvas native title only when it actually changes. */
  private _setCanvasTitle(title: string): void {
    const el = this.deps.canvas.$canvas;
    if (el.title !== title) el.title = title;
  }

  private _cancelHoverClear(): void {
    if (!this._hoverClearTimer) return;
    window.clearTimeout(this._hoverClearTimer);
    this._hoverClearTimer = 0;
  }

  /** Keep hover alive briefly across a gap between dots; clear it if still empty. */
  private _scheduleHoverClear(): void {
    if (this._hoverClearTimer) return;
    this._hoverClearTimer = window.setTimeout(() => {
      this._hoverClearTimer = 0;
      if (this.mouse.mode !== "idle") return;
      const cv = this.deps.canvas;
      if (cv.hoveredIdx < 0) return;
      cv.clearHover();
      cv.scheduleHoverDraw();
      this.deps.onHoverPreview();
      this.deps.onHoverFolderChanged();
    }, 90);
  }

  /** Update hovered dot + sibling glow from canvas pixel coordinates. */
  private _updateCanvasHoverAt(sx: number, sy: number): void {
    const m = this.deps.model;
    const cv = this.deps.canvas;

    this.mouse.lx = sx;
    this.mouse.ly = sy;

    // While positions or the 2-D↔3-D camera are animating, dots move out from
    // under the pointer every frame. Retargeting hover against those moving
    // positions makes the card/audio/folder highlights strobe; keep the
    // currently hovered track (its card follows its projection) until the
    // animation settles.
    // Only projection lenses (and eval galleries) actually blend the camera;
    // a non-projection lens may keep a stale view3dBlend value, which must not
    // permanently freeze hover retargeting.
    const blendTarget = m.is3d ? 1 : 0;
    const blendAnimating =
      (m.evalMode || m.lens().kind === "projection") &&
      m.view3dBlend !== blendTarget;
    if (cv.animPositions != null || blendAnimating) {
      this._cancelHoverClear();
      return;
    }

    const prevIdx = cv.hoveredIdx;
    const prevPath =
      prevIdx >= 0 ? (m.tracks[prevIdx]?.path ?? null) : null;

    // Chrome labels are not part of the scatter: never snap hover onto a dot
    // beneath or beside a Mood-axis pole label.
    if (cv.moodAxisLabelAt?.(sx, sy)) {
      this._cancelHoverClear();
      if (prevIdx >= 0) {
        cv.clearHover();
        cv.scheduleHoverDraw();
        this.deps.onHoverPreview();
        this.deps.onHoverFolderChanged();
      }
      return;
    }

    const nextIdx = cv.hitTest(sx, sy, cv.hoveredIdx);
    if (nextIdx < 0) {
      if (prevIdx >= 0) this._scheduleHoverClear();
      return;
    }
    this._cancelHoverClear();
    cv.hoveredIdx = nextIdx;
    const newPath =
      cv.hoveredIdx >= 0 ? (m.tracks[cv.hoveredIdx]?.path ?? null) : null;

    cv.hoveredBloomTrack = cv.hoveredIdx >= 0 ? m.tracks[cv.hoveredIdx] : null;

    if (cv.hoveredIdx === prevIdx && newPath === prevPath) return;

    cv.scheduleHoverDraw();
    this.deps.onHoverPreview();
    this.deps.onHoverFolderChanged();
  }

  private _onMove(e: MouseEvent): void {
    const m = this.deps.model;
    const cv = this.deps.canvas;
    const mouse = this.mouse;
    const sx = e.offsetX,
      sy = e.offsetY;

    if (mouse.mode === "orbit") {
      orbitDrag(m.view3d, sx - mouse.lx, sy - mouse.ly);
      const pivot = mouse.orbitPivot;
      if (pivot) {
        // Rotating about the cube centre both moves the pivot and changes its
        // perspective scale (depth-dependent zoom). Compensate vp.zoom first so
        // the pivot's projected size stays constant, then shift the viewport so
        // the pivot stays pinned at its starting screen pixel.
        const [, , scaleNew] = cv.projectWorld3DWithScale(
          pivot.wx,
          pivot.wy,
          pivot.wz,
        );
        if (scaleNew > 0) {
          m.vp.zoom = clamp(
            pivot.zoom0 * (pivot.scale0 / scaleNew),
            cv.minZoom(),
            50,
          );
        }
        const [psx, psy] = cv.projectWorld3D(pivot.wx, pivot.wy, pivot.wz);
        const [px, py] = cv.s2w(psx, psy);
        const [ax, ay] = cv.s2w(pivot.sx, pivot.sy);
        m.vp.ox += px - ax;
        m.vp.oy += py - ay;
      }
      mouse.lx = sx;
      mouse.ly = sy;
      cv.scheduleDraw();
      return;
    }

    if (mouse.mode === "pan") {
      const [wx1, wy1] = cv.s2w(mouse.lx, mouse.ly);
      const [wx2, wy2] = cv.s2w(sx, sy);
      m.vp.ox -= wx2 - wx1;
      m.vp.oy -= wy2 - wy1;
      mouse.lx = sx;
      mouse.ly = sy;
      cv.scheduleDraw();
      return;
    }

    if (mouse.mode === "boxsel") {
      cv.boxSel = { x0: mouse.sx, y0: mouse.sy, x1: sx, y1: sy };
      cv.intersectMode = e.ctrlKey || e.metaKey;
      cv.scheduleDraw();
      return;
    }

    if (mouse.mode === "lasso" || mouse.mode === "scope-lasso") {
      cv.lassoPoints.push([sx, sy]);
      cv.intersectMode = mouse.mode === "lasso" && (e.ctrlKey || e.metaKey);
      cv.scheduleDraw();
      return;
    }

    if (mouse.mode === "scope") {
      const d = cv.scopeDrag;
      if (d) {
        // The live preview is the exact screen rectangle the release will open;
        // the box is a world region whose screen image is that rectangle.
        d.x1 = sx;
        d.y1 = sy;
      }
      cv.scheduleDraw();
      return;
    }

    if (mouse.mode === "txform") {
      const [wx, wy] = cv.s2w(sx, sy);
      this._applyTxform(wx, wy);
      cv.scheduleDraw();
      return;
    }

    if (mouse.mode === "pending") {
      if (Math.hypot(sx - mouse.sx, sy - mouse.sy) > DRAG_THRESH) {
        if (mouse.pendingDrag === "box") {
          mouse.mode = "boxsel";
          cv.boxSel = { x0: mouse.sx, y0: mouse.sy, x1: sx, y1: sy };
          cv.intersectMode = false;
          cv.scheduleDraw();
          return;
        }
        if (mouse.pendingDrag === "lasso") {
          // Undo the dot selection made on mousedown so the lasso alone decides
          // membership (matters for a shift-union from an unselected nearby dot).
          if (!mouse.hitWasSelected && mouse.hitIdx >= 0) {
            m.selected.delete(m.tracks[mouse.hitIdx]?.path ?? "");
          }
          mouse.mode = "lasso";
          cv.lassoPoints = [
            [mouse.sx, mouse.sy],
            [sx, sy],
          ];
          cv.intersectMode = e.ctrlKey || e.metaKey;
          cv.scheduleDraw();
          return;
        }
        if (
          m.selected.size > 0 &&
          !m.scope &&
          (m.viewMode === "embeddings" ||
            axisWritable(m.axisX) ||
            axisWritable(m.axisY))
        ) {
          this._startDocDragFromSelection();
        }
      }
      return;
    }

    if (mouse.mode === "drag") {
      // In embedding mode the drag is only for folder-drop; skip tag mutations.
      // A scope re-lays out its tracks, so skip them there too.
      if (m.viewMode !== "embeddings" && !m.scope) {
        const [swx, swy] = cv.s2w(mouse.sx, mouse.sy);
        const [cwx, cwy] = cv.s2w(sx, sy);
        const dx = cwx - swx,
          dy = cwy - swy;
        for (const [, snap] of mouse.snap!) {
          if (axisWritable(m.axisX))
            snap.track.tags[m.axisX!] = clamp(snap.x + dx);
          if (axisWritable(m.axisY))
            snap.track.tags[m.axisY!] = clamp(snap.y + dy);
        }
        m.emit("tags-dirty");
      }
      cv.scheduleDraw();
      return;
    }

    // Idle hover
    this._updateCanvasHoverAt(sx, sy);

    const tabTitle = cv.tabTitleAt?.(sx, sy) ?? null;
    if (tabTitle) {
      this._setCursor("pointer");
      this._setCanvasTitle(tabTitle);
      return;
    }
    this._setCanvasTitle("");

    const txh: TxHandle | { type: string; cursor: string } | null =
      m.selected.size > 0 ? cv.hitTestTransform(sx, sy) : null;
    if (txh) {
      this._setCursor(txh.cursor);
    } else {
      this._setCursor("");
    }
  }

  private _onUp(e: MouseEvent): void {
    const m = this.deps.model;
    const cv = this.deps.canvas;
    const mouse = this.mouse;
    const tracks = m.tracks;

    if (mouse.mode === "scope") {
      const d = cv.scopeDrag;
      cv.scopeDrag = null;
      mouse.mode = "idle";
      cv.scheduleDraw();
      if (d) {
        if (d.sphere) {
          // The drag distance (px) is the sphere's screen radius; the centre
          // was snapped once at the drag origin. A tiny drag is a mis-click.
          const radiusPx = Math.hypot(d.x1 - d.x0, d.y1 - d.y0);
          if (radiusPx >= 6) {
            const { cx, cy, cz } = d.sphere;
            this.deps.openScope(
              {
                shape: "sphere",
                cx,
                cy,
                cz,
                r: cv.worldRadiusForPx(cx, cy, cz, radiusPx),
                lensId: m.scopeLensId,
              },
              m.scopeLensId,
            );
          }
        } else {
          const bL = Math.min(d.x0, d.x1),
            bR = Math.max(d.x0, d.x1);
          const bT = Math.min(d.y0, d.y1),
            bB = Math.max(d.y0, d.y1);
          // A tiny drag is a mis-click, not a region.
          if (bR - bL >= 6 && bB - bT >= 6) {
            const [wx0, wy0] = cv.s2w(bL, bB);
            const [wx1, wy1] = cv.s2w(bR, bT);
            const rx = Math.abs(wx1 - wx0) / 2;
            const ry = Math.abs(wy1 - wy0) / 2;
            this.deps.openScope(
              {
                shape: "box",
                cx: (wx0 + wx1) / 2,
                cy: (wy0 + wy1) / 2,
                r: Math.max(rx, ry),
                rx,
                ry,
                lensId: m.scopeLensId,
              },
              m.scopeLensId,
            );
          }
        }
      }
      return;
    }

    if (mouse.mode === "boxsel") {
      const bs = cv.boxSel;
      cv.boxSel = null;
      cv.intersectMode = false;
      if (bs) {
        const bL = Math.min(bs.x0, bs.x1),
          bR = Math.max(bs.x0, bs.x1);
        const bT = Math.min(bs.y0, bs.y1),
          bB = Math.max(bs.y0, bs.y1);
        const isClick = bR - bL < 4 && bB - bT < 4;
        if (e.ctrlKey || e.metaKey) {
          // AND / intersect: keep only the existing selection that also falls inside the box
          if (!isClick) {
            const inBox = new Set<string>(
              cv.positions
                .filter((p) => p.sx >= bL && p.sx <= bR && p.sy >= bT && p.sy <= bB)
                .map((p) => tracks[p.idx].path),
            );
            for (const path of [...m.selected])
              if (!inBox.has(path)) m.selected.delete(path);
          }
        } else {
          m.selected.clear();
          if (!isClick) {
            for (const p of cv.positions)
              if (p.sx >= bL && p.sx <= bR && p.sy >= bT && p.sy <= bB)
                m.selected.add(tracks[p.idx].path);
          }
        }
      }
      this._finalizeSelection();
      return;
    }

    if (mouse.mode === "txform") {
      for (const path of m.selected) {
        const t = m.trackByPath(path);
        if (!t) continue;
        if (axisWritable(m.axisX) && t.tags[m.axisX!] !== undefined)
          this.deps.queueTagWrite(path, m.axisX!, t.tags[m.axisX!]);
        if (axisWritable(m.axisY) && t.tags[m.axisY!] !== undefined)
          this.deps.queueTagWrite(path, m.axisY!, t.tags[m.axisY!]);
      }
      this.deps.flushTagWrites();
      mouse.mode = "idle";
      mouse.txSnap = null;
      this._setCursor("");
      cv.scheduleDraw();
      this.deps.status.update(m);
          return;
    }

    if (mouse.mode === "scope-lasso") {
      const lassoPts = cv.lassoPoints;
      cv.lassoPoints = [];
      cv.intersectMode = false;
      const inLasso = new Set<string>(
        cv.positions
          .filter((p) => pointInPoly(p.sx, p.sy, lassoPts))
          .map((p) => tracks[p.idx].path),
      );
      if (inLasso.size > 0) {
        // Lasso-select then promote that selection to a scope; openScope clears
        // it while the scope is live and restores it on exit if untouched. The
        // exact lassoed paths are frozen as the scope membership so tracks
        // inside the bounding box but outside the lasso are not pulled in.
        m.replaceSelection(inLasso);
        this._openSelectionScope(inLasso);
      }
    }

    if (mouse.mode === "lasso") {
      const lassoPts = cv.lassoPoints;
      cv.lassoPoints = [];
      cv.intersectMode = false;
      const inLasso = new Set<string>(
        cv.positions
          .filter((p) => pointInPoly(p.sx, p.sy, lassoPts))
          .map((p) => tracks[p.idx].path),
      );
      if (e.ctrlKey || e.metaKey) {
        // AND / intersect: keep only the existing selection that also falls inside the lasso
        for (const path of [...m.selected])
          if (!inLasso.has(path)) m.selected.delete(path);
      } else {
        // Shift starts lasso, so treat shift as additive union
        if (!e.shiftKey) m.selected.clear();
        for (const path of inLasso) m.selected.add(path);
      }
    }

    if (mouse.mode === "pending") {
      const hitPath =
        mouse.hitIdx >= 0 ? tracks[mouse.hitIdx]?.path : null;
      const additive = e.ctrlKey || e.metaKey || e.shiftKey;

      if (mouse.hitInSelectionBox) {
        // Released inside the selection box without dragging: keep selection unchanged.
      } else if (additive) {
        if (hitPath && mouse.hitWasSelected) {
          // Toggle off a track that was already selected.
          m.selected.delete(hitPath);
        }
        // If !hitWasSelected the track was already added in _onDown, keep it.
      } else if (hitPath && mouse.hitWasSelected) {
        // Plain click on a track already in the selection: keep the
        // multi-selection intact and only focus this track in the inspector.
        this.deps.onPrimaryTrack(hitPath);
      } else {
        // Plain click on empty space or an unselected track: narrow down to
        // just this track (or clear if none).
        m.selected.clear();
        if (hitPath) m.selected.add(hitPath);
      }
    }

    // The orbit angle is persisted once when the gesture ends, not per move
    // (mirrors how the 2-D viewport changes persist on release, and pan's
    // reset path below — `_finalizeSelection` — restores the idle mode/cursor).
    if (mouse.mode === "orbit") {
      mouse.orbitPivot = null;
      m.saveLS();
    }

    if (mouse.mode !== "drag") {
      this._finalizeSelection();
    }
  }

  /** Shared post-selection cleanup: resets interaction state and emits
   *  "change" so all views (including folder highlights) update together. */
  private _finalizeSelection(): void {
    this.mouse.mode = "idle";
    this.mouse.pendingDrag = "box";
    this.mouse.snap = null;
    this._setCursor("");
    this.deps.model.emit("change");
  }

  private _onLeave(e?: MouseEvent): void {
    const mouse = this.mouse;
    const cv = this.deps.canvas;
    if (mouse.mode === "drag" || mouse.mode === "txform") {
      mouse.draggingOutside = true;
      return;
    }
    if (mouse.mode !== "idle")
      this._onUp({
        offsetX: mouse.lx,
        offsetY: mouse.ly,
        ctrlKey: false,
        metaKey: false,
      } as MouseEvent);
    const hadBox = cv.boxSel !== null || cv.intersectMode;
    cv.boxSel = null;
    cv.intersectMode = false;
    this._pointerOverCanvas = false;
    this._cancelHoverClear();
    const hadHover =
      cv.hoveredIdx >= 0 ||
      cv.hoveredPath !== null ||
      cv.hoveredBloomTrack !== null;
    cv.clearHover();
    this._setCursor("");
    this._setCanvasTitle("");
    if (!hadHover && !hadBox) return;
    // The audition lasts while the pointer is over the track or its preview;
    // otherwise the selected track resumes as the default preview.
    const toTip = cv.$tip.contains((e?.relatedTarget as Node | null) ?? null);
    if (!toTip) this.deps.onHoverPreview();
    if (hadBox) cv.scheduleDraw();
    else cv.scheduleHoverDraw();
    this.deps.onHoverFolderChanged();
  }

  private _onWheel(e: WheelEvent): void {
    e.preventDefault();
    const m = this.deps.model;
    const cv = this.deps.canvas;
    const vp = m.vp;
    const sx = e.offsetX,
      sy = e.offsetY;

    const norm =
      e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? cv.$canvas.clientHeight : 1;
    const dx = e.deltaX * norm,
      dy = e.deltaY * norm;

    // X + scroll opens a scope at the cursor, or resizes the open one. The
    // growth is exponential in the wheel delta so a trackpad's burst of small events
    // accumulates smoothly instead of jumping.
    if (this._scopeArmed && this._pointerOverCanvas) {
      this._scopeGestureUsed = true;
      const factor = Math.exp(clamp(-dy / 600, -0.4, 0.4));
      if (m.scope) {
        this.deps.resizeScope(factor);
      } else if (m.is3d) {
        // A sphere centred at the picked cube position, starting small *on
        // screen* so the scroll grows it outwards exactly like the 2-D circle.
        const pick = cv.pickCursorWorld3D(sx, sy);
        this.deps.openScope(
          {
            shape: "sphere",
            cx: pick.wx,
            cy: pick.wy,
            cz: pick.wz,
            r: cv.worldRadiusForPx(pick.wx, pick.wy, pick.wz, SCOPE_SCROLL_START_PX),
            lensId: m.scopeLensId,
          },
          m.scopeLensId,
          true,
        );
      } else {
        const [wx, wy] = cv.s2w(sx, sy);
        // Start small *on screen* and grow outwards, so the opening circle looks
        // the same at any zoom instead of appearing already huge.
        const [wxr] = cv.s2w(sx + SCOPE_SCROLL_START_PX, sy);
        this.deps.openScope(
          {
            shape: "circle",
            cx: wx,
            cy: wy,
            r: Math.abs(wxr - wx),
            lensId: m.scopeLensId,
          },
          m.scopeLensId,
          true,
        );
      }
      return;
    }

    // M + scroll adjusts the preview volume at the cursor. A scroll marks the
    // gesture as used, so the M keyup does not also toggle the preview.
    if (this._previewArmed) {
      this._previewGestureUsed = true;
      const factor = Math.exp(clamp(-dy / 600, -0.4, 0.4));
      this.deps.adjustPreviewVolume(factor);
      cv.showVolumeHud(e.clientX, e.clientY);
      return;
    }

    // D + scroll adjusts the selection-bloom range. A scroll marks the gesture
    // as used, so the D keyup does not also move the cursor (mirrors M).
    if (this._bloomArmed) {
      this._bloomGestureUsed = true;
      const factor = Math.exp(clamp(-dy / 600, -0.4, 0.4));
      this.deps.adjustBloomRange(factor);
      cv.showBloomHud(e.clientX, e.clientY);
      return;
    }

    if (e.ctrlKey || e.metaKey) {
      const factor = Math.exp(-dy * 0.005);
      const [wx, wy] = cv.s2w(sx, sy);
      const zMin = cv.minZoom();
      vp.zoom = clamp(vp.zoom * factor, zMin, 50);
      const [wx2, wy2] = cv.s2w(sx, sy);
      vp.ox += wx - wx2;
      vp.oy += wy - wy2;
    } else {
      const isTrackpad =
        e.deltaMode === 0 && (Math.abs(dx) > 0 || Math.abs(dy) < 50);
      if (isTrackpad) {
        const [wx0, wy0] = cv.s2w(0, 0);
        const [wx1, wy1] = cv.s2w(dx, dy);
        vp.ox += wx1 - wx0;
        vp.oy += wy1 - wy0;
      } else {
        const f = dy < 0 ? ZOOM_FACTOR : 1 / ZOOM_FACTOR;
        const [wx, wy] = cv.s2w(sx, sy);
        vp.zoom = clamp(vp.zoom * f, cv.minZoom(), 50);
        const [wx2, wy2] = cv.s2w(sx, sy);
        vp.ox += wx - wx2;
        vp.oy += wy - wy2;
      }
    }
    cv.scheduleDraw();
  }

  /* ── Document-level drag (folder drop) ──────────────────── */

  private _cleanupDocDrag(): void {
    document.removeEventListener("mousemove", this._onDocDragMove);
    document.removeEventListener("mouseup", this._onDocDragUp);
    if (this.mouse.highlightedFolder) {
      this.mouse.highlightedFolder.classList.remove("drop-target");
      this.mouse.highlightedFolder = null;
    }
    this.mouse.draggingOutside = false;
  }

  private _onDocDragMove = (e: MouseEvent): void => {
    if (this.mouse.mode !== "drag") {
      this._cleanupDocDrag();
      return;
    }
    const el = document.elementFromPoint(e.clientX, e.clientY);
    const folderEl =
      el?.closest<HTMLElement>(".folder-label[data-path]") ?? null;
    if (this.mouse.highlightedFolder !== folderEl) {
      if (this.mouse.highlightedFolder)
        this.mouse.highlightedFolder.classList.remove("drop-target");
      this.mouse.highlightedFolder = folderEl;
      if (folderEl) folderEl.classList.add("drop-target");
    }
  };

  private _onDocDragUp = async (e: MouseEvent): Promise<void> => {
    if (this.mouse.mode !== "drag") {
      this._cleanupDocDrag();
      return;
    }
    const el = document.elementFromPoint(e.clientX, e.clientY);
    const folderEl =
      el?.closest<HTMLElement>(".folder-label[data-path]") ?? null;
    this._cleanupDocDrag();

    if (folderEl) {
      this._revertDragSnapToBaseline();
    } else {
      this._commitDrag();
    }


    // Reset interaction state immediately so that any canvas mousemove events
    // fired during the async network call below are ignored.
    this.mouse.mode = "idle";
    this.mouse.snap = null;
    this.deps.canvas.dragGhosts = null;
    this._setCursor("");
    this.deps.canvas.scheduleDraw();
    this.deps.status.update(this.deps.model);

    if (folderEl) {
      const dest =
        folderEl.dataset.path === "." ? "" : folderEl.dataset.path!;
      this.deps.moveSelectionToFolder(dest);
    }
  };

  /* ── Debounced tag writes ───────────────────────────────── */

  /** Undo in-viewport tag offsets when the drag ends with a folder drop instead of a canvas commit. */
  private _revertDragSnapToBaseline(): void {
    const m = this.deps.model;
    // In embedding mode no tag values were mutated during the drag, nothing to revert.
    if (m.viewMode === "embeddings") return;
    for (const [, snap] of this.mouse.snap ?? []) {
      if (axisWritable(m.axisX)) snap.track.tags[m.axisX!] = snap.x;
      if (axisWritable(m.axisY)) snap.track.tags[m.axisY!] = snap.y;
    }
    m.emit("tags-dirty");
  }

  private _commitDrag(): void {
    const m = this.deps.model;
    // In embedding mode no tag values were changed during the drag; nothing to persist.
    if (m.viewMode === "embeddings") return;
    for (const [path, snap] of this.mouse.snap ?? []) {
      if (axisWritable(m.axisX))
        this.deps.queueTagWrite(path, m.axisX!, snap.track.tags[m.axisX!]);
      if (axisWritable(m.axisY))
        this.deps.queueTagWrite(path, m.axisY!, snap.track.tags[m.axisY!]);
    }
    this.deps.flushTagWrites();
  }

  /* ── Fit view to visible track bounds ───────────────────── */

  private _vpFromWorldBounds(
    minX: number,
    maxX: number,
    minY: number,
    maxY: number,
  ): { ox: number; oy: number; zoom: number } {
    const midX = (minX + maxX) / 2,
      midY = (minY + maxY) / 2;
    const margin = 0.1;
    const fit = 1 - 2 * margin;
    const aspect = this.deps.canvas.viewportAspect();
    const spanX = maxX - minX,
      spanY = maxY - minY;
    // The world unit square fits the shorter inset side at zoom 1, so wide
    // bounds can use the viewport's extra width without stretching the map.
    const zx = spanX > 0.01 ? (fit * Math.max(aspect, 1)) / spanX : 50;
    const zy = spanY > 0.01 ? (fit * Math.max(1 / aspect, 1)) / spanY : 50;
    const zoom = Math.max(
      this.deps.canvas.minZoom(),
      Math.min(50, Math.min(zx, zy)),
    );
    return {
      zoom,
      ox: midX - 1 / (2 * zoom),
      oy: midY - 1 / (2 * zoom),
    };
  }

  private _computeFitVP(): { ox: number; oy: number; zoom: number } {
    const m = this.deps.model;
    const visible = m.tracks.filter((t) => m.isVisible(t));
    if (visible.length === 0) return { ox: 0, oy: 0, zoom: 1 };

    // The same world-position helper the canvas draws from (tag axes, embedding
    // positions, a scope's re-layout, the 3-D view frame), so a fit frames what
    // is actually on screen rather than assuming embedding coordinates fill the
    // unit box.
    let minX = Infinity,
      maxX = -Infinity,
      minY = Infinity,
      maxY = -Infinity;
    for (const t of visible) {
      const p = this.deps.canvas.worldPosForTrack(t);
      if (!p) continue;
      if (p.wx < minX) minX = p.wx;
      if (p.wx > maxX) maxX = p.wx;
      if (p.wy < minY) minY = p.wy;
      if (p.wy > maxY) maxY = p.wy;
    }
    if (maxX - minX < 0.01 && maxY - minY < 0.01)
      return { ox: 0, oy: 0, zoom: 1 };

    return this._vpFromWorldBounds(minX, maxX, minY, maxY);
  }

  private _p80Radius(dists: number[]): number {
    if (!dists.length) return 0;
    const s = [...dists].sort((a, b) => a - b);
    const idx = Math.min(
      s.length - 1,
      Math.max(0, Math.ceil(0.8 * s.length) - 1),
    );
    return s[idx];
  }

  /** Fit viewport to an 80th-percentile disc around the centroid of *subset*. */
  /** Apply a fitted viewport: tweened when wired, else instant (tests, fallback). */
  private _applyVp(target: { ox: number; oy: number; zoom: number }): void {
    if (this.deps.tweenViewport) {
      this.deps.tweenViewport(target);
      return;
    }
    Object.assign(this.deps.model.vp, target);
    this.deps.canvas.scheduleDraw();
    this.deps.model.saveLS();
  }

  private _fitViewToTracksPercentile(subset: Track[]): void {
    const m = this.deps.model;
    const pos: { wx: number; wy: number }[] = [];
    for (const t of subset) {
      const p = this.deps.canvas.worldPosForTrack(t);
      if (p) pos.push(p);
    }
    if (pos.length === 0) return;
    let cx = 0,
      cy = 0;
    for (const p of pos) {
      cx += p.wx;
      cy += p.wy;
    }
    cx /= pos.length;
    cy /= pos.length;
    const dists = pos.map((p) => Math.hypot(p.wx - cx, p.wy - cy));
    const rmax = this._p80Radius(dists);
    const inside = pos.filter(
      (p) => Math.hypot(p.wx - cx, p.wy - cy) <= rmax + 1e-9,
    );
    if (inside.length === 0) return;
    let minX = Infinity,
      maxX = -Infinity,
      minY = Infinity,
      maxY = -Infinity;
    for (const p of inside) {
      if (p.wx < minX) minX = p.wx;
      if (p.wx > maxX) maxX = p.wx;
      if (p.wy < minY) minY = p.wy;
      if (p.wy > maxY) maxY = p.wy;
    }
    if (maxX - minX < 0.01 && maxY - minY < 0.01) {
      this._applyVp({ ox: 0, oy: 0, zoom: 1 });
      return;
    }
    this._applyVp(this._vpFromWorldBounds(minX, maxX, minY, maxY));
  }

  private _fitViewToTracks(): void {
    this._applyVp(this._computeFitVP());
  }

  /**
   * The navigation element under the pointer: a card/sidebar hover target wins,
   * otherwise the hovered canvas dot's folder (Library root = ``""``).
   */
  effectiveHoverTarget(): HoverTarget | null {
    const cv = this.deps.canvas;
    if (cv.hoverTarget) return cv.hoverTarget;
    if (cv.hoveredIdx >= 0) {
      const t = this.deps.model.tracks[cv.hoveredIdx];
      if (t) return { kind: "folder", prefix: t.folder ?? "" };
    }
    return null;
  }

  /** Visible, unfiltered tracks belonging to *target* (the fit/solo working set). */
  private _targetTracks(target: HoverTarget): Track[] {
    const m = this.deps.model;
    return m.tracks.filter(
      (t) => m.trackMatchesHoverTarget(t, target) && m.isVisible(t),
    );
  }

  /** Fit-view hotkey (H): hovered target 80th-percentile disc, else full view toggle. */
  fitView(): void {
    const m = this.deps.model;
    const target = this.effectiveHoverTarget();
    if (target) {
      this._fitViewToTracksPercentile(this._targetTracks(target));
      this.deps.canvas.scheduleDraw();
      m.saveLS();
      return;
    }
    const vp = m.vp;
    const fit = this._computeFitVP();
    const atFit =
      Math.abs(vp.ox - fit.ox) < 0.002 &&
      Math.abs(vp.oy - fit.oy) < 0.002 &&
      Math.abs(vp.zoom - fit.zoom) < 0.05;
    if (atFit) {
      this._applyVp({ ox: 0, oy: 0, zoom: 1 });
    } else {
      this._fitViewToTracks();
    }
    this.deps.canvas.scheduleDraw();
    m.saveLS();
  }

  /**
   * Isolate hotkey (S): a hovered dot isolates its bloom class (the folder
   * subtree for folder colour), else the hovered navigation element, else the
   * selection, else everything. A second press on an already-isolated target
   * clears the exclusions (show all); with nothing hovered and no selection it
   * also shows all. Returns the rule it isolated with and its keep-set, so the
   * caller can push a chip that names what filtered the view; ``null`` when the
   * press revealed or cleared instead.
   */
  solo(): SoloOutcome | null {
    const m = this.deps.model;
    const cv = this.deps.canvas;

    // A hovered dot blooms a class: S isolates exactly that class.
    if (cv.hoverTarget === null && cv.hoveredBloomTrack) {
      const keep = m.bloomPaths(cv.hoveredBloomTrack);
      if (keep.size === 0) return null;
      const outcome = this._isolate(keep, m.bloomRule(cv.hoveredBloomTrack));
      m.saveLS();
      return outcome;
    }

    const target = this.effectiveHoverTarget();
    if (target) {
      const keep = m.hoverTargetPaths(target);
      if (keep.size === 0) return null;
      const outcome = this._isolate(keep, m.hoverTargetRule(target));
      m.saveLS();
      return outcome;
    }

    if (m.selected.size) {
      if (m.hasVisibleTracksOutside(m.selected)) {
        m.focusSelection();
        m.saveLS();
        return { rule: m.selectionRule(), keep: new Set(m.selected) };
      }
      m.clearExclusions();
      m.saveLS();
      return null;
    }

    m.clearExclusions();
    m.saveLS();
    return null;
  }

  /**
   * Select hotkey (F): a hovered dot selects its bloom class — the range-aware
   * family **S** isolates — else the hovered navigation element, else nothing.
   * With ``append`` (Shift+F) the tracks join the current selection instead of
   * replacing it; a bare press over the already-selected target clears it.
   * Returns the folder the resolution pinned — a hovered folder, or the bloom
   * ancestor in folder colour — so the caller can open it in the left browser;
   * ``null`` when no folder is in play.
   */
  selectFromHover(append: boolean): string | null {
    const m = this.deps.model;
    const cv = this.deps.canvas;

    // A hovered dot selects its bloom class, exactly as S isolates it.
    if (cv.hoverTarget === null && cv.hoveredBloomTrack) {
      const keep = m.bloomPaths(cv.hoveredBloomTrack);
      if (keep.size === 0) return null;
      m.selectPaths(keep, append);
      if (m.selectionBloom === "folder") {
        return folderAncestor(
          cv.hoveredBloomTrack.folder ?? "",
          bloomFolderLevels(m.bloomRange()),
        );
      }
      return null;
    }

    const target = this.effectiveHoverTarget();
    if (target) {
      const keep = m.hoverTargetPaths(target);
      if (keep.size === 0) return null;
      m.selectPaths(keep, append);
      return target.kind === "folder" ? target.prefix : null;
    }
    return null;
  }

  /**
   * Apply one isolation: reveal a fully hidden keep-set, focus it when visible
   * tracks lie outside, else toggle the exclusions off. Returns the outcome when it
   * isolated, so the caller can push a chip naming the rule.
   */
  private _isolate(keep: Set<string>, rule: RuleChip | null): SoloOutcome | null {
    const m = this.deps.model;
    if (m.pathsFullyHidden(keep)) {
      m.revealThenFocusPaths(keep);
      return { rule, keep };
    }
    if (m.hasVisibleTracksOutside(keep)) {
      m.focusPaths(keep);
      return { rule, keep };
    }
    m.clearExclusions();
    return null;
  }

  /**
   * Fit the viewport to a specific set of track paths (semantic-search result
   * focus). Unlike the folder fit, a single track is centred rather than reset to
   * the full view — focusing one hit is the whole point.
   *
   * The move is tweened (`tweenViewport`), so the camera glides and the user can
   * see where the view went; the hover preview follows its track's screen
   * position and stays attached.
   */
  fitViewToPaths(paths: Iterable<string>): void {
    const m = this.deps.model;
    const wanted = new Set(paths);
    const pos: { wx: number; wy: number }[] = [];
    for (const t of m.allTracks) {
      if (!wanted.has(t.path)) continue;
      const p = this.deps.canvas.worldPosForTrack(t);
      if (p) pos.push(p);
    }
    if (pos.length === 0) return;
    let minX = Infinity,
      maxX = -Infinity,
      minY = Infinity,
      maxY = -Infinity;
    for (const p of pos) {
      if (p.wx < minX) minX = p.wx;
      if (p.wx > maxX) maxX = p.wx;
      if (p.wy < minY) minY = p.wy;
      if (p.wy > maxY) maxY = p.wy;
    }
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const extent = Math.max(maxX - minX, maxY - minY);
    if (extent < 0.02) {
      // A single track (or a degenerate set) has no extent to fit: keep the
      // current zoom and only centre it, so homing one hit *pans* instead of
      // jumping to the ~16x a 0.05-wide window would give.
      const zoom = m.vp.zoom;
      this._applyVp({
        zoom,
        ox: cx - 1 / (2 * zoom),
        oy: cy - 1 / (2 * zoom),
      });
      return;
    }
    const half = extent / 2;
    this._applyVp(
      this._vpFromWorldBounds(cx - half, cx + half, cy - half, cy + half),
    );
  }

  /**
   * Abort an in-flight box/lasso/drag gesture (the deselect hotkey).
   * Returns true when a gesture was cancelled; false means the caller should
   * fall through to clearing the selection.
   */
  cancelActiveGesture(): boolean {
    const m = this.deps.model;
    const cv = this.deps.canvas;
    const mouse = this.mouse;
    if (mouse.mode === "drag") {
      this._revertDragSnapToBaseline();
      this._cleanupDocDrag();
      mouse.mode = "idle";
      mouse.snap = null;
      cv.dragGhosts = null;
      this._setCursor("");
      cv.scheduleDraw();
      this.deps.status.update(m);
          return true;
    }
    if (mouse.mode === "boxsel") {
      cv.boxSel = null;
      cv.intersectMode = false;
      mouse.mode = "idle";
      cv.scheduleDraw();
      return true;
    }
    if (mouse.mode === "lasso" || mouse.mode === "scope-lasso") {
      cv.lassoPoints = [];
      cv.intersectMode = false;
      mouse.mode = "idle";
      cv.scheduleDraw();
      return true;
    }
    if (mouse.mode === "scope") {
      cv.scopeDrag = null;
      mouse.mode = "idle";
      cv.scheduleDraw();
      return true;
    }
    return false;
  }

  /** False while typing in a text field, so X/M/Shift do not fire shortcuts there. */
  private _keysAllowed(target: EventTarget | null): boolean {
    return !isTextEntryTarget(target);
  }

  /** True while the last pointer position is in the scope region or just outside. */
  private _pointerNearScope(scope: Scope): boolean {
    const cv = this.deps.canvas;
    if (scope.shape === "sphere") {
      // Screen-space margin around the sphere's projected circle (a flat s2w
      // has no depth to test against).
      const circle = cv.scopeScreenCircle();
      if (!circle) return false;
      return (
        Math.hypot(this.mouse.lx - circle.cx, this.mouse.ly - circle.cy) <=
        circle.r + SCOPE_NEAR_PX
      );
    }
    const [wx, wy] = cv.s2w(this.mouse.lx, this.mouse.ly);
    // A ~40 px screen margin covers the lens tab bar drawn just outside.
    const [mx] = cv.s2w(this.mouse.lx + SCOPE_NEAR_PX, this.mouse.ly);
    const margin = Math.abs(mx - wx);
    const { hw, hh } = scopeHalfExtents(scope);
    if (scope.shape === "box")
      return (
        Math.abs(wx - scope.cx) <= hw + margin &&
        Math.abs(wy - scope.cy) <= hh + margin
      );
    return Math.hypot(wx - scope.cx, wy - scope.cy) <= scope.r + margin;
  }

  /** X / Shift+X: step the open scope through the lens list and switch it. */
  private _cycleScopeLens(scope: Scope, dir: 1 | -1): void {
    const lenses = scopeLenses(this.deps.model.genreFullEnabled);
    const idx = lenses.findIndex((l) => l.id === scope.lensId);
    const next = lenses[(idx + dir + lenses.length) % lenses.length];
    if (next && next.id !== scope.lensId) this.deps.setScopeLens(next.id);
  }

  /**
   * Fit a box (2-D) or sphere (3-D) scope around the selected tracks' outer
   * positions. Returns false when the selection has no track positions at all.
   * *members* optionally freezes the exact membership (lasso/selection), so
   * unselected tracks inside the fitted bounding region are not pulled in.
   */
  private _openSelectionScope(
    members?: ReadonlySet<string>,
  ): boolean {
    const m = this.deps.model;
    const cv = this.deps.canvas;
    const selected = [...m.selected].sort();
    const memberSet = members ? new Set(members) : new Set(selected);
    const pts: { wx: number; wy: number; wz: number }[] = [];
    for (const path of selected) {
      const t = m.trackByPath(path);
      if (!t) continue;
      const p = cv.outerPosForTrack(t);
      if (p) pts.push({ wx: p.wx, wy: p.wy, wz: p.wz ?? 0.5 });
    }
    if (!pts.length) return false;
    let minX = Infinity,
      minY = Infinity,
      minZ = Infinity,
      maxX = -Infinity,
      maxY = -Infinity,
      maxZ = -Infinity;
    for (const p of pts) {
      minX = Math.min(minX, p.wx);
      maxX = Math.max(maxX, p.wx);
      minY = Math.min(minY, p.wy);
      maxY = Math.max(maxY, p.wy);
      minZ = Math.min(minZ, p.wz);
      maxZ = Math.max(maxZ, p.wz);
    }
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    if (m.shows3d) {
      const cz = (minZ + maxZ) / 2;
      let r = SCOPE_SELECTION_MIN;
      for (const p of pts) {
        r = Math.max(r, Math.hypot(p.wx - cx, p.wy - cy, p.wz - cz));
      }
      this.deps.openScope(
        {
          shape: "sphere",
          cx,
          cy,
          cz,
          r: r + SCOPE_SELECTION_PAD,
          lensId: m.scopeLensId,
          members: memberSet,
        },
        m.scopeLensId,
        false,
        selected,
      );
      return true;
    }
    const rx = Math.max((maxX - minX) / 2, SCOPE_SELECTION_MIN);
    const ry = Math.max((maxY - minY) / 2, SCOPE_SELECTION_MIN);
    this.deps.openScope(
      {
        shape: "box",
        cx,
        cy,
        r: Math.max(rx, ry),
        rx: rx + SCOPE_SELECTION_PAD,
        ry: ry + SCOPE_SELECTION_PAD,
        lensId: m.scopeLensId,
        members: memberSet,
      },
      m.scopeLensId,
      false,
      selected,
    );
    return true;
  }

  /**
   * **X** arms the scope gesture: **X + drag** draws a box, **X + scroll**
   * opens a circle or resizes the open scope. With an open scope a bare **X** /
   * **Shift+X** tap near it cycles its lens; far outside it (or with none open) it
   * closes the scope (**Esc** does too). With no scope open, a bare **X** turns
   * the current track selection into a scope fitted to its bounds.
   */
  private _bindScopeKeys(): void {
    document.addEventListener("keydown", (e: KeyboardEvent) => {
      if (e.code !== SCOPE_KEY || e.repeat) return;
      if (!this._keysAllowed(e.target)) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      this._scopeArmed = true;
      this._scopeGestureUsed = false;
    });
    document.addEventListener("keyup", (e: KeyboardEvent) => {
      if (e.code !== SCOPE_KEY || !this._scopeArmed) return;
      this._scopeArmed = false;
      if (this._scopeGestureUsed) return;
      const scope = this.deps.model.scope;
      if (!scope) {
        if (this.deps.model.selected.size > 0) this._openSelectionScope();
        return;
      }
      // A bare tap (no drag/scroll) with the pointer in or near the scope cycles
      // its lens (X forward, Shift+X backward); far outside, it closes it.
      if (this._pointerOverCanvas && this._pointerNearScope(scope)) {
        this._cycleScopeLens(scope, e.shiftKey ? -1 : 1);
      } else {
        this.deps.closeScope();
      }
    });
    window.addEventListener("blur", () => {
      this._scopeArmed = false;
      this._scopeGestureUsed = false;
    });
  }

  /**
   * **M** toggles the hover preview on a bare tap, but **M + scroll** adjusts
   * the preview volume instead: a scroll during the hold marks the gesture used, so
   * the keyup does not also toggle the preview off.
   */
  private _bindPreviewKeys(): void {
    document.addEventListener("keydown", (e: KeyboardEvent) => {
      if (e.code !== PREVIEW_KEY || e.repeat) return;
      if (!this._keysAllowed(e.target)) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      this._previewArmed = true;
      this._previewGestureUsed = false;
    });
    document.addEventListener("keyup", (e: KeyboardEvent) => {
      if (e.code !== PREVIEW_KEY || !this._previewArmed) return;
      this._previewArmed = false;
      // A scroll already adjusted the volume; a bare tap toggles the preview.
      if (this._previewGestureUsed) this.deps.commitPreviewVolume();
      else this.deps.togglePreview();
    });
    window.addEventListener("blur", () => {
      this._previewArmed = false;
      this._previewGestureUsed = false;
    });
  }

  /**
   * **D** moves the selection-bloom cursor on a bare tap (**Shift+D** backward),
   * but **D + scroll** adjusts the bloom range instead: a scroll during the hold
   * marks the gesture used, so the keyup does not also move the cursor.
   */
  private _bindBloomKeys(): void {
    document.addEventListener("keydown", (e: KeyboardEvent) => {
      if (e.code !== BLOOM_KEY || e.repeat) return;
      if (!this._keysAllowed(e.target)) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      this._bloomArmed = true;
      this._bloomGestureUsed = false;
    });
    document.addEventListener("keyup", (e: KeyboardEvent) => {
      if (e.code !== BLOOM_KEY || !this._bloomArmed) return;
      this._bloomArmed = false;
      // A scroll already adjusted the range; a bare tap moves the cursor.
      if (this._bloomGestureUsed) this.deps.commitBloomRange();
      else this.deps.moveSelectionBloom(e.shiftKey ? -1 : 1);
    });
    window.addEventListener("blur", () => {
      this._bloomArmed = false;
      this._bloomGestureUsed = false;
    });
  }


}
