import type { Model } from "../model";
import { isAudioFeatureAxisId } from "../model";
import { clamp, clamp01 } from "../lib/util";


export class BatchView {
  model: Model;
  $el: HTMLElement;
  private _snapshots = new Map<string, Map<string, number>>();
  private _selHash = "";
  private _dragging = false;

  onApply: ((tag: string, updates: Map<string, number>) => void) | null =
    null;
  onDragEnd: (() => void) | null = null;
  onClearTagFromSelection: ((tag: string) => void) | null = null;

  constructor(model: Model, container: HTMLElement) {
    this.model = model;
    this.$el = container;
  }

  renderDirty(): void {
    if (this._dragging) return;
    this._snapshots.clear();
    this.render();
  }

  render(): void {
    if (this._dragging) return;

    const m = this.model;
    const hash = [...m.selected].sort().join("|");

    if (hash !== this._selHash) {
      this._selHash = hash;
      this._snapshots.clear();
    }

    this.$el.innerHTML = "";

    if (!m.selected.size) return;
    if (!m.tags.length) return;

    const grid = document.createElement("div");
    grid.className = "batch-tag-grid";

    for (const tag of m.tags) {
      if (isAudioFeatureAxisId(tag)) continue;
      const snap = this._getOrCreateSnapshot(tag);
      const vals = [...snap.values()];
      const hasVals = vals.length > 0;
      const origLo = hasVals ? Math.min(...vals) : 0.5;
      const origHi = hasVals ? Math.max(...vals) : 0.5;
      const origAvg = hasVals
        ? vals.reduce((a, b) => a + b, 0) / vals.length
        : 0.5;
      const narrow = !hasVals || origHi - origLo < 0.05;

      const label = document.createElement("span");
      label.className =
        "batch-tag-label" + (hasVals ? "" : " batch-tag-label--unset");
      label.textContent = tag;
      label.title = hasVals ? tag : tag + " (unset)";

      const readout = document.createElement("span");
      readout.className = "option-value";

      const slider = narrow
        ? this._makeSingleSlider(tag, origAvg, !hasVals, readout)
        : this._makeTransformSlider(tag, origLo, origHi, readout);

      const wrap = document.createElement("div");
      wrap.className = "batch-tag-slider-wrap";
      wrap.appendChild(slider);
      wrap.appendChild(readout);

      const clearBtn = document.createElement("button");
      clearBtn.type = "button";
      clearBtn.className = "batch-tag-clear";
      clearBtn.textContent = "×";
      clearBtn.title = "Remove tag from all selected tracks";
      clearBtn.addEventListener("click", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        this.onClearTagFromSelection?.(tag);
      });
      wrap.appendChild(clearBtn);

      grid.appendChild(label);
      grid.appendChild(wrap);
    }

    this.$el.appendChild(grid);
  }

  /* ── Snapshot helpers ───────────────────────────────────── */

  private _getOrCreateSnapshot(tag: string): Map<string, number> {
    if (!this._snapshots.has(tag)) {
      const m = this.model;
      const snap = new Map<string, number>();
      for (const path of m.selected) {
        const t = m.trackByPath(path);
        if (t && t.tags[tag] !== undefined) snap.set(path, t.tags[tag]);
      }
      this._snapshots.set(tag, snap);
    }
    return this._snapshots.get(tag)!;
  }

  private _clearSnapshot(tag: string): void {
    this._snapshots.delete(tag);
  }

  /** Release a drag on pointerup, pointercancel, lost capture, or window release. */
  private _bindDragEnd(el: HTMLElement, onEnd: () => void): void {
    let done = false;
    const end = () => {
      if (done) return;
      done = true;
      el.onpointermove = null;
      el.onpointerup = null;
      el.onpointercancel = null;
      el.onlostpointercapture = null;
      window.removeEventListener("pointerup", end);
      window.removeEventListener("pointercancel", end);
      onEnd();
    };
    el.onpointerup = end;
    el.onpointercancel = end;
    el.onlostpointercapture = end;
    window.addEventListener("pointerup", end);
    window.addEventListener("pointercancel", end);
  }

  /* ── Single translate slider (narrow / uniform range) ───── */

  private _makeSingleSlider(
    tag: string,
    initVal: number,
    isUnset = false,
    readout?: HTMLElement,
  ): HTMLDivElement {
    const outer = document.createElement("div");
    outer.className = "txslider";
    outer.tabIndex = 0;
    outer.setAttribute("role", "slider");
    outer.setAttribute("aria-label", tag);
    outer.setAttribute("aria-valuemin", "0");
    outer.setAttribute("aria-valuemax", "1");

    const trackEl = document.createElement("div");
    trackEl.className = "txslider-track";
    outer.appendChild(trackEl);

    const knob = document.createElement("div");
    knob.className = "txslider-knob";
    if (isUnset) knob.style.opacity = "0.45";
    outer.appendChild(knob);

    let val = initVal;

    const update = () => {
      val = clamp01(val);
      knob.style.left = `calc(${val * 100}% - 6px)`;
      outer.setAttribute("aria-valuenow", val.toFixed(2));
      outer.setAttribute("aria-valuetext", `${Math.round(val * 100)}%`);
      if (readout) readout.textContent = `${Math.round(val * 100)}%`;
    };
    update();

    const fireTransform = () => {
      const snap = this._getOrCreateSnapshot(tag);
      const updates = new Map<string, number>();
      if (!snap.size) {
        for (const path of this.model.selected) updates.set(path, val);
      } else {
        const snapAvg =
          [...snap.values()].reduce((a, b) => a + b, 0) / snap.size;
        const delta = val - snapAvg;
        for (const [path, origVal] of snap)
          updates.set(path, clamp01(origVal + delta));
      }
      this.onApply?.(tag, updates);
    };

    outer.addEventListener("keydown", (e) => {
      const step = e.shiftKey ? 0.1 : 0.01;
      let next: number;
      if (e.key === "ArrowRight" || e.key === "ArrowUp") next = val + step;
      else if (e.key === "ArrowLeft" || e.key === "ArrowDown") next = val - step;
      else if (e.key === "Home") next = 0;
      else if (e.key === "End") next = 1;
      else return;
      e.preventDefault();
      e.stopPropagation();
      val = clamp01(next);
      update();
      fireTransform();
    });

    knob.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.stopPropagation();
      e.preventDefault();
      knob.setPointerCapture(e.pointerId);
      this._dragging = true;

      const startX = e.clientX;
      const startVal = val;
      const W = outer.getBoundingClientRect().width || 100;

      knob.onpointermove = (e) => {
        val = clamp01(startVal + (e.clientX - startX) / W);
        update();
        fireTransform();
      };
      this._bindDragEnd(knob, () => {
        this._dragging = false;
        this._clearSnapshot(tag);
        this.onDragEnd?.();
      });
    });

    return outer;
  }

  /* ── Transform slider (dual-knob scale/translate) ───────── */

  private _makeTransformSlider(
    tag: string,
    origLo: number,
    origHi: number,
    readout?: HTMLElement,
  ): HTMLDivElement {
    const outer = document.createElement("div");
    outer.className = "txslider";
    outer.setAttribute("role", "group");
    outer.setAttribute("aria-label", tag);

    const trackEl = document.createElement("div");
    trackEl.className = "txslider-track";
    outer.appendChild(trackEl);

    const fill = document.createElement("div");
    fill.className = "txslider-fill";
    trackEl.appendChild(fill);

    const loKnob = document.createElement("div");
    loKnob.className = "txslider-knob";
    const hiKnob = document.createElement("div");
    hiKnob.className = "txslider-knob";
    outer.appendChild(loKnob);
    outer.appendChild(hiKnob);

    for (const [knob, label] of [
      [loKnob, `${tag} minimum`],
      [hiKnob, `${tag} maximum`],
    ] as const) {
      knob.tabIndex = 0;
      knob.setAttribute("role", "slider");
      knob.setAttribute("aria-label", label);
      knob.setAttribute("aria-valuemin", "0");
      knob.setAttribute("aria-valuemax", "1");
    }

    let lo = origLo,
      hi = origHi;

    const update = () => {
      lo = clamp01(lo);
      hi = clamp01(hi);
      if (hi < lo) hi = lo;
      fill.style.left = lo * 100 + "%";
      fill.style.right = (1 - hi) * 100 + "%";
      loKnob.style.left = `calc(${lo * 100}% - 6px)`;
      hiKnob.style.left = `calc(${hi * 100}% - 6px)`;
      loKnob.setAttribute("aria-valuenow", lo.toFixed(2));
      hiKnob.setAttribute("aria-valuenow", hi.toFixed(2));
      if (readout)
        readout.textContent =
          `${Math.round(lo * 100)}–${Math.round(hi * 100)}%`;
    };
    update();

    const fireTransform = () => {
      const snap = this._getOrCreateSnapshot(tag);
      const vals = [...snap.values()];
      if (!vals.length) return;
      const sLo = Math.min(...vals);
      const sHi = Math.max(...vals);
      const range = sHi - sLo;
      const targetRange = hi - lo;

      const updates = new Map<string, number>();
      for (const [path, origVal] of snap) {
        const nv =
          range < 0.0001
            ? (lo + hi) / 2
            : lo + ((origVal - sLo) / range) * targetRange;
        updates.set(path, clamp01(nv));
      }
      this.onApply?.(tag, updates);
    };

    const startDrag = (
      el: HTMLElement,
      isKnob: boolean,
      isLo: boolean | null,
    ) => {
      el.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        e.stopPropagation();
        e.preventDefault();
        el.setPointerCapture(e.pointerId);
        this._dragging = true;

        const startX = e.clientX;
        const startLo = lo,
          startHi = hi;
        const span = hi - lo;
        const W = outer.getBoundingClientRect().width || 100;

        el.onpointermove = (e) => {
          const delta = (e.clientX - startX) / W;
          if (!isKnob) {
            lo = clamp(startLo + delta, 0, 1 - span);
            hi = lo + span;
          } else if (isLo) {
            lo = clamp(startLo + delta, 0, hi);
          } else {
            hi = clamp(startHi + delta, lo, 1);
          }
          update();
          fireTransform();
        };

        this._bindDragEnd(el, () => {
          this._dragging = false;
          this._clearSnapshot(tag);
          this.onDragEnd?.();
        });
      });
    };

    const bindKnobKeys = (knob: HTMLElement, which: "lo" | "hi") => {
      knob.addEventListener("keydown", (e) => {
        const step = e.shiftKey ? 0.1 : 0.01;
        const current = which === "lo" ? lo : hi;
        let next: number;
        if (e.key === "ArrowRight" || e.key === "ArrowUp") next = current + step;
        else if (e.key === "ArrowLeft" || e.key === "ArrowDown")
          next = current - step;
        else if (e.key === "Home") next = which === "lo" ? 0 : lo;
        else if (e.key === "End") next = which === "lo" ? hi : 1;
        else return;
        e.preventDefault();
        e.stopPropagation();
        if (which === "lo") lo = clamp(next, 0, hi);
        else hi = clamp(next, lo, 1);
        update();
        fireTransform();
      });
    };
    bindKnobKeys(loKnob, "lo");
    bindKnobKeys(hiKnob, "hi");

    fill.style.cursor = "ew-resize";
    startDrag(fill, false, null);
    startDrag(loKnob, true, true);
    startDrag(hiKnob, true, false);

    return outer;
  }
}
