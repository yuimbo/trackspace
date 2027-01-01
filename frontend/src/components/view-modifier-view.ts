// ─── ViewModifierView ───────────────────────────────────────
//
// Renders the corner stack of **active view modifiers** as chips. The stack is
// view state read from `model.viewModifiers`; each chip carries a × that dismisses
// it, a `proximity` / `external` chip exposes its control inline so the modifier
// is adjustable without leaving the map, and a `permanent` chip is a view filter
// that is never dismissed.
//
// The view is a dumb surface: it renders what it is given and reports intent
// through callbacks the controller implements. Chips are **diffed by id**, so a live
// slider drag does not rebuild the input under the pointer.

import type { ExclusionEntry, ViewModifier } from "../model";
import { hotkeyLabel } from "../hotkeys";
import { chip as buildChip, chipIcon, type ChipIcon } from "../lib/chip";
import { createKbd } from "../lib/dom";
import {
  NULL_FILTER_GRACE_MS,
  filterAxisDef,
  formatFilterRange,
  formatFilterValue,
  keyIndexAt,
  keyIndicesInRange,
  keyNameAt,
  passesFilterRange,
  type FilterAxisDef,
} from "../lib/filter-axes";
import { clamp01 } from "../lib/util";

const SVG_NS = "http://www.w3.org/2000/svg";
/** Key-wheel ring geometry in its fixed 48×48 viewBox. */
const KEY_RING_SIZE = 48;
const KEY_RING_C = KEY_RING_SIZE / 2;
const KEY_RING_R = 15;
const KEY_RING_TICK_IN = 18.5;
const KEY_RING_TICK_OUT = 21.5;

export interface FilterAxisOption {
  id: string;
  label: string;
  hint?: string;
}

export class ViewModifierView {
  private $el: HTMLElement;
  private _chips = new Map<string, HTMLElement>();
  private _filterAxes: FilterAxisOption[] = [];
  private _filterAxesKey = "";
  private _filterAdd: HTMLElement | null = null;
  private _filterMenu: HTMLElement | null = null;
  private _filterMenuOpen = false;
  /** Latest range per filters chip, read by the circular-ring drag handlers. */
  private _filterRanges = new Map<string, [number, number]>();
  /** Latest mode selection per combined Key chip (for its Major/Minor toggles). */
  private _filterModes = new Map<string, [number, number]>();

  /** A chip's × was pressed. */
  onDismiss: ((id: string) => void) | null = null;
  /** One rule row's × inside a combined exclusions chip was pressed. */
  onDismissEntry: ((id: string, key: string) => void) | null = null;
  /** A proximity chip's slider moved (live). */
  onProximityInput: ((id: string, percent: number) => void) | null = null;
  /** A filters chip's min/max slider moved (live, 0–1 model units). */
  onFilterRange: ((id: string, range: [number, number]) => void) | null = null;
  /** A Major/Minor toggle inside the combined Key chip was pressed. */
  onFilterModes: ((id: string, range: [number, number]) => void) | null = null;
  /** An audio-feature axis was picked from the add-filter list. */
  onAddFilter: ((axis: string) => void) | null = null;
  /** An external chip's label was pressed: toggle showing external tracks. */
  onExternalToggle: ((id: string) => void) | null = null;
  /** Pointer entered or left a chip (used to defer null-filter removal). */
  onChipHover: ((id: string, hovered: boolean) => void) | null = null;

  constructor($el: HTMLElement) {
    this.$el = $el;
    this.$el.addEventListener("click", (e) => {
      const target = e.target as HTMLElement;
      const toggle = target.closest<HTMLElement>("[data-modifier-toggle]");
      if (toggle) {
        const id = toggle.closest<HTMLElement>("[data-modifier-id]")?.dataset
          .modifierId;
        if (id) this.onExternalToggle?.(id);
        return;
      }
      const addBtn = target.closest<HTMLButtonElement>(
        "[data-filter-add-button]",
      );
      if (addBtn) {
        this._setFilterMenuOpen(!this._filterMenuOpen);
        return;
      }
      const addItem = target.closest<HTMLButtonElement>("[data-filter-add-axis]");
      if (addItem) {
        const axis = addItem.dataset.filterAddAxis;
        this._setFilterMenuOpen(false, true);
        if (axis) this.onAddFilter?.(axis);
        return;
      }
      const keyMode = target.closest<HTMLButtonElement>("[data-key-mode]");
      if (keyMode) {
        const id = keyMode.closest<HTMLElement>("[data-modifier-id]")?.dataset
          .modifierId;
        const value = Number(keyMode.dataset.keyMode);
        if (id && Number.isFinite(value)) {
          const current = this._filterModes.get(id) ?? [0, 1];
          const both = current[0] <= 0 && current[1] >= 1;
          // Both active = any mode. With both on, pressing a toggle isolates
          // it; with only one active, pressing either toggle enables both.
          const next: [number, number] = both ? [value, value] : [0, 1];
          this.onFilterModes?.(id, next);
        }
        return;
      }
      const entryBtn = target.closest<HTMLElement>(
        "[data-modifier-dismiss-entry]",
      );
      if (entryBtn) {
        const modifierId = entryBtn.closest<HTMLElement>("[data-modifier-id]")
          ?.dataset.modifierId;
        const key = entryBtn.dataset.modifierDismissEntry ?? "";
        if (modifierId && key) this.onDismissEntry?.(modifierId, key);
        return;
      }
      const btn = target.closest<HTMLElement>("[data-modifier-dismiss]");
      const id = btn?.closest<HTMLElement>("[data-modifier-id]")?.dataset
        .modifierId;
      if (id) this.onDismiss?.(id);
    });
    this.$el.addEventListener("keydown", (e) => {
      if (!this._filterMenuOpen) return;
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        this._setFilterMenuOpen(false, true);
        return;
      }
      const items = [
        ...(this._filterMenu?.querySelectorAll<HTMLButtonElement>(
          "[data-filter-add-axis]",
        ) ?? []),
      ];
      if (!items.length) return;
      const current = items.indexOf(document.activeElement as HTMLButtonElement);
      let next = -1;
      if (e.key === "ArrowDown") {
        next = current < 0 ? 0 : (current + 1) % items.length;
      } else if (e.key === "ArrowUp") {
        next = current < 0 ? items.length - 1 : (current - 1 + items.length) % items.length;
      } else if (e.key === "Home") next = 0;
      else if (e.key === "End") next = items.length - 1;
      if (next >= 0) {
        e.preventDefault();
        e.stopPropagation();
        items[next].focus();
      }
    });
    this.$el.addEventListener("input", (e) => {
      const target = e.target as HTMLElement;
      const filter = target.closest<HTMLInputElement>(
        "[data-modifier-filter-min], [data-modifier-filter-max]",
      );
      if (filter) {
        const chip = filter.closest<HTMLElement>("[data-modifier-id]");
        const id = chip?.dataset.modifierId;
        const min = chip?.querySelector<HTMLInputElement>(
          "[data-modifier-filter-min]",
        );
        const max = chip?.querySelector<HTMLInputElement>(
          "[data-modifier-filter-max]",
        );
        if (id && min && max) {
          // Two-handle range: keep min <= max by pinning the dragged handle
          // against the other one, then clamp to the 0–100% axis domain.
          let lo = Number(min.value);
          let hi = Number(max.value);
          if (filter === min) lo = Math.min(lo, hi);
          else hi = Math.max(hi, lo);
          lo = Math.max(0, Math.min(100, lo));
          hi = Math.max(0, Math.min(100, hi));
          if (filter === min) min.value = String(lo);
          else max.value = String(hi);
          this.onFilterRange?.(id, [lo / 100, hi / 100]);
        }
        return;
      }
      const range = target.closest<HTMLInputElement>("[data-modifier-range]");
      const id = range?.closest<HTMLElement>("[data-modifier-id]")?.dataset
        .modifierId;
      if (id && range) this.onProximityInput?.(id, Number(range.value));
    });
  }

  /** Audio-feature axes offered by the add-filter control. */
  setFilterAxes(axes: FilterAxisOption[]): void {
    this._filterAxes = axes;
  }

  /** Render the stack, reusing each existing chip by id. */
  render(modifiers: ViewModifier[]): void {
    // Snapshot positions before the diff so persistent rows can FLIP-animate
    // from their old slots to their new ones instead of jumping.
    const before = this._capturePositions();
    const showAdd = this._filterAxes.length > 0;
    // Static rows (the search prompt) live in the same list, so it only hides
    // when there is truly nothing to show.
    const hasStatic = this.$el.querySelector("[data-modifier-static]") !== null;
    this.$el.classList.toggle(
      "hidden",
      modifiers.length === 0 && !showAdd && !hasStatic,
    );
    const seen = new Set<string>();
    // Keyed diff: only insert/move a chip when it is not already in its slot, so
    // a re-render during a live slider drag or focused control never detaches it.
    let cursor = this.$el.firstElementChild;
    for (const mod of modifiers) {
      seen.add(mod.id);
      let chip = this._chips.get(mod.id);
      if (!chip) {
        chip = this._buildChip(mod);
        this._chips.set(mod.id, chip);
      }
      this._updateChip(chip, mod);
      if (chip === cursor) {
        cursor = cursor.nextElementSibling;
      } else {
        this.$el.insertBefore(chip, cursor);
      }
    }
    for (const [id, chip] of this._chips) {
      if (seen.has(id)) continue;
      if (chip === cursor) cursor = chip.nextElementSibling;
      this._exitChip(chip);
      this._chips.delete(id);
      this._filterRanges.delete(id);
      this._filterModes.delete(id);
    }
    if (showAdd) {
      const add = this._ensureFilterAdd();
      if (add !== cursor) this.$el.insertBefore(add, cursor);
    } else {
      this._setFilterMenuOpen(false);
      this._filterAdd?.remove();
      this._filterAdd = null;
      this._filterMenu = null;
      this._filterAxesKey = "";
    }
    this._flipFrom(before);
  }

  /** Measure visible direct children before a render's DOM mutations. */
  private _capturePositions(): Map<Element, DOMRect> {
    const map = new Map<Element, DOMRect>();
    for (const child of Array.from(this.$el.children)) {
      const rect = child.getBoundingClientRect();
      if (rect.height > 0 || rect.width > 0) map.set(child, rect);
    }
    return map;
  }

  /** Translate surviving rows from their old Y positions to their new ones. */
  private _flipFrom(before: Map<Element, DOMRect>): void {
    for (const child of Array.from(this.$el.children)) {
      const prev = before.get(child);
      if (!prev) continue;
      const el = child as HTMLElement;
      if (typeof el.animate !== "function") continue;
      const next = el.getBoundingClientRect();
      const dy = prev.top - next.top;
      if (Math.abs(dy) < 0.5) continue;
      el.animate(
        [
          { transform: `translateY(${dy}px)` },
          { transform: "translateY(0)" },
        ],
        { duration: 180, easing: "cubic-bezier(0.2, 0, 0, 1)" },
      );
    }
  }

  /**
   * Remove a chip, leaving a short fixed-position ghost so a visible row fades
   * away while the remaining rows slide into its slot.
   */
  private _exitChip(chip: HTMLElement): void {
    const rect = chip.getBoundingClientRect();
    if (
      rect.height > 0 &&
      typeof chip.animate === "function" &&
      document.body.contains(this.$el)
    ) {
      const opacity = Number(getComputedStyle(chip).opacity);
      if (opacity > 0.02) {
        const ghost = chip.cloneNode(true) as HTMLElement;
        ghost.classList.remove("vm-null-fading");
        ghost.classList.add("vm-leaving");
        ghost.removeAttribute("data-modifier-id");
        ghost.setAttribute("aria-hidden", "true");
        ghost.style.position = "fixed";
        ghost.style.left = `${rect.left}px`;
        ghost.style.top = `${rect.top}px`;
        ghost.style.width = `${rect.width}px`;
        ghost.style.height = `${rect.height}px`;
        ghost.style.margin = "0";
        ghost.style.pointerEvents = "none";
        ghost.style.zIndex = "4";
        ghost.style.opacity = String(opacity);
        document.body.appendChild(ghost);
        const anim = ghost.animate(
          [
            { opacity, transform: "translateY(0) scale(1)" },
            { opacity: 0, transform: "translateY(-4px) scale(0.98)" },
          ],
          { duration: 180, easing: "ease-out", fill: "forwards" },
        );
        const remove = () => ghost.remove();
        if (anim.finished) void anim.finished.then(remove, remove);
        else window.setTimeout(remove, 200);
      }
    }
    chip.remove();
  }

  private _onDocPointerDown = (e: PointerEvent): void => {
    if (!this._filterMenuOpen) return;
    const target = e.target as Node | null;
    if (target && this._filterAdd?.contains(target)) return;
    this._setFilterMenuOpen(false);
  };

  private _setFilterMenuOpen(open: boolean, refocusButton = false): void {
    if (!this._filterAdd || !this._filterMenu) return;
    if (this._filterMenuOpen === open) return;
    this._filterMenuOpen = open;
    this._filterMenu.hidden = !open;
    this._filterAdd.classList.toggle("open", open);
    const button = this._filterAdd.querySelector<HTMLButtonElement>(
      "[data-filter-add-button]",
    );
    button?.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) {
      document.addEventListener("pointerdown", this._onDocPointerDown);
      this._filterMenu
        .querySelector<HTMLButtonElement>("[data-filter-add-axis]")
        ?.focus();
    } else {
      document.removeEventListener("pointerdown", this._onDocPointerDown);
      if (refocusButton) button?.focus();
    }
  }

  /** The permanent add-filter "+" button and its popup list of filter types. */
  private _ensureFilterAdd(): HTMLElement {
    if (this._filterAdd) {
      this._syncFilterAxes(this._filterAdd);
      return this._filterAdd;
    }
    const control = document.createElement("div");
    control.className = "vm-filter-add";
    control.setAttribute("role", "listitem");
    control.dataset.modifierKind = "filter-add";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "vm-add-filter";
    button.dataset.filterAddButton = "";
    button.textContent = "+";
    button.title = "Add a filter";
    button.setAttribute("aria-label", "Add a filter");
    button.setAttribute("aria-haspopup", "menu");
    button.setAttribute("aria-expanded", "false");
    const menu = document.createElement("div");
    menu.className = "vm-filter-menu";
    menu.dataset.filterMenu = "";
    menu.hidden = true;
    menu.setAttribute("role", "menu");
    menu.setAttribute("aria-label", "Add filter");
    control.append(button, menu);
    this._filterAdd = control;
    this._filterMenu = menu;
    this._filterAxesKey = "";
    this._syncFilterAxes(control);
    return control;
  }

  private _syncFilterAxes(_control: HTMLElement): void {
    const key = this._filterAxes
      .map((a) => `${a.id}:${a.label}:${a.hint ?? ""}`)
      .join("\u0001");
    if (key === this._filterAxesKey) return;
    this._filterAxesKey = key;
    const menu = this._filterMenu;
    if (!menu) return;
    menu.replaceChildren();
    const title = document.createElement("div");
    title.className = "vm-filter-menu-title";
    title.textContent = "Add filter";
    menu.appendChild(title);
    for (const axis of this._filterAxes) {
      const item = document.createElement("button");
      item.type = "button";
      item.className = "vm-filter-menu-item";
      item.dataset.filterAddAxis = axis.id;
      item.setAttribute("role", "menuitem");
      const iconWrap = document.createElement("span");
      iconWrap.className = "vm-filter-menu-icon";
      const iconKind = this._filterIconKind(axis.id);
      if (iconKind) iconWrap.appendChild(chipIcon(iconKind));
      const text = document.createElement("span");
      text.className = "vm-filter-menu-text";
      const label = document.createElement("span");
      label.className = "vm-filter-menu-label";
      label.textContent = axis.label;
      text.appendChild(label);
      if (axis.hint) {
        const hint = document.createElement("span");
        hint.className = "vm-filter-menu-hint";
        hint.textContent = axis.hint;
        text.appendChild(hint);
      }
      item.append(iconWrap, text);
      menu.appendChild(item);
    }
  }

  private _buildChip(mod: ViewModifier): HTMLElement {
    const chip = document.createElement("div");
    chip.className = "view-modifier";
    chip.setAttribute("role", "listitem");
    chip.dataset.modifierId = mod.id;
    chip.dataset.modifierKind = mod.kind;
    chip.addEventListener("pointerenter", () =>
      this.onChipHover?.(mod.id, true),
    );
    chip.addEventListener("pointerleave", () =>
      this.onChipHover?.(mod.id, false),
    );

    if (mod.entries?.length) {
      chip.classList.add("vm-exclusions");
      this._renderExclusionEntries(chip, mod.entries);
      return chip;
    }

    const label = document.createElement("span");
    label.className = "vm-label";

    if (mod.rule) {
      // An exclusions chip names the rule it filtered with: a coloured rule chip
      // in place of the plain label, prefixed by the action glyph (◉ solo /
      // ⊘ excluded), whose hover title says which action it is.
      const glyph = document.createElement("span");
      glyph.className = "vm-mark";
      glyph.textContent = mod.glyph ?? "";
      glyph.title = mod.label;
      chip.appendChild(glyph);
      chip.appendChild(buildChip(mod.rule));
    } else if (mod.kind === "external") {
      // The permanent external chip: the label is the control (V toggles it), and
      // the refit checkbox sits on its own line below it (R).
      chip.classList.add("vm-external");
      const toggle = document.createElement("button");
      toggle.type = "button";
      toggle.className = "vm-toggle";
      toggle.dataset.modifierToggle = "";
      toggle.title = "Show or hide external-root tracks";
      toggle.appendChild(label);
      const vKey = hotkeyLabel("toggle-external");
      if (vKey) toggle.appendChild(this._hotkey(vKey));
      chip.appendChild(toggle);
    } else {
      chip.appendChild(label);
    }

    const detail = document.createElement("span");
    detail.className = "vm-detail";
    chip.appendChild(detail);

    if (mod.kind === "proximity") {
      const range = document.createElement("input");
      range.type = "range";
      range.min = "0";
      range.max = "100";
      range.step = "1";
      range.className = "vm-range";
      range.dataset.modifierRange = "";
      const proxKey = hotkeyLabel("adjust-proximity");
      range.title = proxKey
        ? `Neighbourhood size: keep the closest (or furthest) tracks (${proxKey})`
        : "Neighbourhood size: keep the closest (or furthest) tracks";
      range.setAttribute("aria-label", "Neighbourhood size");
      chip.appendChild(range);
    }
    if (mod.kind === "filters") {
      const def = filterAxisDef(mod.axis);
      const kind = def?.kind ?? "range";
      chip.classList.add("vm-filter", `vm-filter-kind-${kind}`);
      if (mod.axis) chip.dataset.filterAxis = mod.axis;
      const icon = this._buildFilterIcon(mod.axis, mod.range);
      if (icon) chip.appendChild(icon);
      if (kind === "circular") {
        chip.appendChild(this._buildKeyRing(mod.id));
      } else {
        chip.appendChild(this._buildRangeControl(mod.id));
      }
    }

    if (!mod.permanent) {
      const dismiss = document.createElement("button");
      dismiss.type = "button";
      dismiss.className = "vm-dismiss";
      dismiss.dataset.modifierDismiss = "";
      dismiss.title = "Clear this view modifier (Esc clears the newest)";
      dismiss.setAttribute("aria-label", `Dismiss ${mod.label}`);
      dismiss.textContent = "×";
      chip.appendChild(dismiss);
    }
    return chip;
  }

  /** Glyph for each filter axis (same icons the inspector/hover cards use). */
  private _filterIconKind(
    axis: string | undefined,
    range?: [number, number],
  ): ChipIcon | null {
    switch (axis) {
      case "tempo":
        return "tempo";
      case "key": {
        const turns = range ? range[0] : 0.5;
        return { kind: "key", key: keyNameAt(turns) };
      }
      case "energy":
        return "energy";
      case "danceability":
        return "danceability";
      default:
        return null;
    }
  }

  private _buildFilterIcon(
    axis: string | undefined,
    range?: [number, number],
  ): HTMLElement | null {
    const kind = this._filterIconKind(axis, range);
    if (!kind) return null;
    const box = document.createElement("span");
    box.className = "vm-icon";
    box.appendChild(chipIcon(kind));
    return box;
  }

  private _syncFilterIcon(
    chip: HTMLElement,
    axis: string | undefined,
    range: [number, number],
  ): void {
    if (axis !== "key") return;
    const box = chip.querySelector<HTMLElement>(".vm-icon");
    if (!box) return;
    const name = keyNameAt(range[0]);
    if (box.dataset.keyName === name) return;
    box.dataset.keyName = name;
    box.replaceChildren(chipIcon({ kind: "key", key: name }));
  }

  /** Dual-thumb linear range control; value readouts sit above each handle. */
  private _buildRangeControl(id: string): HTMLElement {
    const wrap = document.createElement("span");
    wrap.className = "vm-filter-range";
    const values = document.createElement("span");
    values.className = "vm-filter-values";
    values.setAttribute("aria-hidden", "true");
    const loValue = document.createElement("span");
    loValue.className = "vm-filter-value";
    loValue.dataset.filterValueLo = "";
    const hiValue = document.createElement("span");
    hiValue.className = "vm-filter-value";
    hiValue.dataset.filterValueHi = "";
    values.append(loValue, hiValue);

    const sliderWrap = document.createElement("span");
    sliderWrap.className = "vm-filter-slider-wrap";
    const track = document.createElement("span");
    track.className = "vm-filter-track";
    track.setAttribute("aria-hidden", "true");
    const fill = document.createElement("span");
    fill.className = "vm-filter-fill";
    track.appendChild(fill);
    const min = document.createElement("input");
    min.type = "range";
    min.min = "0";
    min.max = "100";
    min.step = "1";
    min.className = "vm-range vm-filter-slider";
    min.dataset.modifierFilterMin = "";
    const max = document.createElement("input");
    max.type = "range";
    max.min = "0";
    max.max = "100";
    max.step = "1";
    max.className = "vm-range vm-filter-slider";
    max.dataset.modifierFilterMax = "";
    sliderWrap.append(track, min, max);
    wrap.append(values, sliderWrap);

    // Drag the filled middle band to translate the whole range at once.
    let drag: {
      pointerId: number;
      startX: number;
      width: number;
      range: [number, number];
    } | null = null;
    sliderWrap.addEventListener("pointerdown", (e) => {
      const target = e.target as Element | null;
      if (target?.closest("input[type=range]")) return;
      const current = this._filterRanges.get(id);
      if (!current) return;
      const rect = sliderWrap.getBoundingClientRect();
      if (!(rect.width > 0)) return;
      const pct = ((e.clientX - rect.left) / rect.width) * 100;
      const lo = Math.min(current[0], current[1]);
      const hi = Math.max(current[0], current[1]);
      const loPct = lo * 100;
      const hiPct = hi * 100;
      if (pct < loPct || pct > hiPct) return;
      drag = {
        pointerId: e.pointerId,
        startX: e.clientX,
        width: rect.width,
        range: [lo, hi],
      };
      wrap.classList.add("dragging");
      try {
        sliderWrap.setPointerCapture?.(e.pointerId);
      } catch {
        /* synthetic/unsupported pointer capture: the drag still tracks moves */
      }
      e.preventDefault();
    });
    sliderWrap.addEventListener("pointermove", (e) => {
      if (!drag || e.pointerId !== drag.pointerId) return;
      const width = drag.range[1] - drag.range[0];
      const delta = (e.clientX - drag.startX) / drag.width;
      let lo = clamp01(drag.range[0] + delta);
      if (lo + width > 1) lo = 1 - width;
      if (lo < 0) lo = 0;
      this.onFilterRange?.(id, [lo, lo + width]);
    });
    const endDrag = (e: PointerEvent) => {
      if (drag?.pointerId !== e.pointerId) return;
      drag = null;
      wrap.classList.remove("dragging");
      try {
        if (sliderWrap.hasPointerCapture?.(e.pointerId)) {
          sliderWrap.releasePointerCapture(e.pointerId);
        }
      } catch {
        /* ignore */
      }
    };
    sliderWrap.addEventListener("pointerup", endDrag);
    sliderWrap.addEventListener("pointercancel", endDrag);
    sliderWrap.addEventListener("lostpointercapture", () => {
      drag = null;
      wrap.classList.remove("dragging");
    });
    return wrap;
  }

  /** Circular-of-fifths range ring for the Key axis, with readout above it. */
  private _buildKeyRing(id: string): HTMLElement {
    const wrap = document.createElement("span");
    wrap.className = "vm-key-control";
    const readout = document.createElement("span");
    readout.className = "vm-filter-readout";
    readout.dataset.filterReadout = "";
    readout.setAttribute("aria-hidden", "true");
    wrap.appendChild(readout);
    const body = document.createElement("span");
    body.className = "vm-key-body";
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", `0 0 ${KEY_RING_SIZE} ${KEY_RING_SIZE}`);
    svg.setAttribute("class", "vm-key-ring");
    svg.setAttribute("role", "group");
    svg.setAttribute("aria-label", "Key range on the circle of fifths");
    const title = document.createElementNS(SVG_NS, "title");
    title.textContent =
      "Drag the handles around the circle of fifths to choose keys";
    svg.appendChild(title);

    const track = document.createElementNS(SVG_NS, "circle");
    track.setAttribute("cx", String(KEY_RING_C));
    track.setAttribute("cy", String(KEY_RING_C));
    track.setAttribute("r", String(KEY_RING_R));
    track.setAttribute("class", "vm-key-track");
    svg.appendChild(track);

    const arc = document.createElementNS(SVG_NS, "path");
    arc.setAttribute("class", "vm-key-arc");
    svg.appendChild(arc);
    // Wider invisible stroke so the selected arc itself is easy to grab and drag.
    const arcHit = document.createElementNS(SVG_NS, "path");
    arcHit.setAttribute("class", "vm-key-arc-hit");
    svg.appendChild(arcHit);

    for (let i = 0; i < 12; i++) {
      const { x1, y1, x2, y2 } = this._keyTick(i);
      const tick = document.createElementNS(SVG_NS, "line");
      tick.setAttribute("x1", String(x1));
      tick.setAttribute("y1", String(y1));
      tick.setAttribute("x2", String(x2));
      tick.setAttribute("y2", String(y2));
      tick.setAttribute("class", "vm-key-tick");
      tick.dataset.keyTick = String(i);
      svg.appendChild(tick);
    }

    for (const which of ["lo", "hi"] as const) {
      const handle = document.createElementNS(SVG_NS, "circle");
      handle.setAttribute("class", "vm-key-handle");
      handle.dataset.keyHandle = which;
      handle.setAttribute("r", "4.4");
      handle.setAttribute("tabindex", "0");
      handle.setAttribute("role", "slider");
      handle.setAttribute(
        "aria-label",
        which === "lo" ? "Key range start" : "Key range end",
      );
      handle.setAttribute("aria-valuemin", "0");
      handle.setAttribute("aria-valuemax", "11");
      svg.appendChild(handle);
    }

    type KeyDrag =
      | { pointerId: number; mode: "handle"; which: "lo" | "hi" }
      | {
          pointerId: number;
          mode: "rotate";
          startRange: [number, number];
          lastAngle: number;
          turned: number;
          lastSteps: number;
        };
    let drag: KeyDrag | null = null;
    const handleAt = (target: EventTarget | null): "lo" | "hi" | null => {
      const el = target as Element | null;
      const handle = el?.closest?.("[data-key-handle]") as HTMLElement | null;
      const which = handle?.dataset.keyHandle;
      return which === "lo" || which === "hi" ? which : null;
    };
    const emit = (which: "lo" | "hi", idx: number): void => {
      const range = this._filterRanges.get(id);
      if (!range) return;
      const loIdx = keyIndexAt(range[0]);
      const hiIdx = keyIndexAt(range[1]);
      const next: [number, number] =
        which === "lo" ? [idx / 12, hiIdx / 12] : [loIdx / 12, idx / 12];
      this.onFilterRange?.(id, next);
    };
    const angleFromPointer = (e: PointerEvent): number => {
      const rect = svg.getBoundingClientRect();
      const dx = e.clientX - (rect.left + rect.width / 2);
      const dy = e.clientY - (rect.top + rect.height / 2);
      return Math.atan2(dy, dx);
    };
    const turnsFromPointer = (e: PointerEvent): number => {
      const angle = angleFromPointer(e);
      return ((((angle + 1.5 * Math.PI) / (2 * Math.PI)) % 1) + 1) % 1;
    };
    const inSelectedArc = (
      turns: number,
      range: [number, number],
    ): boolean => {
      const lo = ((range[0] % 1) + 1) % 1;
      const hi = ((range[1] % 1) + 1) % 1;
      return lo <= hi ? turns >= lo && turns <= hi : turns >= lo || turns <= hi;
    };
    svg.addEventListener("pointerdown", (e) => {
      const range = this._filterRanges.get(id);
      if (!range) return;
      const target = e.target as Element | null;
      const onArc = Boolean(
        target?.closest?.(".vm-key-arc, .vm-key-arc-hit"),
      );
      let which = handleAt(e.target);
      const angle = angleFromPointer(e);
      const rotate = onArc || (!which && inSelectedArc(
        ((((angle + 1.5 * Math.PI) / (2 * Math.PI)) % 1) + 1) % 1,
        range,
      ));
      if (rotate) {
        drag = {
          pointerId: e.pointerId,
          mode: "rotate",
          startRange: [range[0], range[1]],
          lastAngle: angle,
          turned: 0,
          lastSteps: 0,
        };
      } else {
        if (!which) {
          const idx = keyIndexAt(turnsFromPointer(e));
          const loIdx = keyIndexAt(range[0]);
          const hiIdx = keyIndexAt(range[1]);
          const dist = (a: number, b: number) => {
            const d = Math.abs(a - b) % 12;
            return Math.min(d, 12 - d);
          };
          which = dist(idx, loIdx) <= dist(idx, hiIdx) ? "lo" : "hi";
        }
        drag = { pointerId: e.pointerId, mode: "handle", which };
      }
      svg.classList.add("dragging");
      try {
        svg.setPointerCapture?.(e.pointerId);
      } catch {
        /* synthetic/unsupported pointer capture: the drag still tracks moves */
      }
      e.preventDefault();
    });
    svg.addEventListener("pointermove", (e) => {
      if (!drag || e.pointerId !== drag.pointerId) return;
      if (drag.mode === "rotate") {
        const angle = angleFromPointer(e);
        let diff = angle - drag.lastAngle;
        if (diff > Math.PI) diff -= 2 * Math.PI;
        else if (diff < -Math.PI) diff += 2 * Math.PI;
        drag.turned += diff;
        drag.lastAngle = angle;
        const steps = Math.round((drag.turned / (2 * Math.PI)) * 12);
        if (steps === drag.lastSteps) return;
        drag.lastSteps = steps;
        const loIdx = keyIndexAt(drag.startRange[0]);
        const hiIdx = keyIndexAt(drag.startRange[1]);
        const nextLo = (((loIdx + steps) % 12) + 12) % 12;
        const nextHi = (((hiIdx + steps) % 12) + 12) % 12;
        this.onFilterRange?.(id, [nextLo / 12, nextHi / 12]);
        return;
      }
      const idx = keyIndexAt(turnsFromPointer(e));
      const range = this._filterRanges.get(id);
      if (!range) return;
      const cur =
        drag.which === "lo" ? keyIndexAt(range[0]) : keyIndexAt(range[1]);
      if (idx === cur) return;
      emit(drag.which, idx);
    });
    const endDrag = (e: PointerEvent) => {
      if (drag?.pointerId !== e.pointerId) return;
      drag = null;
      svg.classList.remove("dragging");
      try {
        if (svg.hasPointerCapture?.(e.pointerId)) {
          svg.releasePointerCapture(e.pointerId);
        }
      } catch {
        /* ignore */
      }
    };
    svg.addEventListener("pointerup", endDrag);
    svg.addEventListener("pointercancel", endDrag);
    svg.addEventListener("lostpointercapture", () => {
      drag = null;
      svg.classList.remove("dragging");
    });
    svg.addEventListener("keydown", (e) => {
      const which = handleAt(e.target);
      if (!which) return;
      let step = 0;
      if (e.key === "ArrowRight" || e.key === "ArrowUp") step = 1;
      else if (e.key === "ArrowLeft" || e.key === "ArrowDown") step = -1;
      else return;
      e.preventDefault();
      e.stopPropagation();
      const range = this._filterRanges.get(id);
      if (!range) return;
      const loIdx = keyIndexAt(range[0]);
      const hiIdx = keyIndexAt(range[1]);
      const cur = which === "lo" ? loIdx : hiIdx;
      emit(which, (cur + step + 12) % 12);
    });
    const modes = document.createElement("span");
    modes.className = "vm-key-modes";
    modes.setAttribute("role", "group");
    modes.setAttribute("aria-label", "Key mode");
    for (const opt of [
      { value: 1, label: "Major" },
      { value: 0, label: "Minor" },
    ]) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "vm-key-mode";
      btn.dataset.keyMode = String(opt.value);
      btn.textContent = opt.label;
      btn.title = `Keep only ${opt.label.toLowerCase()} keys`;
      btn.setAttribute("aria-pressed", "false");
      modes.appendChild(btn);
    }
    body.append(svg, modes);
    wrap.appendChild(body);
    return wrap;
  }

  private _keyRingAngle(index: number): number {
    return 2 * Math.PI * (index / 12) - 1.5 * Math.PI;
  }

  private _keyRingPoint(index: number, radius = KEY_RING_R) {
    const a = this._keyRingAngle(index);
    return {
      x: KEY_RING_C + radius * Math.cos(a),
      y: KEY_RING_C + radius * Math.sin(a),
    };
  }

  private _keyTick(index: number) {
    const inner = this._keyRingPoint(index, KEY_RING_TICK_IN);
    const outer = this._keyRingPoint(index, KEY_RING_TICK_OUT);
    return { x1: inner.x, y1: inner.y, x2: outer.x, y2: outer.y };
  }

  private _updateKeyRing(svg: SVGSVGElement, range: [number, number]): void {
    const loIdx = keyIndexAt(range[0]);
    const hiIdx = keyIndexAt(range[1]);
    const selected = new Set(keyIndicesInRange(range));
    for (const tick of svg.querySelectorAll<SVGLineElement>(
      "[data-key-tick]",
    )) {
      const idx = Number(tick.dataset.keyTick);
      tick.classList.toggle("selected", selected.has(idx));
    }
    const arcs = svg.querySelectorAll<SVGPathElement>(
      ".vm-key-arc, .vm-key-arc-hit",
    );
    if (arcs.length) {
      const steps = (hiIdx - loIdx + 12) % 12;
      let d = "";
      if (steps !== 0) {
        const start = this._keyRingPoint(loIdx);
        const span = (steps / 12) * 2 * Math.PI;
        const a = this._keyRingAngle(loIdx) + span;
        const end = {
          x: KEY_RING_C + KEY_RING_R * Math.cos(a),
          y: KEY_RING_C + KEY_RING_R * Math.sin(a),
        };
        const large = span > Math.PI ? 1 : 0;
        d = `M${start.x.toFixed(2)} ${start.y.toFixed(2)}A${KEY_RING_R} ${KEY_RING_R} 0 ${large} 1 ${end.x.toFixed(2)} ${end.y.toFixed(2)}`;
      }
      for (const arc of arcs) arc.setAttribute("d", d);
    }
    for (const handle of svg.querySelectorAll<SVGCircleElement>(
      "[data-key-handle]",
    )) {
      const which = handle.dataset.keyHandle === "hi" ? "hi" : "lo";
      const idx = which === "lo" ? loIdx : hiIdx;
      const pt = this._keyRingPoint(idx);
      handle.setAttribute("cx", pt.x.toFixed(2));
      handle.setAttribute("cy", pt.y.toFixed(2));
      handle.setAttribute("aria-valuenow", String(idx));
      const name = keyNameAt(idx / 12);
      handle.setAttribute("aria-valuetext", name);
      handle.setAttribute(
        "title",
        `${which === "lo" ? "Start" : "End"} key: ${name}`,
      );
    }
    const readoutText = formatFilterRange("key", range);
    const aria = `Key range: ${readoutText}`;
    const title = svg.querySelector("title");
    if (title) title.textContent = aria;
    svg.setAttribute("aria-label", aria);
    const readout = svg
      .closest(".vm-key-control")
      ?.querySelector<HTMLElement>("[data-filter-readout]");
    if (readout) readout.textContent = readoutText;
  }

  /** A `<kbd>` hotkey badge on a chip. */
  private _hotkey(label: string): HTMLElement {
    return createKbd(label, "vm-hotkey");
  }

  private _updateRangeControl(
    chip: HTMLElement,
    mod: ViewModifier,
    range: [number, number],
  ): void {
    const min = chip.querySelector<HTMLInputElement>(
      "[data-modifier-filter-min]",
    );
    const max = chip.querySelector<HTMLInputElement>(
      "[data-modifier-filter-max]",
    );
    if (!min || !max) return;
    const [lo, hi] = [clamp01(range[0]), clamp01(range[1])];
    const loPct = Math.round(lo * 100);
    const hiPct = Math.round(hi * 100);
    min.value = String(loPct);
    max.value = String(hiPct);
    const axis = mod.axis;
    const loText = axis ? formatFilterValue(axis, lo) : `${loPct}%`;
    const hiText = axis ? formatFilterValue(axis, hi) : `${hiPct}%`;
    const loValue = chip.querySelector<HTMLElement>("[data-filter-value-lo]");
    const hiValue = chip.querySelector<HTMLElement>("[data-filter-value-hi]");
    if (loValue) {
      loValue.textContent = loText;
      loValue.style.left = `${loPct}%`;
    }
    if (hiValue) {
      hiValue.textContent = hiText;
      hiValue.style.left = `${hiPct}%`;
    }
    min.title = axis
      ? `Minimum ${mod.label} (${loText})`
      : `Minimum ${mod.label}`;
    max.title = axis
      ? `Maximum ${mod.label} (${hiText})`
      : `Maximum ${mod.label}`;
    min.setAttribute("aria-label", `${mod.label} minimum`);
    max.setAttribute("aria-label", `${mod.label} maximum`);
    min.setAttribute("aria-valuetext", loText);
    max.setAttribute("aria-valuetext", hiText);
    const fill = chip.querySelector<HTMLElement>(".vm-filter-fill");
    if (fill) {
      const a = Math.min(loPct, hiPct);
      const b = Math.max(loPct, hiPct);
      fill.style.left = `${a}%`;
      fill.style.width = `${Math.max(0, b - a)}%`;
    }
  }

  /** Render the stacked rule rows of one combined exclusions chip. */
  private _renderExclusionEntries(
    chip: HTMLElement,
    entries: ExclusionEntry[],
  ): void {
    const existing = chip.querySelector<HTMLElement>("[data-vm-entries]");
    const stack = existing ?? document.createElement("div");
    stack.className = "vm-exclusions-stack";
    stack.dataset.vmEntries = "";
    stack.replaceChildren();
    for (const entry of entries) {
      const row = document.createElement("div");
      row.className = "vm-exclusion-entry";
      row.dataset.exclusionEntry = entry.key;
      const glyph = document.createElement("span");
      glyph.className = "vm-mark";
      if (entry.glyph === "⊘") glyph.classList.add("vm-mark-not");
      // NOT rules read as exclusion (red), AND/solo rules stay neutral.
      glyph.textContent = entry.glyph;
      glyph.title = entry.label;
      row.appendChild(glyph);
      if (entry.rule) {
        row.appendChild(buildChip(entry.rule));
      } else {
        const label = document.createElement("span");
        label.className = "vm-label";
        label.textContent = entry.label;
        row.appendChild(label);
      }
      const detail = document.createElement("span");
      detail.className = "vm-detail";
      detail.textContent = entry.detail ?? "";
      detail.hidden = !entry.detail;
      row.appendChild(detail);
      const dismiss = document.createElement("button");
      dismiss.type = "button";
      dismiss.className = "vm-dismiss";
      dismiss.dataset.modifierDismissEntry = entry.key;
      dismiss.title = `Remove this filter (${entry.label})`;
      dismiss.setAttribute(
        "aria-label",
        `Remove ${entry.label}: ${entry.rule?.value ?? entry.label}`,
      );
      dismiss.textContent = "×";
      row.appendChild(dismiss);
      stack.appendChild(row);
    }
    if (!existing) chip.replaceChildren(stack);
  }

  private _updateChip(chip: HTMLElement, mod: ViewModifier): void {
    if (mod.fading) {
      chip.style.setProperty("--vm-fade-ms", `${NULL_FILTER_GRACE_MS}ms`);
    } else {
      chip.style.removeProperty("--vm-fade-ms");
    }
    chip.classList.toggle("vm-null-fading", Boolean(mod.fading));
    if (mod.entries?.length) {
      if (chip.querySelector("[data-vm-entries]")) {
        this._renderExclusionEntries(chip, mod.entries);
      }
      return;
    }
    const label = chip.querySelector(".vm-label");
    if (label) label.textContent = mod.label;
    const dismiss = chip.querySelector<HTMLElement>("[data-modifier-dismiss]");
    if (dismiss) dismiss.setAttribute("aria-label", `Dismiss ${mod.label}`);
    const detail = chip.querySelector(".vm-detail") as HTMLElement | null;
    const filterDef =
      mod.kind === "filters" ? filterAxisDef(mod.axis) : undefined;
    if (detail) {
      detail.textContent = mod.detail ?? "";
      // Filter controls own their effective readout (above the handles / toggle),
      // so the side summary is only used by non-filter chips or unknown axes.
      detail.hidden = !mod.detail || Boolean(filterDef);
    }
    const range = chip.querySelector<HTMLInputElement>("[data-modifier-range]");
    if (range) range.value = String(mod.value ?? 100);
    if (mod.kind === "filters") {
      const filterRange = mod.range ?? [0, 1];
      this._filterRanges.set(mod.id, filterRange);
      const def = filterAxisDef(mod.axis);
      const kind = def?.kind ?? "range";
      this._syncFilterIcon(chip, mod.axis, filterRange);
      if (kind === "circular") {
        const modeRange = mod.modeRange ?? [0, 1];
        this._filterModes.set(mod.id, modeRange);
        const svg = chip.querySelector<SVGSVGElement>(".vm-key-ring");
        if (svg) this._updateKeyRing(svg, filterRange);
        for (const btn of chip.querySelectorAll<HTMLButtonElement>(
          "[data-key-mode]",
        )) {
          const value = Number(btn.dataset.keyMode);
          const on = passesFilterRange("mode", modeRange, value);
          btn.classList.toggle("active", on);
          btn.setAttribute("aria-pressed", on ? "true" : "false");
        }
      } else {
        this._updateRangeControl(chip, mod, filterRange);
      }
    }
  }
}
