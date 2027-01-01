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

import type { ViewModifier } from "../model";
import { hotkeyLabel } from "../hotkeys";
import { chip as buildChip } from "../lib/chip";
import { createKbd } from "../lib/dom";
import { clamp01 } from "../lib/util";

export interface FilterAxisOption {
  id: string;
  label: string;
}

export class ViewModifierView {
  private $el: HTMLElement;
  private _chips = new Map<string, HTMLElement>();
  private _filterAxes: FilterAxisOption[] = [];
  private _filterAxesKey = "";
  private _filterAdd: HTMLElement | null = null;

  /** A chip's × was pressed. */
  onDismiss: ((id: string) => void) | null = null;
  /** A proximity chip's slider moved (live). */
  onProximityInput: ((id: string, percent: number) => void) | null = null;
  /** A filters chip's min/max slider moved (live, 0–1 model units). */
  onFilterRange: ((id: string, range: [number, number]) => void) | null = null;
  /** An audio-feature axis was picked from the add-filter control. */
  onAddFilter: ((axis: string) => void) | null = null;
  /** An external chip's refit toggle flipped. */
  onExternalRefit: ((id: string, checked: boolean) => void) | null = null;
  /** An external chip's label was pressed: toggle showing external tracks. */
  onExternalToggle: ((id: string) => void) | null = null;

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
      const btn = target.closest<HTMLElement>("[data-modifier-dismiss]");
      const id = btn?.closest<HTMLElement>("[data-modifier-id]")?.dataset
        .modifierId;
      if (id) this.onDismiss?.(id);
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
    this.$el.addEventListener("change", (e) => {
      const target = e.target as HTMLElement;
      const axis = target.closest<HTMLSelectElement>(
        "[data-modifier-filter-axis]",
      );
      if (axis) {
        const value = axis.value;
        axis.value = "";
        if (value) this.onAddFilter?.(value);
        return;
      }
      const box = target.closest<HTMLInputElement>("[data-modifier-refit]");
      const id = box?.closest<HTMLElement>("[data-modifier-id]")?.dataset
        .modifierId;
      if (id && box) this.onExternalRefit?.(id, box.checked);
    });
  }

  /** Audio-feature axes offered by the add-filter control. */
  setFilterAxes(axes: FilterAxisOption[]): void {
    this._filterAxes = axes;
  }

  /** Render the stack, reusing each existing chip by id. */
  render(modifiers: ViewModifier[]): void {
    const showAdd = this._filterAxes.length > 0;
    this.$el.classList.toggle("hidden", modifiers.length === 0 && !showAdd);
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
      chip.remove();
      this._chips.delete(id);
    }
    if (showAdd) {
      const add = this._ensureFilterAdd();
      if (add !== cursor) this.$el.insertBefore(add, cursor);
    } else {
      this._filterAdd?.remove();
    }
  }

  /** The permanent add-filter control at the end of the stack. */
  private _ensureFilterAdd(): HTMLElement {
    if (this._filterAdd) {
      this._syncFilterAxes(this._filterAdd);
      return this._filterAdd;
    }
    const control = document.createElement("div");
    control.className = "view-modifier vm-filter-add";
    control.setAttribute("role", "listitem");
    control.dataset.modifierKind = "filter-add";
    const wrap = document.createElement("label");
    wrap.className = "vm-filter-axis";
    const label = document.createElement("span");
    label.className = "vm-label";
    label.textContent = "Filter";
    const select = document.createElement("select");
    select.dataset.modifierFilterAxis = "";
    select.setAttribute("aria-label", "Add a feature-axis filter");
    select.title = "Filter the map by an audio-feature range";
    wrap.append(label, select);
    control.appendChild(wrap);
    this._filterAdd = control;
    this._syncFilterAxes(control);
    return control;
  }

  private _syncFilterAxes(control: HTMLElement): void {
    const key = this._filterAxes.map((a) => `${a.id}:${a.label}`).join("\u0001");
    if (key === this._filterAxesKey) return;
    this._filterAxesKey = key;
    const select = control.querySelector<HTMLSelectElement>(
      "[data-modifier-filter-axis]",
    );
    if (!select) return;
    select.replaceChildren();
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = "Add feature…";
    select.appendChild(placeholder);
    for (const axis of this._filterAxes) {
      const option = document.createElement("option");
      option.value = axis.id;
      option.textContent = axis.label;
      select.appendChild(option);
    }
  }

  private _buildChip(mod: ViewModifier): HTMLElement {
    const chip = document.createElement("div");
    chip.className = "view-modifier";
    chip.setAttribute("role", "listitem");
    chip.dataset.modifierId = mod.id;
    chip.dataset.modifierKind = mod.kind;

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
      // Compact two-handle range control on the chip itself: min and max
      // sliders over the feature axis's 0–100% domain.
      chip.classList.add("vm-filter");
      const wrap = document.createElement("span");
      wrap.className = "vm-filter-range";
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
      wrap.append(min, max);
      chip.appendChild(wrap);
    }
    if (mod.kind === "external") {
      // Only a *shown* external chip has anything to refit; `_updateChip` hides
      // the row while externals are off the map.
      const wrap = document.createElement("label");
      wrap.className = "vm-refit";
      wrap.title = "Refit the layout with external tracks included";
      const box = document.createElement("input");
      box.type = "checkbox";
      box.dataset.modifierRefit = "";
      wrap.appendChild(box);
      const text = document.createElement("span");
      text.textContent = "Refit";
      wrap.appendChild(text);
      const rKey = hotkeyLabel("toggle-external-refit");
      if (rKey) wrap.appendChild(this._hotkey(rKey));
      chip.appendChild(wrap);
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

  /** A `<kbd>` hotkey badge on a chip. */
  private _hotkey(label: string): HTMLElement {
    return createKbd(label, "vm-hotkey");
  }

  private _updateChip(chip: HTMLElement, mod: ViewModifier): void {
    const label = chip.querySelector(".vm-label");
    if (label) label.textContent = mod.label;
    const dismiss = chip.querySelector<HTMLElement>("[data-modifier-dismiss]");
    if (dismiss) dismiss.setAttribute("aria-label", `Dismiss ${mod.label}`);
    const detail = chip.querySelector(".vm-detail") as HTMLElement;
    detail.textContent = mod.detail ?? "";
    detail.hidden = !mod.detail;
    const range = chip.querySelector<HTMLInputElement>("[data-modifier-range]");
    if (range) range.value = String(mod.value ?? 100);
    const min = chip.querySelector<HTMLInputElement>(
      "[data-modifier-filter-min]",
    );
    const max = chip.querySelector<HTMLInputElement>(
      "[data-modifier-filter-max]",
    );
    if (min && max) {
      const [lo, hi] = mod.range ?? [0, 1];
      const loPct = Math.round(clamp01(lo) * 100);
      const hiPct = Math.round(clamp01(hi) * 100);
      min.value = String(loPct);
      max.value = String(hiPct);
      min.title = `Minimum ${mod.label}`;
      max.title = `Maximum ${mod.label}`;
      min.setAttribute("aria-label", `${mod.label} minimum`);
      max.setAttribute("aria-label", `${mod.label} maximum`);
      min.setAttribute("aria-valuetext", `${loPct}%`);
      max.setAttribute("aria-valuetext", `${hiPct}%`);
    }
    const box = chip.querySelector<HTMLInputElement>("[data-modifier-refit]");
    if (box) {
      box.checked = Boolean(mod.checked);
      box.closest<HTMLElement>(".vm-refit")!.hidden = mod.checked === undefined;
    }
  }
}
