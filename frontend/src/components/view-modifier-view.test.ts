import { afterEach, describe, expect, it, vi } from "vitest";
import type { ViewModifier } from "../model";
import { ViewModifierView } from "./view-modifier-view";

const D_ATTR_MIN = "[data-modifier-filter-min]";
const D_ATTR_MAX = "[data-modifier-filter-max]";

function makeView(): { view: ViewModifierView; el: HTMLElement } {
  const el = document.createElement("div");
  el.className = "view-modifiers hidden";
  document.body.appendChild(el);
  return { view: new ViewModifierView(el), el };
}

function mod(over: Partial<ViewModifier> = {}): ViewModifier {
  return { id: "vm-1", kind: "search", label: "techno", ...over };
}

afterEach(() => {
  document.body.innerHTML = "";
});

describe("ViewModifierView", () => {
  it("renders one chip per modifier with its label", () => {
    const { view, el } = makeView();
    view.render([mod(), mod({ id: "vm-2", kind: "scope", label: "Camelot" })]);
    const chips = el.querySelectorAll<HTMLElement>(".view-modifier");
    expect(chips).toHaveLength(2);
    expect(chips[0].querySelector(".vm-label")?.textContent).toBe("techno");
    expect(chips[1].querySelector(".vm-label")?.textContent).toBe("Camelot");
    expect(el.classList.contains("hidden")).toBe(false);
  });

  it("hides the stack when there are no modifiers", () => {
    const { view, el } = makeView();
    view.render([mod()]);
    view.render([]);
    expect(el.classList.contains("hidden")).toBe(true);
    expect(el.querySelectorAll(".view-modifier")).toHaveLength(0);
  });

  it("shows a + add-filter button even with no active filters", () => {
    const { view, el } = makeView();
    view.setFilterAxes([
      { id: "energy", label: "Energy", hint: "Energy (0–1)" },
      { id: "tempo", label: "Tempo", hint: "Tempo in BPM" },
    ]);
    view.render([]);
    expect(el.classList.contains("hidden")).toBe(false);
    const picker = el.querySelector<HTMLElement>(".vm-filter-add")!;
    const button = picker.querySelector<HTMLButtonElement>(".vm-add-filter")!;
    expect(button.textContent).toBe("+");
    expect(button.getAttribute("aria-label")).toBe("Add a filter");
    expect(button.getAttribute("aria-expanded")).toBe("false");
    expect(picker.querySelector(".vm-dismiss")).toBeNull();
    const menu = picker.querySelector<HTMLElement>(".vm-filter-menu")!;
    expect(menu.hidden).toBe(true);
    expect(
      [...menu.querySelectorAll("[data-filter-add-axis]")].map((b) =>
        b.querySelector(".vm-filter-menu-label")?.textContent,
      ),
    ).toEqual(["Energy", "Tempo"]);
  });

  it("opens the filter list from + and reports the picked axis", () => {
    const { view, el } = makeView();
    const onAddFilter = vi.fn();
    view.onAddFilter = onAddFilter;
    view.setFilterAxes([
      { id: "energy", label: "Energy", hint: "Energy (0–1)" },
      { id: "tempo", label: "Tempo", hint: "Tempo in BPM" },
    ]);
    view.render([]);
    const picker = el.querySelector<HTMLElement>(".vm-filter-add")!;
    const button = picker.querySelector<HTMLButtonElement>(".vm-add-filter")!;
    const menu = picker.querySelector<HTMLElement>(".vm-filter-menu")!;
    button.click();
    expect(menu.hidden).toBe(false);
    expect(button.getAttribute("aria-expanded")).toBe("true");
    expect(document.activeElement).toBe(
      menu.querySelector<HTMLButtonElement>('[data-filter-add-axis="energy"]'),
    );

    menu.querySelector<HTMLButtonElement>('[data-filter-add-axis="tempo"]')!.click();
    expect(onAddFilter).toHaveBeenCalledWith("tempo");
    expect(menu.hidden).toBe(true);
    expect(button.getAttribute("aria-expanded")).toBe("false");
    expect(document.activeElement).toBe(button);
  });

  it("closes the filter list on Escape and outside pointerdown", () => {
    const { view, el } = makeView();
    view.setFilterAxes([{ id: "energy", label: "Energy" }]);
    view.render([]);
    const picker = el.querySelector<HTMLElement>(".vm-filter-add")!;
    const button = picker.querySelector<HTMLButtonElement>(".vm-add-filter")!;
    const menu = picker.querySelector<HTMLElement>(".vm-filter-menu")!;

    button.click();
    expect(menu.hidden).toBe(false);
    menu.querySelector<HTMLButtonElement>("[data-filter-add-axis]")!.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
    );
    expect(menu.hidden).toBe(true);
    expect(document.activeElement).toBe(button);

    button.click();
    expect(menu.hidden).toBe(false);
    document.body.dispatchEvent(new Event("pointerdown", { bubbles: true }));
    expect(menu.hidden).toBe(true);
  });

  it("keeps the axis picker after active modifiers", () => {
    const { view, el } = makeView();
    view.setFilterAxes([{ id: "energy", label: "Energy" }]);
    view.render([mod({ id: "vm-5", kind: "filters", label: "Energy" })]);
    const children = [...el.children];
    expect(children).toHaveLength(2);
    expect(children[0].classList.contains("view-modifier")).toBe(true);
    expect(children[1].classList.contains("vm-filter-add")).toBe(true);
  });

  it("reports pointer enter and leave on a chip for deferred removal", () => {
    const { view, el } = makeView();
    const onChipHover = vi.fn();
    view.onChipHover = onChipHover;
    view.render([mod({ id: "vm-8", kind: "filters", axis: "energy", label: "Energy" })]);
    const chip = el.querySelector<HTMLElement>('[data-modifier-id="vm-8"]')!;
    chip.dispatchEvent(new Event("pointerenter"));
    expect(onChipHover).toHaveBeenLastCalledWith("vm-8", true);
    chip.dispatchEvent(new Event("pointerleave"));
    expect(onChipHover).toHaveBeenLastCalledWith("vm-8", false);
  });

  it("reports a chip's × with the modifier id", () => {
    const { view, el } = makeView();
    const onDismiss = vi.fn();
    view.onDismiss = onDismiss;
    view.render([mod({ id: "vm-7" })]);
    el.querySelector<HTMLElement>(".vm-dismiss")!.click();
    expect(onDismiss).toHaveBeenCalledWith("vm-7");
  });

  it("shows the detail readout when present", () => {
    const { view, el } = makeView();
    view.render([mod({ detail: "42 hidden" })]);
    const detail = el.querySelector<HTMLElement>(".vm-detail")!;
    expect(detail.textContent).toBe("42 hidden");
    expect(detail.hidden).toBe(false);
  });

  it("gives a proximity chip a slider that reports its value", () => {
    const { view, el } = makeView();
    const onProximityInput = vi.fn();
    view.onProximityInput = onProximityInput;
    view.render([mod({ id: "vm-3", kind: "proximity", value: 40 })]);
    const range = el.querySelector<HTMLInputElement>(".vm-range")!;
    expect(range.value).toBe("40");
    range.value = "25";
    range.dispatchEvent(new Event("input", { bubbles: true }));
    expect(onProximityInput).toHaveBeenCalledWith("vm-3", 25);
  });

  it("gives a permanent external chip a toggle, no × and no refit toggle", () => {
    const { view, el } = makeView();
    const onExternalToggle = vi.fn();
    view.onExternalToggle = onExternalToggle;
    view.render([
      mod({
        id: "vm-4",
        kind: "external",
        label: "Hiding External",
        permanent: true,
      }),
    ]);
    expect(el.querySelector(".vm-dismiss")).toBeNull();
    expect(el.querySelector(".vm-refit")).toBeNull();
    expect(el.querySelector("[data-modifier-refit]")).toBeNull();
    expect(el.querySelector(".vm-label")?.textContent).toBe("Hiding External");
    el.querySelector<HTMLElement>("[data-modifier-toggle]")!.click();
    expect(onExternalToggle).toHaveBeenCalledWith("vm-4");
  });

  it("shows only the V hotkey hint on the external chip", () => {
    const { view, el } = makeView();
    view.render([
      mod({
        id: "vm-4",
        kind: "external",
        label: "Showing External",
        permanent: true,
      }),
    ]);
    const hints = [...el.querySelectorAll(".vm-hotkey")].map(
      (k) => k.textContent,
    );
    expect(hints).toEqual(["V"]);
  });

  it("gives a filters chip min/max sliders with labels and its range", () => {
    const { view, el } = makeView();
    view.render([
      mod({ id: "vm-5", kind: "filters", label: "Energy", range: [0.2, 0.8] }),
    ]);
    const chip = el.querySelector<HTMLElement>('[data-modifier-id="vm-5"]')!;
    const min = chip.querySelector<HTMLInputElement>(
      "[data-modifier-filter-min]",
    )!;
    const max = chip.querySelector<HTMLInputElement>(
      "[data-modifier-filter-max]",
    )!;
    expect(min.value).toBe("20");
    expect(max.value).toBe("80");
    expect(min.getAttribute("aria-label")).toBe("Energy minimum");
    expect(max.getAttribute("aria-label")).toBe("Energy maximum");
    expect(min.getAttribute("aria-valuetext")).toBe("20%");
    expect(max.getAttribute("aria-valuetext")).toBe("80%");
    expect(min.title).toBe("Minimum Energy");
    expect(max.title).toBe("Maximum Energy");
  });

  it("reports filter range changes and clamps min against max", () => {
    const { view, el } = makeView();
    const onFilterRange = vi.fn();
    view.onFilterRange = onFilterRange;
    view.render([
      mod({ id: "vm-5", kind: "filters", label: "Energy", range: [0.2, 0.8] }),
    ]);
    const min = el.querySelector<HTMLInputElement>(
      "[data-modifier-filter-min]",
    )!;
    const max = el.querySelector<HTMLInputElement>(
      "[data-modifier-filter-max]",
    )!;

    // Dragging the minimum past the maximum pins it to the maximum.
    min.value = "90";
    min.dispatchEvent(new Event("input", { bubbles: true }));
    expect(onFilterRange).toHaveBeenLastCalledWith("vm-5", [0.8, 0.8]);
    expect(min.value).toBe("80");

    // Dragging the maximum below the minimum pins it to the minimum.
    max.value = "10";
    max.dispatchEvent(new Event("input", { bubbles: true }));
    expect(onFilterRange).toHaveBeenLastCalledWith("vm-5", [0.8, 0.8]);
    expect(max.value).toBe("80");

    // Both sliders report live in 0–1 model units.
    min.value = "30";
    min.dispatchEvent(new Event("input", { bubbles: true }));
    expect(onFilterRange).toHaveBeenLastCalledWith("vm-5", [0.3, 0.8]);
  });

  it("updates filter slider values in place on re-render", () => {
    const { view, el } = makeView();
    view.render([
      mod({ id: "vm-5", kind: "filters", label: "Energy", range: [0.2, 0.8] }),
    ]);
    const chip = el.querySelector(".view-modifier");
    view.render([
      mod({ id: "vm-5", kind: "filters", label: "Energy", range: [0.05, 0.6] }),
    ]);
    expect(el.querySelector(".view-modifier")).toBe(chip);
    expect(
      el.querySelector<HTMLInputElement>("[data-modifier-filter-min]")!.value,
    ).toBe("5");
    expect(
      el.querySelector<HTMLInputElement>("[data-modifier-filter-max]")!.value,
    ).toBe("60");
  });

  it("reuses the chip element across a re-render, so a drag keeps its input", () => {
    const { view, el } = makeView();
    view.render([mod({ id: "vm-3", kind: "proximity", value: 40 })]);
    const before = el.querySelector(".view-modifier");
    view.render([mod({ id: "vm-3", kind: "proximity", value: 30 })]);
    const after = el.querySelector(".view-modifier");
    expect(after).toBe(before);
    expect(el.querySelector<HTMLInputElement>(".vm-range")!.value).toBe("30");
  });

  it("does not touch chip DOM nodes when the order and parent are unchanged", () => {
    const { view, el } = makeView();
    view.render([mod({ id: "vm-1" }), mod({ id: "vm-2" })]);
    const first = el.querySelector(".view-modifier");
    const insertBefore = vi.spyOn(el, "insertBefore");
    const appendChild = vi.spyOn(el, "appendChild");

    view.render([mod({ id: "vm-1" }), mod({ id: "vm-2" })]);

    expect(insertBefore).not.toHaveBeenCalled();
    expect(appendChild).not.toHaveBeenCalled();
    expect(el.querySelector(".view-modifier")).toBe(first);
  });

  it("reorders chips in place when the modifier order changes", () => {
    const { view, el } = makeView();
    view.render([mod({ id: "vm-1" }), mod({ id: "vm-2" })]);
    const first = el.querySelector<HTMLElement>('[data-modifier-id="vm-1"]')!;
    const second = el.querySelector<HTMLElement>('[data-modifier-id="vm-2"]')!;

    view.render([mod({ id: "vm-2" }), mod({ id: "vm-1" })]);

    const chips = [...el.querySelectorAll<HTMLElement>(".view-modifier")];
    expect(chips).toEqual([second, first]);
  });

  it("labels chips, dismiss buttons and the proximity slider for accessibility", () => {
    const { view, el } = makeView();
    view.render([
      mod({ id: "vm-1", label: "techno" }),
      mod({ id: "vm-3", kind: "proximity", label: "Neighbours", value: 40 }),
    ]);
    const chip = el.querySelector<HTMLElement>('[data-modifier-id="vm-1"]')!;
    expect(chip.getAttribute("role")).toBe("listitem");
    const dismiss = chip.querySelector<HTMLElement>(".vm-dismiss")!;
    expect(dismiss.getAttribute("aria-label")).toBe("Dismiss techno");
    expect(dismiss.title).toBeTruthy();
    const range = el.querySelector<HTMLInputElement>(".vm-range")!;
    expect(range.getAttribute("aria-label")).toBe("Neighbourhood size");
  });

  it("drops a chip no longer in the list", () => {
    const { view, el } = makeView();
    view.render([mod({ id: "vm-1" }), mod({ id: "vm-2" })]);
    view.render([mod({ id: "vm-2" })]);
    const chips = el.querySelectorAll<HTMLElement>(".view-modifier");
    expect(chips).toHaveLength(1);
    expect(chips[0].dataset.modifierId).toBe("vm-2");
  });

  it("renders an exclusions chip's rule in place of its label", () => {
    const { view, el } = makeView();
    view.render([
      mod({
        id: "vm-9",
        kind: "exclusions",
        label: "Solo",
        glyph: "◉",
        rule: {
          value: "House/sub",
          icon: "folder",
          colors: ["hsl(0,60%,55%)"],
          title: "House/sub",
        },
        detail: "2 tracks",
      }),
    ]);
    // The rule chip replaces the plain label, behind the action glyph.
    expect(el.querySelector(".vm-label")).toBeNull();
    expect(el.querySelector(".vm-mark")?.textContent).toBe("◉");
    expect(el.querySelector<HTMLElement>(".vm-mark")?.title).toBe("Solo");
    expect(el.querySelector(".chip-value")?.textContent).toBe("House/sub");
    expect(el.querySelector(".chip-icon-folder")).not.toBeNull();
    expect(el.querySelector<HTMLElement>(".chip")?.title).toBe("House/sub");
    expect(el.querySelector(".vm-detail")?.textContent).toBe("2 tracks");
  });

  it("stacks combined exclusion entries inside one chip and dismisses one row", () => {
    const { view, el } = makeView();
    const onDismissEntry = vi.fn();
    view.onDismissEntry = onDismissEntry;
    view.render([
      mod({
        id: "vm-9",
        kind: "exclusions",
        label: "Filters",
        entries: [
          {
            key: "solo",
            glyph: "◉",
            label: "Solo",
            rule: { value: "House", icon: "folder" },
            detail: "10 tracks",
          },
          {
            key: "folder:Techno",
            glyph: "⊘",
            label: "Excluded",
            rule: { value: "Techno", icon: "folder" },
            detail: "4 tracks",
          },
        ],
      }),
    ]);
    const chips = el.querySelectorAll<HTMLElement>(".view-modifier");
    expect(chips).toHaveLength(1);
    expect(chips[0].classList.contains("vm-exclusions")).toBe(true);
    const rows = chips[0].querySelectorAll<HTMLElement>(".vm-exclusion-entry");
    expect(rows).toHaveLength(2);
    expect(
      [...rows].map((row) => [
        row.querySelector(".vm-mark")?.textContent,
        row.querySelector(".chip-value")?.textContent,
        row.querySelector(".vm-detail")?.textContent,
      ]),
    ).toEqual([
      ["◉", "House", "10 tracks"],
      ["⊘", "Techno", "4 tracks"],
    ]);
    expect(rows[1].querySelector(".vm-mark")?.classList.contains("vm-mark-not")).toBe(
      true,
    );
    expect(rows[0].querySelector(".vm-mark")?.classList.contains("vm-mark-not")).toBe(
      false,
    );
    rows[1].querySelector<HTMLElement>("[data-modifier-dismiss-entry]")!.click();
    expect(onDismissEntry).toHaveBeenCalledWith("vm-9", "folder:Techno");
  });

  it("keeps the plain label for a chip without a rule", () => {
    const { view, el } = makeView();
    view.render([mod({ id: "vm-9", kind: "exclusions", label: "Solo" })]);
    expect(el.querySelector(".vm-label")?.textContent).toBe("Solo");
    expect(el.querySelector(".chip")).toBeNull();
  });

  it("renders effective BPM readouts above the range handles", () => {
    const { view, el } = makeView();
    view.render([
      mod({
        id: "vm-5",
        kind: "filters",
        axis: "tempo",
        label: "Tempo",
        detail: "98–212 BPM",
        range: [0.2, 0.8],
      }),
    ]);
    const min = el.querySelector<HTMLInputElement>(D_ATTR_MIN)!;
    const max = el.querySelector<HTMLInputElement>(D_ATTR_MAX)!;
    expect(min.getAttribute("aria-valuetext")).toBe("98 BPM");
    expect(max.getAttribute("aria-valuetext")).toBe("212 BPM");
    expect(min.title).toBe("Minimum Tempo (98 BPM)");
    const range = el.querySelector(".vm-filter-range")!;
    expect(range.querySelector(".vm-filter-values")).not.toBeNull();
    const values = [
      ...range.querySelectorAll<HTMLElement>("[data-filter-value-lo], [data-filter-value-hi]"),
    ];
    expect(values.map((v) => v.textContent)).toEqual(["98 BPM", "212 BPM"]);
    expect(values.map((v) => v.style.left)).toEqual(["20%", "80%"]);
    // The side summary is replaced by the per-handle readouts.
    expect(el.querySelector<HTMLElement>(".vm-detail")!.hidden).toBe(true);
  });

  it("uses a distinct glyph for every filter type", () => {
    const { view, el } = makeView();
    view.render([
      mod({ id: "vm-t", kind: "filters", axis: "tempo", label: "Tempo", range: [0.2, 0.8] }),
      mod({ id: "vm-k", kind: "filters", axis: "key", label: "Key", range: [0.5, 0.75] }),
      mod({ id: "vm-e", kind: "filters", axis: "energy", label: "Energy", range: [0.2, 0.8] }),
      mod({ id: "vm-d", kind: "filters", axis: "danceability", label: "Dance", range: [0.2, 0.8] }),
    ]);
    expect(el.querySelector('[data-modifier-id="vm-t"] .chip-icon-tempo')).not.toBeNull();
    expect(el.querySelector('[data-modifier-id="vm-k"] .chip-icon-key-signature')).not.toBeNull();
    expect(el.querySelector('[data-modifier-id="vm-e"] .chip-icon-energy')).not.toBeNull();
    expect(el.querySelector('[data-modifier-id="vm-d"] .chip-icon-danceability')).not.toBeNull();

    // The Key glyph tracks the range start key.
    view.render([
      mod({ id: "vm-k", kind: "filters", axis: "key", label: "Key", range: [7 / 12, 0.75] }),
    ]);
    const glyph = el.querySelector('[data-modifier-id="vm-k"] .chip-icon-key-signature')!;
    expect(glyph.querySelectorAll('[data-accidental="sharp"]')).toHaveLength(1);
  });

  it("shows the Key range readout above its ring handles", () => {
    const { view, el } = makeView();
    view.render([
      mod({
        id: "vm-k",
        kind: "filters",
        axis: "key",
        label: "Key",
        detail: "C–A",
        range: [0.5, 0.75],
      }),
    ]);
    const wrapper = el.querySelector(".vm-key-control")!;
    expect(wrapper.querySelector("[data-filter-readout]")?.textContent).toBe("C–A");
    expect(wrapper.querySelector(".vm-key-ring")).not.toBeNull();
    expect(el.querySelector<HTMLElement>(".vm-detail")!.hidden).toBe(true);
  });

  it("drags the middle of a range slider to move both handles", () => {
    const { view, el } = makeView();
    const onFilterRange = vi.fn();
    view.onFilterRange = onFilterRange;
    view.render([
      mod({
        id: "vm-r",
        kind: "filters",
        axis: "energy",
        label: "Energy",
        detail: "0.20–0.60",
        range: [0.2, 0.6],
      }),
    ]);
    const slider = el.querySelector<HTMLElement>(".vm-filter-slider-wrap")!;
    vi.spyOn(slider, "getBoundingClientRect").mockReturnValue({
      left: 0,
      width: 100,
      top: 0,
      right: 100,
      bottom: 16,
      height: 16,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    });
    const pointer = (type: string, clientX: number) => {
      const ev = new MouseEvent(type, { clientX, bubbles: true, cancelable: true });
      Object.defineProperty(ev, "pointerId", { value: 1 });
      return ev;
    };

    // Grab the filled middle at 40%, drag right by 20% → both handles move +0.2.
    slider.dispatchEvent(pointer("pointerdown", 40));
    expect(el.querySelector(".vm-filter-range")?.classList.contains("dragging")).toBe(true);
    slider.dispatchEvent(pointer("pointermove", 60));
    let moved = onFilterRange.mock.lastCall as [string, [number, number]];
    expect(moved[0]).toBe("vm-r");
    expect(moved[1][0]).toBeCloseTo(0.4);
    expect(moved[1][1]).toBeCloseTo(0.8);
    // Clamp at the right edge without changing the range width.
    slider.dispatchEvent(pointer("pointermove", 500));
    moved = onFilterRange.mock.lastCall as [string, [number, number]];
    expect(moved[1][0]).toBeCloseTo(0.6);
    expect(moved[1][1]).toBeCloseTo(1);
    slider.dispatchEvent(pointer("pointerup", 500));
    expect(el.querySelector(".vm-filter-range")?.classList.contains("dragging")).toBe(false);

    // Pressing outside the active band does nothing.
    onFilterRange.mockClear();
    slider.dispatchEvent(pointer("pointerdown", 10));
    expect(el.querySelector(".vm-filter-range")?.classList.contains("dragging")).toBe(false);
  });

  it("FLIP-translates surviving chips when a filter disappears", () => {
    const { view, el } = makeView();
    view.render([
      mod({ id: "vm-1", kind: "filters", axis: "energy", label: "Energy", range: [0.2, 0.8] }),
      mod({ id: "vm-2", kind: "filters", axis: "tempo", label: "Tempo", range: [0.2, 0.8] }),
    ]);
    const first = el.querySelector<HTMLElement>('[data-modifier-id="vm-1"]')!;
    const second = el.querySelector<HTMLElement>('[data-modifier-id="vm-2"]')!;
    const rectAt = (node: HTMLElement) => {
      const idx = [...node.parentElement!.children].indexOf(node);
      return {
        left: 0,
        top: idx * 30,
        width: 100,
        height: 24,
        right: 100,
        bottom: idx * 30 + 24,
        x: 0,
        y: idx * 30,
        toJSON: () => ({}),
      };
    };
    vi.spyOn(first, "getBoundingClientRect").mockImplementation(() => rectAt(first));
    vi.spyOn(second, "getBoundingClientRect").mockImplementation(() => rectAt(second));
    const animate = vi.fn();
    (second as unknown as { animate: typeof animate }).animate = animate;

    view.render([
      mod({ id: "vm-2", kind: "filters", axis: "tempo", label: "Tempo", range: [0.2, 0.8] }),
    ]);

    expect(animate).toHaveBeenCalledTimes(1);
    expect(animate.mock.calls[0][0]).toEqual([
      { transform: "translateY(30px)" },
      { transform: "translateY(0)" },
    ]);
  });

  it("fades a null filter chip while it waits for deferred removal", () => {
    const { view, el } = makeView();
    const chipMod = mod({
      id: "vm-fade",
      kind: "filters",
      axis: "energy",
      label: "Energy",
      range: [0, 1],
    });
    view.render([{ ...chipMod, fading: true }]);
    const chip = el.querySelector<HTMLElement>('[data-modifier-id="vm-fade"]')!;
    expect(chip.classList.contains("vm-null-fading")).toBe(true);
    expect(chip.style.getPropertyValue("--vm-fade-ms")).toBe("1500ms");

    view.render([{ ...chipMod, fading: false }]);
    expect(chip.classList.contains("vm-null-fading")).toBe(false);
    expect(chip.style.getPropertyValue("--vm-fade-ms")).toBe("");
  });

  it("embeds Major/Minor toggles in the combined Key widget", () => {
    const { view, el } = makeView();
    const onFilterModes = vi.fn();
    view.onFilterModes = onFilterModes;
    view.render([
      mod({
        id: "vm-k",
        kind: "filters",
        axis: "key",
        label: "Key",
        detail: "C–A",
        range: [0.5, 0.75],
        modeRange: [0, 1],
      }),
    ]);
    const buttons = [
      ...el.querySelectorAll<HTMLButtonElement>("[data-key-mode]"),
    ];
    expect(buttons.map((b) => b.textContent)).toEqual(["Major", "Minor"]);
    expect(buttons.map((b) => b.getAttribute("aria-pressed"))).toEqual([
      "true",
      "true",
    ]);
    // Clicking a mode while both are active selects it exclusively.
    buttons[0].click();
    expect(onFilterModes).toHaveBeenLastCalledWith("vm-k", [1, 1]);
    // With only one active, pressing either toggle enables both modes together.
    view.render([
      mod({
        id: "vm-k",
        kind: "filters",
        axis: "key",
        label: "Key",
        detail: "C–A",
        range: [0.5, 0.75],
        modeRange: [1, 1],
      }),
    ]);
    expect(buttons.map((b) => b.getAttribute("aria-pressed"))).toEqual([
      "true",
      "false",
    ]);
    buttons[1].click();
    expect(onFilterModes).toHaveBeenLastCalledWith("vm-k", [0, 1]);
    view.render([
      mod({
        id: "vm-k",
        kind: "filters",
        axis: "key",
        label: "Key",
        detail: "C–A",
        range: [0.5, 0.75],
        modeRange: [0, 0],
      }),
    ]);
    buttons[0].click();
    expect(onFilterModes).toHaveBeenLastCalledWith("vm-k", [0, 1]);
  });

  it("renders Key as a circular ring and edits it with the keyboard", () => {
    const { view, el } = makeView();
    const onFilterRange = vi.fn();
    view.onFilterRange = onFilterRange;
    view.render([
      mod({
        id: "vm-7",
        kind: "filters",
        axis: "key",
        label: "Key",
        detail: "C–A",
        range: [0.5, 0.75],
      }),
    ]);
    const ring = el.querySelector<SVGSVGElement>(".vm-key-ring")!;
    expect(ring).not.toBeNull();
    expect(ring.querySelectorAll("[data-key-tick]")).toHaveLength(12);
    expect(ring.querySelectorAll(".vm-key-tick.selected")).toHaveLength(4);
    const handles = [
      ...ring.querySelectorAll<SVGCircleElement>("[data-key-handle]"),
    ];
    expect(handles.map((h) => h.dataset.keyHandle)).toEqual(["lo", "hi"]);
    expect(handles[0].getAttribute("aria-valuetext")).toBe("C");
    expect(handles[1].getAttribute("aria-valuetext")).toBe("A");

    handles[1].dispatchEvent(
      new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }),
    );
    expect(onFilterRange).toHaveBeenLastCalledWith("vm-7", [0.5, 10 / 12]);
  });

  it("drags the Key ring arc to rotate both handles together", () => {
    const { view, el } = makeView();
    const onFilterRange = vi.fn();
    view.onFilterRange = onFilterRange;
    view.render([
      mod({
        id: "vm-k",
        kind: "filters",
        axis: "key",
        label: "Key",
        detail: "C–A",
        range: [0.5, 0.75],
      }),
    ]);
    const svg = el.querySelector<SVGSVGElement>(".vm-key-ring")!;
    vi.spyOn(svg, "getBoundingClientRect").mockReturnValue({
      left: 0,
      width: 48,
      top: 0,
      right: 48,
      bottom: 48,
      height: 48,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    });
    const hit = svg.querySelector<SVGPathElement>(".vm-key-arc-hit")!;
    expect(hit.getAttribute("d")).toBeTruthy();
    const pointer = (
      type: string,
      clientX: number,
      clientY: number,
      target: Element = svg,
    ) => {
      const ev = new MouseEvent(type, {
        clientX,
        clientY,
        bubbles: true,
        cancelable: true,
      });
      Object.defineProperty(ev, "pointerId", { value: 1 });
      target.dispatchEvent(ev);
    };
    // Grab the arc at the right (angle 0) and rotate one key step clockwise.
    pointer("pointerdown", 39, 24, hit);
    expect(svg.classList.contains("dragging")).toBe(true);
    pointer("pointermove", 37, 31.5);
    expect(onFilterRange).toHaveBeenLastCalledWith("vm-k", [7 / 12, 10 / 12]);
    pointer("pointerup", 37, 31.5);
    expect(svg.classList.contains("dragging")).toBe(false);
  });

  it("lists every filter type with its icon and hint in the add list", () => {
    const { view, el } = makeView();
    view.setFilterAxes([
      { id: "tempo", label: "Tempo", hint: "Tempo in BPM" },
      { id: "key", label: "Key", hint: "Circle of fifths" },
      { id: "energy", label: "Energy", hint: "Energy (0–1)" },
      { id: "danceability", label: "Dance", hint: "Danceability (0–1)" },
    ]);
    view.render([]);
    el.querySelector<HTMLButtonElement>(".vm-add-filter")!.click();
    const items = [
      ...el.querySelectorAll<HTMLButtonElement>("[data-filter-add-axis]"),
    ];
    expect(items.map((b) => b.dataset.filterAddAxis)).toEqual([
      "tempo",
      "key",
      "energy",
      "danceability",
    ]);
    expect(
      items.map((b) => b.querySelector(".vm-filter-menu-label")?.textContent),
    ).toEqual(["Tempo", "Key", "Energy", "Dance"]);
    expect(
      items.map((b) => b.querySelector(".vm-filter-menu-hint")?.textContent),
    ).toEqual([
      "Tempo in BPM",
      "Circle of fifths",
      "Energy (0–1)",
      "Danceability (0–1)",
    ]);
    expect(items[0].querySelector(".chip-icon-tempo")).not.toBeNull();
    expect(items[1].querySelector(".chip-icon-key-signature")).not.toBeNull();
    expect(items[2].querySelector(".chip-icon-energy")).not.toBeNull();
    expect(items[3].querySelector(".chip-icon-danceability")).not.toBeNull();
  });
});
