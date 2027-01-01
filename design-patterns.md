# Trackspace — design patterns & interaction affordances

How interaction is modelled, so a new element behaves like the ones already there.
`ui_conventions.md` states the rules for specific surfaces (canvas, folders,
hotkeys); this file names the *patterns* those surfaces share. Visual principles,
progressive disclosure and shared primitives live in `design-system.md`. When you
add a UI element, find the pattern it belongs to and implement it through the same seam.

---

## Pattern: navigation targets

**The problem.** Folders, clusters, musical keys and BPM all mean "a set of tracks".
Before this pattern each one had its own hover field and its own solo/fit branch, so the
affordances drifted: a folder row glowed and answered **S**/**H**, a cluster row glowed
but had its own branch, and the card's key/BPM text did nothing.

**The pattern.** One descriptor names the hovered set, and one matcher resolves it:

```ts
type HoverTarget =
  | { kind: "folder"; prefix: string }   // "" = library root
  | { kind: "cluster"; id: number }
  | { kind: "key"; value: string }       // musical key, e.g. "Am"
  | { kind: "bpm"; value: number }       // ± BPM_MATCH_TOLERANCE
  | { kind: "track"; path: string }      // a single hovered track
  | { kind: "paths"; paths: string[]; color?: string; label?: string }; // a bloom cluster
```

- `Model.trackMatchesHoverTarget(track, target)` is the **only** place a target is
  interpreted. Everything else composes it.
- `CanvasView.hoverTarget` holds the *currently* hovered target. It is visual-only
  state on the view (no model event), per `ui_conventions.md` → *Adding new
  interaction surfaces*.
- Whichever list renders an element owns setting/clearing that field on
  `mouseenter`/`mouseleave`: the folder tree for folders, the cluster panel for
  clusters, the right-panel inspector for folder/cluster/key/BPM chips, and the
  selected-tracks overlay —
  whose tabs break the current selection down by folder, BPM, key, or cluster — for
  all four. A BPM/key overlay row is a *bloom cluster*, so it names its members as a
  `paths` set (and carries the cluster's colour for the halo) rather than a single
  representative value.

**What every target gets, for free:**

| Affordance | Implementation | Effect |
|---|---|---|
| Glow | `CanvasView._inHoverGlow` / `_hoverGlowColor` | matching dots halo (folder colour, cluster swatch, a bloom cluster's own colour, or the neutral accent; `_hoverGlowColor` also handles the `track` kind via `hoveredPath`) |
| **S** solo | `CanvasInteractionController.solo()` → `Model.focusPaths` / `Model.bloomPaths` | over a bloomed dot: isolate its bloom class (folder subtree for folder colour); else the target's tracks; press again to show all |
| **H** fit | `CanvasInteractionController.fitView()` | 80th-percentile disc around the target's visible tracks |
| **F** select | `CanvasInteractionController.selectFromHover()` → `Model.selectPaths` | over a bloomed dot: select its bloom class (folder subtree for folder colour), else the target's tracks; again on the same selection clears; **Shift+F** appends; a folder resolution opens in the left browser |
| **O** reveal | `Controller._revealInFinder()` → `FolderTreeCoordinator.revealInFinder` | open the hovered target's folder (most common folder for a class) in Finder |
| **Shift+S** additive solo | `CanvasInteractionController.solo(true)` → `Model.revealPaths` | add the target's tracks to the current solo filter |
| **Alt+S** exclude | folder: `hideFolderTree`; others: `hidePaths` | hide the target; press again on a fully hidden target to reveal it |

`solo()` and `selectFromHover()` resolve a live hovered **bloomed dot** first
(`Model.bloomPaths`), then the target through `CanvasInteractionController.effectiveHoverTarget()`:
the live hovered canvas dot wins (its folder is the target), otherwise the hovered off-canvas
target. A selected set is only the fallback for **S** when nothing is hovered; a stale navigation
target can never outrank the dot under the pointer.

**Adding a new navigation target kind.** Four steps, no new branches:

1. Add the kind to `HoverTarget` and one `case` to `Model.trackMatchesHoverTarget`.
2. Render the element with a `data-hover-target='{"kind":…}'` attribute (the card's
   `markTarget()` helper does this and adds the `.tt-target` class). Do not add a
   browser `title` tooltip — the card is already the tooltip.
3. If the element lives in the right-panel inspector, it is picked up automatically:
   `InspectorView` delegates `mouseover`/`mouseout` to `onHoverTarget` →
   `canvas.hoverTarget`.
4. Test the matcher in `model`/`tooltip` tests and the glow in
   `canvas-interaction.test.ts`.

**Presentation.** A navigation target must look and behave like a list row, not like
body text:

- `.tt-target` gives it the pointer cursor and a hover background.
- It must not be a click target with a different meaning: clicking a card result row
  *focuses* one track, while hovering a target *glows a set*. A result row's compact
  folder/tag jump buttons are the exception: they are their own hover targets (folder
  / cluster) **and** click targets that select and fit that whole set through
  `Model.selectOnlyHoverTarget` (the same selection path as a folder/cluster row),
  so "same folder" / "same cluster" is one click away without changing the row's
  focus-on-click meaning.

**Constraint.** The canvas hover preview is `pointer-events: none` and anchored
above the hovered dot (centred horizontally, sticking to the canvas edge when the
dot is off screen), so it must never swallow canvas hovers. Navigation targets
live in the interactive right-panel inspector, or in sidebar rows.

---

## Pattern: hover state is view state

Hover never mutates the model. `hoverTarget`, `hoveredPath`
(the card-anchor field shared by every non-map hover source: search hits,
Properties/playlist rows, ranked inspector rows, cluster-tree rows) and `hoveredIdx`
live on `CanvasView` and repaint via `scheduleDraw()`; they do not emit
`"change"`. The model owns only the *pure matcher* and the mutations an explicit
action (S/Shift+S/H/F/Alt+S) performs. This keeps a mousemove from re-rendering every
sidebar panel.

---

## Pattern: explicit actions go through the controller

A view never calls the API or mutates the model directly. Views expose callbacks
(`onPickFolder`, `onInspectAction`, …) that `Controller` implements, and self-contained
flows get a coordinator with structural deps (`SearchCoordinator`, `InspectCoordinator`,
`AnalysisCoordinator`, …). This is what makes the coordinators unit-testable without the
DOM-heavy component classes — see `architecture.md` → *Frontend orchestration*.

---

## Pattern: keyboard-reachable menus and dialogs

Interactive rows stay focusable (`role="button"`, `tabindex="0"`). A row's action menu
opens from the keyboard with **Shift+F10** or **ContextMenu** as well as right-click; its
`role="menu"` items use ArrowUp/ArrowDown/Home/End, and **Esc**/**Tab** close it and
return focus to the invoking row. This is the rule for every folder-style row popout:
keyboard-opened menus are pinned open (hover-leave does not close them) and carry a
`:focus-visible` ring.

Dialogs go through `Modal` (`lib/dom.ts`). A dialog marked `role="dialog"`
`aria-modal="true"` (plus a labelled heading and `.modal-close`) gets an automatic Tab
focus trap and restores focus to the element that opened it when closed; `Modal.bind`
owns the backdrop/Esc dismissal so Esc never leaks to the canvas. On open the coordinator
moves focus to the dialog's primary input when it has one.

---

## Pattern: perceptual input controls

A raw `0–1` value bound linearly to an output reads as broken at both ends: most of
the travel does nothing audible, then the last few pixels are deafening. For any control
whose output is perceived non-linearly (gain, speed, zoom):

- store the **slider position** on the model (`previewVolume`), and apply a documented
  **taper** at the boundary (`previewGain` = `v²`),
- default to a **moderate** value (`DEFAULT_PREVIEW_VOLUME`), not full scale,
- show a **readout** (`.option-value`) so the position is legible,
- treat an **unset-or-zero** persisted value as unset — `Number(null) === 0` silently
  starts a control muted, so a 0 default is indistinguishable from "never configured".

---

## Pattern: hotkeys describe their target

`HOTKEY_MAP` entries are the single source of truth: the F1 overlay is rendered from
them, and their `description` must name every target the action resolves
(e.g. "Isolate to hovered cluster/folder or selection"); the description phrasing rule
lives in `ui_conventions.md` → *Hotkey system*. When an action gains a new target
kind, update its description — the overlay follows automatically. The F1
view is a non-modal overlay, not a modal: each card is anchored near its real UI
affordance so labels sit beside the control they describe.

---

## Pattern: persistent canvas tabbers

A hotkey whose effect is a **mode** (which lens is active, how dots are coloured)
needs feedback. The feedback is the **tabber itself**, always visible at the top of
the canvas: a lens row and a colour-mode row, with the active tab highlighted, so
pressing **E** / **C** moves the highlight and a click switches directly. No
transient flash, no toast — a toast stacks a history of "now X" / "now Y", and a
flash disappears exactly when the user wants to confirm the state.

- `CanvasView._drawTopTabs(w)` draws the lens and colour rows with `_drawTabs`
  (the same routine the scope tab bar uses) and stores their screen rects.
- The tabbers are **chrome**, not data: clicking one is routed before any gesture
  (`topLensTabAt` / `topColorTabAt` in `canvas-interaction.ts`) and only calls the
  coordinator (`switchLens`, `setColorMode`).
- It is view state: the rows read `model.lensId` and `model.colorMode`
  each frame, so no model event or persistence is needed — just `scheduleDraw()`.
- A mode that cannot apply is still explained with a warn toast; a one-off outcome
  ("Analysis complete") is still a toast.
- **A tabber can carry a second, independent cursor.** The colour row draws both the
  active-mode highlight and the **selection-bloom cursor** (`model.selectionBloom`,
  moved with **D** / **Shift+D**), because the bloom variable is a separate choice from
  the dot colour. The cursor ring borrows the hovered class's colour. A click sets both;
  the cursor alone moves with the key. The extra marker is drawn by `_drawTabCursor`
  after `_drawTabs`, so it never changes the hit rects a click resolves against. The
  hovered track's class in **every** colour mode (each at its own bloom range) is shown
  on the hover card instead of a chip under the tabber.

---

## Pattern: active view modifiers

**The problem.** Several affordances change *what the canvas shows* without being a
mode: a semantic search, a neighbourhood-proximity filter, a scope, the exclusions,
a feature-axis filter, the shown externals. Each was surfaced differently — search lived in the
right panel, "Show all" was a lone button, the proximity filter only lived inside
the inspector, a scope only had its on-canvas region — so there was no one
place that answered "what is currently constraining my view?", and no one key that
undid the most recent one.

**The pattern.** One ordered stack of descriptors on the model, one owner for the
clear callbacks, one chip stack in a canvas corner:

```ts
type ViewModifierKind =
  | "search" | "proximity" | "scope" | "exclusions" | "filters" | "external";
interface ViewModifier { id: string; kind: ViewModifierKind; label: string; detail?: string; value?: number; checked?: boolean; permanent?: boolean; glyph?: string; rule?: RuleChip; entries?: ExclusionEntry[]; }
interface ViewRule extends ViewModifier {
  matches?(track: Track): boolean;      // true = keep; absent = no visibility effect
}
```

An exclusions chip carries either a single `rule` (`RuleChip`) or `entries`
(`ExclusionEntry[]`) rendered as stacked coloured rule pills inside one chip, each behind
its action `glyph` (◉ solo / ⊘ excluded) with its own row ×. The pills use the shared
`lib/chip` geometry, so the stack and the hover card match. **S** replaces the whole
exclusion filter (a new solo drops the previous solo/entries); **Shift+S** adds the
target to the current solo filter; **Alt+S** appends an exclusion combined with AND.
`Model.hoverTargetRule` / `bloomRule` / `selectionRule`
build the readouts, and `CanvasInteractionController.solo` returns the `{ rule, keep }`
it isolated so `Controller` can push the new entry with its keep-set size.

- `Model.viewRules` is the stack, **oldest → newest**; `Model.viewModifiers` is a
  getter over the same array (the corner view renders the descriptors). A rule that
  carries `matches` also decides visibility, so the chip stack and the visible set
  share one source: `Model.isVisible(track)` ANDs the view union, the explicit
  exclusions and the distance filter, then every active rule's `matches`. The
  exclusions, proximity, feature-axis filter and external chips each carry their own
  `matches`; a search fade or a scope re-layout has none. Session-only, like the
  exclusions and the scope it may describe.
- `ViewModifierCoordinator` owns the stack operations and a `Map<id, clear>`:
  `push(mod, clear)`, `update(id, patch)`, `dismiss(id)`, `remove(id)`,
  `popNewest()`, `find(kind)`. A modifier owns only its *descriptor*; the
  coordinator owns the callback that undoes it, so the clear runs in one place.
- `ViewModifierView` renders the stack as chips in `#view-modifiers` inside the
  `#view-corner` overlay; the search prompt is a permanent static row at the end of
  the same list, and the search results list hangs under the stack. Each chip has
  a label, an optional detail readout, and a `×` — unless it is a **permanent** view
  filter (the external visibility chip), which has no `×` and is never popped. A
  `proximity` chip exposes its slider inline (the A+scroll map gesture additionally
  opens a transient cursor slider and a track-anchored pill for the same modifier,
  both owned by `InspectCoordinator`'s proximity path); a `filters` chip carries an
  axis-specific control driven by the descriptor's `axis` + `range` (0–1 model
  units): a dual-thumb slider for scaled axes (Tempo BPM, Energy, Dance; the
  filled middle band drags both handles together), a circle-of-fifths ring for
  Key (arc endpoints, wrapping when lo > hi; dragging the arc rotates both
  handles together) with Major/Minor toggle pills embedded beside the ring.
  Mode is not a separate filter/chip: `filterRanges.mode` lives inside the Key
  chip; all-keys + both modes is the null state and the chip remains while either
  half is active. Effective values (BPM, key names, 0–1 decimals), not raw
  percentiles, sit above the handles/ring; each type has its own chip glyph, also
  shown in the + filter list. An `external` chip's label is itself the show/hide
  control — the chip is the control, not just a status light — and reads *Showing
  External* / *Hiding External*.
  A permanent **+** button after the stack opens a prettier icon+label+hint list of
  every supported feature axis; picking one seeds a new range through
  `Model.setFilterRange`, so filters can be created as well as edited.
- **Esc dismisses the newest dismissible modifier.** `Controller`'s `deselect` handler cancels
  an in-flight gesture first, then calls `popNewest()`, and only clears the selection
  when the stack is empty (clearing the selection also closes the inspector).

**Clear callbacks must be idempotent, and direct closes must remove their entry.**
A modifier can be cleared from outside the chip (a lens switch drops a scope, the
chip's × or **Esc** clears the exclusions, a library switch drops library-scoped modifiers including the
proximity filter), so each owner
calls `viewMods.remove(id)` on its own direct-close path *as well as* registering the
callback. `dismiss` removes the entry first and then runs the callback; `remove` removes
it without running the callback, for a path that already reverted the state.

**Adding a view modifier kind:**

1. Add the kind to `VIEW_MODIFIER_KINDS`.
2. Push/update it from the owner as its state changes (`ViewModifierSink`), and
   register a clear callback that reverts the underlying model state. If the kind
   *filters* tracks, give the descriptor a `matches(track)` predicate, so
   `Model.isVisible` consults it without a parallel branch.
3. On the owner's direct-close path, call `viewMods.remove(id)` so the chip never
   goes stale.
4. Refresh in place (`update`) rather than re-pushing on every step, so a slider drag
   or a keystroke burst does not stack chips.

**Not every mode is a modifier.** A *base mode* (the lens, the colour mode) is
persisted and always exactly one active; it stays in the top tabbers. The inspector is
selection-driven, not a filter of the visible set; it stays separate and clears when
the selection clears.

---

## Checklist for a new interaction surface

1. Is it a *set of tracks* under the pointer? Make it a `HoverTarget` (above) — do
   not add a parallel hover field.
2. Does it change the model structurally? `m.emit("change")`. Purely visual?
   `canvas.scheduleDraw()` only (never emit `"change"` in an animation loop).
3. Is it a key binding? Add it to `HOTKEY_MAP`, register a handler in
   `Controller._bindKeyboard`, and it appears in F1 automatically.
4. Is it a click on a list element? It needs the pointer cursor and a hover
   highlight; a tooltip/`title` says what it does.
5. Does it need an API call? Put the fetch in a coordinator with an injectable
   `fetchX` dep so the test never touches `fetch`.
