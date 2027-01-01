# Trackspace — Design System

The visual and interaction rules every component follows. `ui_conventions.md`
documents surface-specific behaviour and `design-patterns.md` documents the
shared interaction seams; this file is the contract for **how the UI looks,
groups, reveals, and responds**.

---

## 1. Principles

1. **Calm by default, reveal on request.** The map is the product. Chrome should
   only show what the user needs for the current decision. Secondary and
   technical controls live behind a collapsed disclosure (`<details
   class="ds-disclosure">`) with a plain-language summary.
2. **One primary action per region.** Each panel / dialog has at most one
   `.btn-primary`. Multi-step or destructive work is progressive: *Analyze →
   Review plan → Apply moves*; destructive actions use `.btn-danger` and still
   confirm.
3. **Similar functions live together.** Anything that acts on the same object
   or answers the same question sits in one place:
   - Selection + selected-track details → Inspector (Selection list + flattened two-column
     selected-track card: placement/features/coordinates + Navigate/Describe).
   - Progress & analysis → status-bar **Status** button → floating status popout
     (unified upload/scan/analysis/layout progress, current upload controls,
     coverage, problems, Analyse selected).
   - Clusters / folder head / weights / layout mode / perplexity / iteration budgets → collapsed Advanced.
   - View display toggles → status-bar View popout; tuning knobs → its Advanced fold.
4. **Plain language over internal names.** User-facing labels describe the
   outcome ("Selection", "Audio analysis", "Sort folder…", "Clusters"). Internal
   terms (Leiden, Jacobian, t-SNE) belong inside advanced tooltips/readouts.
5. **Progressive disclosure, not deletion.** Technical knobs stay wired and
   testable, but are hidden behind Advanced folds. Never leave an unreachable
   control half-wired.
6. **Keyboard reachable, mouse convenient.** Every click target is a button or
   keyboard-operable row, has a visible `:focus-visible` ring, and carries a
   `title` or `aria-label` when its glyph is not self-explanatory. Hover-only
   actions must also appear on `:focus-within`.
7. **One geometry per primitive.** Modals share `.modal-close`/`.modal-head`/
   `.modal-hint`; buttons share the global `button` base; disclosures share
   `.ds-disclosure`; action rows share `.ds-actions`; chips use `lib/chip.ts`.
8. **State is always visible.** Mode changes update persistent chrome (top
   tabbers, active tab, checked chips), not transient toasts. Long-running work
   (uploads, scans, analysis, layout, colours) is folded into one unified progress
   summary in the Status popout; the canvas pill mirrors the
   analysis queue.

---

## 2. Tokens (`theme.css`)

- **Palette roles:** `--surface-*`, `--text-*`, `--border*`, `--accent*`,
  `--success*`, `--warning*`, `--danger*`, `--control-surface*`. Components read
  these; never raw colours.
- **Canvas + runtime tokens:** `--canvas-*` tokens hold concrete colours for the
  2D/WebGL renderers and control chrome. TypeScript resolves them via
  `lib/tokens.ts` (`cssToken`, `tokenAlpha`), never hex/rgb literals in draw
  calls. `--text-on-light` / `--text-on-dark` are the contrast tokens for
  data-coloured chips.
- **Categorical data palette:** folder/cluster/tempo/key hues are generated in
  **OKLCH** by `lib/colors.ts` (constant perceptual lightness/chroma per tier,
  emitted as sRGB hex) and mirrored by the backend folder swatches; this algorithm
  is shared data, not UI chrome. Folder family tints keep the anchor hue fixed and
  apply depth-decaying lightness/chroma deviation plus a small sibling hue wiggle
  so same-depth siblings remain distinguishable. Everything else uses tokens.
- **Shape:** `--radius-sm` (controls/inputs/chips), `--radius-md` (cards),
  `--radius-lg` (panels/modals). Never hard-code a radius where a token fits.
- **Overlay ladder:** `--scrim` for modal backdrops; `--z-modal`, `--z-toast`,
  `--z-loading` for stacking. Toasts stay above modals so errors raised inside a
  dialog remain visible.
- **Spacing rhythm:** 4 / 6 / 8 / 10 / 12 px; panel sections use 8–12 px padding.
- **Typography:** Publik; 13 px base, 11–12 px controls, 10 px captions,
  sentence case for headings and buttons.

---

## 3. Shared primitives

| Primitive | Where | Use |
|---|---|---|
| `el()`, `createKbd()`, `placeAt()`, `Modal`, `buildTabStrip()`, `actionButton()` | `lib/dom.ts` | DOM creation, hotkey badges, popover placement, dialog wiring |
| `chip()`, `chipIcon()` | `lib/chip.ts` | Every pill: colours, labels, metadata |
| `.ds-disclosure` / `.ds-disclosure-compact` | `trackspace.css` | Collapsible secondary / advanced groups |
| `.ds-disclosure-body`, `.ds-subhead` | `trackspace.css` | Inner layout and nested section headings |
| `.ds-actions` | `trackspace.css` | Wrapping button rows inside panels/modals |
| `.btn-primary`, `.btn-danger` | `trackspace.css` | Single primary action, destructive confirmation action |
| `.modal-head`, `.modal-close`, `.modal-hint` | `trackspace.css` | Shared dialog chrome (all modals) |
| `icon()` | `lib/icons.ts` | Inline stroke SVG icons (`.ds-icon`/`.rail-icon`) instead of font glyphs |
| `.ds-label`, `.ds-empty` | `trackspace.css` | Form labels and empty-state copy |
| `.folder-action-sep`, `.folder-action-btn.danger` | `trackspace.css` | Destructive separation in the row popout |

### Disclosure markup

```html
<details class="ds-disclosure">
  <summary>Training folders</summary>
  <div class="ds-disclosure-body">
    <section id="…">…</section>
  </div>
</details>
```

- Summary is a short outcome label; never "Show more".
- Closed by default for technical or secondary groups; open by default only for
  the primary content of a tab.
- Dialogs use `role="dialog"`, `aria-modal="true"`, a labelled heading and a
  `.modal-close` button. Backdrop + Esc close through `Modal` (or equivalent)
  and every modal must stop Esc from leaking to the canvas.

---

## 4. Component rules

### Buttons
- Default = neutral gradient (`:where(button)`). `.btn-primary` for the one
  forward action; `.btn-danger` for the irreversible move/apply/discard.
- Icon-only buttons need `aria-label` + `title`.
- Disable while an async request is in flight; never leave a button where a
  double-click can duplicate work.

### Tabs
- Role `tablist`/`tab` with `aria-selected` and `aria-controls`; arrow keys move
  between tabs. The active tab uses the accent bar; inactive tabs are muted.

### Rows and lists
- Rows are buttons (or `role="button" tabindex="0"`) with pointer cursor, hover
  tint and focus ring. Hover-revealed row actions also reveal on
  `:focus-within`.
- A list row that navigates/filters the map carries `data-hover-target` and the
  `.tt-target` affordance (`design-patterns.md` → navigation targets).

### Modals
- Centered card, shared chrome, single scroll container, actions in
  `.ds-actions` aligned right/bottom.
- Non-blocking work uses a floating panel instead of a modal: the upload chooser
  (`#upload-modal`, `.upload-panel`) has no scrim, leaves the rest of the UI
  interactive, and hands progress to the Status popout once an upload starts.
  Destructive actions inside it (cancel upload) confirm inline.
- Search is not a modal: its prompt is a row in the corner active filters list
  and the results list hangs underneath (see
  `ui_conventions.md` → *Search prompt and map highlight*).

### Canvas chrome
- Persistent top tabbers are the single feedback for lens/colour modes; they
  must show a pointer cursor and a tooltip over clickable tabs.
- View options open from the status bar as a popout panel; advanced tuning is
  collapsed under *Advanced*.

---

## 5. End-user scenarios (affordance map)

| Scenario | Primary path | Supporting affordances |
|---|---|---|
| **Sort the music library** | Status-bar **Status** → Folder head → **Sort folder…** → Analyze → Review plan → Apply moves | Train head, training folders, archive/compare under *Archive & compare*; folder-row right-click → Project structure |
| **Upload music / watch progress** | Library settings (or Folders **+**) → choose/drop folder → **Start upload** → Status popout opens with unified progress | Unified progress list in the Status popout; pause/resume/cancel (confirm) and per-file retry in Status → Current upload; unfinished sessions listed with Discard |
| **Discover related / compatible tracks (DJ)** | Select one track → right-panel Inspector → Similar tracks (Nearest/Farthest; A+scroll filters distance on the map) | Selected-tracks overlay tabs breakdown by BPM / key / cluster (click a class to select it); nested playlist plays the selection in order; semantic search `/`; folder/key/BPM hover targets (S isolate, H fit, F select, Shift+F append); bloom cursor D; hover preview M |
| **Navigate the view** | Top tabbers (E lens, C colour), click/scroll/pan canvas | H fit, S solo, Shift+S add to solo, Alt+S exclude, V externals, 3 3-D, X scope, Esc pops filters; View options display toggles; active filter chips dismiss individually |
| **Decide what to analyse and iterate** | Status-bar **Analysis** popout → coverage bars + broken files + **Analyse selected** | Per-stage hover ↻, Re-run all (confirm), broken-file click/retry; selection stays live so the user can narrow by folder/BPM/key/cluster and re-queue |

---

## 6. Checklist for new UI

1. Where does it belong? Group it with the function it shares, not by widget type.
2. Is it primary or advanced? Advanced → collapsed `.ds-disclosure`.
3. Reuse a primitive (`dom.ts`, `.ds-*`, `.chip`) before adding CSS.
4. Keyboard: focusable, labelled, Esc/Enter behave as expected.
5. State feedback: active classes / chips / status text, not toast-only.
6. Destructive? Confirm + `.btn-danger`, never one-click.
7. Update the relevant doc (`design-patterns.md` / `ui_conventions.md`) and a
   test if behaviour is user-visible.
