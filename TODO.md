-> Allow "bloom scroll" on the cluster coloring; i.e. scrolling can bloom selection at a finer/rougher clustering level

-> Add a third tabbable view layer "iso-surfaces":
  Off / Predicted folders / Clusters
  Or maybe it should just be an "iso-surface" toggle when inside the predicted folder or cluster colour mode? (which would render those iso-blobs instead of the per-track dots)

-> Move into "view options"
  2D/3D toggle
  Cluster granularity?

-> "Move to my library"-button not working?



# Trackspace — engineering TODO

Remaining, actionable work only. Completed work and the reasoning behind it live in
the docs: `architecture.md`, `ui_conventions.md`, `audio_pipeline.md`,
`design-patterns.md`.

## User feedback
- [ ] **Hide or remove the custom-tags UI.** Tags are no longer central (the 3-D view,
  scopes and weight sliders ignore them). Hide-only is ~10 files (`lenses.ts` drop the
  `tags` lens + E-cycle slot, `tag-panel-view.ts`, `batch-view.ts`, `index.html`
  sections, `canvas-view.ts` axis labels + transform box, `canvas-interaction.ts` tag
  drag/txform, `controller.ts`, `main.ts`); full removal ~25 incl. `model.ts`,
  `command.ts`, `backend/routes/api_tags.py`, `backend/tags.py` and ~8 test files.

- [ ] **Undo leaves empty fan-out folders.** The move journal restores every
  file but does not remove the subfolders a fan-out created (they are often empty
  afterwards). Sweep empty directories on undo, bounded to the fan-out root so it can
  never touch an unrelated tree. Files:
  `backend/services/analysis_pipeline.py` (`undo_fanout_supervised`).
- [ ] **The move journal is never pruned.** `fanout_journal` keeps every applied
  batch forever (undone rows included). Prune batches older than the last N (or older
  than a few weeks) on startup; the journal is only needed for the most recent undo.
  Files: `backend/embeddings/feature_cache.py`.
- [ ] **The match floor is a fixed 5th percentile.** `DEFAULT_MATCH_PERCENTILE` is
  not user-tunable and there is no preview of what would be left unmatched. Consider
  a slider in the imprint panel that re-plans against a given percentile (the plan
  already reports `unmatched`), and re-measure the default on the real library.
  Files: `backend/embeddings/supervised.py`, `frontend/src/coordinators/head-coordinator.ts`.

### Source-weight comparability (normalising the source blocks)

The rationale is in `audio_pipeline.md` → *Composite vector construction*.

- [x] **Frozen reference normalisation.** Done in
  `backend/embeddings/source_normalization.py`: per-source mean centring + a scalar
  dispersion scale fitted on a deterministic reference sample (≥64 rows, frozen at
  512), stored in `FeatureCache` metadata keyed by source version and folded into the
  composite/fit key token. (`PROJECTION_RECIPE_VERSION` is now 12.)
- [ ] **Validate and tune the reference calibration.** Centre + dispersion scale is
  the conservative baseline; measure it with the landmark fidelity harness and
  compare per-column z-score (`clustering._standardize`), **whitening** (ZCA/PCA),
  **CORAL**, **CCA / Deep CCA**, or **optimal transport** only if neighbourhood
  recall / trustworthiness improves. Files: `backend/embeddings/source_normalization.py`,
  `backend/embeddings/layout_fidelity.py`.
- [ ] **Align clustering with the frozen source transforms.** `clustering.build_weighted_matrix`
  still column-standardises over the current track set (stateless per run, but the
  block geometry differs from the map's reference-calibrated blocks). Have clustering
  consume the same `source_normalization` transform (or prove the difference does not
  matter) so the map and microgenre assignments describe one space. Files:
  `backend/embeddings/clustering.py`, `backend/services/analysis_pipeline.py`.
- [ ] **Do not whiten blindly.** Whitening decorrelates dimensions and can destroy
  the cosine geometry the clustering relies on (`build_weighted_matrix` L2-normalises
  rows because cosine kNN assumes it). Validate with the landmark fidelity harness
  below — neighbourhood recall / trustworthiness, not cluster count.
- [ ] **Reading list for the write-up.** The relevant names to search:
  *distribution matching*, *standardisation / z-scoring*, *whitening (ZCA)*, *CORAL*,
  *canonical correlation analysis (CCA / Deep CCA)*, *Procrustes alignment* (MUSE,
  VecMap), *optimal transport / Wasserstein / Gromov-Wasserstein*, *the modality gap*
  (Liang et al. 2022 — directly relevant, CLAP is CLIP-style), *alignment &
  uniformity* (Wang & Isola 2020), *multi-view / multi-modal representation
  learning*, *domain adaptation*. Document whatever is chosen in
  `audio_pipeline.md` → *Embedding sources*.
- [ ] **Landmark 2-D fidelity is unmeasured.** The landmark extension's derivative
  is exact (checked against central differences of the same `g`), but whether its 2-D
  layout tracks the *real* t-SNE chart across the weight range is empirical. The harness
  now exists (`backend/embeddings/layout_fidelity.py`); run it with the landmark model's
  placed rows against the base chart. The naive comparison is confounded — a refit is not
  a smooth function, so Procrustes cannot align its cluster rearrangements — so measure
  against a *fixed* chart instead. Tune `n_landmarks` (default 128) and `tau` (median of
  `D²`) on the real library.
- [ ] **Fidelity harness: the researcher's §8 checks.** The neighbourhood-recall
  half is built (`backend/embeddings/layout_fidelity.py`, bench entrypoint in
  `tests/test_profiling_embeddings.py`, unit tests in `tests/test_layout_fidelity.py`)
  and measured the incremental placement (0.313 vs the base layout's 0.360 at k=10) and
  near-duplicate collapse (0.5% at 0.999). Still open: trustworthiness, weight
  hold-out generalization (hold out *weight combinations*, not just tracks — a stationary
  map is perfectly smooth and fails this), derivative correctness (`J·Δw` against the
  *same frozen mapping* at decreasing step sizes, expecting a quadratic residual), and
  operational checks (10k/20k, insertion batches, row permutations, old-coordinate
  byte-stability).

## Lenses & scopes

- [ ] **Local scope refit.** A projection scope lens reuses its *global* layout,
  min-max normalised into the circle, so the subset's internal geometry is the one
  it had in the full map. A t-SNE fit over just the in-scope tracks would show the
  local structure better; it is a per-scope fit, so it needs a progress indicator and
  a way to invalidate it when the scope moves. Files:
  `frontend/src/coordinators/embedding-coordinator.ts` (`_computeScopeRaw` /
  `_mapIntoScope`), `backend/embeddings/layout.py`.
- [ ] **Multiple scopes.** Only one scope is open at a time; a second X + drag
  replaces it. Multiple non-overlapping scopes (and a per-scope close) would let a
  user compare two clusters in two lenses at once. `Model.scope` / `scopePositions`
  would become a list. Files: `frontend/src/model.ts`,
  `frontend/src/components/canvas-view.ts`, `canvas-interaction.ts`.
- [ ] **Box scope resize is uniform.** X + scroll scales a box scope's half-width and
  half-height by the same factor, so a wide box can only be grown proportionally.
  Edge/corner drag handles on the box outline would resize each axis independently
  (the way the tag-selection transform handles do). Files:
  `frontend/src/coordinators/embedding-coordinator.ts` (`_scaleScope`),
  `frontend/src/coordinators/canvas-interaction.ts`.
- [ ] **Energy/dance semantic 2-space (experiment).** The re-encoded `features`
  block leaves energy and danceability linear. Test a more semantic encoding (e.g.
  polar around an energy×dance axis) against the §8 fidelity harness — only keep it
  if neighbourhood recall improves. Files:
  `backend/embeddings/feature_encoding.py`, `tests/`.
- [ ] **Preset export/import.** Lens presets live in `localStorage` only; a small
  JSON export/import would let a tuned view move between machines. Files:
  `frontend/src/model.ts` (`addLensPreset`), `frontend/src/coordinators/options-panel.ts`.
- [ ] **Per-source lens readiness hint.** A lens whose source is disabled on the
  server (e.g. `--no-clap`) shows an empty map rather than an explanatory note.
  Files: `frontend/src/coordinators/embedding-coordinator.ts` (`ensureAndProject`).
- [ ] **Mood axes lens loading/error state.** `/api/lenses/mood` returns 503 while CLAP is
  loading or disabled; `_applyDeterministic` currently treats that as an empty map
  and marks embeddings ready until the user revisits the lens. Keep the lens on a
  visible wait/error state, poll model readiness or retry, and do not settle a
  failed fixed-position fetch as ready. Files:
  `frontend/src/coordinators/embedding-coordinator.ts` (`_fixedMap` /
  `_applyDeterministic`), `backend/routes/api_embeddings.py` (`api_mood`).
- [ ] **Validate the layer-guide lens mappings and train probe heads.** Production
  stores all 24 MERT hidden layers (`mert_l1` … `mert_l24`, `MERT_VERSION=6`) and
  maps the guide layers to single-layer t-SNE lenses: L14→Timbre, L21→Rhythm,
  L16→Mood, L4→Harmony, L22→Tagging; the unified Genre map combines L19+L23
  (.075/.075 split of the MERT budget). The old Mood axes/Camelot wheel remain
  separate deterministic lenses. These are raw-layer
  similarity maps, not the guide's trained probes (Emotion/Chords all-layer MLPs,
  Tagging/Genre/Instrument supervised heads, LRs). Validate with listening tests
  before trusting defaults; the earlier proxy experiment still favored DSP for
  rhythm. Optional: key-anchored L4 alignment (no exact key → embedding map exists)
  and a tuned all-layer MLP head over the stored 24 layers. Files:
  `backend/embeddings/projection_config.py`, `backend/embeddings/mood.py`,
  `frontend/src/lib/lenses.ts`, `musical-lenses.md`.
- [ ] **Prefetch scope — view-driven warming done; presets remain on demand.** A full
  projection request now warms every other built-in lens for the same view options
  (2-D/3-D, fit scope, external flag, iteration budget), see
  `backend/app.py` (`_prefetch_views` / `_prefetch_lens`) and
  `tests/test_layout_prefetch.py`. Still on demand: user weight presets (dead UI),
  non-empty folder slices, and the other dimensionality unless the user is currently
  in it. Files: `backend/app.py`, `backend/embeddings/projection_config.py`.
- [ ] **Placed-external jacobian fallback.** With `fit_scope=library` and externals
  shown, the projection extends them by Nyström; but if the chart cannot be fit
  (fewer than two library tracks) the weight-jacobian falls back to a fit-scope refit
  and the external dots drop out until the drag is released. Extend the fallback too,
  or accept the transient. Files: `backend/routes/api_embeddings.py`
  (`_place_into_chart`), `frontend/src/lib/weight-jacobian.ts`.
- [ ] **External placement fidelity is unmeasured.** The Nyström extension places
  external roots onto the library chart, but whether they land where an
  external-inclusive fit would put them is empirical. The harness now exists
  (`backend/embeddings/layout_fidelity.py`); run it on the external tracks' placed
  positions against the library chart. Files:
  `backend/embeddings/landmark_projection.py` (`build_landmark_model`).

## Deferred / optional

### Frontend

- [ ] **Selection → Find similar uses a fixed k=25 near ranking.** Add an optional neighbour
      count / proximity control and, for the DJ scenario, a BPM/key compatibility filter that
      composes with the existing feature-lens targets. Files:
      `frontend/src/controller.ts` (`_findSimilar`), `frontend/src/components/properties-view.ts`.
- [ ] **Lens presets are unreachable.** The lens `<select>` and the Save/Delete
      preset buttons were removed from the view panel, so `Model.addLensPreset` /
      `applyLensPreset` / `deleteLensPreset` and `localStorage` persistence are
      dead UI. Re-surface presets in the top lens tabber (a preset row) or delete
      the feature. Files: `frontend/src/model.ts`, `frontend/src/lib/lenses.ts`,
      `frontend/src/components/canvas-view.ts` (`_drawTopTabs`).
- [ ] **The bloom cursor is silent when its variable cannot place a track.** Moving the
      selection-bloom cursor onto *Cluster colour* with no clusters, or *Predicted folder*
      with no head, blooms nothing without saying why — unlike the colour mode's warn toast.
      Either warn on the cursor move or grey the cursor tab. Files:
      `frontend/src/coordinators/analysis-coordinator.ts` (`applySelectionBloom`),
      `frontend/src/components/canvas-view.ts` (`_drawTabCursor`).
- [ ] **Modifier chips: inline editing and keyboard nav.** The `⌘F` search panel has no
      arrow-key navigation of the ranked rows (Up/Down + Enter), and a `filters` chip
      is read-only — editing its range still needs the tag panel's slider. Adding both
      makes the chips true view-modifier surfaces. Files:
      `frontend/src/components/search-view.ts`,
      `frontend/src/components/view-modifier-view.ts`,
      `frontend/src/controller.ts` (`_syncFilterModifiers`).
- [ ] **Proximity ranking is pinned to the last inspected track.** The `proximity` chip
      survives the inspect card closing, but re-ranks around that track; re-homing to the
      current selection would decouple it from the card. Files:
      `frontend/src/coordinators/inspect-coordinator.ts`.
- [ ] **Folder action popout is mouse-only.** `#folder-actions` opens on row hover and
      closes on leave; it has no keyboard path (focus the row, open with a key, arrow
      between buttons) and no focus-visible styling. Also the 6 px gap between row and
      popout briefly clears `canvas.hoverTarget` when the pointer crosses it (restored on
      popout `mouseenter`). Files: `frontend/src/coordinators/folder-tree-coordinator.ts`,
      `frontend/src/trackspace.css`.
- [ ] **Alt+click folder exclusions push no chip.** The one-chip-per-action stack is
      pushed from `_runCanvasAction` (the S / Shift+S hotkeys and the row popout), but
      `FolderTreeCoordinator._onFolderLabelActivate`'s Alt+click calls `hideFolderTree`
      directly, so that exclusion has no chip to dismiss. Route it through the same push.
      Files: `frontend/src/coordinators/folder-tree-coordinator.ts`,
      `frontend/src/controller.ts`.
- [ ] **Key/BPM nav-target rule chips render uncoloured.** `Model.hoverTargetRule` has no
      track to read `audio_features` from for a `key`/`bpm` `HoverTarget`, so those
      rule pills come out neutral while the bloom branch (which has the hovered track)
      colours them. Look the matching track up (or thread the hovered track through)
      to fill them with the feature-lens colour. Files:
      `frontend/src/model.ts` (`hoverTargetRule`),
      `frontend/src/controller.ts` (`_runCanvasAction`).
- [ ] **The head modal is mouse-only.** `#head-modal` opens by right-clicking a folder
      inside an External root (or the row popout's *Imprint structure…*); there is no
      keyboard path to open it, and the folder context menu has no arrow-key navigation
      or focus-visible styling. Files:
      `frontend/src/coordinators/folder-tree-coordinator.ts`,
      `frontend/src/coordinators/head-coordinator.ts`.
- [ ] **Residual lens disagreement is real, not gauge noise.** After Procrustes
      alignment the mean pairwise RMSE is still 0.305 (worst pair 0.40): lenses
      genuinely disagree about where tracks belong, which is the point of having
      them. If switching still feels jumpy, the remaining lever is *animating* the
      transition (the shared `animPositions` overlay already does this) rather than
      aligning harder. Do not chase RMSE → 0; that would mean the lenses stopped
      differing. Files: `backend/embeddings/lens_gauge.py`,
      `frontend/src/coordinators/embedding-coordinator.ts`.
- [ ] **Pin the SSE progress contract with a test.** The backend's
      `/api/library/stream` progress event carries a `tracks` batch; a stale
      `frontend/dist` that still read `track` threw on every event (~15k console
      errors, library never loaded) until rebuilt. Add a backend test asserting the
      event shape and a vitest for the controller's handler so a wire change cannot
      land without both sides updated. Files: `backend/services/library_scan.py`,
      `frontend/src/controller.ts`.
- [ ] **No legend for the tempo/key colour modes.** `tempoColor`/`keyColor`
      (`frontend/src/lib/colors.ts`) reuse the lens polar geometry, but the canvas
      gives no key for what a hue or a bright/dark shade means. Add a small legend
      when the colour mode is tempo or key (hue = angle, brightness = radius), or
      fade the mode back to folder when the matching guide is off screen.
- [ ] **The folder-anchor build walks the library twice.** `FolderAnchors._refresh`
      computes the library signature (a full walk + `getmtime` per file) and then
      `_build_track_infos` walks again for the fingerprint gather. Both are off
      the request thread now, but on a Dropbox-backed library the duplicate walk
      is the slow part. Reuse the signature walk's path list in the gather, or make
      the signature a by-product of the gather, so the tree refresh pays one walk.
      Files: `backend/services/folder_anchors.py`,
      `backend/services/virtual_paths.py`.
- [ ] **Tune the semantic anchor threshold against the real library.**
      `VARIATION_MIN_COSINE` (0.6) and `MIN_ANCHOR_TRACKS` (4) in
      `backend/services/folder_anchors.py` are a starting point; the absolute
      cosine depends on the frozen weighting, so a diffuse parent or a dominant
      child can misclassify. If genres collapse or sub-genres split wrongly on
      the canvas, tune the two constants (or switch the test to the parent's own
      median track-to-centroid cosine, which self-calibrates per folder).
- [ ] **Optional sibling hue wiggle.** Family tints currently differ only in
      lightness/saturation (`frontend/src/lib/colors.ts` / `backend/services/dir_colors.py`).
      If same-depth siblings still read too alike on the canvas, add a small hue deviation
      that also decays with depth; bump the shared golden vectors in
      `frontend/src/lib/dir-color-vectors.json` (asserted by both suites).
- [ ] **The map stays interactive while a lens fits.** A lens switch keeps the
      previous lens on screen (with the throbber pill stacked under any analysis
      progress), and pointer gestures still act on the *old* lens's positions. Gate
      selection/drag while `model.projectionPending`, or dim the canvas, so a click
      during the wait cannot act on a stale layout. Files:
      `frontend/src/coordinators/canvas-interaction.ts`,
      `frontend/src/components/canvas-view.ts`.
- [ ] **Hovered search row can go stale on live search.** `SearchView.renderResults`
      rebuilds every row on each debounced query, so a hovered row's `mouseleave`
      may not fire and its glow/card can linger. Clear `canvas.hoveredPath` when the
      list rebuilds. Files: `frontend/src/components/search-view.ts`,
      `frontend/src/controller.ts`.
- [ ] **Inspect card follow-ups.** The pinned card (Shift over a dot) has Navigate
      (a nearest/anti-track toggle + distance-filter slider + result focus) and Describe
      (flat click-to-search CLAP terms) tabs, plus the semantic coordinates next
      to the audio features; its folder/cluster/key/BPM elements
      are navigation targets (glow + S/H/F/Shift+S) — see `design-patterns.md`. Still open:
      "same cluster" / "same folder" jumps from the result rows, a `k` control instead of
      the fixed `NEAR_K`/`DESCRIBE_K`, and showing that the similarity score is a cosine, not a
      probability. The distance filter pre-loads the full ranking on pin, so
      `_fetchSimilar` now builds the whole-library matrix on the first pin of a
      session — a warm-up on library load would hide that latency (cached for
      `CACHE_TTL_SECONDS` after that).
- [ ] **M + scroll is canvas-scoped.** `CanvasInteractionController._onWheel` owns the
      preview-volume gesture, so it only fires over the viewport; holding M and
      scrolling over the sidebar instead falls through to the M tap toggle. Move the
      listener to the document (capture) if the gesture should work anywhere.
      Files: `frontend/src/coordinators/canvas-interaction.ts`.
- [ ] **AllMusicCaps description bank is fixed and English-only.** `FACET_BANK`
      (`backend/embeddings/clap_describe.py`) is a ~160-phrase curated
      DJ/electronic list, so the Describe tab only surfaces phrases it contains
      and never this library's own vocabulary. A user-extensible bank, or ranking
      the library's tags/cluster names as candidates, would make it reflect the
      collection.
- [ ] **The semantic axes are hand-authored and reference-calibrated.** `AXES`
      carries a mean/std/reliability fitted on AllMusicCaps v6 vectors from the
      499-track / 21-genre evaluation cohort; the wider live library may drift.
      Re-fit the reference distribution from the live library (cached by
      AllMusicCaps write epoch) when that shows. A validation harness — new axes
      must separate known folder pairs (Techno vs Ambient, …) at |Cohen's d| ≥ 0.5
      — would catch a junk axis before it ships.
- [ ] **Coordinates use the pooled AllMusicCaps mean only.** A section-specific concept
      (a talking-voice interlude, a breakbeat drop) is averaged away by the
      3-segment mean. Scoring each axis against the per-segment vectors and keeping
      the best, tagged with its section, would surface it — the search route
      already does this (`/api/search` best-segment).
- [ ] **Preview audio may need a user gesture.** The preview volume now tapers
      (`previewGain`) and defaults to a moderate 80 %, but a browser that blocks autoplay
      will silently drop the *first* hover's `play()` (`_startPreview` swallows the
      rejection). Unreproduced in headless Chromium, so unconfirmed: if a user reports a
      silent first hover after a reload, catch `NotAllowedError` and show a one-time
      "click to enable preview audio" hint, then retry on the next gesture.
- [ ] **Projection refit progress is phase-level only.** The layout streams its
      phase as `layout_progress` (`compute_projection`'s `on_progress`), so the pill
      and status bar show "laying out" → "landmarks" → "Jacobian" instead of a static
      "Computing layout…". The base `layout` phase itself is still one opaque step:
      neither the sklearn fallback nor mlx-vis exposes iteration callbacks, so a percent
      needs a custom optimize loop (openTSNE's `optimize` is a generator).
- [ ] **Optional: split `coordinators/canvas-interaction.ts`** (~1460 lines, the
      second-largest frontend file after `canvas-view.ts` at ~2110). The ~200 lines of
      fit-view math (`_vpFromWorldBounds`, `_computeFitVP`, `_p80Radius`,
      `_fitViewToTracksPercentile`, `_fitViewToTracks`, `fitView`) are the natural
      seam into a `canvas-fit-view.ts`.
- [ ] **Optional: `lib/event-bus.ts`, `model/persistence.ts`, `api/types.ts`.**
      Extract the EventBus base, localStorage persistence, and shared API response
      types out of `model.ts` / `lib/api.ts`.
- [ ] **ApiClient dependency injection.** `Analysis`, `Embedding`, `Head` and
      `FolderTree` coordinators import `lib/api` directly, while `Search` and
      `Inspect` take injectable fetchers — so only the latter are unit-testable
      without `vi.stubGlobal("fetch")`. Introduce one `ApiClient` interface in
      `lib/api.ts`, add it to each coordinator's deps (defaulting to the module
      singleton), and build the four test harnesses from a shared fake. Files:
      `frontend/src/lib/api.ts`, `coordinators/{analysis,embedding,head,folder-tree}-coordinator.ts`
      and their tests.
- [ ] **Structure preview follow-up.** `_fetchStructure` (`controller.ts`) fetches one
      path per hover — a batched request for the visible tracks would cut the
      round-trips.
- [ ] **Shared lens registry.** Musical lens sources are now backend-owned
      (`MUSICAL_PROJECTIONS` in `backend/embeddings/projection_config.py`), but the
      frontend `BUILTIN_LENSES` list/order and the legacy combined/MAEST/Folder-head
      specs are still mirrored, and `tests/test_layout_prefetch.py` pins ids by hand
      with a "keep in sync" comment. The cluster weights and the feature geometry are
      shared JSON (`frontend/src/lib/cluster-weights.json`, `feature-geometry.json`);
      do the same for the remaining registry, or have the backend test parse
      `lenses.ts`. Files: `backend/embeddings/projection_config.py`,
      `frontend/src/lib/lenses.ts`, `tests/test_layout_prefetch.py`.
- [ ] **CSS base classes.** `trackspace.css` repeats a glass popover shell (~6
      surfaces), a modal backdrop/card (~5), a progress bar (~7), a slider knob (2),
      a scrollbar rule (~12), a truncation triplet (~20) and a list-row hover.
      Extract `.glass`, `.overlay`/`.overlay-card`, `.progress`, `.scroll-thin`,
      `.truncate`, `.list-row`, plus `.tab`/`.chip` base + modifier classes.
      Needs a visual pass (a human verifies taste), so it was deferred.
- [ ] **Tree/row builders.** The head training-folders tree
      (`head-coordinator.ts` `_folderNodeEl`) and the HTMX folder tree share no
      code, and the selected-tracks overlay row and the cluster rows re-build the
      same swatch+label+count row. A shared `buildRow`/`buildTree` would unify
      them; deferred as the smallest payoff of the DOM pass.
- [ ] **Preferences registry.** `model.ts` `saveLS`/`loadLS` list the same ~21
      fields twice with a hand-cast per field, and the four `_migrate*` helpers are
      bespoke. A `PREFERENCES` registry of typed `{key, default, parse, serialize}`
      entries would make both loops; deferred as roughly line-neutral and it risks a
      god-registry if the fields are not truly uniform.
- [ ] **Variable registry.** `COLOR_MODES`/`COLOR_MODE_LABELS` (`lib/lenses.ts`),
      the bloom range keys and max constants (`lib/bloom.ts`) and
      `CLUSTER_WEIGHT_LABELS`/`_DESCRIPTIONS` (`model.ts`) are three parallel
      maps over related ids. One `VARIABLES` table keyed by colour mode would
      remove the risk that a new mode silently misses a bloom slot or label;
      deferred as the three domains (colour by, bloom range, clustering weight) may
      not share enough to justify one registry.
- [ ] **Remaining rendering hot-path follow-ups (from the parallel audit).**
      (a) `analysis-coordinator.ts` / `embedding-coordinator.ts` still call
      `status.update(m)` per SSE `progress` event; coalesce to one rAF/100 ms tick
      and batch worker progress server-side (`backend/jobs/worker.py`,
      `routes/api_embeddings.py`). (b) The filter-slider `input` still emits
      model `"change"` per tick, rebuilding tag panels/properties/playlist/folder
      tree and sync `saveLS`; coalesce the DOM fan-out and persist on settle.
      (c) `CanvasView._updateTooltip` still calls `buildTooltip` on every pan
      frame for a pinned/hovered track; cache the built card keyed by model
      revision/track identity. (d) Tempo/key colour strings are still generated
      and parsed per visible track per frame; cache linear RGB per track with
      colour-mode invalidation. (e) Cap WebGL target DPR at 2 on DPR-3 displays
      (`lib/webgl-layer.ts`, `PointLayer` viewport/depth targets).
      (f) Server: cache status while `running` by `write_epoch`/queue epoch and
      split `coverage_only` from layout-revision hashing; raise idle worker sleep
      / pre-check before `BEGIN IMMEDIATE`; run projection fits off the request
      thread and hold one `user_projection()` slot around the 2-D+3-D pair.

### Backend

- [ ] **The map's "analysis ready" gate spans external roots.** `ensureAndProject`
      (`frontend/src/coordinators/embedding-coordinator.ts`) keys on
      `tracks_pending_maest/rhythm` across *all* roots, but the default layout is
      library-only. A large external root being analysed still holds the map on the PCA
      preview even though none of its tracks are in the default fit. Scope the gate to
      library tracks, or fetch the layout once the library slice is complete.
- [ ] **Clustering still includes external roots.** `/api/clusters` and `ClusterStore`
      build over every root, while the default 2-D layout is library-only. Decide
      whether cluster assignments and cluster colouring should follow the projection
      scope or stay whole-library (the supervised head already learns from library
      folders only).
- [ ] **`services/analysis_pipeline.py` — split if it grows again.** Handlers are
      already one factory function per stage; the cluster store and the enqueue helpers
      are the natural next seams.
- [ ] **Drop the dead generation helpers.** `coverage.build_generation_work` and
      `clap.batch_ensure_embeddings` have no callers since the durable queue took
      over (the queue's `enqueue_library_work` filter supersedes them); remove them
      and their re-exports in `embeddings/__init__.py` / `layout.py`.
- [ ] **Predicted folders are recomputed per fetch.** `GET /api/supervised/predictions`
      walks the whole library and re-reads every cached `supervised` row on the first
      selection of the *Predicted folder* colour mode (and again after each head
      change). It is a pure function of the cached rows + the head's centroids, so
      cache the payload server-side keyed on the head run id and serve it until the
      head changes. Files: `backend/services/analysis_pipeline.py`
      (`supervised_predictions`).
- [ ] **Cheaper loudness envelope for `structure` — chromaprint idea rejected.** `fpcalc`
      runs with `-length 120`, so it only decodes the first ~2 minutes, not the whole
      track; raising the length would change every fingerprint/cache key. A future
      streaming block decode at native sr could avoid the 61 MB whole-track buffer and
      soxr resample (~9% of structure CPU) but changes the envelope slightly
      (`STRUCTURE_VERSION` bump, cheap backfill).
- [ ] **Terminal model-load failure leaves gated jobs pending forever.** A worker gated
      on `is_model_ready()` waits indefinitely when `load_model()` failed (e.g. missing
      weights or an import error); the error string is in the status payload but the
      queued jobs never fail or clear. Consider a tri-state readiness (loading / ready /
      failed) so a terminal failure fails the batch with `retry=False` (and the broken
      state surfaces in the problems list) instead of spinning forever. Files:
      `backend/app.py` worker gates, `backend/jobs/worker.py`.
- [ ] **Invalidate `supervised` rows when an input encoder version changes.** The head
      records `source_versions` in its meta, but `cache_version()` only returns the run
      id, so a MAEST/CLAP/rhythm version purge leaves stale supervised projections mixed
      with the new vectors until the user retrains. Make the effective supervised
      version depend on `(run_id, source_versions)` (or purge + enqueue a retrain on
      mismatch) so layout/cluster never consume a mismatched head. Files:
      `backend/embeddings/supervised.py`, `backend/services/analysis_pipeline.py`.
- [ ] **Finish consolidating UI status into one store.** The backend now shares model
      readiness / generating progress (`services/status_payload.py`) and the jobs SSE
      snapshot carries queue + models + clusters, but `EmbeddingCoordinator` still polls
      `/api/embeddings/status?models_only=1` every 3 s and `AnalysisCoordinator` fetches
      coverage separately. Folding models/clusters/coverage into one `/api/status`
      snapshot consumed by both coordinators would remove the last duplicate poll and
      the two SSE interpretations. Files: `frontend/src/coordinators/*`, `backend/routes/`.
- [ ] **Slow SSE subscribers are evicted silently.** `EmbeddingBroadcaster.publish`
      drops a full queue permanently while the HTTP connection stays open (only
      keepalives thereafter). Either drop-oldest per subscriber or end the stream so the
      browser reconnects with a fresh snapshot. Files:
      `backend/services/embedding_broadcaster.py`.

## Analysis speed — round 2 candidates (need decision/measurement)

- [ ] **MAEST adaptive excerpt count — measured and rejected.** On the 42-track
      GENRES sample, 2×30 s (20/80) gave −25% `analyze_batch` time (0.323 → 0.242
      s/track) but changed 14% of top-1 Discogs styles, lowered kNN retrieval and
      shifted genre-spanning flags (dispersion corr 0.896); 1× centre was −46%
      but 0.805 min embedding cosine and no dispersion signal. Keep 3 excerpts;
      numbers in `audio_pipeline.md` → *MAEST model management*. Do not revisit
      without a larger offline retrieval cohort.
- [ ] **Cheaper tempo window — measured and rejected.** On a 48-track GENRES sample,
      15/12/10 s central slices cut `features` 269.5 → 211.8 / 177.2 / 153.1 ms/track
      (−21% / −34% / −43%) but changed 8–12% of tempos (features exact vs 20 s:
      44/48, 43/48, 43/48; 10 s adds non-octave errors) and danceability depends on
      tempo, so adoption needs `FEATURES_VERSION` 9 + backfill. Keep 20 s; numbers in
      `audio_pipeline.md` → *Audio feature extraction*. The 499-track cohort is still
      unvalidated (48-track sample only).
- [ ] **Progressive tiers / draft map.** Structure gating was measured on a 28-track
      GENRES sample and **reverted**: time-to-map stayed 9.50 → 9.43 s (noise;
      structure ran fully in MAEST's shadow) while all-stages drain rose ~29%
      (9.50 → 12.27 s). Still open: a tiered hint/draft map after MAEST only (and/or
      hover/seek-driven structure, only if a larger-scale benchmark shows contention).
- [ ] **Bundle CLI first-call import overhead.** `embedding_bundle` lazily imports
      encoder modules just to read the per-source version constants on first
      export/import (~3.1 s torch/transformers import). Move the constants to a
      light `embeddings/versions.py` re-exported by the encoders if the CLI matters.
      Files: `backend/embeddings/embedding_bundle.py`, `clap.py`, `maest.py`,
      `mert.py`, `librosa_audio_features.py`, `rhythm_features.py`, `structure.py`.
      (Portable embedding bundles themselves are done: format/validation/benchmarks
      in `audio_pipeline.md` → *Portable embedding bundles*.)
- [ ] **Storage/RAM follow-ups from the round-2 audit.** Layout caches are entry- not
      byte-capped and store fat JSON path lists (`layout_cache`: 32 rows, ~30 MB of path
      JSON vs 3.9 MB coords on the real DB); feature/blob reads do avoidable
      `.copy()`/`astype(copy=True)` allocations. (`tsne_fit_cache` pruning/compression is
      done: keep 6, `TSF2` deflate; numbers in `audio_pipeline.md` → *Projection
      methods*. Float16 blob storage is done for `clap`, `clap_segments`,
      `maest_layer7`, `mert_l19`; numbers in *Independent versioning per source*.)
      Files: `feature_cache.py`, `layout.py`.
- [ ] **Trace the remaining perceived-latency items.** Frontend `status.update`/DOM
      rebuild runs per `progress` event (coalesce to ~4–10 Hz); `/api/jobs/enqueue`,
      `/api/similar` and `api_imprint` still use the uncached
      `build_track_infos_fn`; `EmbeddingCoordinator` still polls
      `/api/embeddings/status?models_only=1` every 3 s.

## Product roadmap (analysis)

Ordered roughly by expected value. Each is additive to the cached feature store —
none require re-running an encoder over the library.

- [ ] **Playlist labels.** Playlists do not exist in the product yet; when they do,
  they are another noisy label source for the same head (the training recipe already takes
  a label vector, so this is a data-plumbing change, not a new model).
- [ ] **Search follow-ups.** Folder-scoped search (`folder` param) and a minimum-score
  threshold / "select all" affordance. Fit-on-focus, live search (`SearchView`
  debounce, `SEARCH_DEBOUNCE_MS`), and hybrid metadata + semantic search with
  result-dot map highlights are done. The backend `/api/search?field=1` landmark
  sample is now unused by the frontend and can be removed if no other caller wants it.
- [ ] **Persist cluster results.** `ClusterStore` is in-memory; a restart now
  self-heals one re-cluster at startup (`app.main`), which recomputes in seconds at
  current library size. Persist only if that startup cost stops being negligible.
- [ ] **Explore better aggregation of multi-segment embeddings.** Per-source pooled
  vectors are currently an **unnormalized arithmetic mean** over the up-to-3
  excerpts: MERT temporal-means valid frames per layer then `np.stack(...).mean(axis=0)`
  in `analyze_batch_layers` (missing excerpts dropped), CLAP averages its 10 s
  segment vectors (per-segment vectors still cached in `clap_segments` and used by
  `/api/search`), MAEST pools its blocks the same way. Averaging can distort: it is
  a centroid rather than a set of sections (a distinctive drop/breakdown diluted by
  generic excerpts), unnormalized mean weights excerpts by magnitude rather than
  direction, a centroid of vectors on a curved/anisotropic manifold can sit
  off-manifold, and within-excerpt temporal mean dilutes short events. Reasonable
  cheap default for whole-track similarity and matches the offline extractor, but
  lossy and never ablated. **Per-excerpt storage is done** (`mert_excerpts`
  (n, 24, 1024) float16, `maest_excerpts` / `maest_excerpts_logits` /
  `maest_excerpts_layer7`, `clap_segments`; `MAEST_VERSION=2`, `MERT_VERSION=7`,
  CLAP unchanged). Remaining: run the ablation — compare arithmetic mean vs
  spherical/normalized mean vs max/best-excerpt similarity across MERT per-layer,
  MAEST embedding/logits/layer7 and CLAP, using the cached per-excerpt vectors, and
  only adopt a new aggregator if it wins on the offline retrieval harness before
  bumping a source version. Files: `backend/embeddings/mert.py`,
  `backend/embeddings/clap.py`, `backend/embeddings/maest.py`,
  `backend/embeddings/feature_cache.py`.

## Offline genre benchmark (heldout microgenre evaluation)

The benchmark itself is a README section: *Offline genre benchmark*; findings and presets
are single-sourced in `audio_pipeline.md` → *Genre-space evaluation conclusions (October
2026)*. Code: `backend/experiments/genre_space/`. The scale-500 run and listening pass are
done. The detailed, sliced plans for the work below live in `embedding-next-steps.md`:

- [ ] **WS 1 follow-up — single-pass L7 timing and peak RSS.** MERT live parity is done
  (Dec 2026: production `_extract_l19` matched an independent full forward, the frozen
  extractor matched production within `1.14e-5`, `MERT_VERSION=6` captures all 24
  hidden layers, and the early-stop pre-hook was checked across 6 alternating warm runs
  with no measurable delta). The 6-probe MERT extract recorded peak RSS ~864 MB and MPS
  driver ~4.76 GB. Still capture single-pass L7 wall-clock/GPU-time removal
  (~99 ms/3-excerpt) plus peak RSS / MPS memory for `maest_layer7` alongside the 24
  `mert_l*` columns (and re-measure the full MERT pass on real batches). Do not mark
  these measurements done until actually taken.
- [ ] **WS 3 follow-up — AllMusicCaps listening audit after the production switch.**
  Production now uses AllMusicCaps v6 (`backend/embeddings/allmusiccaps.py`); the
  offline comparison stays browsable with inline audio via
  `python -m backend.experiments.search_eval.demo` (AllMusicCaps beat CLAP, FIGMA and
  MuQ-MuLan on short, descriptive and compound queries; fusion did not help). Use the
  demo to audition top-five results and preview sections (folder/proxy metrics cannot
  judge mood/texture/space/voice or preview accuracy), and review the CC BY-NC-SA 4.0
  license before distributing the app.
- [ ] **WS 6 — Semantic steering follow-up.** Offline AllMusicCaps additive slider
  (`unit(q + alpha * axis_direction)`) is prototyped in
  `backend/experiments/search_eval/steering.py` and browsable in the same demo: alpha
  0.25–0.5 keeps genre NDCG near baseline while nudging brightness/tempo, but the bass
  proxy failed and the published MuQ SAE cross-check collapsed preservation. Next:
  audition the seven axes (especially bass and mood/texture/space/voice), then design
  the UI slider (alpha 0–1, default ~0.5) only if listening passes. Files:
  `backend/experiments/search_eval/steering.py`, `backend/experiments/search_eval/demo.py`,
  `backend/experiments/search_eval/demo.html`.
- [ ] **WS 4 — Larger real microgenre validation, if viable.** The 33 eligible depth-2
  parents gave tiny per-parent query counts (often nq=1), so confidence is low; a bigger
  real cohort would firm it up. `genre_full` is recorded and selected, not proven at scale —
  no further model grid is planned. Plan: `embedding-next-steps.md` → *WS 4*.
- [ ] **WS 4 — Confidence intervals as generic scoring code.** The L7/MERT pair bootstrap
  is done; generalise `scoring.py` so any recipe comparison reports CIs without a bespoke
  analysis pass. No further speculative model tests are planned. Plan:
  `embedding-next-steps.md` → *WS 4*.

## AllMusicCaps lens fit (report, Dec 2026)

After the production semantic swap to AllMusicCaps v6, the 13 current lens entries were
analysed against the same question: does the 512-D joint audio/text embedding carry
genre, timbre, mood, harmonic or rhythm information useful to that lens? AllMusicCaps
is trained on Discogs metadata + ~245k album-review-derived descriptions, so it is a
strong semantic/genre/tag space and a credible mood/timbre-texture source, but it has
no key/chord supervision and no exact-tempo output. Its text-retrieval win
(`data/search_eval/demo.json`: 41.4% / 41.6% NDCG@10 on short / descriptive prompts vs
legacy CLAP 12.2% / 15.8%) is not proof of better audio-cluster geometry.

**Prior/current CLAP role.** CLAP previously powered: the Combined map (`clap` weight
0.10), the Folder-head input (0.10), the `genre_full` tunable slot (0.00), Mood axes,
Tags semantic weighting, and the Describe/search text tower. The old CLAP-only lens id
is now a legacy alias to Timbre/MERT L14. The current Timbre, Rhythm, Mood, Harmony
and Tagging maps are MERT single-layer maps; MAEST genre is pure MAEST; Camelot wheel
and Tempo spiral are deterministic DSP lenses.

**Coalesced fit.**
- **Keep/use AllMusicCaps:** Combined map (0.10), Folder-head input (0.10 after retrain),
  Tags/Describe/search, Mood axes (already reads pooled AllMusicCaps + refitted AXES).
  Genre (`genre_full`) stays at `clap: 0.00` until an audio-geometry ablation clears.
- **Test as lens candidate (after v6 backfill):** Timbre (strongest candidate; currently
  MERT L14), Mood projection (credible complement; currently MERT L16), Tagging
  (complement; currently MERT L22), plus Combined/Genre weight sweeps and Describe prompt
  audit. Text steering shows real but coarse movement on brightness/bpm/mood/texture;
  bass proxy did not move reliably.
- **Keep specialised sources:** Rhythm (MERT L21; DSP is stronger on tempo/beat),
  Harmony (MERT L4; AllMusicCaps has no key/chord supervision), Camelot wheel and Tempo
  spiral (DSP key/mode/tempo), MAEST genre (trained Discogs logits). Do not replace
  these on retrieval/self-proxy evidence.
- **Correctness guard:** `project_supervised_missing` now skips a head whose recorded
  `source_versions` differ from current encoders (via `bundle_version_mismatches`),
  preventing a CLAP-v5 head from silently projecting AllMusicCaps-v6 vectors; covered in
  `tests/test_supervised.py`. The head still needs retraining after backfill.

- [ ] **Retrain the Folder head after the AllMusicCaps v6 backfill.** Let the startup
      backfill drain, retrain via *Train* in Folder head, verify
      `supervised_head.json` records `source_versions.clap == 6`, then compare folder
      prediction quality with the old run before touching `SUPERVISED_INPUT_WEIGHTS`.
      Files: `backend/services/analysis_pipeline.py`, `backend/embeddings/supervised.py`.
- [ ] **Timbre lens A/B (highest-priority lens experiment).** Compare `clap`
      (AllMusicCaps) only vs `mert_l14` only vs a blend (e.g. 0.7/0.3) on the same
      cohort: timbre/texture descriptor agreement, held-out genre/NDCG and a listening
      pass for instrument/texture/brightness. Keep `MERT L14` until the blend wins;
      change `MUSICAL_PROJECTIONS["timbre"]` + `frontend/src/lib/lenses.ts` in lockstep
      and bump the lens cache version if adopted. Files:
      `backend/embeddings/projection_config.py`, `frontend/src/lib/lenses.ts`.
- [ ] **Mood projection lens A/B.** Compare `mert_l16` only vs `mert_l16 + clap`
      (e.g. 70/30) vs `clap` only with a listening/holdout mood check (MERT L23 is
      another candidate from the layer-proxy table). Note Mood axes already uses
      AllMusicCaps; keep the map on L16 unless the blend wins. Files:
      `backend/embeddings/projection_config.py`, `backend/embeddings/mood.py`.
- [ ] **Tagging lens A/B + Describe audit.** Compare `mert_l22` only vs
      `mert_l22 + clap` (50/50) vs `clap` only on tag/descriptor agreement (not text
      search NDCG), and audit `FACET_BANK` top matches with AllMusicCaps (threshold
      `MIN_SIMILARITY=0.35` already lets ~96% of the evaluation cohort through). Files:
      `backend/embeddings/clap_describe.py`, `backend/routes/api_describe.py`,
      `backend/embeddings/projection_config.py`.
- [ ] **Genre / Combined weight sweeps.** Add the AllMusicCaps `clap` block (512-D)
      as a sixth source to the frozen 499-track genre-space cohort; sweep `genre_full`
      weights 0.05/0.10/0.15 against the current recipe with paired bootstrap CIs and
      broad-P@10/micro-P@5 scoring. Separately sweep Combined `clap` 0.10/0.15/0.20
      against cluster purity/neighbour metrics. Promote only if evidence clears zero
      and map legibility holds. Files: `backend/experiments/genre_space/`,
      `backend/embeddings/projection_config.py`.
- [ ] **Mood axes validation.** The refitted AllMusicCaps v6 `AXES` constants are
      fitted on the 499-track / 21-genre cohort; on 143 held-out tracks check axis
      correlation, p10/p50/p90 stability and human/listened mood agreement before
      trusting the lens. Files: `backend/embeddings/mood.py`,
      `backend/embeddings/clap_describe.py`, `backend/experiments/musical_lenses.py`.

## Analysis performance

Making the pipeline faster. Ordered roughly by expected value; measure before and after.
Baselines and measured conclusions live in `audio_pipeline.md` → *Per-stage throughput*.

### Parallelism

- [ ] **Features process pool: cut child startup.** Each spawned child re-imports
      `backend.app` (hence torch, ~3.5 s) before `warm()` builds its madmom
      processors. A `forkserver` pool with a lightweight preload, or a dedicated
      worker entrypoint, would remove that; only worth it if the server is restarted
      often relative to library size.
- [ ] **Tune `scan`.** `batch_size=8` with `TRACKSPACE_FPCALC_CONCURRENCY`
      (default `min(8, cpus)`). Measure whether fpcalc subprocesses or the SQLite
      writes are the limit and raise only the one that is.
- [ ] **Structure pool sizing.** The `structure` stage runs 4 threads by default
      (`TRACKSPACE_STRUCTURE_WORKERS`; measured ~2.1× at 4 on a 16-track sample).
      Sweep the worker count on the real library and confirm threads stay ahead of a
      process pool as the library (and decode mix) grows.
- [ ] **Parallelise within a stage.** `features` and `maest` decode per track
      sequentially; a small per-stage thread pool (decode+compute) could overlap the
      locked open with DSP/GPU work without adding workers.
- [ ] **Share one 30 s decode between `features` and `rhythm`.** They currently decode
      the same file twice (20 s and 30 s centered windows at 22.05 kHz). Decoding 30 s
      once and slicing the central 20 s for the 6-D vector halves that decode; verify
      the edge-resampler delta is numerically negligible before deciding whether a
      version bump is warranted. Files: `backend/services/features_worker.py`,
      `backend/embeddings/librosa_audio_features.py`, `rhythm_features.py`.
- [ ] **MERT homogeneous-length batching.** `mert.analyze_batch` groups by exact sample
      length, so a short/edge excerpt splits a chunk into an extra forward. Padding all
      segments to a fixed 30 s (as MAEST does) would make each batch one subgroup;
      measure timing/parity together with the real-weight MERT run. Files:
      `backend/embeddings/mert.py`.
- [ ] **Cap main-process torch threads under concurrent stages.** No
      `torch.set_num_threads` call exists; MAEST's CPU mel front and the supervised head
      default to all cores while the features process pool and structure threads run
      concurrently. Measure whether capping main-process torch/OMP threads reduces
      contention under a full pipeline run.
- [ ] **One startup/lifecycle reclaimer and clean worker shutdown.** Every worker calls
      `reclaim_expired()` on its own timer (a nine-worker stampede at startup), and
      `WorkerPool.stop_all()` is never called so shutdown leaves in-flight leases. Move
      reclaim to one pool-owned timer and join workers on shutdown. Files:
      `backend/jobs/worker.py`, `backend/trackspace_state.py`, `backend/app.py`.

### Acceleration

- [ ] **Fix missing `hop_length` in `librosa.feature.tempo()` calls.** In
      `backend/embeddings/librosa_audio_features.py` (`extract_audio_features_and_warning`
      and `_compute_danceability`), the onset envelope uses `_FEATURE_HOP=1024` but
      `librosa.feature.tempo()` is called without `hop_length` (defaults to 512), which
      distorts the librosa fallback and `reconcile_tempo_octave()`'s reference (it fired
      6/48 vs 4/48 with corrected hop on the benchmark sample). Fixing it changes cached
      features (tempo/danceability) → bump `FEATURES_VERSION` with a backfill.
      Files: `backend/embeddings/librosa_audio_features.py`.
- [ ] **Stop using libsndfile for MP3 (correctness, not speed).** It is the SIGBUS
      source (`audio_pipeline.md` → *Audio decoding*) and forces the open lock.
      **The original `torchaudio` plan is stale:** on torchaudio 2.11 the sox/ffmpeg
      file backends are gone — `torchaudio.load` raises `ImportError: TorchCodec is
      required` (torchcodec is not installed). So this now means adding torchcodec +
      FFmpeg shared libs, or shelling out to the `ffmpeg` already on PATH.
      Measured: an `ffmpeg` subprocess is *not* faster (equal on whole tracks,
      ~2.7× slower per 15 s segment from process spawn), so the only win is
      dropping `_DECODE_LOCK` for the SIGBUS invariant.
- [ ] **MAEST mel front end.** Already batched: `analyze_batch` stacks every
      excerpt of the claimed batch (up to `batch_size * MAEST_NUM_SEGMENTS`) into one
      `_mel(wave)` call, not three per track. The remaining CPU mel cost is the
      front end itself, which would need a different transform or device split.
- [ ] **Re-validate the single-net tempo default.** `TRACKSPACE_MADMOM_FAST`
      defaults to the single BLSTM (~4× faster; 26/29 tracks within 1 BPM), with
      `reconcile_tempo_octave()` guarding the exact half/double lock against librosa;
      `TRACKSPACE_MADMOM_FAST=0` restores the ensemble. `FEATURES_VERSION` was
      bumped to 8 for the recipe change; validate against a labelled tempo set before
      relying on it further.
- [ ] **openTSNE fit cache is cold on the first request after a restart.**
      The fitted embedding + PCA basis persist in `tsne_fit_cache` and the cache is on by
      default, so a restart transforms rather than refits — but the blob is loaded lazily
      on the first request. Preload it at startup, or accept the one cold request.
      Files: `backend/embeddings/projection_backends.py`,
      `backend/embeddings/feature_cache.py`.
- [ ] **Projection backends: re-benchmark after a torch/librosa bump.** mlx-vis only
      wins below ~7k tracks (n=7k: 10.4 s vs sklearn 12.8 s; n=10k: 24.6 vs 19.3;
      n=14k: 45.6 vs 42.0), so the 10k `TRACKSPACE_MLX_TSNE_MAX_POINTS` cap is
      conservative but correct — raising it would regress. Note mlx-vis raises
      `UnboundLocalError` on a pre-reduced float32 matrix (its PCA branch expects the
      raw input); `_project_tsne_fallback` passes the raw composite, so this is latent —
      do not "optimise" by pre-reducing there. Also: the fallback chain does not pass
      the production 50/0 iteration budget through, so the map differs by backend —
      decide whether to thread `OPENTSNE_N_ITER` / `OPENTSNE_EARLY_EXAGGERATION_ITER`
      through or accept and document the difference. Files:
      `backend/embeddings/projection_backends.py`.

### Dependencies

- [ ] **AllMusicCaps v6 backfill and supervised-head retrain.** The production swap
      (`EMBEDDING_VERSION=6`) purges every cached v5 `clap` row on next startup and
      the queue's startup backfill regenerates `clap` / `clap_segments` /
      `clap_segment_pos` with AllMusicCaps (decode-dominated, likely tens of minutes
      on the real library). Until it drains `/api/search`, Describe and Mood have no
      current-version vectors. Let it drain, check real-track search/describe/mood,
      then retrain the head via *Train* in Folder head — it consumes the `clap`
      block (`SUPERVISED_INPUT_WEIGHTS`) and is stale until retrained. Files:
      `backend/embeddings/allmusiccaps.py`, `backend/embeddings/clap_describe.py`.
- [ ] **Rename the legacy `clap` source key and columns to model-neutral names.**
      Production is AllMusicCaps behind the old `clap` cache source id/columns
      (`clap_embedding`, `clap_segments`, `clap_segment_pos`) and weight key; a
      schema/projection migration would remove the naming mismatch. Files:
      `backend/embeddings/feature_cache.py`,
      `backend/embeddings/projection_config.py`,
      `frontend/src/lib/cluster-weights.json`.
- [ ] **`madmom` is unmaintained** (last release 2020) and already emits
      `pkg_resources` (removal slated) and NumPy 2.4 `align=0` deprecations. It will
      break on a future setuptools/NumPy. Evaluate replacing the tempo/key estimators
      or vendoring the two processors we use.
- [ ] **`libsndfile`/mpg123 thread safety.** Track the upstream fix for the
      `mpeg_decoder_init` FIXME and drop `_DECODE_LOCK` when it lands.
- [ ] **Pin the GPU/ML stack.** `torch` 2.11 / `mlx-vis` 0.7 are
      unpinned floors; a breaking change would land silently. Add upper bounds for the
      ones that affect embeddings.

### Profiling & benchmarks

- [ ] **AllMusicCaps `max_batch` sweep.** The 499-track evaluation run measured
      ~31 s for 1497 excerpts (decode-dominated); production defaults to 8 tracks
      (24 segments) per batch. Low priority; sweep `max_batch` vs MPS memory if a
      profile puts the stage near the top.
- [ ] **Purge leftover EffNet cache rows.** `data/audio_features.db` still holds
      `effnet_embedding` / `effnet_version` columns and rows from before the source
      was deleted (~48 MB at 9.5k tracks), and `data/models/discogs-effnet-*.onnx`
      is still on disk. `data/` is gitignored and nothing reads them, so this is
      only worth doing if the disk footprint matters.
- [ ] **Cold vs warm end-to-end run.** The harness gives the warm per-track sum
      (~1.18 s/track across scan+features+structure+maest+clap ≈ 51 tracks/min, so
      ~3.5 h for 10.8k tracks), but a full `force` re-analysis wall-clock and a
      no-op re-run are still unrecorded; capture both.
- [ ] **MAEST batch-size sweep — the top per-track lever.** MAEST is the slowest
      stage (~0.4 s/track), so its batch size is the remaining lever now that
      `torch.compile` is ruled out. A sweep on a **quiet** machine was inconclusive
      under load (batch 1/2/4/8/16 spread ~70–150 tracks/min with no clean winner;
      the loaded machine's run-to-run spread exceeded the effect). Re-run
      `tests/profile_pipeline.py --stages maest --maest-batch N --repeat 3` when idle.
      If the machine never goes idle, an interleaved batch-N pair under identical load
      is still more informative than one under-load run, because the ratio cancels the
      load.
- [ ] **Peak RSS / GPU memory.** No memory baseline exists; capture peak RSS and MPS
      allocation per stage before adding workers or batches.
- [ ] **Cluster/projection timing at scale.** `DEFAULT_RESOLUTIONS` and k=20 were
      calibrated at ~9.5k tracks; re-measure once the library doubles.
- [ ] **Layout-evaluation: score the remaining generated galleries.** The
      scaling benchmark (`backend/benchmark_layout_scaling.py`) scores selected
      recipe sets across library sizes, and `hierarchy-ramps-timings.json` scores
      the 14 fraction/density/gamma recipes at the 7,153-track library-root
      cohort. Still missing: per-artifact neighbourhood-recall for `base`, the
      `budget`/`scale`/`early`/`mixes`/`ablation` sets, and the
      `hierarchy`/`hierarchy-budget`/`hierarchy-depth` galleries (the other
      built-in sets have a full-scale scaling report). Apply
      `backend/embeddings/layout_fidelity.py` to every map already generated; do
      not regenerate just to score. Questions: do the 500/1000/2000 coarse samples
      seed landmarks that survive the refinement, is there a coarse-budget floor,
      and does multilevel depth beat a two-level map at the same final budget?
      Files: `backend/embeddings/layout_evaluation.py`,
      `backend/benchmark_layout_scaling.py`.

## Projection speed and quality follow-ups

Open questions from the projection work. Settled experiments (the early-phase and
neighbourhood sweeps) are not re-listed; measured conclusions live in
`audio_pipeline.md` → *Projection methods*.

- [ ] **Hierarchical explorer — viewport-driven detail and local refinement.**
      The k-means tree layout (`embeddings/hierarchical_layout.py`) is now the
      production default (flat `method=tsne` is the opt-in switch). Next
      milestone: render-only level-of-detail from the same tree, then optional
      anchored/local refinement with fixed external context and deterministic
      global reconciliation; measure replay drift, search-to-item and boundary
      recall before enabling local computation.
- [ ] **Production-projection benchmark default.** `backend/benchmark_production_projection.py`
      still measures the flat `_fit_tsne` opt-in after the hierarchical default
      switch; add a layout-mode/case switch (or route its default through
      `_fit_hierarchical`) so its "production" label matches the app default.
- [ ] **Hierarchy benchmark multi-seed + full-catalog repeats.** Run
      `backend/benchmark_hierarchical_layout.py` over seeds 42/43/47 and repeats,
      including `genre_full`, worst cross-boundary queries and retained affinity
      mass; current artifacts are one seed at 7,151 and the full catalog.
      Affinity guidance matched or slightly trailed jitter on the real cohort;
      keep guidance as an experiment until it wins a paired multi-seed gate.
- [ ] **Weighted t-SNE surrogate for coarse cluster levels.** The prototype uses
      equal-mass openTSNE fits on cluster centroids and only a quadratic
      affinity pull for expansion; evaluate a mass-weighted objective validated
      against finite differences before adding more hierarchy levels.
- [ ] **Centroid fidelity regression check.** Add a forced Barnes-Hut centroid
      control alongside `centroids` in `backend/benchmark_production_projection.py:301`
      and compare multiple cohorts before setting recall tolerances. Recipe 15
      lost ~1 percentage point of default recall@100 on the 7,151-track cohort.
- [ ] **Original-space neighbour audition.** Add playable kNN results independent of
      2-D positions — a hover-play view of nearest neighbours in the *unprojected*
      composite space would separate representation limits from projection limits (the
      user observed CLAP/rhythm-only maps are diffuse). Reuse the experimental score
      CSV/ranking; the metric harness is done, the UI is not.
- [ ] **Measure request-level first projection after a restart** on the real library.
      The cache wins in `audio_pipeline.md` → *Projection caching* are measured per
      call only; capture the actual first `/api/embeddings/projection` latency
      (queue + gather + fit + Nyström, not the benchmark's pipeline estimate) and a
      warm re-run. The gallery's per-recipe PCA is recomputed and UMAP pays a JIT
      cost on a fresh process, so include one cold gallery generation too.
- [ ] **Per-track `has()` / per-job SQLite connection churn in analysis workers**
      (`services/analysis_pipeline.py`, `embeddings/feature_cache.py`,
      `jobs/queue.py`) is deliberately unchanged: invariant 11 closes the handle
      per call for FD-leak reasons, and the gain would be ~0.1 ms/call. Accepted
      unless profiling shows analysis throughput is connection-bound; do not hold
      connections across rows.
- [ ] **Split `backend/embeddings/layout_evaluation.py`**: the seams
      are recipes + registry / fit primitives + alignment / generation + manifest
      IO.
