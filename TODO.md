# Trackspace — engineering TODO

Remaining, actionable work only. Completed work and the reasoning behind it live in
the docs: `architecture.md`, `ui_conventions.md`, `audio_pipeline.md`,
`design-patterns.md`.

Ordered top to bottom by priority × leverage: fix broken or confusing behavior and
correctness first, then lens/map quality, UX gaps, performance and experiments,
and finally refactors and housekeeping.

## P1 — Lens, representation & map quality

### AllMusicCaps lens fit (report, Dec 2026)

After the production semantic swap to AllMusicCaps v6, the 13 current lens entries were
analysed against the same question: does the 512-D joint audio/text embedding carry
genre, timbre, mood, harmonic or rhythm information useful to that lens? AllMusicCaps
has a strong semantic/genre/tag space and is a credible mood/timbre-texture source, but
no key/chord supervision and no exact-tempo output. Its text-retrieval win
(`data/search_eval/demo.json`: 41.4% / 41.6% NDCG@10 on short / descriptive prompts vs
legacy CLAP 12.2% / 15.8%) is not proof of better audio-cluster geometry.

**Current decisions.** Combined map uses AllMusicCaps at `clap: 0.10`; Folder-head input
`0.10`; `genre_full` stays at `clap: 0.00` until an audio-geometry
ablation clears. Timbre, Rhythm, Mood and Tagging use single MERT layers.
Harmony blends L4 with key evidence. Camelot and Tempo are deterministic.
AllMusicCaps already drives Tags/Describe/search and Mood axes. Correctness guard
implemented in `b208e25`: `project_supervised_missing` skips a head whose recorded
`source_versions` differ from current encoders (via `bundle_version_mismatches`),
covered in `tests/test_supervised.py`; the Folder head was retrained with all seven
input sources on clap v6 (2026-12-31).

- [ ] **Re-measure the default match floor on the real library.** The imprint panel's
  **Match floor** slider now previews matched/unmatched counts at any percentile
  (`match_percentile`, computed from the head's stored quantiles), but
  `DEFAULT_MATCH_PERCENTILE` is still the untuned 5th percentile. Sweep the slider on
  the real library / a representative imprint folder and adjust the default (or leave 5
  with a recorded rationale). Files: `backend/embeddings/supervised.py`,
  `audio_pipeline.md` → *Match floor*.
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
- [ ] **Audition contrastive describe picks and tune the heuristic weights.**
  `rank_descriptions` now adds `CONTRAST_WEIGHT=0.75 * local neighbour excess` and
  greedy MMR diversity (`DIVERSITY_WEIGHT=0.4`, `FACET_PENALTY=0.02`) over the
  expanded 10-facet bank. Listen on tracks with distinctive instruments/vocals to
  check whether generic neighbourhood terms truly drop out and whether the contrast
  picks are accurate (not just unusual); sweep the two weights and `DEFAULT_NEIGHBOR_K`
  on a labelled cohort. Optional follow-up: generate phrasing paraphrases with a tiny
  local LLM, but only adopt if listening and coverage beat the expanded static bank.
  Files: `backend/embeddings/clap_describe.py`, `backend/routes/api_describe.py`,
  `backend/services/similarity.py`, `research.md`.
- [ ] **Genre / Combined weight sweeps.** Add the AllMusicCaps `clap` block (512-D)
  as a sixth source to the frozen 499-track genre-space cohort; sweep `genre_full`
  weights 0.05/0.10/0.15 against the current recipe with paired bootstrap CIs and
  broad-P@10/micro-P@5 scoring. Separately sweep Combined `clap` 0.10/0.15/0.20
  against cluster purity/neighbour metrics. Promote only if evidence clears zero
  and map legibility holds. Files: `backend/experiments/genre_space/`,
  `backend/embeddings/projection_config.py`.
- [ ] **Listen for structural false positives.** Compare ABA breakdowns and
  gradual builds with the two excerpt measures in `clap_describe.segment_zscores`.
  Check beatless against annotated pulse presence and Voice axes on instrumental
  tracks before treating those contrasts as presence detectors.
- [ ] **Mood axes listening validation.** Rate contrasting tracks in each quadrant
  for perceived mood and energy, especially instrumental tracks with little melody.
  The caption comparison in `research.md` measures redundancy only. Compare ratings
  against `backend/embeddings/mood.py` percentiles.

### Lens mappings & source comparability

The source-normalisation rationale is in `audio_pipeline.md` → *Composite vector
construction*. (`PROJECTION_RECIPE_VERSION` is currently 17.)

- [ ] **Check tempo estimates across genres.** Compare fast and slow subsets
  before using section votes for the tempo spiral. The prior in
  `backend/benchmark_tempo.py:50` favours dance tempos and could suppress
  genuine half-time material. Check catalogue disagreements by ear and
  retain source labels when resolving them.
- [ ] **Handle missing Harmony/Rhythm maps in deterministic spread.** Camelot and
  Tempo now spread same-class tracks radially from the Harmony/Rhythm map
  positions (`frontend/src/lib/lenses.ts`, `_spreadOffsets` in
  `frontend/src/coordinators/embedding-coordinator.ts`). On a server with MERT
  disabled those maps are empty, so same-key/BPM tracks stack on the exact class
  marker. Decide on a lightweight non-random fallback (e.g. per-track spread from
  another cached embedding or a small deterministic orbit) and validate the
  per-class radial magnitudes and neighbour-interpolation gains against real
  libraries.
- [ ] **Benchmark Harmony against independent keys.** Extend the January study
  in `musical-lenses.md` with mix-family holdouts, verified major-key references,
  and compare CNN and HPCP with the multi-excerpt MERT combiner. Major keys still
  have only 26% agreement after fallback on held-out artists. See
  `backend/embeddings/librosa_audio_features.py:93` and
  `backend/embeddings/projection_config.py:522`.
- [ ] **Validate the layer-guide lens mappings and train probe heads.** Production
  stores all 24 MERT hidden layers (`mert_l1` … `mert_l24`, `MERT_VERSION=7`) and
  maps the guide layers to lenses: L14→Timbre, L21→Rhythm,
  L16→Mood, L4 + key→Harmony, L22→Tagging; the unified Genre map combines L19+L23
  (.075/.075 split of the MERT budget). The old Mood axes/Camelot wheel remain
  separate deterministic lenses. Except for Harmony these are raw-layer
  similarity maps, not the guide's trained probes (Emotion/Chords all-layer MLPs,
  Tagging/Genre/Instrument supervised heads, LRs). Validate with listening tests
  before trusting defaults; the earlier proxy experiment still favored DSP for
  rhythm. Optional: key-anchored L4 alignment (no exact key → embedding map exists)
  and a tuned all-layer MLP head over the stored 24 layers. See *AllMusicCaps lens
  fit* above for the pending Timbre/Mood/Tagging A/Bs. Files:
  `backend/embeddings/projection_config.py`, `backend/embeddings/mood.py`,
  `frontend/src/lib/lenses.ts`, `musical-lenses.md`.
- [ ] **Validate and tune the reference calibration.** Centre + dispersion scale is
  the conservative baseline; measure it with the landmark fidelity harness and
  compare per-column z-score over the current track set (the old clustering approach,
  now removed), **whitening** (ZCA/PCA),
  **CORAL**, **CCA / Deep CCA**, or **optimal transport** only if neighbourhood
  recall / trustworthiness improves. Do not whiten blindly: whitening decorrelates
  dimensions and can destroy the cosine geometry the clustering relies on
  (`build_weighted_matrix` row-normalises raw blocks and the frozen transform applies
  the dispersion scale; cosine kNN assumes comparable row geometry) —
  validate with the harness, never cluster count. Reading list for the write-up:
  distribution matching, standardisation/z-scoring, whitening (ZCA), CORAL, CCA/Deep
  CCA, Procrustes alignment (MUSE, VecMap), optimal transport / Wasserstein /
  Gromov-Wasserstein, the modality gap (Liang et al. 2022), alignment & uniformity
  (Wang & Isola 2020), multi-view/multi-modal representation learning, domain
  adaptation. Files: `backend/embeddings/source_normalization.py`,
  `backend/embeddings/layout_fidelity.py`.
- [ ] **Forward `features_blend` / `feature_mask` to clustering.** Clustering,
  similarity and folder anchors now use the shared transforms and the same perceptual
  `features` re-encoding, but hard-code the frozen `FROZEN_FEATURES_BLEND` and an
  all-ones mask; a map request with a tuned blend/mask and nonzero `features` weight
  describes a slightly different block. Thread the effective features recipe into
  the clustering space (or pass it through the cluster store) so map and microgenres
  stay identical for every slider state. Files: `backend/embeddings/clustering.py`,
  `backend/embeddings/layout.py`, `backend/services/analysis_pipeline.py`.
- [ ] **Canonical reference sample scope for source normalization.** Before a source
  transform freezes at `REFERENCE_MAX_ROWS` (512), `get_source_transform` refits from
  whichever consumer (projection lens scope, clustering library roots, folder
  anchors) has more present rows, so the reference mean/scale can shift when scopes
  differ. Fit from a canonical library-root sample (or persist the reference
  fingerprint set) so the frozen transform has one deterministic provenance. Files:
  `backend/embeddings/source_normalization.py`,
  `backend/services/analysis_pipeline.py`.
- [ ] **Run the fidelity harness on the real library and record the numbers.**
  The §8 harness is now built in `backend/embeddings/layout_fidelity.py` with unit
  coverage in `tests/test_layout_fidelity.py`: neighbourhood recall, boundary recall,
  trustworthiness (sklearn-parity), near-duplicate collapse, weight hold-out
  generalization (with stationary control), derivative correctness (quadratic
  residual order), and operational checks (row permutation, synthetic scale,
  insertion batches, byte-stable old coordinates). A 499-track `genre_full`
  measurement is recorded in `audio_pipeline.md` → *Layout fidelity harness*.
  Remaining real-library runs to capture: trustworthiness and the explicit
  four-field near-duplicate collapse on the full combined-lens layout (replacing
  the old unattributed 0.5 %-at-0.999 figure), landmark weight hold-out across real
  weight combinations, derivative residual on the production landmark model, and
  10k/20k operational timings / insertion batches against the real incremental
  cache. Files: `backend/embeddings/layout_fidelity.py`, `audio_pipeline.md`.
- [ ] **Landmark 2-D fidelity is unmeasured.** The landmark extension's derivative
  is exact (checked against central differences of the same `g`), but whether its 2-D
  layout tracks the *real* t-SNE chart across the weight range is empirical. The harness
  now exists (`backend/embeddings/layout_fidelity.py`); run it with the landmark model's
  placed rows against the base chart. The naive comparison is confounded — a refit is not
  a smooth function, so Procrustes cannot align its cluster rearrangements — so measure
  against a *fixed* chart instead. Tune `n_landmarks` (default 128) and `tau` (median of
  `D²`) on the real library.
- [ ] **External placement fidelity is unmeasured.** The Nyström extension places
  external roots onto the library chart, but whether they land where an
  external-inclusive fit would put them is empirical. The harness now exists
  (`backend/embeddings/layout_fidelity.py`); run it on the external tracks' placed
  positions against the library chart. Files:
  `backend/embeddings/landmark_projection.py` (`build_landmark_model`).
- [ ] **Energy/dance semantic 2-space (experiment).** The re-encoded `features`
  block leaves energy and danceability linear. Test a more semantic encoding (e.g.
  polar around an energy×dance axis) against the §8 fidelity harness — only keep it
  if neighbourhood recall improves. Files:
  `backend/embeddings/feature_encoding.py`, `tests/`.
- [ ] **Adopt a live-library axis reference when drift shows.** `AXES` mean/std/
      reliability remain fitted on the frozen cohort. The validation/refit harness
      (`python -m backend.embeddings.axis_validation --mode validate|refit`)
      already checks known pairs/split replication and reports a read-only live
      cache candidate (which already shows mean/std drift on the current library).
      Deliberately decide whether to ship a refit after drift shows; do not
      auto-refit per request. If wired into the server, cache the
      fitted stats by AllMusicCaps version + `FeatureCache.write_epoch` and keep
      reliability cohort-labelled (folder labels are not in the vector cache).
      Files: `backend/embeddings/axis_validation.py`, `research.md`.
- [ ] **Reference distribution for localized axes.** `AXES` mean/std are calibrated on
      pooled AllMusicCaps embeddings, but single-track `/api/tracks/describe` now scores
      non-structural axes on per-segment vectors and keeps the strongest `|z|`, which
      makes localized percentiles steeper than the pooled reference. Re-fit (or add a
      separate) segment-valued reference on the evaluation cohort and record whether
      the inspector track poles should use it. Files:
      `backend/embeddings/clap_describe.py`, `backend/routes/api_describe.py`,
      `research.md`.
- [ ] **Localize steering suggestions.** `/api/tracks/steer` suggestions still score
      `suggest_steers` from the pooled seed vector, so a section-specific lean (e.g. a
      bright interlude) does not surface in the "More …" chips. Thread the cached
      segments/positions through `suggest_steers` → `coordinates` once the localized
      axis reference is settled. Files: `backend/embeddings/semantic_steering.py`,
      `backend/routes/api_search.py`.
- [ ] **Tune the semantic anchor threshold against the real library.**
      `VARIATION_MIN_COSINE` (0.6) and `MIN_ANCHOR_TRACKS` (4) in
      `backend/services/folder_anchors.py` are a starting point; the absolute
      cosine depends on the frozen weighting, so a diffuse parent or a dominant
      child can misclassify. If genres collapse or sub-genres split wrongly on
      the canvas, tune the two constants (or switch the test to the parent's own
      median track-to-centroid cosine, which self-calibrates per folder).
## P2 — UX & interaction gaps

- [ ] **Refresh the library while an upload is still streaming.** Analysis starts per
  committed file, but `LibraryCoordinator._onUploadUpdate` only calls
  `_refreshActiveLibrary()` once the upload job is terminal, so files uploaded early in a
  long upload are absent from the track list (and the streaming draft layout has no dots
  to draw for them) until the whole upload finishes. Add a debounced incremental track
  refresh while `importedCount` grows (or append committed tracks from the upload
  snapshot without a full `switchLibrary` reset). Files:
  `frontend/src/coordinators/library-coordinator.ts`,
  `frontend/src/coordinators/upload` / `frontend/src/lib/upload.ts`,
  `frontend/src/controller.ts`.
- [ ] **Measure streaming draft layouts on a real bulk ingest.** The draft path reuses
  the config fit + `.transform` and refits at the 30 % growth threshold; no numbers yet
  for first-draft latency, per-draft gather cost at 10k/20k (`prepare_projection_input`
  recomputes the composite each request), or how often a 30 % refit fires mid-upload.
  Profile with a synthetic add into a real library and tune `DRAFT_PROGRESS_*` ms in
  `embedding-coordinator.ts` / the refit fraction if a draft costs more than the progress
  cadence. Files: `frontend/src/coordinators/embedding-coordinator.ts`,
  `backend/routes/api_embeddings.py`, `backend/embeddings/layout.py`.

- [ ] **Eagerly re-warm the similarity index after a drained analysis run.** The
      `SimilarityIndex` key now includes `FeatureCache.write_epoch`, so a background
      analysis batch invalidates the matrix lazily on the next `/api/tracks/similar`
      request; that first request pays the full gather/weight build. Expose a
      server-side warm callable from the blueprint and invoke it from the analysis
      drain handler in `backend/app.py` (behind the same read-only checks as `/warm`,
      off the request thread). Files: `backend/routes/api_similar.py`,
      `backend/factory.py`, `backend/app.py`.
- [ ] **Warm neighbour structure rows with the audio preload.** Hovering a track
      prefetches its map neighbours' audio, but a neighbour's first audition still
      fetches `/api/tracks/structure` lazily and plays from 0 until the drop row
      lands. Queue the same neighbours through `Controller._fetchStructure` when
      `getNeighbors` runs (the queue already batches up to 64 paths). Files:
      `frontend/src/controller.ts` (`getNeighbors`), `audio-preview-context.ts`.
- [ ] **Map-native nearest-search hotkey.** Explore a modifier + scroll over a track that
      runs the nearest/anti-track search immediately, shows the proximity slider next to the
      cursor, and anchors a small widget on the track (keeping the existing view-modifier
      proximity chip). Reuse `InspectCoordinator`'s proximity path; files:
      `frontend/src/coordinators/canvas-interaction.ts`,
      `frontend/src/components/canvas-view.ts`,
      `frontend/src/coordinators/inspect-coordinator.ts`,
      `frontend/src/components/view-modifier-view.ts`.
- [ ] **No creation path for feature-axis filter ranges.** A `filters` chip now edits
      its range inline, but `filterRanges` can only be seeded by persisted state/tests —
      there is no UI to start filtering on an audio-feature axis. Add a small axis/range
      entry point (e.g. from the inspector Audio features rows or View options) that
      calls `Model.setFilterRange`. Files: `frontend/src/model.ts`,
      `frontend/src/components/view-modifier-view.ts`, `frontend/src/controller.ts`.
- [ ] **Large-selection centroid proximity over GET.** Multi-selection proximity now
      sends repeated `paths` to `GET /api/tracks/similar` (bounded at 2000 paths), but
      browser/proxy URL limits bite far earlier (~100–200 long paths), so a very large
      selection fails the ranking request. Add a POST variant or a cached centroid
      handle so large selections rank from their centroid without a long URL, and fall
      back to the reference track when the selection exceeds the GET budget. Files:
      `backend/routes/api_similar.py`,
      `frontend/src/coordinators/inspect-coordinator.ts`,
      `frontend/src/controller.ts`.
- [ ] **Lens presets are unreachable.** The lens `<select>` and the Save/Delete
      preset buttons were removed from the view panel (options-panel has no preset UI),
      so `Model.addLensPreset` / `applyLensPreset` / `deleteLensPreset` and
      `localStorage` persistence are dead UI. Re-surface presets in the top lens tabber
      (a preset row) or delete the feature; a small JSON export/import would let a
      tuned view move between machines. Files: `frontend/src/model.ts`,
      `frontend/src/lib/lenses.ts`, `frontend/src/components/canvas-view.ts`
      (`_drawTopTabs`), `frontend/src/coordinators/options-panel.ts`.
- [ ] **Tempo colour legend.** Pair the key legend in
      `frontend/src/components/key-legend.ts` with a tempo guide that shows
      how hue wraps at double tempo and how brightness changes with BPM.
- [ ] **Folder action popout hover gap.** The 6 px gap between a folder row and the
      keyboard/hover action popout briefly clears `canvas.hoverTarget` when the pointer
      crosses it (restored on popout `mouseenter`). Files:
      `frontend/src/coordinators/folder-tree-coordinator.ts`.
- [ ] **Bloom scroll on cluster colouring.** Scrolling should bloom the selection at a
  finer/coarser clustering level from the current one. Not implemented. Files:
  `frontend/src/lib/bloom.ts`,
  `frontend/src/coordinators/analysis-coordinator.ts` (`applySelectionBloom`),
  `frontend/src/components/canvas-view.ts` (`showBloomHud`).
- [ ] **Box scope resize is uniform.** X + scroll scales a box scope's half-width and
  half-height by the same factor, so a wide box can only be grown proportionally.
  Edge/corner drag handles on the box outline would resize each axis independently.
  Files: `frontend/src/coordinators/embedding-coordinator.ts` (`_scaleScope`),
  `frontend/src/coordinators/canvas-interaction.ts`.
- [ ] **Multiple scopes.** Only one scope is open at a time; a second X + drag
  replaces it. Multiple non-overlapping scopes (and a per-scope close) would let a
  user compare two clusters in two lenses at once. `Model.scope` / `scopePositions`
  would become a list. Files: `frontend/src/model.ts`,
  `frontend/src/components/canvas-view.ts`, `canvas-interaction.ts`.
- [ ] **Third tabbable iso-surfaces view layer / toggle.** Off / Predicted folders /
  Clusters, or an iso-surface toggle inside the predicted-folder or cluster colour
  mode that renders iso-blobs instead of per-track dots.
- [ ] **Projection refit progress is phase-level only.** The layout streams its
      phase as `layout_progress` (`compute_projection`'s `on_progress`), so the pill
      and status bar show "laying out" → "landmarks" → "Jacobian" instead of a static
      "Computing layout…". The base `layout` phase itself is still one opaque step:
      neither the sklearn fallback nor mlx-vis exposes iteration callbacks, so a percent
      needs a custom optimize loop (openTSNE's `optimize` is a generator).
- [ ] **Calibrated absolute search threshold.** The result band is a fixed 80 % ratio of
      the best hit (matching the map cutoff band), so the same percentage means
      different absolute similarities across queries and between the metadata and
      semantic sources. If `backend/experiments/search_eval/` yields a calibrated
      similarity scale, expose an absolute threshold (or combine sources on one
      relevance scale) instead. Files:
      `frontend/src/coordinators/search-coordinator.ts`,
      `backend/routes/api_search.py`.

## P3 — Analysis speed, measurement & experiments

Making the pipeline faster and measuring before/after. Baselines and measured
conclusions live in `audio_pipeline.md` → *Per-stage throughput*.

### Interaction hot paths & pipeline throughput

- [ ] **Reduce the remaining bulk-selection frame spike.** With external
      roots enabled, growing a 3,500-track selection to 15,544 peaked at
      62.5 ms. Trace style/layout after `frontend/src/controller.ts:595`
      and benchmark asynchronous ordering at
      `frontend/src/coordinators/playlist-coordinator.ts:144` with cancellation
      on selection changes. Preserve immediate playback and primary focus.
- [ ] **Projection route still awaits its off-thread fit.** Fits now run on
      `state.thread_pool` and a 3-D pair shares one user slot, but the HTTP handler
      still blocks on `future.result()` and shares the pool with library scans. A
      dedicated projection executor (or a client-pollable layout job with
      cancellation on query supersession) would let a superseded lens switch stop
      waiting and stop sharing workers with scans. Files:
      `backend/routes/api_embeddings.py`, `backend/trackspace_state.py`,
      `backend/services/projection_priority.py`.
- [ ] **Extend the queue read pre-check to other no-op maintenance calls.**
      `reclaim_expired` and `claim` now pre-check before `BEGIN IMMEDIATE`, but
      `retry_failed`, `purge_done`, and `drop_kind` still open a write transaction even
      when there is nothing to change (e.g. repeated UI retry clicks), and each call
      opens a fresh connection. Add the same read-only pre-check where periodic/no-op
      callers exist. Files: `backend/jobs/queue.py`, `backend/jobs/worker.py`.
- [ ] **Skip the reclaimer tick when no local worker is busy.** Startup already calls
      `reclaim_all_running()` and one server owns `jobs.db`, so the periodic reclaimer
      exists for wedged local tasks; when `WorkerPool.any_busy()` is false even the
      read-only query is unnecessary. Verify cross-process assumptions before coupling
      the reclaimer to pool busy state. Files: `backend/jobs/worker.py`.
- [ ] **Single-flight the track-info cache build.** `_track_infos_cached` is a
      read-through LRU without an in-flight map, so two routes arriving together
      after a library change can both walk the tree and read metadata. Share one
      future per `(folder, recursive, signature)` key. Files:
      `backend/app.py`, `backend/services/embedding_status_cache.py`.
- [ ] **Share the search-index key builder between search and steer.** `/api/search`
      and `/api/tracks/steer` each build `(embedding_version, write_epoch, track_set)`
      inline before `SearchIndex.lookup/build` (`backend/routes/api_search.py`), so a
      new invalidation input can drift between the two call sites just as the ranked
      cache key did. Extract one helper inside the blueprint. Files:
      `backend/routes/api_search.py`.
- [ ] **Structure pool sizing.** The `structure` stage defaults to
  `min(8, max(4, cpu_budget // 2))` threads (`TRACKSPACE_STRUCTURE_WORKERS`).
  Sweep the worker count on the real library and confirm threads stay ahead of a
  process pool as the library (and decode mix) grows.
- [ ] **Cap main-process torch threads under concurrent stages.** No
  `torch.set_num_threads` call exists; MAEST's CPU mel front and the supervised head
  default to all cores while the features process pool and structure threads run
  concurrently. Measure whether capping main-process torch/OMP threads reduces
  contention under a full pipeline run.
- [ ] **Stop using libsndfile for MP3 (correctness, not speed).** It is the SIGBUS
      source (`audio_pipeline.md` → *Audio decoding*) and forces the open lock.
      **The original `torchaudio` plan is stale:** on torchaudio 2.11 the sox/ffmpeg
      file backends are gone — `torchaudio.load` raises `ImportError: TorchCodec is
      required` (torchcodec is not installed), and the requirements still carry the
      stale torchaudio floor. So this now means adding torchcodec +
      FFmpeg shared libs, or shelling out to the `ffmpeg` already on PATH.
      Measured: an `ffmpeg` subprocess is *not* faster (equal on whole tracks,
      ~2.7× slower per 15 s segment from process spawn), so the only win is
      dropping `_DECODE_LOCK` for the SIGBUS invariant.
- [ ] **Re-validate the single-net tempo default.** `TRACKSPACE_MADMOM_FAST`
      defaults to the single BLSTM (~4× faster; 26/29 tracks within 1 BPM), with
      `reconcile_tempo_octave()` guarding the exact half/double lock against librosa;
      `TRACKSPACE_MADMOM_FAST=0` restores the ensemble. `FEATURES_VERSION` was
      bumped for the recipe/decode changes; validate against a labelled tempo set before
      relying on it further.
- [ ] **Validate persisted openTSNE fits against the installed library version.**
      A `tsne_fit_cache` blob is namespaced by the recipe but not the openTSNE
      version; a library upgrade can unpickle an incompatible `TSNEEmbedding` and
      fail later at `transform`, which currently falls through to the
      non-incremental backend rather than dropping the fit and refitting openTSNE.
      Record/check the openTSNE version in the fit or drop and refit on transform
      errors. Files: `backend/embeddings/projection_backends.py`,
      `backend/embeddings/feature_cache.py`.
- [ ] **Projection backends: re-benchmark after a torch/librosa bump.** mlx-vis only
      wins below ~7k tracks (n=7k: 10.4 s vs sklearn 12.8 s; n=10k: 24.6 vs 19.3;
      n=14k: 45.6 vs 42.0), so the 10k `TRACKSPACE_MLX_TSNE_MAX_POINTS` cap is
      conservative but correct — raising it would regress. Note mlx-vis raises
      `UnboundLocalError` on a pre-reduced float32 matrix (its PCA branch expects the
      raw input); `_project_tsne_fallback` passes the raw composite, so this is latent —
      do not "optimise" by pre-reducing there. Also: the production iteration budget is
      now 250/150, while the fallback intentionally keeps its own defaults
      (`audio_pipeline.md`); decide whether to thread the production budget through or
      accept and keep documenting the difference. Files:
      `backend/embeddings/projection_backends.py`.
- [ ] **Storage/RAM follow-ups from the round-2 audit.** `layout_cache` is entry- not
      byte-capped (32 entries) and stores fat JSON path lists (~30 MB of path JSON vs
      3.9 MB coords on the real DB); feature/blob reads may do avoidable
      `.copy()`/`astype(copy=True)` allocations — verify whether they guard LRU
      aliasing before removing. (`tsne_fit_cache` pruning/compression is done: keep 6,
      `TSF2` deflate. Float16 blob storage is done for `clap`, `clap_segments`,
      `maest_layer7`, `maest_excerpts_layer7`, `mert_excerpts` and all `mert_l*`
      layers; numbers in `audio_pipeline.md` → *Independent versioning per source*.)
      Files: `feature_cache.py`, `layout.py`.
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
- [ ] **Blocked major dependency upgrades.** `amclap==0.1.0` caps
      `transformers<5` and `sentence-transformers<5.2`, which blocks
      transformers 5, huggingface-hub 2 and sentence-transformers 6 (a code scan
      found no API incompatibilities, so bump the coupled stack when a newer
      amclap lands). `numpy 2.6` is capped by numba's `<2.6` requirement; retry
      when numba supports it. Files: `requirements.txt`.
- [ ] **`libsndfile`/mpg123 thread safety.** Track the upstream fix for the
      `mpeg_decoder_init` FIXME and drop `_DECODE_LOCK` when it lands.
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
      calibrated at ~9.5k tracks; the library is already 15,195 rows past that and has
      switched to AllMusicCaps, so re-measure now.
- [ ] **Cold vs warm end-to-end run.** The harness gives the warm per-track sum
      (~1.18 s/track across scan+features+structure+maest+clap ≈ 51 tracks/min, so
      ~5 h for 15,195 tracks), but a full `force` re-analysis wall-clock and a
      no-op re-run are still unrecorded; capture both.
- [ ] **AllMusicCaps `max_batch` sweep.** The 499-track evaluation run measured
      ~31 s for 1497 excerpts; production defaults to `max_batch=24` (8 tracks × 3
      segments). Forward-cost is now the dominant term; low priority, sweep
      `max_batch` vs MPS memory if a profile puts the stage near the top.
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

### Projection speed and quality follow-ups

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
- [ ] **Production-projection benchmark basis default.** The layout default now
      matches production (`_fit_hierarchical`), but `native`/`threadsN`/`exagN`
      still use the legacy exact-SVD `full` folder basis at boost 6 / depth 3;
      production uses the centroid-only basis at boost 2.4 / depth 3
      (`FROZEN_FOLDER_BASIS_MODE`/`FROZEN_FOLDER_BOOST`). Route the default cases
      through the production folder params (or rename `native`) so prepare timing
      and gallery provenance match the app default without passing `--cases
      centroids`.
- [ ] **Hierarchy benchmark multi-seed + full-catalog repeats.** Run
      `backend/benchmark_hierarchical_layout.py` over seeds 42/43/47 and repeats,
      including `genre_full`, worst cross-boundary queries and retained affinity
      mass; current artifacts are one seed at 7,151 and the full catalog.
      Affinity guidance matched or slightly trailed jitter on the real cohort;
      keep guidance as an experiment until it wins a paired multi-seed gate.
- [ ] **Replace k-means with e-means where possible.** The hierarchical layout and
      landmark selection use Lloyd/MiniBatch k-means (`hierarchical_layout.py:139-154`,
      `landmark_projection.py:178-180`); evaluate replacing with e-means (EM-based
      clustering / assignment) wherever it applies, gate on cluster purity, landmark
      representativeness and wall-clock before switching.
- [ ] **Weighted t-SNE surrogate for coarse cluster levels.** The prototype uses
      equal-mass openTSNE fits on cluster centroids and only a quadratic
      affinity pull for expansion; evaluate a mass-weighted objective validated
      against finite differences before adding more hierarchy levels.
- [ ] **Compare centroid vs forced-Barnes-Hut fidelity across cohorts.** The
      `centroids-bh` control now exists alongside `centroids` in
      `backend/benchmark_production_projection.py`, sharing input/seed and forcing
      Barnes-Hut on every hierarchical pass, but only unit tests have run. Run the
      paired cases on multiple cohorts/recipes and set recall tolerances from the
      deltas (the unexplained default recall@100 drop .4806 → .4705 on the
      7,151-track cohort is the baseline to beat):
      `.venv/bin/python -m backend.benchmark_production_projection --cases
      centroids,centroids-bh --dims 2,3 --scope all --recipe genre_full --repeats 2
      --metric-reference unweighted --output
      data/layout-evaluation/centroid-bh-genre-full.json` and the same command with
      `--scope library --recipe <recipe>` for other cohorts. Update
      `layout-evaluation.md` with the paired deltas and any adopted tolerance.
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

### Offline genre benchmark (heldout microgenre evaluation)

The benchmark itself is documented in `research.md`: *Offline genre benchmark*; findings and presets
are single-sourced in `audio_pipeline.md` → *Genre-space evaluation conclusions (October
2026)*. Code: `backend/experiments/genre_space/`; data in `data/genre-space`. The scale-500
run and listening pass are done.

- [ ] **Single-pass L7 timing and peak RSS.** MERT live parity is done (Dec 2026:
  production `_extract_l19` matched an independent full forward, the frozen extractor
  matched production within `1.14e-5`, `MERT_VERSION=7` captures all 24 hidden layers,
  and the early-stop pre-hook was checked across 6 alternating warm runs with no
  measurable delta). The +98.8 ms/3-excerpt wall-clock for single-pass L7 is already
  recorded in `audio_pipeline.md`. Remaining: capture peak RSS / MPS memory for
  `maest_layer7` alongside the 24 `mert_l*` columns, and re-measure the full MERT pass
  on real batches. Do not mark these measurements done until actually taken.
- [ ] **AllMusicCaps listening audit after the production switch.** Production uses
  AllMusicCaps v6 (`backend/embeddings/allmusiccaps.py`); the offline comparison stays
  browsable with inline audio via `python -m backend.experiments.search_eval.demo`
  (AllMusicCaps beat CLAP, FIGMA and MuQ-MuLan on short, descriptive and compound
  queries; fusion did not help). Use the demo to audition top-five results and preview
  sections (folder/proxy metrics cannot judge mood/texture/space/voice or preview
  accuracy), and review the CC BY-NC-SA 4.0 license before distributing the app.
- [ ] **Steering quality audit.** Production `/api/tracks/steer` + the inspector Steer
  block now implement `unit(seed + alpha * direction)` with track-specific suggestions
  from the calibrated opposite poles. Still open: audition suggested steers and custom
  text directions by ear (the offline bass proxy failed; exact pole names now
  use the same contrast as suggestions), tune suggestion count /
  alpha range, and consider caching per-track suggestion payloads. Files:
  `backend/embeddings/semantic_steering.py`, `backend/routes/api_search.py`,
  `frontend/src/lib/tooltip.ts`, `frontend/src/coordinators/inspect-coordinator.ts`.
- [ ] **Larger real microgenre validation, if viable.** The 33 eligible depth-2
  parents gave tiny per-parent query counts (often nq=1), so confidence is low; a bigger
  real cohort would firm it up. `genre_full` is recorded and selected, not proven at scale —
  no further model grid is planned. See `audio_pipeline.md` genre conclusions and
  `data/genre-space`.
- [ ] **Surface recipe CI comparisons in the score CLI.** `scoring.compare_recipes`
  works on any `evaluate` report but currently needs a Python call; add an optional
  pairwise CI summary in the `score` CLI/report (delta, CI, `p_gt0` for selected recipe
  pairs) so routine comparisons need no scratch script. Files:
  `backend/experiments/genre_space/__main__.py`, `scoring.py`.
- [ ] **Cluster resampling for correlated splits in CI helpers.** `paired_bootstrap` /
  `compare_recipes` resample queries (optionally per-label stratified) and treat heldout
  queries as independent; that matches the L7/MERT numbers because the real heldout
  artists are singletons, but a split with multi-track artists or releases needs
  artist/release cluster resampling (like `search_eval.score.paired_delta` does for
  genre folders). Add an optional cluster key before trusting CIs on such splits. Files:
  `backend/experiments/genre_space/scoring.py`,
  `backend/experiments/search_eval/score.py`.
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

## P4 — Refactors, housekeeping & deferred

- [ ] **User port is read-only but not authenticated.** The read-only user port
  (`backend/services/read_only.py`) blocks mutations, but `/api/audio/...` and read
  APIs (library listing, embeddings, search) have no login, so anyone with a tunnel
  URL can browse and stream the whole library. If routine sharing is wanted, add an
  access gate on the user server (`backend/app.py` `main()`).

- [ ] **`services/analysis_pipeline.py` — split if it grows again** (2474 lines).
      Handlers are already one factory function per stage; the cluster store and the
      enqueue helpers are the natural next seams.
- [ ] **Finish consolidating UI status into one store.** There is no `/api/status`
      yet; the jobs SSE snapshot carries queue + models + clusters but omits MERT in
      the models payload and carries no coverage, while `EmbeddingCoordinator` polls
      `/api/embeddings/status?models_only=1` every 3 s (only needed while MAEST is
      blocked) and `AnalysisCoordinator` fetches coverage separately. Folding
      models/clusters/coverage into one `/api/status` snapshot consumed by both
      coordinators would remove the last duplicate poll and the two SSE interpretations.
      Files: `frontend/src/coordinators/*`, `backend/routes/`.
- [ ] **Optional: split `coordinators/canvas-interaction.ts`** (1864 lines; the
      second-largest frontend file after `canvas-view.ts` at 3736, just ahead of
      `embedding-coordinator.ts` at 2595). The fit-view math (`_vpFromWorldBounds`,
      `_computeFitVP`, `_p80Radius`, `_fitViewToTracksPercentile`, `_fitViewToTracks`,
      `fitView`, `fitViewToPaths`) is the natural seam into a `canvas-fit-view.ts`.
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
- [ ] **Shared lens registry.** Musical lens sources are now backend-owned
      (`MUSICAL_PROJECTIONS` in `backend/embeddings/projection_config.py`), but the
      frontend `BUILTIN_LENSES` list/order and the legacy combined/MAEST/Folder-head
      specs are still mirrored, and `tests/test_layout_prefetch.py` pins ids by hand
      with a "keep in sync" comment. The cluster weights and the feature geometry are
      shared JSON (`frontend/src/lib/cluster-weights.json`, `feature-geometry.json`);
      do the same for the remaining registry, or have the backend test parse
      `lenses.ts`. Files: `backend/embeddings/projection_config.py`,
      `frontend/src/lib/lenses.ts`, `tests/test_layout_prefetch.py`.
- [ ] **CSS base classes.** `trackspace.css` (3576 lines) repeats a modal
      backdrop/card and progress-bar shell, a slider thumb (2 rules), a single thin
      scrollbar rule, and ~30 `text-overflow: ellipsis` truncation triplets; there is
      no `.glass`, `.overlay`, `.truncate` etc. yet. Extract `.overlay`/`.overlay-card`,
      `.progress`, `.scroll-thin`, `.truncate`, `.list-row`, plus `.tab`/`.chip` base
      + modifier classes. Needs a visual pass (a human verifies taste), so it was
      deferred.
- [ ] **Tree/row builders.** The head training-folders tree
      (`head-coordinator.ts` `_folderNodeEl`) and the HTMX folder tree share no
      code, and the selected-tracks overlay row and the cluster rows re-build the
      same swatch+label+count row. A shared `buildRow`/`buildTree` would unify
      them; deferred as the smallest payoff of the DOM pass.
- [ ] **Preferences registry.** `model.ts` `saveLS` writes 28 keys with a hand-cast
      per field, and there are 8 bespoke `_migrate*` helpers. A `PREFERENCES` registry
      of typed `{key, default, parse, serialize}` entries would replace them; deferred
      as roughly line-neutral and it risks a god-registry if the fields are not truly
      uniform.
- [ ] **Variable registry.** `COLOR_MODES`/`COLOR_MODE_LABELS` (`lib/lenses.ts`),
      the bloom range keys and max constants (`lib/bloom.ts`) and
      `CLUSTER_WEIGHT_LABELS`/`_DESCRIPTIONS` (`model.ts`) are three parallel
      maps over related ids. One `VARIABLES` table keyed by colour mode would
      remove the risk that a new mode silently misses a bloom slot (head mode already
      has no bloom slot) or label; deferred as the three domains (colour by, bloom
      range, clustering weight) may not share enough to justify one registry.
- [ ] **Split `backend/embeddings/layout_evaluation.py`** (2601 lines): the seams
      are recipes + registry / fit primitives + alignment / generation + manifest
      IO.
- [ ] **Purge leftover EffNet cache rows.** `data/audio_features.db` still holds
      `effnet_embedding` / `effnet_version` columns and rows from before the source
      was deleted (~14.5 MB of rows at the audited library size) and
      `data/models/discogs-effnet-*.onnx` (~17 MB) is still on disk. `data/` is
      gitignored and nothing reads them, so this is only worth doing if the disk
      footprint matters.
- [ ] **Persist cluster results.** `ClusterStore` is in-memory; a restart now
  self-heals one re-cluster at startup (`app.main`), which recomputes in seconds at
  current library size. Persist only if that startup cost stops being negligible.
- [ ] **Playlist labels.** Playlists do not exist in the product yet; when they do,
  they are another noisy label source for the same head (the training recipe already takes
  a label vector, so this is a data-plumbing change, not a new model).

### Multi-user follow-ups (Jan 2027)

- **Watch roots created after startup.** `LibraryRegistry.register_user_libraries()`
  adds a new user's root to `state.roots`, but `_schedule_root_watch` only runs in
  `main()` at boot (and `/api/roots/add`), so a freshly registered user's directory
  is not watched until restart. Upload commits enqueue `ingest` directly, so this only
  affects files dropped into `users/<name>/library/` outside the app. Hook
  registration/root-watch in one lifecycle helper.
- **Admin user management UI/API.** `UserStore.delete_user` / `set_password` exist but
  have no endpoints or admin UI (list users, reset password, delete/rename library,
  disk usage per user). Deleting a user should also remove or archive
  `users/<username>/`.
- **Combined "Total" map across visible libraries.** The scope seam is the selected
  library's root-id tuple (`library_context`); a union scope over several libraries
  would need a new pseudo-library id resolving to multiple root sets and a selector in
  the outer rail. Folder head stays per-library.
- **Folder-head tools for user libraries.** Backend routes are library-scoped and the
  head path resolves to `users/<name>/supervised_head.pt`, but the UI has no library
  selector in the Analysis panel and auto-training on first MAEST drain is still
  wired to the legacy library only (`_after_cluster_inputs_changed`).
- **Resumable-upload UX across reloads.** Open sessions are now listed in the chooser
  with progress and a Discard action, and same-folder re-selection resumes. Remaining:
  persist file handles/selection in IndexedDB (or store the top-level folder root on
  the session) so "Resume" works without re-picking a folder; partial-selection
  resume currently leaves unmatched session files pending (needs a drop-pending
  finish or per-file cancel); server-side `failed` files cannot be reset by client
  retry (`uploads.py` `_chunk_target`); chunk-level dedupe/hash verification.
- **Upload API error contract + quota preflight.** Error bodies carry only prose
  (`api_uploads.py`), quota/size validation maps to 400 rather than 413/507, and
  `library_used_bytes` walks the tree on every start. Add machine-readable codes,
  status-code semantics, a cached `GET /api/library/<id>/quota` for a pre-start
  warning, and an owner filter on `/api/library/uploads` session listings.
- **Surface ingest/transcode failures on the upload.** Lossless→MP3 failures land
  in the job queue and Broken files list, but the upload result only says "analysis
  continues". Correlate committed relpaths with ingest job failures or link the
  Status upload section to the failed ingest rows.
- **Legacy admin upload target choice.** The admin library's uploads now land in its
  first configured root (or a registered `users/admin/library` root when none exist);
  with multiple configured admin roots there is no target-picker UI yet.
- **WMA preview.** The pipeline decodes WMA via ffmpeg, but browsers cannot play it
  in the `<audio>` preview; either transcode WMA on upload or reject it in
  `audio_formats` for uploads.
- **Hide admin-only folder actions on the user port.** The legacy root-add UI is now
  gated, but folder-row actions (New folder, rename, move, root role/remove, reveal,
  imprint) still render on the shared port and fail with 403. Gate them on
  `model.readOnly` / library manage rights and leave upload as the only write surface.
  Files: `frontend/src/coordinators/folder-tree-coordinator.ts`,
  `frontend/src/controller.ts`.
- **Per-user upload concurrency/abuse limits.** User-port rate limiting exists
  globally; a single authenticated user uploading hundreds of large files can still
  saturate disk/queue workers. Add per-user bandwidth/concurrent-session limits and a
  quota warning in the UI.
- **SSE disconnect detection and load-failure UI.** `ReadOnlyMiddleware` now releases
  an abandoned response slot on GC, but a closed client still holds its slot until the
  next keepalive write (25–60 s in `api_jobs.py`, `api_embeddings.py`, `api_library.py`);
  rapid reloads can still transiently exhaust `SSE_CONCURRENCY_LIMIT`. Poll the client
  socket for disconnect or shorten keepalives, and make the frontend show a load error
  instead of an empty "No tracks loaded" canvas when `/api/library/stream` returns 429.
