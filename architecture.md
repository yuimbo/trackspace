# Trackspace — Architecture

System shape and structure: what lives where, how the layers talk, and the
conventions that keep them coherent. Behavioural/UI rules live in
`ui_conventions.md`; the audio/ML pipeline lives in `audio_pipeline.md`.

---

## Where things live

```
backend/
  app.py                  CLI entry + wiring (helpers, ANALYSIS_DEPS, worker registration)
  factory.py              create_app() + blueprint registration
  trackspace_state.py     TrackspaceState: caches, roots, queue, workers, clusters
  precompute_layout_evaluation.py  CLI: offline eval maps (read-only over caches)
  benchmark_hierarchical_layout.py  hierarchical-vs-flat/landmark benchmark + HTML report
  routes/                 one blueprint per surface (embeddings, jobs, library, folders, tags, search, similar, describe, structure, supervised, imprint, layout_evaluation, static_audio)
  tags.py                 ID3 tag read/write via mutagen
  cache.py                TrackCache (path+mtime → metadata, LRU + SQLite)
  fingerprint.py          Chromaprint audio fingerprinting (fpcalc)
  audio_features.py       shim → ``backend.embeddings.audio_features`` (barrel module)
  jobs/                   durable analysis queue: kinds, queue (leases/retry), worker (threads)
  services/
    analysis_pipeline.py  job handlers + ClusterStore (queue ↔ models seam)
    request_validation.py ApiValidationError + payload helpers
    ...                   roots registry, path helpers, status caches, payload builders,
                          folder colour anchors, shared status primitives
                          (`status_payload.py`: model readiness + generating progress)
  embeddings/
    layout.py             composite vectors + compute_projection orchestration
    source_normalization.py frozen per-source mean/dispersion calibration for composite weights
    semantic_weighting.py folder centroid decomposition + AllMusicCaps text directions
    projection_backends.py PCA preview + cuML / mlx-vis / sklearn t-SNE
    maest.py              primary genre model: 519 logits + 768-D embedding
    clustering.py         weighted blocks → PCA → cosine kNN → multi-resolution Leiden
    supervised.py         folder-supervised 128-D projection head (weak supervision)
    layout_evaluation.py  precomputed eval maps + manifest (read-only over caches)
    multilevel_tsne.py    reusable multilevel t-SNE core: expansion, level loop, fraction schedule
    hierarchical_layout.py recursive k-means cluster-tree layout (production default)
    rhythm_features.py    14-D rhythm/DSP descriptors
    allmusiccaps.py       AllMusicCaps audio + text encoder (production)
    clap.py               legacy LAION CLAP encoder (offline eval baseline only)
    clap_describe.py      zero-shot phrase bank + contrastive semantic coordinates
    feature_cache.py      content-addressed SQLite cache (versioned sources)
    embedding_bundle.py   portable FeatureCache bundle export/import (CLI + API)
    ...                   audio_decode, librosa features, coverage, revision
  templates/partials/     Jinja templates served by Flask (HTMX)
frontend/src/
  controller.ts           wiring: events, view callbacks, API calls, keyboard dispatch
  model.ts                single source of truth (EventBus)
  hotkeys.ts              HotkeyManager + key binding definitions
  command.ts              Command pattern (optimistic UI + undo)
  coordinators/           controller fragments, one concern per file:
                            analysis-coordinator   queue SSE + status polling + cluster panel
                            head-coordinator       head info/train/export/import/compare + imprint + undo
                            embedding-coordinator  layout cache + SSE + position animations
                            folder-tree-coordinator HTMX tree, roots, highlights, overlay
                            playlist-coordinator   selection playlist + sequential playback
                            canvas-interaction     pointer gestures + transforms + fit view
                            options-panel          status-bar hover-preview control
                            search-coordinator     hybrid search: metadata text + semantic fetch, selection, results panel
                            evaluation-coordinator read-only eval gallery: manifest + artifacts + ratings
                            view-modifier-coordinator  active-view-modifier stack + chips
  components/             one view per file (canvas, tags, properties, batch, status, search, eval-toolbar)
  lib/toast.ts            shared DOM helpers
  lib/api.ts              shared fetch / postJSON
  lib/util.ts             shared clamp / escape / confirm / cycle helpers
  lib/async.ts            shared debounce / throttle / seq / in-flight / SSE helpers
  lib/dom.ts              shared el / modal / popover / tab-strip / kbd seams
  lib/lenses.ts           lens registry + deterministic feature geometry
  lib/layout-eval.ts      eval manifest/artifact parsing + schema version check
  lib/eval-ratings.ts     eval gallery ratings (localStorage, keyed by fingerprint + revision)
  lib/eval-readonly.ts    read-only eval gate (lib/api.ts write refusal)
  lib/cluster-weights.json  shared FE/BE clustering + layout weights
  lib/feature-geometry.json shared FE/BE BPM / Camelot / spiral geometry
tests/                    pytest suite (backend); vitest lives beside frontend sources
data/                     SQLite caches (gitignored, created at runtime)
```

---

## Scale snapshot

| Area | File | Lines | Notes |
|------|------|-------|-------|
| Backend entry + wiring | `backend/app.py` | 1048 | Helpers, deps assembly, `main()` |
| Process state | `backend/trackspace_state.py` | 98 | `TrackspaceState.create()` |
| App factory | `backend/factory.py` | 293 | `create_app()` + blueprints |
| Eval CLI | `backend/precompute_layout_evaluation.py` | 257 | Offline eval maps (read-only over caches) |
| Analysis seam | `backend/services/analysis_pipeline.py` | 1931 | Job handlers + `ClusterStore` + supervised training/projection/undo |
| Queue | `backend/jobs/` | 999 | `queue.py` + `worker.py` + `kinds.py` |
| ML / layout | `backend/embeddings/layout.py` | 846 | Composite gather + orchestration |
| Semantic weighting | `backend/embeddings/semantic_weighting.py` | 270 | Folder/text directions |
| Weak supervision | `backend/embeddings/supervised.py` | 1125 | Folder-labelled projection head, match floors, excerpt dispersion |
| Track structure | `backend/embeddings/structure.py` | 304 | Intro/drop/break from a loudness envelope |
| Projection backends | `backend/embeddings/projection_backends.py` | 527 | PCA + cuML/mlx-vis/sklearn t-SNE |
| Feature cache | `backend/embeddings/feature_cache.py` | 883 | One generic `_SOURCES` registry + fan-out journal + origin memory |
| Clustering | `backend/embeddings/clustering.py` | 578 | |
| Layout fidelity (bench) | `backend/embeddings/layout_fidelity.py` | 61+ | Neighbourhood + boundary recall; imported only by benchmarks/tests, not production |
| Layout evaluation | `backend/embeddings/layout_evaluation.py` | — | Eval recipes + fitting + manifest/artifact IO (read-only) |
| Frontend orchestration | `frontend/src/controller.ts` | 1231 | Wiring, data loading, tag-write queue, preview, keyboard |
| Analysis coordinator | `frontend/src/coordinators/analysis-coordinator.ts` | 1108 | Queue SSE + cluster panel + source weights |
| Head coordinator | `frontend/src/coordinators/head-coordinator.ts` | 730 | Head info + train/export/import/compare, imprint, fan-out undo |
| Embedding coordinator | `frontend/src/coordinators/embedding-coordinator.ts` | 1226 | Layout cache + SSE + animations + lenses + scopes |
| Folder-tree coordinator | `frontend/src/coordinators/folder-tree-coordinator.ts` | 1321 | HTMX tree + roots + highlights |
| Canvas interaction | `frontend/src/coordinators/canvas-interaction.ts` | 1458 | Pointer gestures + transforms + scope gesture |
| Evaluation coordinator | `frontend/src/coordinators/evaluation-coordinator.ts` | 359 | Eval gallery: manifest + artifacts + ratings |
| Options panel | `frontend/src/coordinators/options-panel.ts` | 79 | Status-bar hover-preview control (volume) |
| Canvas view | `frontend/src/components/canvas-view.ts` | 2113 | |
| Eval toolbar | `frontend/src/components/eval-toolbar-view.ts` | 199 | Compact gallery toolbar overlay |
| State | `frontend/src/model.ts` | 1785 | Optional persistence / EventBus split |

Line counts are `wc -l` on the frozen tree. `canvas-view.ts` is the largest
frontend file; the fit-view math in `canvas-interaction.ts` is the natural next
split if it needs to shrink (see `TODO.md`).

---

## Frontend architecture: three-layer MVC

The frontend uses **Vite + TypeScript**, **Alpine.js**, and **HTMX**.

- **UI modules:** `frontend/src/components/` — one file per view (`canvas-view.ts`,
  `tag-panel-view.ts`, …). Shared DOM helpers (toast, loading overlay) live in
  `frontend/src/lib/toast.ts`; folder/cluster/tempo/key colours live in `frontend/src/lib/colors.ts`;
  the max-blended glow overlay is `frontend/src/lib/glow-layer.ts`; the WebGL point
  scatter pass is `frontend/src/lib/point-layer.ts` with its shutter tracker in
  `frontend/src/lib/screen-motion.ts`; the 3-D orbit camera is the pure
  `frontend/src/lib/camera3d.ts` (see `ui_conventions.md` → *3-D view*).
- **Alpine.js:** Declarative islands in `frontend/index.html` (e.g. shortcuts modal
  `x-data`, `x-cloak`). Heavier logic stays in TypeScript (controller, coordinators, canvas).
- **HTMX:** The folder sidebar list is HTML from Flask (`GET /partials/folder-tree`) loaded
  via `htmx.ajax()` in `FolderTreeCoordinator.refresh()`. Jinja template:
  `backend/templates/partials/folder_tree.html`. In dev, Vite proxies `/partials` to Flask
  (port 5111).
- **Production:** `npm run build` → `frontend/dist/`; Flask serves static assets and keeps
  serving `/partials/...` for any future HTMX fragments.

```
model.ts                    – single source of truth, extends EventBus
components/*-view.ts        – imperative views (canvas, tags, properties, batch, status)
coordinators/*.ts           – controller fragments (analysis, embedding, folder tree,
                              canvas interaction, options panel)
controller.ts               – wires events, view callbacks, API calls, keyboard dispatch
```

**Views never mutate the model directly.** They expose named callbacks
(`onPickFolder`, `onHoverTrack`, …) that the controller implements.

**The controller and its coordinators are the only places that read DOM events and
call API endpoints** (except Alpine handling for purely local UI like the F1 shortcuts
modal). Each coordinator owns one concern and takes a structural `deps` object, so it
is unit-testable without the DOM-heavy views — see `coordinators/*.test.ts`.

**Eval gallery mode makes the frontend read-only.** With `?layout_eval=1`,
`model.evalMode` is set for the session: `lib/api.ts` refuses every non-GET
request (`isEvalReadOnly`), `Model.saveLS` is a no-op, and no lens/scope/weight
compute runs — so the write invariants above hold even while the gallery is open.
See layout-evaluation.md.

### Event bus: two granularities of change

The model is its own event bus (`on` / `emit`).  Two event levels are used:

| Event | When | Who listens |
|-------|------|-------------|
| `"change"` | Selection changed, folder switched, tracks loaded — anything that needs a full UI refresh | All views |
| `"tags-dirty"` | Tag values mutated in memory during an in-flight drag — no structural change | BatchView only (`renderDirty`) |

**Rule:** if you mutate tag values without committing to disk (e.g. live drag), emit
`"tags-dirty"` — not `"change"`. Emitting `"change"` during every animation frame is
expensive and resets state (e.g. BatchView snapshots, props scroll position).

Never emit `"change"` inside a tight animation loop.

---

## Backend: packages, imports, and refactors

Principles that emerged from consolidating the embedding / audio-feature stack into
`backend/embeddings/` and similar cleanups:

- **Co-locate what changes together.**  CLAP, librosa features, FeatureCache,
  coverage, layout revision, and 2-D layout share caches, versions, and import edges — a
  dedicated subpackage keeps the mental model and grep scope small.

- **No import-time side effects.**  `backend/app.py` builds `TrackspaceState` and the
  Flask app inside `build_app(state)` / `main()`, not at module level. Importing a module
  must not create caches, start threads, or purge data — that both surprises operators and
  blocks test injection. When a lifecycle helper must close over `state`, expose it (e.g.
  `app.extensions["trackspace_lifecycle"]`) rather than reintroducing a module global.
  Regression test: `tests/test_app_lifecycle.py`.

- **Resolve the “package vs module file” clash.**  A directory `embeddings/` cannot
  coexist with `embeddings.py`; the heavy layout/projection implementation lives in a
  clearly named module (`layout.py`) inside the package, and `embeddings/__init__.py`
  defines the public façade.

- **Preserve stable import paths with thin shims.**  When a widely used entry point moves
  (e.g. `from backend import audio_features`), a tiny module at the old path that
  delegates to the new one avoids churn across `app`, tests, and docs.

- **Lazy package exports when import cost differs wildly.**  If loading
  `package/__init__.py` would pull Torch, projection backends, or other heavy stacks,
  but some callers only need a small submodule, use module-level `__getattr__` (or
  import submodules only) so cheap imports stay cheap.

- **Tests that touch internals should name the implementation module.**  Facades and lazy
  `__init__` may not expose `_cache` globals; import `backend.embeddings.layout` (or the
  relevant submodule) when asserting on tier caches and similar details.

- **Short names inside a package; drop repeated prefixes.**  e.g. `coverage.py` under
  `embeddings/`, not `embedding_coverage.py` — the package path already supplies context.

- **Delete dead code deliberately.**  Unused helpers and redundant `__all__` lists (only
  relevant for `from module import *` or some re-export tooling) add noise; remove them
  when nothing references them.

---

## Process state & lifecycle

`TrackspaceState` (`backend/trackspace_state.py`) owns the caches, roots registry, job
queue, worker pool, and cluster store. `main()` builds it after CLI parsing and
`build_app(state)` wires helpers, workers, and blueprints around it.

- Importing `backend.app` creates **no** SQLite caches, thread pool, or startup purges.
- Tests inject a scratch state instead of mutating a module global
  (`tests/test_app_lifecycle.py`).
- Root-watch / root-loading hooks are returned via
  `app.extensions["trackspace_lifecycle"]` so `main()` needs no module global.
- **Startup backfill.** A source-version bump blanks the stale cache rows on load, but
  the queue still holds their jobs in a terminal state, so an ordinary enqueue would skip
  them: `enqueue_library_work` therefore revives terminal rows for tracks the *cache*
  reports as missing (the cache, not the queue, is the source of truth; `force` only widens
  the filter to already-cached tracks). `main()` then re-queues exactly what the purge
  blanked (`backfill_purged_analysis`, a background thread), so a version bump self-heals.
  A standing schema backlog that is *not* a version purge — e.g. the CLAP segment vectors
  added later — is deliberately not swept into an unrelated restart; it is retriggered from the
  coverage panel, whose per-stage re-run icons now revive terminal jobs too.
- Flask runs with `use_reloader=False`: the reloader would fork a second set of worker
  threads competing for the same queue.
- **Every cache connection goes through `sqlite_conn.ClosingConnection`.** The stdlib
  `with sqlite3.connect(...) as conn:` only ends the transaction and leaves the handle
  open, so the per-access `with self._conn() as conn:` idiom leaked one connection (db +
  wal + shm FDs) per cache call — 112k open `track_cache.db` handles exhausted
  `RLIMIT_NOFILE` and SQLite began failing with "unable to open database file". Each
  cache's `_conn()` wraps the raw connection; do not construct a bare `sqlite3.connect`
  in a `with`.
- **Batch reads before fanning out, and read presence not blobs.** `TrackCache.get_many`
  and `FeatureCache.get_all`/`presence` replace one SQLite connect per track (measured
  ~730 us each, ~10 s per library scan). Layouts persist by `layout_revision` in the
  `layout_cache` table, and coverage/revision tests use `FeatureCache.presence()` (one
  boolean-per-source query) instead of decoding every blob. `layout_revision` also
  hashes an optional-coverage digest (presence of nonzero-weight optional lens
  sources over eligible tracks), so a zero-filled genre fit refits when layer-7/MERT
  rows arrive while the frontend's readiness gate waits only on the required MAEST
  pair. See `audio_pipeline.md` → *Projection caching*.

---

## Library roots and roles

Roots are registered by absolute path in `data/roots.json`; ids are short hashes
recomputed on load (`services/roots_registry.py`). Each root carries a role:

- **`library`** (default) — the user's own tracks; the canvas, tags, search and the
  supervised head's *labels* all use these.
- **`external`** — downloads, reference material, or an imprint target. External roots
  are scanned, analysed and embedded exactly like library roots (the fingerprint-keyed
  `FeatureCache` never cares where a file lives), but they stay out of the default
  projection: `/api/embeddings/projection` walks the library roots only unless the
  request carries `include_external=1`, which the frontend sends when externals are
  shown. Showing externals does **not** refit the map: the fit scope is
  controlled separately by `fit_scope=library|all` (default `library`), so with the
  default the server fits the library chart and places the external tracks onto it by
  Nyström extension (`landmark_projection.build_landmark_model(..., place_infos=…)`).
  The external view-modifier chip's **Refit** toggle sends `fit_scope=all` to opt into
  the old external-inclusive refit. Visibility also gates their drawing
  (`Model.isVisible`), and the head does not learn from their folder labels by
  default. A `dims=3` request is always a single chart over every visible track (no
  Nyström placement; see `audio_pipeline.md`).
  Because analysis is content-addressed, marking a root external — or removing it —
  never discards its cached embeddings; re-adding restores it instantly.

Persistence stores only the *paths* whose role is external (`external_roots` in
`roots.json`); library is the default so old files stay valid. The folder-tree partial
renders a muted "External" section, root rows carry `data-root-role` and `data-root-abs`,
and `POST /api/roots/role` flips a root between the two. `POST /api/roots/remove` drops a
root (from the row's hover action popout, or dragging the row out of the sidebar); the files and
their content-addressed embeddings stay, so re-adding restores it. Ephemeral imprint roots
(`temp_roots`) are a separate, shorter-lived concept — they are marked external while alive
and removed when the imprint finishes.

A fan-out can also remember where a moved track used to live: the `origin_folders` table in
the feature cache is keyed by fingerprint (content-addressed like every source), so a recursive
fan-out's pre-move relative folder survives the move journal being pruned.

---

## HTTP API: validation and error shape

- **Every request is validated in one place.**  `backend/services/request_validation.py`
  holds `ApiValidationError` plus helpers (`parse_json_body`, `require_str`,
  `opt_int`, `one_of`, …). Routes parse, validate, and hand plain values to the domain
  layer — never index a payload (`data["path"]`) or coerce with bare `int()`.
- **Every failure is JSON.**  `factory._register_error_handlers` maps
  `ApiValidationError` → 400, `HTTPException` → its status, `OSError` → 500, and any
  other exception → 500, always as `{"ok": false, "error": "…"}`.  Do not add
  per-route HTML error paths; raise (or `abort`) and let the handler shape it.
- **Batch IO keeps partial success.**  A per-file failure (unwritable ID3 frame, missing
  file) is collected in an `errors` array and the rest of the batch still commits —
  see `/api/tracks/tags` and `/api/tracks/move`.  The frontend's `api()` /
  `postJSON` read `error` from the JSON body into the toast, so messages must stay
  client-safe (never include a traceback or absolute paths).
- **Analysis reads are read-only over `FeatureCache`.** `/api/search` (AllMusicCaps text
  ranking; the frontend merges local metadata text matching with it), `/api/tracks/describe` (GET one track: zero-shot phrase ranking + semantic
  coordinates against its cached AllMusicCaps audio vector; POST `paths` list: the same
  ranking/coordinates against the selection's unit-mean AllMusicCaps centroid, partial over
  tracks without embeddings),
  `/api/tracks/structure` (cached intro/drop/break + genre-spanning flag, plus
  the header-probed track duration the seekbar needs) and
  `/api/tracks/similar` (nearest/anti-track over the composite vectors) never
  re-encode a track's *audio* on a request thread; expensive analysis goes
  through the queue. `/api/search` ranks against a cached vectorised index
  (`services/search_index.py`, ~91 MB at 15k tracks) keyed on `(AllMusicCaps version,
  FeatureCache write epoch, library signature/track set)` and uses the shared
  signature-keyed track-infos cache — warm scoring is ~1.7 ms with no cache
  decode or tree walk (numbers in `audio_pipeline.md` → *Text search*);
  `/api/search` and `/api/tracks/describe` run only the AllMusicCaps
  text tower, under `allmusiccaps.inference_lock`; describe's phrase bank and axis
  directions are encoded once per process and cached
  (`embeddings/clap_describe.PromptBank` / `AxisDirections`), it drops phrases
  below `MIN_SIMILARITY` so the list is not padded with noise, and its
  coordinates are z-scored against a reference distribution baked into `AXES`, so no
  library scan is needed on a request. `/api/tracks/similar` is the one exception
  to "reads are cheap": it rebuilds the weighted matrix that clustering/layout use,
  cached by `(clustering revision, weights, library mtime)` with a TTL — see
  `services/similarity.py`. **Folder colour anchors** (`services/folder_anchors.py`)
  are the same shape of read: subtree centroids over the frozen weighted matrix
  decide whether a folder is a sub-genre of its parent, cached by library
  signature + roots + roles, and embedded in the folder-tree partial for the
  client. The build runs off the request thread so the library load never waits
  on it — see `ui_conventions.md` → *Folder colours*.
- **`/api/layout-evaluation` is a read-only GET surface over precomputed
  artifacts.** `GET /api/layout-evaluation[?set=]` returns the eval manifest
  (dataset fingerprint, source weights, versions, per-recipe status/timing);
  `GET /api/layout-evaluation/<id>[?set=]` returns one recipe's positions
  (`{path, x, y}`), revision and timing. Only recipes the current manifest marks
  `complete` are served; ids are validated (`[A-Za-z0-9_-]+`) and
  missing/corrupt/non-finite artifacts are a JSON error. `?set=` selects one of
  the `GALLERY_SETS` names (every non-`base` set is a fixed subdirectory of the
  eval dir). Usage and the set recipes live in layout-evaluation.md; this file
  only inventories the surface.
- **`/api/embeddings/projection-settings` is the cheap projection-config read.**
  It parses the same `method` / `dims` / `recipe` / `sources` / `w` /
  `tsne_*` query as `GET /api/embeddings/projection` and returns the effective
  source weights (all sources, zeros outside the active lens), the editable weight
  keys, the recipe id, the budget defaults, and the frozen folder-basis /
  coarse-schedule / audio-feature constants. It performs no library scan, model load
  or fit, and the final-fit perplexity is a textual rule because the runtime track
  count is deliberately not resolved. `EmbeddingCoordinator` fetches it per
  projection query (cached, sequence-guarded, eval-inert) and `AnalysisCoordinator`
  renders the fixed/absent influences and processing readouts in the View options
  panel.
- **The production projection defaults to the hierarchical cluster-tree layout
  for every lens.** `embeddings/projection_backends._fit_hierarchical` delegates to
  `embeddings/hierarchical_layout.py` and keeps the final openTSNE embedding for
  incremental placement; `method=tsne` selects the flat multilevel chain in
  `embeddings/multilevel_tsne.py` as an opt-in switch. Both modes take the same
  iteration budget and optional final-perplexity override; the trade-off and
  production perplexity rule are single-sourced in `audio_pipeline.md` →
  *Projection methods*. The schedule depends only on `n` and the output
  dimensionality, so 2-D and 3-D (and the `default` and `genre_full` recipes)
  share it; the recipe selects the sources/weights, not the optimiser. Production
  folder weighting is the centroid-only semantic basis (`audio_pipeline.md` →
  *Semantic weighting*), and data-driven folder directions apply without CLAP
  when the recipe has no CLAP column and no tags. Non-`features` source blocks
  pass through the frozen reference-calibrated transform in
  `embeddings/source_normalization.py` (mean direction + dispersion scale cached
  in `feature_cache` metadata) so slider weights are comparable across sources
  without per-request drift. The fit is cached and persisted under
  `PROJECTION_RECIPE_VERSION` (16), so a cold fit is paid once and later library
  additions are placed with `TSNEEmbedding.transform`.
- **The projection request selects a canonical recipe and an openTSNE budget.**
  `POST /api/embeddings/projection` with `{"paths": [...]}` fits a fresh 2-D
  PCA→t-SNE on exactly that subset (scope refinement): it filters the library infos to
  the paths, treats them as one fit scope (no Nyström split), slices the subset rows
  from the main map's library-context composite matrix (`semantic_context_infos`) so it
  uses the same global folder-direction semantic basis, and passes a track-set-hashed
  `fit_key_suffix` so the subset fit neither reuses nor evicts the library's
  per-config fit (and is not persisted as a library fit). Subset requests run with
  `local_focus` (single PCA-initialised t-SNE, perplexity cap 8 vs the main
  map's 20) for tighter local clusters and do not trigger the background
  whole-library view prefetch.
  `GET /api/embeddings/projection` accepts `recipe=genre_full` (the default pure-genre
  lens — Genre is the default; `--no-genre-full` disables its analysis blocks — which
  fixes its sources/weights/budget, mutually exclusive with `sources=`/`w=`) and
  `tsne_n_iter` (50–2000) /
  `tsne_early_exaggeration_iter` (0–1000) overrides of the active recipe's budget. Any
  deviation is part of `layout_revision` and the fit-cache key, so a user-chosen budget
  never shares a fit with the recipe default. `POST /api/clusters/rebuild` accepts
  `recipe=default|genre_full` to switch the *clustering* weights to the genre vector —
  changing the projection lens never changes the cluster assignments; re-clustering is a
  separate, explicit action. The recipe registry, weights and budgets are single-sourced
  in `backend/embeddings/projection_config.py`; the cluster ids/weights alias that
  registry (`clustering.CLUSTER_RECIPE_IDS` / `CLUSTER_GENRE_FULL_WEIGHTS`).
- **Every lens over a configured library shares one gauge family.** The projection
  route, the status revision and the layout-prefetch job pass the configured library
  root ids as the canonical `library:<id>|<id>` scope
  (`services/lens_layout.gauge_scope_for`), for 2-D, the 3-D head-on reference and
  every lens recipe alike. The scope never comes
  from the requested folder, so a folder subset or external-only view stays in the
  same workspace frame; it is also part of the coordinate `layout_revision`, so
  changing the configured roots/roles re-keys the coordinates rather than serving
  the previous frame (the t-SNE fit cache is untouched and still reused). With no
  library roots it is omitted and the root prefixes
  of the request paths are the fallback, absolute paths being scoped by their common
  ancestor. The gauge applies only rotation,
  reflection and translation (uniform scale ignored), and the final served
  coordinates are normalised per axis, so every lens fills `[0, 1]` on every axis.
  That per-axis stretch is intentional display geometry: cross-lens orientation is
  preserved, exact 2-D/3-D overlay and distance ratios are not. The family
  reference is the first layout with at least `MIN_SHARED` (8) shared tracks;
  disjoint layouts are excluded by the overlap guard rather than aligned by guess,
  so a shared family is a workspace convention, not a promise that every pair of
  lenses lines up. The reference revision is persisted in `FeatureCache` metadata
  and restored on a cache hit; if that row is pruned, the next complete layout
  replaces the pointer. See `audio_pipeline.md` → *Lens gauge*.
- **MERT is an independent `mert` job kind.** Genre is the default, so layer-7 is always
  captured by the MAEST job; MERT is wired when the server was started without
  `--no-mert` **and** with `--trust-remote-code` (the CC-BY-NC licence is accepted by
  default for this personal project). It never auto-downloads weights. Its `mert_l19`
  cache source has its own version column, written by `make_mert_handler`
  (`services/analysis_pipeline.py`) under the shared `inference_lock`.
- **`/api/analysis/problems` is the actionable counterpart to the coverage counts.**
  It lists tracks fpcalc cannot fingerprint at all plus per-path terminal job failures
  (aggregated across kinds), so the UI can surface the damaged files behind a short
  coverage bar. `/api/embeddings/generate` accepts a `paths` list to restrict an
  enqueue to specific tracks (the per-row retry).

---

## Modularisation log

Structural refactors already completed. Kept as a record of where the seams landed.

**Backend**

- ✅ `TrackspaceState` lifecycle: no import-time side effects; `main()` builds the state
  and `build_app(state)` wires around it (see *Process state & lifecycle*).
- `analysis_pipeline.py` — split again only if it grows; handlers are one factory function
  per stage, so the cluster store and enqueue helpers are the next seams. The
  `supervise` stage (folder-supervised head) was added as one more handler plus the
  supervised projection helpers, without changing the existing seams.
- `embeddings/supervised.py` — the weak-supervision module. Pure functions plus a
  small persistence layer; it depends only on `embeddings/*` (never on
  `analysis_pipeline`), so the job handler owns the cache gathering and the module
  stays unit-testable.
- `embeddings/structure.py` — intro/drop/break detection. A pure envelope detector
  plus a fixed-length cache blob; it decodes through
  `audio_decode.load_resilient_full_mono` (which itself only needs `decode_stderr`), so
  the `structure` stage handler owns the cache write and the thread pool.

**Frontend** — `controller.ts` went from ~2250 to ~700 lines. Extracted, in order, each
with vitest coverage:

- ✅ `lib/api.ts` — centralised `fetch` / `postJSON`; the controller stays the caller.
  Pulled forward so coordinators could import it without a circular dependency
  (`command.ts` shares it, passing `silent` where its manager toasts).
- ✅ `AnalysisCoordinator` — job-queue SSE stream, status polling, cluster fetch/panel,
  and the source-weight sliders.
- ✅ `HeadCoordinator` — the folder-supervised head: the trained-head info block, train
  (and its persisted folder selection), export/import/compare, the imprint flow, and the
  fan-out move undo. The queue reaches it only through `syncTrainEnabled` (and the info
  refresh through `refreshHeadInfo`), so the head panel is independent of the queue +
  cluster panel.
- ✅ `EmbeddingCoordinator` — layout cache, embedding SSE, projection polling, lens
  switching, scope re-layout, and all canvas position animations. Owns the shared
  `canvas.animPositions` overlay and the single animation frame, so tag-axis and
  embedding animations cannot fight over the overlay.
- ✅ `FolderTreeCoordinator` — HTMX refresh/bind, root import/removal, tree interaction,
  highlights, the selected-tracks overlay (tabs: folders / BPMs / keys / clusters /
  descriptions, the last lazily fetching the selection centroid's CLAP phrases).
  Undoable renames and root-driven library reloads stay
  in the controller via deps callbacks (`renameFolder`, `onRootsChanged`).
- ✅ `CanvasInteractionController` — pointer gestures (click/box/lasso select, tag drag,
  transform handles, pan/zoom, folder-drop), scope gesture, fit view. Owns the mouse state;
  exposes `isPointerBusy()` (consumed by the folder coordinator), `cancelActiveGesture()`,
  `fitView()`, `effectiveHoverTarget()`. The debounced tag-write queue stays in the
  controller (shared with `BatchView.onApply`) behind `queueTagWrite` / `flushTagWrites` deps.
- ✅ `OptionsPanelBinder` — the status-bar hover-preview control (toggle +
  volume) with `bind()` / `sync()` / `syncPreviewVolume()`. The lens and colour
  controls were removed; the top tabbers are their single surface.
- ✅ `ViewModifierCoordinator` — the active-view-modifier stack (search, proximity, scope,
  exclusions, filters, external) with `push`/`update`/`dismiss`/`remove`/`popNewest`, plus
  the corner chip view. See `design-patterns.md` → *Active view modifiers*.
- ✅ `EvaluationCoordinator` — the read-only eval gallery (`?layout_eval=1`):
  manifest fetch + schema-version check, per-recipe artifact load, one blind letter
  per paired `group` (2-D base + explicit 3-D sibling), the selected-dimension
  toggle, ratings persistence/export keyed by artifact revision, and the read-only
  session wiring (`setEvalReadOnly` / `model.evalMode` / `model.evalDims`). It owns
  no write path — `lib/api.ts` refuses non-GET while eval is active. Usage:
  layout-evaluation.md.

**Cross-cutting unification** — the recurring UI/async/data shapes were pulled into shared
modules so a concept has one definition:

- ✅ `lib/util.ts` — `clamp`/`clamp01` (eight copies), `escapeHtml`, `confirmAction`
  (four sites) and `cycle`.
- ✅ `lib/async.ts` — `debounce`, `throttle`, `clearOnNewTimer`, `latestSeq`,
  `keyedInFlight`, `CoalescedTask`, `Poller`, `SseSubscription`, replacing fifteen
  hand-rolled race guards, eleven timer wrappers and three SSE wirings.
- ✅ `lib/dom.ts` — `el`, `createKbd`, `Modal` (one backdrop + document-capture Esc),
  `placeAt` and `buildTabStrip`.
- ✅ `ViewRule` — `Model.viewRules` is the single ordered stack; a rule with a
  `matches(track)` predicate also filters, and `Model.isVisible` is the one predicate the
  canvas and the fit/select paths share (the chip stack and the visible set agree).
- ✅ `coverage_payload` emits one `sources[]` row per source; the frontend renders it
  directly, so adding a source is a one-place backend change.
- ✅ `cluster-weights.json` / `feature-geometry.json` — the clustering weights and the
  BPM/Camelot/spiral geometry are shared JSON, guarded from both languages.

---

## Non-goals

- Framework swap, microservices, heavy DI frameworks.
- Storing the job queue anywhere but SQLite — the durability is the point.
- Running ML inference inside Flask request handlers: all expensive analysis goes through the
  durable queue.
