# Trackspace — Architecture

System shape and structure: what lives where, how the layers talk, and the
conventions that keep them coherent. Behavioural/UI rules live in
`ui_conventions.md`; the audio/ML pipeline lives in `audio_pipeline.md`.

---

## Where things live

A directory/module map, not an exhaustive inventory. This file deliberately keeps no
hand-maintained line counts or per-file listings — let the tree be the source of truth.

```
backend/
  app.py                  CLI entry + wiring (helpers, ANALYSIS_DEPS, worker registration)
  factory.py              create_app() + blueprint registration
  trackspace_state.py     TrackspaceState: caches, roots, queue, workers, clusters, similarity, broadcaster, status cache, observer
  cache.py                TrackCache (path+mtime → metadata, LRU + SQLite)
  fingerprint.py          Chromaprint audio fingerprinting (fpcalc)
  metadata.py             ID3 artist/title, key and BPM read via mutagen
  key_predictions.py     optional versioned local key estimates by fingerprint
  benchmark_keys.py      artist-grouped evaluation and offline prediction export
  decode_stderr.py        serialised native MP3 open + resilient decode helpers
  sqlite_conn.py          ClosingConnection — every cache `_conn()` returns this
  fs_watch.py / process_limits.py / runtime_logging.py / sse.py / tuning.py
                          fs watcher, FD limit raise, logging setup, SSE helpers, tuning constants
  benchmark_*.py          hierarchical layout / layout scaling / production projection benchmarks
  precompute_layout_evaluation.py  CLI: offline eval maps (read-only over caches)
  routes/                 routes/api_*.py (one blueprint per JSON surface) + static_audio.py
                          api_auth (session/register/login), api_libraries (visibility),
                          api_uploads (resumable chunk upload)
  jobs/                   durable analysis queue: kinds, queue (leases/retry), worker (threads)
  services/
    analysis_pipeline.py  job handlers + ClusterStore (queue ↔ models seam)
    request_validation.py ApiValidationError + payload helpers
    roots_registry.py     library/external root registration + persistence
    search_index.py / similarity.py       bounded caches for search + similar reads
    folder_anchors.py / dir_colors.py     folder colour anchors + shared colour vectors
    status_payload.py / embedding_status_cache.py / embedding_broadcaster.py
    layout_revision_for_status.py / lens_layout.py / projection_request.py / projection_priority.py
    library_scan.py / virtual_paths.py / track_payload.py / parallel_reads.py / features_worker.py
    library_context.py / library_registry.py / users.py / access.py
                            per-library scope context, root↔library registry, accounts + sessions
    audio_formats.py        audio extension classes (mp3 / lossless / lossy)
    uploads.py / transcode.py / ingest.py   resumable uploads, lossless→MP3, ingest job handler
  embeddings/
    layout.py / layout_revision.py / projection_config.py / projection_backends.py
    hierarchical_layout.py / multilevel_tsne.py / landmark_projection.py
    lens_gauge.py         shared gauge family for cross-lens layout alignment
    clustering.py / supervised.py / semantic_weighting.py / source_normalization.py
    feature_cache.py / feature_encoding.py / embedding_bundle.py / coverage.py
    allmusiccaps.py / clap.py / clap_describe.py
    maest.py / mert.py / mert_layers.py / mood.py
    rhythm_features.py / madmom_tempo.py / librosa_audio_features.py / audio_features.py / audio_decode.py
    linalg_utils.py       shared linear-algebra/matrix helpers
    structure.py          intro/drop/break from a loudness envelope
    layout_evaluation.py / layout_fidelity.py
  experiments/            offline research: genre_space, search_eval, musical_lenses.py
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
                            canvas-interaction     pointer gestures + folder-drop drag + fit view
                            options-panel          status-bar hover-preview control
                            search-coordinator     hybrid search: metadata text + semantic fetch, selection, results panel
                            evaluation-coordinator read-only eval gallery: manifest + artifacts + ratings
                            view-modifier-coordinator active-view-modifier stack + chips
                            inspect-coordinator    selected-track inspector data/wiring
                            library-coordinator    outer library rail, auth modal, non-blocking resumable upload UI
                                                   (progress mirrored to Model.uploadProgress for StatusView)
  components/             one view per file: canvas, inspector, status, search, eval-toolbar, view-modifier,
                          library-rail
  lib/
    api.ts                shared fetch / postJSON
    async.ts              debounce / throttle / seq / in-flight / SSE helpers
    util.ts               clamp / escape / confirm / cycle helpers
    dom.ts                el / modal / popover / tab-strip / kbd seams
    toast.ts              toast notifications
    lenses.ts / projection-settings.ts / weight-jacobian.ts   lens registry + feature geometry + projection UI helpers
    library.ts / upload.ts   active-library URL scoping + resumable folder-upload state machine
    icons.ts                shared inline stroke SVG icons
    colors.ts / tokens.ts / chip.ts / tooltip.ts              shared visual primitives (simple hover preview + rich inspector card)
    camera3d.ts / point-layer.ts / glow-layer.ts / webgl-layer.ts / screen-motion.ts / bloom.ts / bass-flux.ts
    layout-eval.ts / eval-ratings.ts / eval-readonly.ts       eval gallery parsing, ratings, read-only gate
    pipeline.ts / structure.ts / track-search.ts / path-presenter.ts / selected-tracks.ts / procrustes.ts
    cluster-weights.json / feature-geometry.json / dir-color-vectors.json   shared FE/BE data, guarded from both languages
tests/                    pytest suite (backend); vitest lives beside frontend sources
data/                     SQLite caches (gitignored, created at runtime)
```

---

## Frontend architecture: three-layer MVC

The frontend uses **Vite + TypeScript**, **Alpine.js**, and **HTMX**.

- **UI modules:** `frontend/src/components/` — one `*-view.ts` per view (canvas,
  inspector, status, search, eval-toolbar, view-modifier). Shared DOM
  helpers (`el`, `Modal`, `placeAt`, `buildTabStrip`) live in `lib/dom.ts`; toast UI in
  `lib/toast.ts`; folder/cluster/tempo/key colours in `lib/colors.ts`; the max-blended
  glow overlay is `lib/glow-layer.ts`; the WebGL point scatter pass is `lib/point-layer.ts`
  with its shutter tracker in `lib/screen-motion.ts`; the 3-D orbit camera is the pure
  `lib/camera3d.ts` (see `ui_conventions.md` → *3-D view*).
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
components/*-view.ts        – imperative views
coordinators/*.ts           – controller fragments, one concern each, structural deps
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

### Structural seams and conventions

- `lib/util.ts` / `lib/async.ts` / `lib/dom.ts` are the single homes for shared
  helpers (clamping, escape/confirm, debounce/throttle/seq/in-flight/SSE, DOM
  `el`/`Modal`/tab-strip). Add to them rather than duplicating.
- **`ViewRule`**: `Model.viewRules` is the single ordered stack; a rule with a
  `matches(track)` predicate also filters, and `Model.isVisible` is the one predicate
  the canvas and the fit/select paths share (the chip stack and the visible set agree).
- **`coverage_payload`** emits one `sources[]` row per source; the frontend renders it
  directly, so adding a source is a one-place backend change.
- **Shared JSON guards**: `cluster-weights.json`, `feature-geometry.json`, and
  `dir-color-vectors.json` are shared FE/BE data, validated from both languages (tests in
  FE and BE). Keep them in sync by editing the JSON, not by copying constants.
- **Tested module naming**: tests live beside their module (`*.test.ts` for vitest,
  `tests/test_*.py` for pytest) and name the implementation module they exercise.

### Event bus: structural change vs visual repaint

The model is its own event bus (`on` / `emit`). Structural changes — selection,
folder switch, tracks loaded, view rules — emit `"change"`, which refreshes all views.
Purely visual changes (hover, animation frames, viewport pan/zoom) do **not** emit:
they call `canvas.scheduleDraw()` / `scheduleHoverDraw()` directly.

Never emit `"change"` inside a tight animation loop.

---

## Backend: packages, imports, and conventions

- **Co-locate what changes together.** Audio-feature, layout, and projection code share
  caches, versions, and import edges — keeping them under `backend/embeddings/` keeps the
  mental model and grep scope small.
- **No import-time side effects.** `backend/app.py` builds `TrackspaceState` and the
  Flask app inside `build_app(state)` / `main()`, not at module level. Importing a module
  must not create caches, start threads, or purge data. When a lifecycle helper must
  close over `state`, expose it via `app.extensions["trackspace_lifecycle"]` rather than
  reintroducing a module global. Regression test: `tests/test_app_lifecycle.py`.
  (See AGENTS.md invariant #1.)
- **Resolve the “package vs module file” clash.** A directory `embeddings/` cannot
  coexist with `embeddings.py`; the heavy layout/projection implementation lives in a
  named module inside the package and `embeddings/__init__.py` is the public façade.
- **Preserve stable import paths with thin shims.** When an entry point moves (e.g.
  `from backend import audio_features`), a tiny module at the old path delegates to the
  new one.
- **Lazy package exports when import cost differs wildly.** Use module-level
  `__getattr__` (or import submodules only) so cheap imports stay cheap and don't pull
  Torch or heavy backends.
- **Tests that touch internals should name the implementation module.** Facades and lazy
  `__init__` may not expose `_cache` globals; import `backend.embeddings.layout` (or the
  relevant submodule) when asserting on caches and similar details.
- **Short names inside a package; drop repeated prefixes.** e.g. `coverage.py` under
  `embeddings/`, not `embedding_coverage.py`.
- **Delete dead code deliberately.** Unused helpers and redundant `__all__` lists add
  noise; remove them when nothing references them.

---

## Process state & lifecycle

`TrackspaceState` (`backend/trackspace_state.py`) owns the caches, roots registry, job
queue, worker pool, cluster store, similarity cache, embedding broadcaster, status cache,
and root observer. `main()` builds it after CLI parsing and `build_app(state)` wires
helpers, workers, and blueprints around it.

- Importing `backend.app` creates **no** SQLite caches, thread pool, or startup purges.
- Tests inject a scratch state instead of mutating a module global
  (`tests/test_app_lifecycle.py`).
- Root-watch / root-loading hooks are returned via
  `app.extensions["trackspace_lifecycle"]` so `main()` needs no module global.
- **Startup backfill.** A source-version bump blanks stale cache rows on load, but the
  queue still holds their jobs in a terminal state, so an ordinary enqueue would skip
  them: `enqueue_library_work` revives terminal rows for tracks the *cache* reports as
  missing (the cache, not the queue, is the source of truth; `force` widens the filter to
  already-cached tracks). `main()` then re-queues what the purge blanked
  (`backfill_purged_analysis`, a background thread), so a version bump self-heals.
  AllMusicCaps additionally self-heals after its model loads (`backfill_clap_analysis`,
  mirroring `backfill_mert_analysis`): rows blanked by a prior process (or `--no-clap`)
  are re-queued even when this startup's purge reports zero, while failed jobs stay put.
  A standing schema backlog that is not a version purge is deliberately not swept into an
  unrelated restart; it is retriggered from the coverage panel, whose per-stage re-run
  icons revive terminal jobs too.
- **Startup openTSNE fit preload.** `main()` starts a daemon thread calling the
  `preload_tsne_fits` lifecycle hook, which warms the in-memory fit cache from
  persisted `tsne_fit_cache` blobs matching the current recipe and installed openTSNE
  version. It is best-effort and non-blocking: missing openTSNE, an empty cache, or a
  corrupt/mismatched blob leaves the lazy load path untouched.
- Flask runs with `use_reloader=False`: the reloader would fork a second set of worker
  threads competing for the same queue.
- **Every cache connection goes through `sqlite_conn.ClosingConnection`.** Each cache's
  `_conn()` returns it; never construct a bare `sqlite3.connect` in a `with` (see
  AGENTS.md invariant #11 and the `sqlite_conn.py` docstring).
- **Batch reads before fanning out, and read presence not blobs.** `TrackCache.get_many`
  and `FeatureCache.get_all`/`presence` replace one SQLite connect per track. Layouts
  persist by `layout_revision` in the `layout_cache` table, and coverage/revision tests
  use `FeatureCache.presence()` instead of decoding blobs. `layout_revision` also hashes
  an optional-coverage digest (presence of nonzero-weight optional lens sources over
  eligible tracks), so a zero-filled genre fit refits when layer-7/MERT rows arrive while
  the frontend readiness gate waits only on the required MAEST pair. See
  `audio_pipeline.md` → *Projection caching*.
- **Reuse the track-info snapshot across route fan-outs.** `services/track_infos.py`
  resolves `build_track_infos_fn` through the signature-keyed `track_infos_cached`
  status cache for jobs enqueue, similarity rebuild, imprint and supervised
  predictions/fan-out (search already resolved its snapshot through the same cache),
  falling back to a fresh walk when the cache callbacks are not wired (tests) or the
  cache hook fails.
- **Idle queue polling does not take SQLite's write lock.** `JobQueue.claim` runs a
  read-only `SELECT 1 … LIMIT 1` pre-check for pending work,
  `JobQueue.reclaim_expired` does the same for an expired running lease (and the
  worker pool's reclaimer skips the call entirely while no local worker is busy), and the
  maintenance calls (`retry_failed`, `purge_done`, `drop_kind`) skip `BEGIN IMMEDIATE`
  when their WHERE matches nothing (the UPDATE/DELETE still re-checks under the lock),
  and the worker's fallback idle sleep is 5 s (`wake()` still starts enqueued work
  immediately).
- **Projection fits run off the request thread, with one slot per 3-D pair.** The
  projection route submits the fit + Nyström placement to the injected shared executor
  (`state.thread_pool`) and awaits the result, preserving the synchronous HTTP contract.
  A `dims=3` request holds one lazily acquired `user_projection()` slot around its 2-D
  reference + 3-D fit so a prefetch cannot slip between them; cached layouts still
  short-circuit before the slot.

---

## Library roots and roles

Roots are registered by absolute path in `data/roots.json`; ids are short hashes
recomputed on load (`services/roots_registry.py`). Each root carries a role:

- **`library`** (default) — the user's own tracks; the canvas, search and the
  supervised head's *labels* all use these.
- **`external`** — downloads, reference material, or an imprint target. External roots
  are scanned, analysed and embedded exactly like library roots (the fingerprint-keyed
  `FeatureCache` never cares where a file lives), but they stay out of the default
  projection: `/api/embeddings/projection` walks the library roots only unless the
  request carries `include_external=1`, which the frontend sends whenever external
  roots exist. Showing externals **always refits** with them included
  (`fit_scope=all` in the same request); hiding returns to the default
  `fit_scope=library`, where the server fits the library chart and places external
  tracks onto it by Nyström extension (`landmark_projection.build_landmark_model(..., place_infos=…)`).
  There is no refit toggle. Visibility also gates their drawing (`Model.isVisible`), and
  the head does not learn from their folder labels by default. Microgenre clustering
  also fits library roots only (`app._clustering_track_infos`), so external tracks have
  no cluster assignment and cluster colour mode falls back to their folder colour.
  A `dims=3` request is
  always a single chart over every visible track (no Nyström placement; see
  `audio_pipeline.md`). Because analysis is content-addressed, marking a root external —
  or removing it — never discards its cached embeddings; re-adding restores it instantly.

Persistence stores only the *paths* whose role is external (`external_roots` in
`roots.json`); library is the default so old files stay valid. The folder-tree partial
renders a muted "External" section, root rows carry `data-root-role` and `data-root-abs`,
and `POST /api/roots/role` flips a root between the two. `POST /api/roots/remove` drops a
root (from the row's hover action popout, or dragging the row out of the sidebar); the
files and their content-addressed embeddings stay, so re-adding restores it. Ephemeral
imprint roots (`temp_roots`) are a separate, shorter-lived concept — marked external while
alive and removed when the imprint finishes.

A fan-out can remember where a moved track used to live: the `origin_folders` table in
the feature cache is keyed by fingerprint (content-addressed like every source), so a
recursive fan-out's pre-move relative folder survives the move journal being pruned.

---

## Multi-user libraries, accounts and uploads

Trackspace supports per-user music libraries alongside the admin's legacy library.

**Storage layout.** Accounts live in `data/users.db` (`users`, `libraries`) and
per-user music lives under `<project>/users/<username>/` (`library/`, `staging/`,
per-library `supervised_head.pt`); `users/` is gitignored and the location can be
overridden with `TRACKSPACE_USERS_DIR`. The legacy admin library is still the roots in
`data/roots.json` and is recorded in `libraries` as id `"legacy"` (owner `admin`) so it
has visibility and can be listed like any other library — the rail shows it as the
admin's `Library` alongside user libraries, scoped to its previous roots. User
library roots are registered at startup from `users.db`; `roots.json` never persists
them, and their root ids stay `sha1(abs_path)[:8]` so existing legacy virtual paths
and caches are unchanged. If the admin library has no configured roots, the first
upload registers and persists a dedicated `users/admin/library` root so it behaves
like any other library.

**Scoping.** `services/library_context.py` carries the selected library id in a
`ContextVar`, defaulting to `"legacy"`. The request hook in `factory.py` resolves
`?library=<id>`/`X-Trackspace-Library` against the principal's visible libraries
(404 when hidden), else picks the default (admin → legacy; logged-in → own library;
anonymous → legacy if public, else first public). Every library-wide helper
(`_library_root_ids`, `_list_mp3s`, `_build_track_infos`, folder tree, projection,
clustering, search, coverage, similarity) uses `LibraryRegistry.root_ids_for(current
library)`; `_resolve`/`_list_mp3s` enforce library visibility on request contexts.
External roots are owner-only: other viewers of a shared library (and anonymous
visitors) only see its `library` roots — `access.can_view_external_roots` gates both
enumeration (`_visible_root_ids`, folder tree, tracks, caches keyed by viewer scope)
and direct path resolution.
Per-library derived state: `LibraryClusterStores` (a facade over `ClusterStore`s keyed
by library), layout revisions already hash virtual paths + per-library signatures,
the folder head lives in the library's data dir via `AnalysisDeps.data_dir_for`, and
per-track jobs for non-legacy libraries carry `library` in their payload. JobWorker
aggregates those ids into its `drained` event so cluster/layout follow-up jobs are
enqueued for the library that actually completed work. A future combined "Total" map
is a union root-id scope fed through the same code; the folder head stays per-library.

**Accounts & permissions.** Passwords are `hashlib.scrypt` (n=2^14, r=8, p=1) over an
HMAC-SHA256 pepper pre-hash, stored as `scrypt$n$r$p$salt$hash`. Secrets come from
`TRACKSPACE_PASSWORD_PEPPER` / `TRACKSPACE_SECRET_KEY` or an auto-generated 0600
`data/auth_secret.json` (sessions survive restarts). Flask's signed session cookie
holds the user id (`HttpOnly`, `SameSite=Lax`; `TRACKSPACE_COOKIE_SECURE=1` behind
HTTPS). `services/access.py` is the single source of truth for visibility/ownership:
admin port = superuser (all libraries, private included); anonymous user-port callers
see public libraries; logged-in users additionally see and manage their own library.
`api_auth.py` exposes `GET /api/auth/session`, `POST /api/auth/{register,login,logout}`
(with per-username login throttling); `api_libraries.py` exposes `GET /api/libraries`
and `POST /api/libraries/<id>/visibility`.

**Uploads.** `api_uploads.py` + `services/uploads.py` implement a resumable per-file
chunk protocol over `data/uploads.db` + `<user>/staging/<upload_id>/`:
`POST /api/library/upload/start` (manifest validation, quota 200 GiB default
`TRACKSPACE_USER_QUOTA_GB`, free-space check, skip-if-present, extension reject list),
`PUT /api/library/upload/<id>/file?relpath=…` with raw 8–16 MiB chunks and
`X-Upload-Offset` (409 returns the server's `received` offset for resume), GET
status/list open sessions for resume after reload, `finish`/`abort`, and
`GET /api/library/<id>/quota` for a pre-start warning (used bytes are TTL-cached
per library and invalidated when a file commits). Authenticated owners are also
capped per user by open-session count (`TRACKSPACE_MAX_UPLOAD_SESSIONS`, default
8), pending file count (`TRACKSPACE_MAX_OPEN_UPLOAD_FILES`, default 200) and a
sliding-window upload bandwidth budget (`TRACKSPACE_UPLOAD_BANDWIDTH_MB_PER_MIN`,
default 2048); limits reset on finish/abort and legacy/admin uploads
(`owner_id=None`) are exempt. Upload failures carry a
machine-readable `code` alongside `error` (400 validation, 409 offset/state,
413 chunk too large, 404 unknown session/file, 507 quota/disk-space) and open
session listings are owner-filtered for non-admins (`owner_id` for admins). Each completed
file is sha256-hashed, atomically moved into the library and triggers
`on_committed` → an `ingest` job. `services/transcode.py` + `services/ingest.py`
convert lossless uploads to 320 kbps CBR MP3 (libmp3lame `-b:a 320k`, tags/cover
copied, ffprobe-verified, source deleted only after success) and leave MP3/lossy
non-MP3 files in place; both call `_on_ingested`, which fingerprints the file and
enqueues the normal analysis chain (`features/structure/maest/mert/clap`) plus a
per-library re-cluster. While an upload streams, the frontend debounces
`Controller.refreshTracks()` (merge new `/api/tracks` rows into the model) as
`importedCount` grows, then refreshes folders and the projection at completion
without a full `switchLibrary` reset. Native non-MP3 decoding is supported by
`services/audio_formats.py` + the ffmpeg fallback in `decode_stderr.py` and
format-aware tag reading in `metadata.py` — no cache versions were bumped for the
legacy library.

---

## HTTP API: validation and error shape

- **Validation lives in one module.** `backend/services/request_validation.py` holds
  `ApiValidationError` plus helpers (`parse_json_body`, `require_str`, `opt_int`,
  `one_of`, …). Routes parse and validate request values and hand plain values to the
  domain layer — never index a payload (`data["path"]`) or coerce with bare `int()`.
  Most routes go through these helpers; a few read raw Flask args directly.
- **Every failure is JSON.** `factory._register_error_handlers` maps
  `ApiValidationError` → 400, `HTTPException` → its status, `OSError` → 500, and any
  other exception → 500, always as `{"ok": false, "error": "…"}` (with an optional
  machine-readable `"code"` when the route sets one). Do not add
  per-route HTML error paths; raise (or `abort`) and let the handler shape it.
- **Batch IO keeps partial success.** A per-file failure (missing file, failed move)
  is collected in an `errors` array and the rest of the batch still commits — see
  `/api/tracks/move`. The frontend's `api()` / `postJSON` read
  `error` from the JSON body into the toast, so messages must stay client-safe (never
  include a traceback or absolute paths).
- **The server runs two ports: loopback admin (superuser) and shared user port.**
  `main()` serves the same Flask app on the admin port (`--port`, default 5111,
  always bound to `127.0.0.1`, writable, bypasses visibility checks) and the user
  port (`--user-port`, default 5112, bound to `--host`, for sharing/tunnels). The
  user server wraps the app in `ReadOnlyMiddleware` (`services/read_only.py`, the
  name is historical): it still tags requests so `is_read_only_request()` is true
  for shared-port semantics (path redaction, cached-only reads, admin-only route
  gates) and applies rate limits (300 req/min; the upload API has its own
  3000 req/min bucket because each 8 MiB chunk is a request), heavy-request caps (8, only genuinely
  expensive endpoints — see `HEAVY_PATHS`) and SSE caps (64, all long-lived streams
  including `/api/library/stream`). Its `before_request` guard rejects mutating requests with JSON 403 except
  the data-only POST allowlist (describe, centroid, subset projection, similarity
  warm-up) plus owner-scoped writes that enforce their own auth/ownership checks:
  `/api/auth/*`, library visibility toggling and `/api/library/upload*`. Anonymous
  visitors can browse and play public libraries; logged-in owners can upload to and
  manage their own library; all other mutations (folder moves, roots, clustering,
  head tools, retries) stay admin-port only. User-port reads are cached-only,
  absolute root paths/failure errors are redacted (and jobs SSE/failures are scoped
  to the selected library), `/api/audio` serves only allowlisted audio extensions
  (MIME-typed) inside the visible root realpath, and request bodies are capped at
  32 MiB (chunk uploads stay below the cap). `GET /api/settings/read-only` still
  reports which port served the page (status-bar "Read-only" badge).
- **Analysis reads are read-only over `FeatureCache`.** `/api/search` (AllMusicCaps text
  ranking; the frontend merges local metadata text matching with it),
  `/api/tracks/describe` (GET one track: zero-shot phrase ranking + semantic coordinates
  against its cached AllMusicCaps segments—each phrase/non-structural axis takes its
  best-matching segment and reports its `section` fraction, falling back to the pooled
  audio vector when segments are unavailable; POST `paths` list: the same against the
  selection's unit-mean AllMusicCaps centroid with no localization, partial over tracks
  without embeddings; its candidate bank combines the built-in `FACET_BANK`, atomic
  style labels from the current cluster levels (`Library` facet), and optional user
  phrases sent as repeated GET `phrases` args or a POST `phrases` list (`Custom` facet);
  duplicate texts are dropped case-insensitively; single-track ranking uses the same
  composite nearest-neighbour index as `/api/tracks/similar` to add a local-contrast
  term and greedily selects diverse facets/phrase directions instead of raw top-cosine),

  `/api/tracks/structure` (cached intro/drop/break + genre-spanning flag, plus the
  header-probed duration), `/api/tracks/steer` (directional `unit(seed + alpha *
  direction)` ranking + track-specific suggestion axes), and `/api/tracks/similar`
  (nearest/anti-track over the composite vectors; optional bounded repeated/comma
  GET `paths` or a POST JSON `paths` list ranks against the selection centroid using
  the same mean-vector math as `/api/tracks/centroid`, keeping single-`path` and
  `all=1` semantics; the POST variant avoids URL limits for large selections) never
  re-encode a track's *audio* on a request thread. `/api/search`, `/api/tracks/describe` and `/api/tracks/steer`
  run only the AllMusicCaps text tower, under
  `allmusiccaps.inference_lock`; describe's base bank/axis directions are encoded once
  per process, `embeddings/clap_describe.PromptBankCache` keeps bounded LRUs of assembled
  matrices per prompt tuple and per-caption text embeddings (phrase edits encode only
  new captions; both caches key on `allmusiccaps.text_checkpoint_identity()` so a
  checkpoint swap never reuses old-tower vectors), `/api/search`'s ranked-query LRU
  includes that same identity in its key, `AxisDirections` caches axis poles
  through that same caption cache (including `/api/lenses/mood` axis pairs), and its text coordinates use the reference
  in `AXES`. Repetitive and static use
  `segment_zscores` on complete stacks, averaging valid scores for selections; they stay
  whole-track rather than choosing a best segment.
  Their steering adjusts seed similarity by signed stability and falls back
  to the text query for incomplete candidates. `/api/search` ranks
  against a cached vectorised index (`services/search_index.py`) keyed on
  `(AllMusicCaps version, FeatureCache write epoch, library signature/track set)`,
  bounded by `MAX_CACHED_ELEMENTS`, with an optional validated `folder` prefix
  narrowing candidates before pagination; scoring details and numbers are in `audio_pipeline.md`
  → *Text search*. `/api/tracks/similar` rebuilds the weighted matrix cached by
  `(clustering revision, weights, library mtime, FeatureCache write epoch)`
  (`services/similarity.py`, no TTL — background analysis writes invalidate it);
  `GET /api/tracks/similar/warm` builds the same cache without a query track (the
  frontend calls it once after the library loads, skipped in read-only eval mode);
  the analysis drain handler re-warms it off the worker thread after stages that
  advance the write epoch or clustering revision.
  Folder colour anchors (`services/folder_anchors.py`) are the same shape of read:
  subtree centroids over the frozen weighted matrix cached by library signature + roots
  + roles, embedded in the folder-tree partial; the build runs off the request thread
  (see `ui_conventions.md` → *Folder colours*).
- **`/api/layout-evaluation` is a read-only GET surface over precomputed artifacts.**
  `GET /api/layout-evaluation[?set=]` returns the eval manifest (dataset fingerprint,
  source weights, versions, per-recipe status/timing); `GET /api/layout-evaluation/<id>[?set=]`
  returns one recipe's positions (`{path, x, y}`), revision and timing. Only recipes the
  manifest marks `complete` are served; ids are validated (`[A-Za-z0-9_-]+`) and
  missing/corrupt/non-finite artifacts are a JSON error. `?set=` selects one of the
  `GALLERY_SETS` names. Usage lives in layout-evaluation.md.
- **`/api/embeddings/projection-settings` is the cheap projection-config read.** It
  parses the same query as `GET /api/embeddings/projection` and returns the effective
  source weights (all sources, zeros outside the active lens), editable weight keys,
  recipe id, budget defaults, and frozen constants. It performs no library scan, model
  load, or fit. `EmbeddingCoordinator` fetches it per projection query (cached,
  sequence-guarded, eval-inert); `AnalysisCoordinator` renders the readouts.
- **Projection, gauge, and semantic-weighting rules are single-sourced in
  `audio_pipeline.md`** (*Projection methods*, *Lens gauge*, *Semantic weighting*,
  *Projection caching*). Route contract facts: `GET /api/embeddings/projection` accepts
  `recipe=genre_full` (the default pure-genre lens; mutually exclusive with
  `sources=`/`w=`) and `tsne_n_iter` / `tsne_early_exaggeration_iter` budget overrides;
  any deviation is part of `layout_revision` and the fit-cache key. `POST
  /api/embeddings/projection` with `{"paths": [...]}` fits a fresh 2-D PCA→t-SNE on
  exactly that subset (scope refinement: single fit scope, same global folder-direction
  semantic basis, track-set-hashed `fit_key_suffix`, not persisted as a library fit,
  no background prefetch). `POST /api/clusters/rebuild` accepts
  `recipe=default|genre_full` for *clustering* weights only — changing the projection
  lens never changes cluster assignments. The recipe registry, weights and budgets are
  single-sourced in `backend/embeddings/projection_config.py`; clustering aliases it
  (`clustering.CLUSTER_RECIPE_IDS` / `CLUSTER_GENRE_FULL_WEIGHTS`).
- **MERT is an independent `mert` job kind.** Genre is the default, so layer-7 is
  always captured by the MAEST job; MERT is wired when the server was started without
  `--no-mert` **and** with `--trust-remote-code`. It never auto-downloads weights. Its
  `mert_l19` cache source has its own version column, written by `make_mert_handler`
  (`services/analysis_pipeline.py`) under the shared `allmusiccaps.inference_lock`.
- **`/api/analysis/problems` is the actionable counterpart to the coverage counts.**
  It lists tracks fpcalc cannot fingerprint at all plus per-path terminal job failures
  (aggregated across kinds, including `ingest` lossless→MP3 transcode failures), so the UI
  can surface damaged files behind a short coverage bar. `/api/embeddings/generate`
  accepts a `paths` list to restrict an enqueue to specific tracks (the per-row retry,
  including `stages: ["ingest"]` to retry a failed transcode).

---

## Non-goals

- Framework swap, microservices, heavy DI frameworks.
- Storing the job queue anywhere but SQLite — the durability is the point.
- Per-track audio analysis or extraction inside Flask request threads: expensive
  analysis goes through the durable queue. (Cheap reads and the AllMusicCaps text tower
  for search/describe under `inference_lock` are the exceptions.)
