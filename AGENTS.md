# Trackspace — Agent & Contributor Guidelines

Trackspace organises music in a 2D/3D embedding space; audio similarity comes
from cached embeddings, and standard ID3 metadata (artist/title) is read for display.

**This file is the entry point.** Read it first, then follow the link for the area
you are touching.

## Documentation map

| Doc | Covers |
|-----|--------|
| `architecture.md` | Where things live, frontend MVC + event bus, backend conventions, lifecycle, HTTP API, non-goals |
| `ui_conventions.md` | Frontend interaction rules: canvas, selection, folder tree, commands, hotkeys |
| `design-system.md` | Visual principles, tokens, shared primitives, progressive disclosure, scenario affordance map |
| `design-patterns.md` | Shared interaction patterns: navigation targets, hover state, coordinators, input controls |
| `audio_pipeline.md` | Fingerprinting → embeddings → projection → clustering, the analysis job queue, plus the WS2 scheduler/draft-map design brief and projection ADR rationale |
| `layout-evaluation.md` | Offline layout-evaluation recipe catalogue, CLI, gallery and benchmark protocols |
| `research.md` | Model/flag details for the Genre lens, offline layout evaluation and the offline genre-space benchmark |
| `musical-lenses.md` | Musical lens abstraction (Timbre/Rhythm/Mood/Harmony), source mapping and MERT layer evaluation |
| `cloudflare.md` | Sharing workflow: admin vs read-only user port, keeping the tunnel URL stable, DNS checks |
| `TODO.md` | Actionable tasks, deferred work, product roadmap |
| `README.md` | Setup and running |

---

## Repository map

```
backend/    Python package: Flask server + ML pipeline (routes/, services/, jobs/, embeddings/)
frontend/   Vite + TypeScript + Alpine.js + HTMX (src/coordinators/, components/, lib/)
tests/      pytest suite; frontend vitest tests live beside their sources
data/       SQLite caches (gitignored, created at runtime)
```

The detailed module map and conventions are in `architecture.md`.

---

## Running

**Backend:**  `python -m backend.app /path/to/music`
Genre is the default lens; MERT additionally needs `--trust-remote-code` (and is
skipped with `--no-mert`). `--no-genre-full` opts out of the genre lens entirely.

**Frontend build:**  from `frontend/`: `npm run build` (`tsc --noEmit` + vite).
Production serves `frontend/dist/` from Flask — rebuild after changing `frontend/src/`.

**Dev mode:**  from `frontend/`: `ROOT=/path/to/music npm run dev:all`
  (`concurrently` runs Flask + Vite; `/api` and `/partials` are proxied to Flask
  on port 5111). `dev:all` passes `--trust-remote-code` so MERT is wired in dev
  (`MERT_ALLOW_DOWNLOAD=1 npm run dev:all` allows the one-time MERT weight download).

**Backend tests:**  `.venv/bin/python -m pytest tests/ -v`
  or standalone:  `.venv/bin/python -m tests.test_embeddings`

**Frontend tests:**  from `frontend/`: `npm test` (vitest + happy-dom).
  Vitest picks up `src/**/*.test.ts`; `EventSource` and `fetch` are stubbed with
  `vi.stubGlobal` because the DOM environment implements neither.

**Layout-evaluation CLI + gallery:** `python -m backend.precompute_layout_evaluation`
  generates the offline eval maps; open the app with `?layout_eval=1` for the browser
  gallery. Recipe catalogue, CLI, gallery and benchmarks: `layout-evaluation.md`.

---

## Core invariants

The rules most likely to be violated. Each links to its full explanation.

1. **No import-time side effects.** `backend/app.py` builds `TrackspaceState` and the
   Flask app inside `build_app(state)` / `main()`. Importing a module must not create
   caches, start threads, or purge data. → `architecture.md`
2. **Views never mutate the model directly.** They expose named callbacks
   (`onPickFolder`, …) that the controller implements. The controller and its
   coordinators are the only places that read DOM events and call API endpoints.
   → `architecture.md`
3. **Structural changes emit `"change"`; visual repaints do not.** Never emit
   `"change"` inside an animation loop — call `scheduleDraw()` /
   `scheduleHoverDraw()` directly. → `architecture.md`
4. **Optimistic mutations go through the controller's CommandManager.** Views expose
   callbacks; commands own execute/undo and the server commit. → `ui_conventions.md`
5. **One animation frame for all position animations.** New position animations route
   through `EmbeddingCoordinator`, never their own `requestAnimationFrame` loop.
   → `ui_conventions.md`
6. **Every HTTP failure is JSON** (`{"ok": false, "error": "…"}`). Request values are
   validated through `backend/services/request_validation.py` helpers (not every arg is
   wrapped — a few routes read raw Flask args). Batch IO keeps partial success and error
   messages stay client-safe. → `architecture.md`
7. **Guard GPU work from request threads** with the shared `allmusiccaps.inference_lock`,
   or prove the backend is thread-safe under mixed PyTorch/MLX load. → `audio_pipeline.md`
8. **Version every embedding source independently.** Changing how a source is produced
   means bumping that source's version constant; all cache reads use
   empty-blob-as-absent. → `audio_pipeline.md`
9. **Expensive analysis goes through the durable job queue.** Never raise for one bad
   track — return `JobResult.failure(...)` and let the queue own the retry.
   → `audio_pipeline.md`
10. **Serialise the native MP3 open, not the decode.** libsndfile calls the global,
    non-thread-safe `mpg123_init()` on every `sf_open`; concurrent opens from the
    `features` and `maest` workers kill the process with SIGBUS. All decode goes
    through `decode_stderr.librosa_load` / `librosa_get_duration`, which hold
    `decode_stderr._DECODE_LOCK` across the open. → `audio_pipeline.md`
11. **Never `with sqlite3.connect(...) as conn:`.** The stdlib connection context
    manager only commits/rolls back — it does **not** close the handle, so a connection
    (and its db/wal/shm FDs) leaks on every cache access. Return
    `backend.sqlite_conn.ClosingConnection` from each cache's `_conn()`; the
    `with self._conn() as conn:` idiom is then correct at every call site.
    → `architecture.md`
12. **Store raw outputs, derive later.** When an encoder already computes extra
    per-excerpt, per-layer or per-segment vectors, persist all of them in the same
    pass instead of keeping only a pooled summary. Disk is cheap; re-running the
    analysis is hours. Adding the storage is a version bump; cherry-picking what to
    consume later is free. → `audio_pipeline.md`
13. **Scope every library-wide operation to the selected library.** The selected
    library rides on `backend/services/library_context.py` (set per request from
    `?library=`/`X-Trackspace-Library`, and pinned from each job payload in
    background handlers). Resolve roots via `LibraryRegistry.root_ids_for(current
    library)`, never "all roots in `state.roots`"; non-legacy job payloads carry
    `library` so drain events and follow-ups target the right library. Derived state
    (cluster stores, layout revision, per-library head dir) is keyed by library —
    never assume there is one library. → `architecture.md`

---

## Continuous improvement

After any major session, ask yourself:

- Any architectural insight about things to abstract or refactor → the *Structural seams
  and conventions* / *Backend* sections of `architecture.md`, or a task in `TODO.md`.
- Any common pitfall worth recording → the relevant doc above, or `AGENTS.md` if it is
  a top-level invariant.

---

## Finishing a task

Before you call a task done, always do all four of these:

1. **Remove finished work from `TODO.md`.** Tick or delete anything this task completed;
   a stale TODO is worse than no TODO. If it is now a `✅` line in the product roadmap,
   keep it only while it is still useful context, otherwise delete it.
2. **Add viable follow-ups to `TODO.md`.** Anything you noticed but did not do —
   refactors, correctness gaps, perf work, dependency risks — goes in as a concrete,
   actionable item with file/line references and a "why". Follow the existing sections
   (`User feedback`, `Deferred / optional`, `Product roadmap`, `Analysis performance`);
   add a new section if none fits. Do not pad it with speculative work you would not act
   on.
3. **Sanity-review your local changes.** Re-read `git diff` for the files you touched:
   no debug leftovers, no dead code, no missing direct dependencies for new imports, no
   docs that now contradict the code, and tests for new behaviour. Run the relevant suites
   (`.venv/bin/python -m pytest tests/`, and `npm test` + `npm run build` from
   `frontend/` for frontend changes) and fix what you broke.
4. **Commit — only when asked and only in repos you maintain.** Stage the intended files
   (never secrets or unrelated scratch) and write a message that matches the repo style: a
   short imperative subject, then a body explaining the what and why. One topic per commit
   where the change can be separated cleanly; do not bundle unrelated work. If the user
   did not ask for a commit, leave changes in the working tree.
