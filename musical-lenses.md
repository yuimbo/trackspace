# Musical lenses

The user-facing map tabs are named after musical properties, not the encoder that
currently produces them. The UI owns the tab id, label, guide and ordering; the
backend owns which cached source blocks, weights and coordinate transform back a
property. Swapping a source model therefore changes the backend mapping and cache
versions, not the tab id, saved scopes or preset migration.

## Presentation → source mapping

| Lens | Kind | Current source | Coordinates |
|------|------|----------------|-------------|
| **Timbre** (`timbre`) | projection | `MUSICAL_PROJECTIONS["timbre"]` → `clap` block, weight 1 | t-SNE fit over the named lens |
| **Rhythm** (`rhythm`) | projection | `MUSICAL_PROJECTIONS["rhythm"]` → `rhythm` block, weight 1 | t-SNE fit over the named lens |
| **Mood** (`mood`) | fixed | pooled `clap` audio vectors | `/api/lenses/mood`: two calibrated contrasts, fixed percentiles |
| **Harmony** (`harmony`) | projection | `MUSICAL_PROJECTIONS["harmony"]` → `mert_l4`, weight 1 | t-SNE fit over the MERT L4 similarity space |
| **Camelot wheel** (`camelot`) | fixed | cached `features` key/mode | client-side Camelot wheel (`camelot_xy`) |
| **Tempo spiral** (`tempo`) | fixed | cached `features` tempo | client-side spiral |

Projection requests use `?lens=timbre`, `?lens=rhythm` or `?lens=harmony`; the
backend rejects combining `lens` with `recipe`, `sources` or `w`. The prefetch job
keeps its durable ids (`clap`, `rhythm`, `harmony`) and warms the same
`ProjectionLens` specs, so already queued prefetch work and old
`sources=clap`/`sources=rhythm` API requests still match the same fit.

**Harmony has no exact key → embedding-position mapping.** MERT L4 is a learned
1024-D representation, not the 12-key Camelot geometry. The Harmony map is an
unlabelled t-SNE similarity map over L4 (no key guide); the deterministic
key-labelled wheel stays available as the separate **Camelot wheel** lens
(`camelot`). Aligning L4 to key labels would require a separate supervised
alignment/centroid fit, which is not implemented.

Mood axes are the existing calibrated `AXES` contrasts:

- x: **Melancholic ↔ Euphoric**, melancholic at the left and euphoric at the right;
- y: **Loungy ↔ Energetic**, loungy at the bottom and energetic at the top.

`mood.py` reuses the same reference mean/std and normal-CDF percentile as track
descriptions, inverting it so `Axis.neg` (euphoric/energetic) points right/up.
Coordinates depend only on cached vectors, not on the current library or scope.
`/api/lenses/mood` returns `503` until the semantic model is ready; it reads one
batched cache query and encodes the four pole prompts once per process.

## Compatibility

Legacy ids migrate in the frontend wherever lens state is read: `clap → timbre`,
including saved active lens, scope lens, presets, scope chips and per-view t-SNE
iteration keys. `camelot` stays the Camelot wheel; `harmony` is the learned L4 map.
Backend prefetch ids are unchanged for Timbre/Rhythm, and legacy projection requests
by `sources=` still parse.

New top-level keys are `MUSICAL_PROJECTIONS` and `mood.py`; `PROJECTION_LENSES`
expands the same values into its existing list. Status now includes
`required_sources` for the parsed lens, so the frontend waits on the backend's
mapping instead of mirroring source blocks for musical lenses.

## Production MERT layers (v5)

Production now captures **all six evaluated probe layers** in the existing MERT
forward: L1, L4, L14, L16, L19, L23 (one-based blocks; `MERT_LAYER_BLOCKS` in
`backend/embeddings/mert_layers.py`). Scoped hooks read each block's hidden state
with `output_hidden_states=False`; the forward now stops before block 24 instead of
block 20, so L23 adds four transformer blocks (~21% more block passes) relative to
the L19-only pass. L1/L4/L14/L16 are on the existing path and cost only hooks,
pooled copies and cache writes.

Each layer is stored as a float16 blob in its own `audio_features` column
(`mert_l1`, `mert_l4`, `mert_l14`, `mert_l16`, `mert_l19`, `mert_l23`) under the
shared `mert_version` (bumped **4 → 5**). One MERT job writes all six atomically
through `FeatureCache.put_many`; a track counts as cached only when every layer is
present, so a missing or failed layer re-queues the job. Startup purge/backfill and
portable embedding bundles include every layer. Projection now exposes `mert_l4`
(the Harmony lens) and `mert_l19` (Genre); the remaining columns are stored for
later lenses and can be read directly with
`FeatureCache.get("mert_l14", fp, version=MERT_VERSION)`. The coverage panel still
shows one `MERT L19` row for the shared MERT stage; `mert_l4` is mapped to that row
while waiting for MERT analysis.

**Space.** 1024 dimensions × float16 = **2 KiB per layer per track**:

| Tracks | One layer | All six (MERT total) | Five new columns |
|-------:|----------:|---------------------:|-----------------:|
| 14,401 | 28.1 MiB | 168.8 MiB (~177 MB) | 140.6 MiB (~147 MB) |
| 15,195 (current DB rows) | 29.7 MiB | 178.1 MiB (~187 MB) | 148.4 MiB (~156 MB) |

SQLite page overhead/WAL can add a few percent during backfill; the file does not
shrink until `VACUUM`. Storing all 24 hidden layers instead of the six probes would
be 4× larger (~700 MiB for 15k tracks) and was not done.

## MERT layer evaluation (corrected v4 extraction, Dec 2026)

Experiment: `python -m backend.experiments.musical_lenses
data/genre-space/rotary-v4` (read-only DB connection, local CLAP snapshot, same row
intersection for every layer). Cohort: 356 dev / 143 heldout tracks, group-disjoint;
499/500 corrected MERT tracks matched current cache rows. Artifact digest and
`rotary == rebuilt_from_config_v1` are required, so old v3 vectors are rejected.

Metric: at **k=5**, mean reduction in distance to each proxy from the random dev-pool
distance (`%`, higher is better), using only dev neighbours to answer heldout queries.
Proxies: rhythm = onset/beat/pulse/kick/rhythm-complexity DSP columns; timbre =
spectral/bass DSP columns; mood = fixed CLAP mood percentiles; harmony = Camelot key
coordinates.

| Source | Rhythm | Timbre | Mood | Harmony |
|--------|-------:|-------:|-----:|--------:|
| MERT L1  | 13.39 | **26.24** | 34.60 | 19.35 |
| MERT L4  | 13.70 | 24.03 | 34.20 | **22.53** |
| MERT L14 | **19.83** | 23.57 | 43.10 | 3.48 |
| MERT L16 | 19.22 | 23.75 | 41.97 | 3.98 |
| MERT L19 | 19.31 | 24.06 | 42.40 | 2.31 |
| MERT L23 | 19.76 | 21.93 | **43.66** | 8.45 |
| CLAP | 19.47 | 26.65 | 52.96* | 0.62 |
| DSP | 38.38* | 51.87* | 27.03 | -2.47 |

\* Self-proxy: CLAP mood and DSP rhythm/timbre share columns with their target
descriptors, so those rows are ceiling/sanity baselines, not independent model
comparisons. The MERT L1–L23 rows against mood and the DSP rows against MERT are
cross-model, but all targets are descriptors rather than human labels.
Mood axis correlation is `r = 0.659`; percentiles at p10/p50/p90 are
`[0.085, 0.610, 0.885]` (x) and `[0.083, 0.621, 0.886]` (y), so the diagonal is
broadly populated rather than the axes being independent.

### Reading

- **Harmony** clearly favors L4 (22.53), matching the MERT layer guide's key/harmony
  recommendation; L19 is near-useless for this proxy (2.31).
- **Mood** is strong from L14 onward, with L23 (43.66) and L14 (43.10) slightly ahead
  of L19 (42.40); early layers L1/L4 are weaker (34.6/34.2).
- **Rhythm** is flat across L14–L23 (19.2–19.8), with L19 within noise of the best
  MERT layer. The explicit DSP rhythm block is far stronger on its own proxy.
- **Timbre** favors L1 (26.24), close to CLAP (26.65) and above L19 (24.06), though
  all middle layers are within ~1 point and the proxy is spectral/bass descriptors
  only.
- The earlier independent genre benchmark (session #1, `rotary-v4/NOTES.md`) still
  favors L19/L23 for genre. Do not replace L19 globally; if adding layers, L4 is the
  clearest distinct gain (harmony/timbre), with L23/L14 a smaller mood gain.

## Limits and open tweaks

These are descriptor-agreement measurements on one cohort, not listening tests and
without confidence intervals. CLAP mood is a proxy, not ground truth. Production
stores all six probe layers; Harmony now consumes L4 as a learned similarity map
while Camelot wheel remains deterministic. Timbre still uses CLAP (open choice:
L1/L14 or blend), Mood still uses CLAP-calibrated axes (open choice: MERT L14/L23
recalibration), and Rhythm stays DSP. A key-labelled L4 map would need a separate
alignment fit; no key → embedding-position map is assumed.

Mood reuses CLAP-calibrated reference means/stds; swapping the semantic model would
need those constants recalibrated. Axis correlation is ~0.66, so a future calibration
should also check whether the two mood axes are too diagonal.

Tests: `tests/test_musical_lenses.py`, `tests/test_mert.py`,
`tests/test_genre_full_stage.py`, `tests/test_feature_cache.py`,
`tests/test_embedding_bundle.py`, `frontend/src/lib/lenses.test.ts`,
`frontend/src/model.test.ts`, `frontend/src/coordinators/embedding-coordinator.test.ts`.
