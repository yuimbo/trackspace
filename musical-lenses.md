# Musical lenses

The user-facing map tabs are named after musical properties, not the encoder that
currently produces them. The UI owns the tab id, label, guide and ordering; the
backend owns which cached source blocks, weights and coordinate transform back a
property. Swapping a source model therefore changes the backend mapping and cache
versions, not the tab id, saved scopes or preset migration.

## Presentation → source mapping

| Lens | Kind | Current source | Coordinates |
|------|------|----------------|-------------|
| **Timbre** (`timbre`) | projection | `MUSICAL_PROJECTIONS["timbre"]` → `mert_l14` (Instrument) | t-SNE fit over the MERT L14 similarity space |
| **Rhythm** (`rhythm`) | projection | `MUSICAL_PROJECTIONS["rhythm"]` → `mert_l21` (Beat) | t-SNE fit over the MERT L21 similarity space |
| **Mood** (`mood`) | projection | `MUSICAL_PROJECTIONS["mood"]` → `mert_l16` (Mood/theme) | t-SNE fit over the MERT L16 similarity space |
| **Mood axes** (`mood_axes`) | deterministic | pooled AllMusicCaps vectors (legacy cache key `clap`) | `/api/lenses/mood`: two AllMusicCaps-v6-calibrated contrasts, fixed percentiles |
| **Harmony** (`harmony`) | projection | `MUSICAL_PROJECTIONS["harmony"]` → `mert_l4` (Key) | t-SNE fit over the MERT L4 similarity space |
| **Camelot wheel** (`camelot`) | deterministic | cached `features` key/mode | client-side Camelot wheel (`camelot_xy`) |
| **Tagging** (`tagging`) | projection | `MUSICAL_PROJECTIONS["tagging"]` → `mert_l22` (Tagging) | t-SNE fit over the MERT L22 similarity space |
| **Tempo spiral** (`tempo`) | deterministic | cached `features` tempo | client-side spiral |

The unified **Genre** map (`genre_full`) combines the genre blocks: MAEST
logits/embedding/layer-7, **MERT L19 + L23** (the .15 MERT budget split .075/.075),
and the tunable rhythm/AllMusicCaps/supervised blocks (legacy source key `clap`). The old single-layer Genre L23 lens
migrates to Genre.

Projection requests use `?lens=timbre|rhythm|mood|harmony|tagging`; the
backend rejects combining `lens` with `recipe`, `sources` or `w`. The prefetch job
keeps its durable ids (`clap` for Timbre, `rhythm`, plus the named ids) and warms
the same `ProjectionLens` specs; legacy `sources=clap`/`sources=rhythm` requests
still parse as source-block projections.

**MERT layers are learned similarity spaces, not key-labelled geometry.** MERT L4
is not the 12-key Camelot plane: Harmony is an unlabelled t-SNE map over L4, while
the deterministic key-labelled wheel stays available as **Camelot wheel**
(`camelot`). **Mood axes** uses the AllMusicCaps-v6-calibrated fixed contrast view
(legacy cache key `clap`; previously CLAP-calibrated).
Aligning L4 to key labels or training the guide's supervised probe heads
(Emotion/Chords all-layer MLPs) is not implemented; all 24 layer vectors are now
stored so those probes can be trained later.

Mood axes default to two calibrated `AXES` contrasts:

- x: **Melancholic ↔ Euphoric**, melancholic at the left and euphoric at the right;
- y: **Loungy ↔ Energetic**, loungy at the bottom and energetic at the top.

The picker has six groups of five. Warm-up ↔ peak-time and tense ↔ resolved
map energy against harmonic tension. Straight ↔ syncopated and steady ↔
drop-heavy separate groove from breakdowns. Repetitive ↔ evolving compares
the first and last excerpts. Static ↔ constantly changing looks for a change
across both successive transitions. Incomplete stacks use the original text
contrasts. See `research.md` for the MERT comparison.

Any other pair of `AXES` contrasts can be selected with
`/api/lenses/mood?x=<pos>&y=<pos>` (the positive-pole ids, e.g. `x=dark&y=warm`);
the response echoes `x`/`y` and returns the full `axes` metadata list for the UI.
`Axis.neg` still points right/up. The Mood axes View options fold exposes X/Y
selects (hidden on other lenses), and clicking either on-canvas pole label opens
a list picker of all contrasts for that axis, grouped into category columns
(`Structure`, `Timbre`, `Density`, `Energy`, `Mood`, `Voice`); choosing the other side's axis
swaps them. **Spread to visible** rank-normalises the currently visible Mood points
independently on x and y into `[0, 1]` (ties keep their average rank), so an isolated
subset fills the map instead of bunching in one corner. Visibility changes debounce
(`240 ms`) before the spread re-tweens (`420 ms`) on the shared position frame;
turning the option off tweens back to calibrated coordinates. While on, the guide
draws the axes along the outer plot rim and percentile scale ticks at the spread
positions of the reference `0/25/50/75/100` percentiles, making the distortion
visible. Off by default; persisted as `moodSpread`. The selection is persisted as `moodXAxis`/`moodYAxis`. Direction encoders
are cached per selected axis pair, and all pairs share one process caption
cache, so repeat/same-pair requests reuse one text forward and a new pair
encodes only previously unseen pole captions.

`mood.py` reuses the same reference mean/std and normal-CDF percentile as track
descriptions, inverting it so `Axis.neg` (euphoric/energetic) points right/up.
Coordinates depend only on cached pooled vectors, not on the current library or scope;
the Mood axes map stays whole-track pooled while the inspector's single-track
coordinates localize onto the best segment.
`/api/lenses/mood` returns `503` until the semantic model is ready; it reads one
batched cache query and encodes only previously unseen pole prompts of each
selected axis pair per process.

## Compatibility

Legacy ids migrate in the frontend wherever lens state is read: `clap → timbre`,
including saved active lens, scope lens, presets, scope chips and per-view t-SNE
iteration keys. `camelot` and `harmony` pass through unchanged (`camelot` stays the
Camelot wheel; `harmony` combines L4 and key). `legacyToGenreLensId` maps `combined`,
`maest` and `supervised` to `genre_full` when the genre map is enabled; `maest` and
`supervised` are hidden from the lens cycle (`GENRE_HIDDEN_IDS`), and `combined` is
replaced by `genre_full`. Backend prefetch ids are unchanged for Timbre/Rhythm, and
legacy projection requests by `sources=` still parse.

The top-level keys `MUSICAL_PROJECTIONS` and `mood.py` hold the mapping;
`PROJECTION_LENSES` expands the same values into its existing list. Status includes
`required_sources` for the parsed lens, so the frontend waits on the backend's
mapping instead of mirroring source blocks for musical lenses.

## Production MERT layers (v7)

Production captures **all 24 hidden layers** in the existing MERT forward:
`mert_l1` … `mert_l24` (`MERT_CAPTURE_BLOCKS` in
`backend/embeddings/mert_layers.py`). Scoped hooks read each block's hidden state
with `output_hidden_states=False`; the full capture runs through block 24 (the
model's final block), adding one block relative to L23 and five relative to L19. The
offline genre/musical experiments continue to use the original six probe blocks
(`MERT_PROBE_BLOCKS = L1/L4/L14/L16/L19/L23`).

Each layer is stored as a float16 blob in its own `audio_features` column under the
shared `mert_version`. The version history is **5 → 6** (all 24 layers) and
**6 → 7** (the per-excerpt stack). The internal MERT persistent storage also includes
`mert_excerpts`, a float16 blob of shape `(n_excerpts, 24, 1024)` in
`MERT_LAYER_BLOCKS` order. One MERT job writes `(*MERT_LAYER_SOURCES, "mert_excerpts")`
atomically through `FeatureCache.put_many`; a track counts as cached only when every
layer plus `mert_excerpts` is present, so a missing or failed blob re-queues the job.
Startup purge/backfill and portable embedding bundles include it. Projection maps the guide layers:
L14→Timbre, L21→Rhythm, L16→Mood, L4→Harmony, L22→Tagging; L19 and L23 both join
the unified Genre map. The coverage panel still shows one `MERT` row for the shared MERT
stage; every mapped MERT source maps to that row while waiting for analysis.

**Space.** 1024 dimensions × float16 = **2 KiB per layer per track**:

| Tracks | One layer | All 24 pooled layers (MERT total) | 18 new columns since v5 |
|-------:|----------:|----------------------------------:|------------------------:|
| 14,401 | 28.1 MiB | 675.0 MiB (~708 MB) | 506.3 MiB (~531 MB) |
| 15,195 (current DB rows) | 29.7 MiB | 712.3 MiB (~747 MB) | 534.2 MiB (~560 MB) |

The v7 per-excerpt stack (`mert_excerpts`) adds up to ~144 KiB/track (≈1.9–2.0 GiB at
14.4–15.2k rows). SQLite page overhead/WAL can add a few percent during backfill; the
file does not shrink until `VACUUM`. L13 is included as part of the all-24 capture for
all-layer probes, but there is no Top-50 lens.

## MERT layer evaluation (corrected v4 extraction, Dec 2026)

Historical experiment (CLAP-era run; the current script uses the local AllMusicCaps
snapshot): `python -m backend.experiments.musical_lenses
data/genre-space/rotary-v4` (read-only DB connection, same row intersection for every layer). Cohort: 356 dev / 143 heldout tracks, group-disjoint;
499/500 corrected MERT tracks matched the then-current CLAP v5 cache rows. Artifact
digest and `rotary == rebuilt_from_config_v1` are required, so old v3 vectors are rejected.
The table below is the pre-swap CLAP-v5 run; the current script uses the production
AllMusicCaps mood source and reports an `AllMusicCaps` row rather than `Legacy CLAP`.

Metric: at **k=5**, mean reduction in distance to each proxy from the random dev-pool
distance (`%`, higher is better), using only dev neighbours to answer heldout queries.
Proxies: rhythm = onset/beat/pulse/kick/rhythm-complexity DSP columns; timbre =
spectral/bass DSP columns; mood = CLAP-era fixed mood percentiles; harmony = Camelot key
coordinates.

| Source | Rhythm | Timbre | Mood | Harmony |
|--------|-------:|-------:|-----:|--------:|
| MERT L1  | 13.39 | **26.24** | 34.60 | 19.35 |
| MERT L4  | 13.70 | 24.03 | 34.20 | **22.53** |
| MERT L14 | **19.83** | 23.57 | 43.10 | 3.48 |
| MERT L16 | 19.22 | 23.75 | 41.97 | 3.98 |
| MERT L19 | 19.31 | 24.06 | 42.40 | 2.31 |
| MERT L23 | 19.76 | 21.93 | **43.66** | 8.45 |
| Legacy CLAP (v5, pre-swap) | 19.47 | 26.65 | 52.96* | 0.62 |
| DSP | 38.38* | 51.87* | 27.03 | -2.47 |

\* Self-proxy: semantic-model mood and DSP rhythm/timbre share columns with their target
descriptors, so those rows are ceiling/sanity baselines, not independent model
comparisons. The MERT L1–L23 rows against mood and the DSP rows against MERT are
cross-model, but all targets are descriptors rather than human labels.
CLAP-era mood axis correlation was `r = 0.659`; percentiles at p10/p50/p90 were `[0.085, 0.610, 0.885]` (x) and
`[0.083, 0.621, 0.886]` (y), so the diagonal was broadly populated rather than the
axes being independent.

### Reading

- **Harmony** clearly favors L4 (22.53), matching the MERT layer guide's key/harmony
  recommendation; L19 is near-useless for this proxy (2.31).
- **Mood** is strong from L14 onward, with L23 (43.66) and L14 (43.10) slightly ahead
  of L19 (42.40); early layers L1/L4 are weaker (34.6/34.2).
- **Rhythm** is flat across L14–L23 (19.2–19.8), with L19 within ~0.5 pts of L14/L23;
  no confidence intervals were measured. The explicit DSP rhythm block is far stronger
  on its own proxy.
- **Timbre** favors L1 (26.24), close to legacy CLAP (26.65) and above L19 (24.06), though
  all middle layers are within ~1 point and the proxy is spectral/bass descriptors
  only.
- The earlier independent genre benchmark (session #1, `rotary-v4/NOTES.md`) still
  favors the L19/L23 genre pair. L4 is chosen for Harmony and all 24 layers are already
  captured in production, so no extra layers are needed.

## Limits and open tweaks

These are descriptor-agreement measurements on one cohort, not listening tests and
without confidence intervals. The semantic-model mood score is a proxy, not ground truth;
the table above is the pre-swap legacy CLAP v5 run, not the production AllMusicCaps v6
source. The proxy evaluation only covered six probe layers; L21/L22 were never measured,
so the Rhythm and Tagging maps are guide-driven trials. Production stores all 24 layers
(MERT v7) and maps the guide's specific layers to lenses; Mood axes and Camelot wheel
remain available as the earlier deterministic views. The guide's supervised probe heads
(Emotion/Chords all-layer MLPs, Tagging/Genre/Instrument probe training and their
learning rates) are not implemented; our lens mappings use raw-layer t-SNE similarity.
The earlier layer-proxy evaluation still reported DSP rhythm stronger than MERT on its
rhythm descriptor proxy, so the L21 Rhythm map is a guide-driven trial rather than a
validated replacement. A key-labelled Harmony map would need a separate alignment fit;
no key → embedding-position map is assumed. Top-50 (L13) has no lens; L13 is stored only
as part of the full 24-layer capture.

Mood axes uses AllMusicCaps v6 reference means/stds refitted on the 499-track / 21-genre
evaluation cohort (`AXES`). With melody and groove captions the held-out percentile
correlation is 0.393. See `research.md` for the prompt comparison and limitations.

Tests: `tests/test_musical_lenses.py`, `tests/test_mert.py`,
`tests/test_genre_full_stage.py`, `tests/test_feature_cache.py`,
`tests/test_embedding_bundle.py`, `tests/test_supervised.py` (stale-head layout/cluster
invalidation guard), `frontend/src/lib/lenses.test.ts`, `frontend/src/model.test.ts`,
`frontend/src/coordinators/embedding-coordinator.test.ts`.
