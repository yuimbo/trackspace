# Trackspace — Research & evaluation

Extended notes moved out of the README: model and flag details for the Genre lens,
offline layout evaluation, and the offline genre-space benchmark.

---

**Search / describe.** The production audio+text model is **AllMusicCaps** (legacy cache key
`clap`; CC BY-NC-SA 4.0). Text search uses `GET /api/search` and track descriptions use
`/api/tracks/describe`; its candidate bank combines the built-in captions, the library's
cluster style labels, and user-added custom phrases. Retrieval demo: `python -m backend.experiments.search_eval.demo`
(port 5112, reads `data/search_eval/demo.json`). See `audio_pipeline.md` for details.

**Localized describe coordinates.** Single-track `/api/tracks/describe` scores each
phrase and non-structural `AXES` contrast against the cached AllMusicCaps segments and
keeps the strongest excerpt (max cosine for phrases, max `|z|` for axes), returning the
winning segment centre as `section`; the pooled three-segment mean is the fallback when
segments are absent. `AXES` mean/std are still calibrated on pooled embeddings, so a
segment-max percentile is steeper than the pooled reference distribution — re-fit a
separate reference before treating localized percentiles as calibrated. Multi-track
selection centroids, the Mood axes map, and the structural repetitive/static axes remain
whole-track pooled.

**Contrastive, diverse descriptions.** Single-track describe ranking adds a local
contrast term against the pooled AllMusicCaps vectors of the track's nearest composite
map neighbours and selects greedily with an MMR penalty on phrase-vector similarity and
a small facet-reuse penalty (`clap_describe.rank_descriptions`). The built-in bank is
expanded to ten facets (adding `Production`) with ~430 captions, all still encoded in
one cached text batch. No LLM is involved: the text tower still only ranks candidates;
contrastive selection is a post-scoring heuristic, and phrase paraphrasing via a small
LLM remains an optional future experiment.

**Semantic-axis validation and reference drift.** `AXES` is gated by
`backend/embeddings/axis_validation.py` (pure, no import-time model/cache side
effects):

```sh
python -m backend.embeddings.axis_validation --mode validate  # exit 1 on failure
python -m backend.embeddings.axis_validation --mode refit     # read-only live candidate
```

`validate` projects the frozen 500-track manifest (all cached v6 rows; the
original 499 figure excluded one failed MERT decode) and requires every axis to
reach |Cohen's d| ≥ 0.5 on some folder pair and to replicate its best dev pair
with the same sign on held-out rows; curated known pairs assert expected
directions (Techno vs Ambient beat-driven/stimulating/energetic, Deep House vs
Ambient warmer, Dnb vs Ambient percussive/drums, Techno vs Downtempo
energetic/explosive, Dubstep vs Ambient bass-led, Dub Techno vs Ambient calm).
Current 30 axes pass (smallest max-|d| 2.58; all held-out replications pass).
`refit` recomputes candidate mean/std over all current AllMusicCaps cached rows
and preserves reliability, since folder labels are absent from the vector cache;
it only prints/optionally writes JSON and never mutates the DB or `AXES`.
Runtime auto-refit is intentionally not wired: percentiles are user-visible and
mean/std should change only in a reviewed constants update (see `TODO.md`).

### AllMusicCaps prompt comparison

The [authors’ paper, sections 3.1, 4.4 and 5.1](https://arxiv.org/html/2608.25244v1)
uses short, self-contained sentences under 15 words in AMCQuotes training and
“This is a [genre] song.” for zero-shot genre classification. Review supervision
helps complex Song Describer queries. This comparison varies training data,
so it does not establish an optimal inference template. The
[all-layers model card](https://huggingface.co/mtg-upf/allmusiccaps_all_layers)
also demonstrates a short instrument phrase. The contrasts below are Trackspace
choices.

Local v6 checkpoint, rotary-v4 cohort, 356 development and 143 held-out tracks.
Reference moments and maximum pooled pairwise folder Cohen’s d use all 499 as
before. These are exploratory comparisons on a known collection. Folder labels,
spectral centroid and axis redundancy each measure a different proxy.

- **Steer.** For each held-out seed rank all other tracks by best segment at
  alpha 0.5. Mean top-ten spectral centroid change in cohort standard deviations
  for “bright” rose from +0.010 to +0.102 using bright music minus dark music.
  Same-folder share rose from 38.3% to 38.7% (unsteered 42.2%). “Fast” expanded
  to “fast tempo” moved mean BPM by +0.028 versus +0.004 SD, a weak effect.
  Exact axis names reuse the signed contrast. Preserve specific free text and
  explicit custom pairs.
- **Describe.** Rank the original 37 genres on the 110 held-out tracks with an
  exact short tag in the bank. Top-one accuracy was 27.3% for existing captions,
  24.5% for the paper template, 24.5% for tag plus music and 23.6% for bare tags.
  Keep the original genre syntax. Across all 143, adding four genre captions and
  sharing mood cues with the axes raised exact folder-tag hits in the top eight
  above cosine 0.35 from 68 to 77. Count a hit when stripping article and final
  “track” gives the short tag in `search_eval/queries.py`. This favors vocabulary
  coverage and gives no credit for synonyms. The gain was already present with
  the genre additions alone.
- **Mood axes.** Describe melodic affect on X and groove intensity on Y.
  Correlation of reference percentiles fell from .631 to .420 on development
  and .585 to .393 on held-out tracks. Replacing just X gave .516 held out.
  Full-cohort r went from .617 to .412. New p10/50/90 are .101/.528/.913
  and .116/.447/.916. Recheck with
  `python -m backend.experiments.musical_lenses data/genre-space/rotary-v4`.
  Listening judgments are still needed for emotional accuracy.
- **Lens A/B + Describe audit (January 2027).** The same script now adds production
  cosine blends, `mert_l22`, held-out genre P@5/NDCG@10 and a FACET_BANK audit. On the
  499-track cohort, AllMusicCaps alone remains top-1 for `a future house track`
  (77/499), `a trance-inducing track` (62) and `a dubstep track` (46); at
  `MIN_SIMILARITY=0.35` the median track has 16 eligible prompts and 98.2% of tracks
  pass the floor, while the top Genre-facet prompt matches the folder tag on only
  80/499 (22/143 held out). Full tables and conclusions are in `musical-lenses.md`.

### All 17 contrasts and nine description facets

This follow-up uses the preceding 499-track cohort and v6 checkpoint. Both splits
informed prompt selection, so the 143-track results below are exploratory.
Each axis had one new pair of captions. For acoustic proxies the table gives
Pearson r between the positive pole projection and the measured feature.
Negative values are expected for sparse, dark, restrained, beatless and smooth.
Other rows compare against a second pair of paraphrases encoded by the same
model. Agreement measures wording sensitivity and can reflect shared biases.

| Positive pole | Check (positive vs negative for paraphrases) | Before | Trial | Decision |
|---|---|---:|---:|---|
| Sparse | Onset density | −.106 | −.054 | Keep |
| Hypnotic | Mesmerizing pulse vs startling surprises | .152 | .432 | Adopt |
| Repetitive | Loop vs gradual development | −.175 | .074 | Keep, weak |
| Dark | Spectral centroid | −.378 | −.530 | Adopt |
| Dry | Intimate recording vs reverberant hall | .760 | .861 | Adopt |
| Mechanical | Robotic precision vs human feel | .813 | .720 | Keep |
| Restrained | Loudness | −.190 | −.233 | Keep, weaker reverse steer |
| Beatless | Pulse clarity | .201 | .005 | Adopt for steering, weak coordinate |
| Meditative | Peaceful vs invigorating | .757 | .792 | Adopt |
| Instrumental | Purely instrumental vs lead singer | .637 | .712 | Adopt |
| Melancholic | Sad vs joyful | .664 | .526 | Keep |
| Smooth | Mean onset strength | −.132 | −.464 | Adopt |
| Static | Unchanging vs rapidly shifting texture | −.004 | .193 | Keep, weak |
| Minimal | Bare composition vs embellishments | .216 | .323 | Keep, dev gain .002 |
| Warm | Mellow analog vs frosty digital | .623 | .643 | Keep, small gain |
| Jazzy | Jazz improvisation vs synthesizer music | .799 | .855 | Adopt |
| Loungy | Laid back vs high energy | .959 | .847 | Keep |

Seed steering uses the same top-ten protocol as above. Changes in mean feature
SD for the two directions (toward negative / toward positive pole) were:

| Target feature | Before | Trial |
|---|---:|---:|
| Treble (centroid) | +.102 / −.124 | +.199 / −.282 |
| Attack (onset strength) | +.062 / −.056 | +.196 / −.126 |
| Loudness | +.088 / −.098 | +.120 / −.050 |
| Pulse clarity | −.043 / +.004 | +.038 / −.073 |

Bright steering reduced same-folder share from 38.7% to 37.3%. Beat-driven
steering now moves pulse clarity in the intended direction, though individual
track projections still have negligible linear agreement with pulse clarity.
Recalibration uses population mean and SD of the 499 unit audio projections
and largest absolute pooled within-folder Cohen's d over all folder pairs.
The existing maximum-d weighting can overstate trust in a structural axis.

For Describe, compare the top label within each facet for all three pairs of
segments per track. The table gives agreement percentages. A generic sentence
names the facet (for example “The arrangement sounds dense.”). The cue trial
adds audible detail to selected labels. Final weights blend unit text vectors
before renormalizing. Labels without cues retain their previous prompt.

| Facet | Before | Generic | Full cue | Selected cue weight | Final |
|---|---:|---:|---:|---:|---:|
| Genre | 52.4 | 60.4 | 55.0 | 50% | 61.8 |
| Mood | 54.8 | 51.7 | 65.5 | 100% | 65.5 |
| Density | 67.1 | 68.1 | 62.5 | 0% | 67.1 |
| Motion | 67.6 | 70.2 | 61.3 | 25% | 68.8 |
| Texture | 75.1 | 59.0 | 54.3 | 0% | 75.1 |
| Low-end | 57.3 | 66.4 | 64.3 | 25% | 58.3 |
| Instruments | 54.5 | 64.8 | 65.3 | 50% | 64.1 |
| Vocals | 60.1 | 60.1 | 59.0 | 0% | 60.1 |
| Use | 62.9 | 59.0 | 66.0 | 25% | 67.8 |

A dominant label can inflate agreement. Generic Density raised the most
frequent winner from 70 to 93 of 143 tracks, generic Low-end from 41 to 76.
The final Low-end winner took 48. Concentration still rose in Genre (20 to 34),
Instruments (42 to 52) and Use (38 to 53). Changing sections can legitimately
have different vocals or instruments. These checks do not establish precision.

In the combined bank exact genre hits at eight rose from 77 to 89 of 143.
Counting only scores ≥ .35, mean distinct facets in the top eight rose from
1.92 to 2.22 and tracks with any qualifying phrase rose from 135 to 138.
The API also displays the first result below threshold.

### Segment change and DJ axis selection

On the same 499 tracks, compare chronological unit AllMusicCaps excerpts with
an independent MERT v7 proxy. For each encoder, measure first-to-last cosine
distance (evolution) and the smaller of the two consecutive distances (sustained
change). Average the MERT distances over layers 4, 14, 19 and 23. MERT sees
three 30-second excerpts, AllMusicCaps three 10-second excerpts. Spearman
agreement with MERT, oriented toward change:

| Measure | Text dev | Segments dev | Text held | Segments held |
|---|---:|---:|---:|---:|
| Evolution | .129 | .561 | .041 | .527 |
| Sustained change | .178 | .615 | .176 | .582 |

These proxies measure changes in sound. They cannot count repeated bars or
tell a gradual build from an abrupt switch. A breakdown followed by a return
to the opening sound can score high on both repetition and sustained change.
For coordinates use the negative z-score of log(1 + 100 × distance). Calibrate
on the full cohort. The measured folder separations are 1.831 and 1.231,
replacing the earlier prompt weights of 12.494 and 2.753.

For each held-out seed, exclude the seed and compare top-ten mean MERT change
in cohort SD at alpha .5. The old evolving and repetitive queries scored
−.011 and .000, the new ones +.519 and −.390. Constantly changing and static
went from +.109 and −.008 to +.650 and −.445. Add .04 times the signed
stability z-score clipped to ±2 to best-segment similarity at this alpha.
At .04, same-folder share for evolving fell from 39.4% to 37.1% and for
constantly changing from 39.7% to 34.7%. Doubling the bonus lowered those to
31.1% and 27.8%. Incomplete stacks use text steering.

Screened 19 additional pairs for folder separation, projection spread,
redundancy and DJ usefulness. Retained 13. Straight/syncopated and
steady/drop-heavy correlated at −.02. Warm-up/peak-time overlapped strongly
with floating/driving (.90) and slow/fast (.85), so only the set-role pair
was added. Voice contrasts are most interpretable on tracks with vocals.
The selected new pairs span maximum folder |d| of 2.58–5.08. Across 14,366
cached v6 rows with three excerpts, all 30 axes straddled zero at p10/p90,
and the two temporal z-scores correlated at .319. Cache rows may include
tracks outside the active roots. These comparisons are exploratory.

**Genre is the default (the Genre map).** The app opens on the **Genre** lens — the
`genre_full` projection: a canonical 8-source recipe (logits .40 / maest .20 /
layer-7 .25 / MERT-L19 .075 + L23 .075; the other three at zero) fitted by the production
hierarchical cluster-tree layout (see `audio_pipeline.md` → *Projection methods*) with a
Balanced 250/150 final-fit budget for the flat `method=tsne` opt-in (the gallery 500/250 is
an explicit override, not the default).
MAEST layer-7 is a **default-on** analysis block; the independent MERT encoder
runs by default too, but only once the backend is started with `--trust-remote-code`
(`npm run dev:all` does this; plain `python -m backend.app` requires the flag).
The Genre map replaces the legacy Combined map when enabled (MAEST and Folder-head maps
are hidden from the cycle); the other lenses are Timbre, Rhythm, Mood, Mood axes, Harmony,
Camelot wheel, Tagging and Tempo spiral. Nothing downloads or executes MERT by itself — see
the flags below.

Run the full genre blocks (MAEST layer-7 + MERT) with the default start; add
`--trust-remote-code` to enable MERT:

```bash
.venv/bin/python -m backend.app /path/to/music \
  --trust-remote-code
```

That is **local-only**: it never downloads MERT weights (weights are fetched only with
the separate `--allow-download` flag) and never runs untrusted remote code. MERT's
weights are **CC-BY-NC 4.0 (~2.5 GB)** and it ships pinned repo-specific modeling code;
the CC-BY-NC licence is accepted by default for this **personal project**, but running
MERT always requires the explicit `--trust-remote-code` flag.

- `--no-genre-full` — disable the genre_full blocks (Genre is the default): no MAEST
  layer-7 and no MERT worker, and the legacy Combined map replaces the Genre map. The
  legacy `default` recipe is retained internally for compatibility.
- `--no-mert` — keep layer-7 but disable MERT (a MAEST-only genre recipe; faster, no
  download).
- `--trust-remote-code` — **required to run MERT**: allow MERT's pinned repo-specific
  modeling code.
- `--allow-download` — **separate, optional**: fetch uncached MERT weights. Without it
  the server keeps `local_files_only` and refuses to download.

See *Genre lens & Genre-full rebuild* below for how the Genre view relates to clustering.

## Genre lens & Genre-full rebuild

The **Genre lens** is the default `genre_full` projection described above. The
server serves the genre recipe by default; `--no-genre-full`
disables its layer-7/MERT analysis blocks (the recipe id itself is always served, and a
disabled server's frontend falls back to the Combined map).

**Switching to the Genre lens is a view only.** It changes the *projection* (where
tracks sit on the canvas), never the cluster assignments — a cluster's membership and
the Microgenres panel are unchanged by which lens you are looking at. Re-clustering
into the genre space is a **separate, explicit** action: the Analysis panel's rebuild
sends `POST /api/clusters/rebuild` with `recipe=genre_full` (also gated on the server's
genre_full state). The plain rebuild button is a re-run, not a reset; only an explicit
`recipe=genre_full` switches the clustering weights to the genre vector.

**Genre map weights preview.** While the Genre map is active, its eight tunable sources
(logits / maest / layer-7 / MERT L19 / MERT L23 / rhythm / AllMusicCaps / supervised) live
in the **View options** panel. Dragging a slider previews the map through the in-memory weight
Jacobian (a draft is never written to disk and never triggers a request on its own);
**Apply** commits the vector — a cluster rebuild + exact re-layout — and **Reset**
restores the exact applied baseline without a round-trip. A source whose server stage is
off (or with no cached vectors yet) has a disabled slider.

**openTSNE iteration presets & overrides.** The view-options panel exposes the
full-fit `tsne_n_iter` and early-exaggeration `tsne_early_exaggeration_iter` as
named presets plus free numeric fields, persisted **per dimensionality** (keyed
by `d2`/`d3`, so every 2-D embedding-map lens shares the 2-D budget and 3-D keeps
its own separate budget):

- Presets: *Balanced* (250/150, the default and the active recipe's production
  budget), *Fast* (100/100), *Gallery* (500/250).
- Ranges: `tsne_n_iter` 50–2000, `tsne_early_exaggeration_iter` 0–1000 (0 disables
  early exaggeration). The iteration controls do not expose the canonical late
  exaggeration on the final fit (1.25); it is always applied unless a benchmark
  passes an explicit comparison value.
- A deviation from the active recipe's default is part of the **layout revision and
  the fit-cache key**, so a user-chosen budget never shares a fit with the recipe
  default (and `early=0` is treated as a real override, not silently restored to the
  default). Switching lens or 2-D↔3-D resyncs the control to that dimensionality's
  stored budget.

**Production projection.** The default fit is the hierarchical k-means cluster-tree layout
(`DEFAULT_PROJECTION_METHOD = "hierarchical"`); the flat multilevel sample-init t-SNE chain
is the opt-in `method=tsne` path. Per-axis display normalisation and the cache version are
single-sourced in `audio_pipeline.md` → *Projection methods*; this file does not repeat
those constants. Fits are cached and persisted, so a cold fit is paid once and later
additions are placed with `TSNEEmbedding.transform` rather than a refit.

**Production folder weighting** uses the **centroid-only** semantic basis
(hierarchical contrast directions, no within-folder PC SVD) with depth emphasis.
The exact mode/amplitude live in `audio_pipeline.md` → *Semantic weighting*; the
centroid basis is cheap, so a cold first run no longer pays the exact-SVD
full-basis cost.


## Layout evaluation

Offline, reproducible gallery maps over the *same* cached embeddings, generated by
`backend/precompute_layout_evaluation.py` and served read-only by the app. It never
writes the production layout cache, the fit cache, or MP3 tags.

```bash
# Base eight-map gallery → <data-dir>/layout-evaluation
python -m backend.precompute_layout_evaluation --set base
```

`--set` takes its recipes, alignment reference and output directory from
`GALLERY_SETS` (base, hierarchy-gamma, hierarchy-combination, plus external sets);
`--recipes` remains available for an ad-hoc list. Full set list in `layout-evaluation.md`.
Then open the gallery:

```
http://localhost:5173/?layout_eval=1&set=base   # dev
http://127.0.0.1:5111/?layout_eval=1&set=base   # production build
```

The built-in generator uses the **library-root cohort only** (7,153 tracks here,
external roots excluded). The all-roots production benchmark covers a different
**15,571-track** eligible set; keep the cohorts distinct when comparing numbers.
The `genre*` and `folder-*` sets are generated by their own tools, not `--set`.

Full recipe catalogue, every CLI option, the blind-gallery/ratings workflow, and
the scaling and production-benchmark protocols and caveats live in
`layout-evaluation.md`. Production projection policy (layout method, folder basis,
perplexity) is single-sourced in `audio_pipeline.md` → *Projection methods*.


## Folder-head input evaluation (Dec 2026)

Measured on the 7,045 labelled library-root tracks in 220 leaf folders (`MIN_FOLDER_LABEL_SIZE=8`),
10 stratified 80/20 splits with the production SupCon head (`epochs=30, patience=6`) and
nearest-centroid folder prediction. Numbers are held-out top-1 accuracy, macro accuracy and
top-3 (paired SE vs `current7` across folds):

| Input recipe | Dim | Top-1 | Macro | Top-3 | Matched cov. |
|---|---:|---:|---:|---:|---:|
| Old 4-source (`baseline4`) | 1,813 | 26.18% | 27.78% | 49.86% | 96.7% |
| **Current 7-source** (`logits/maest/layer7/L19/L23/rhythm/clap`) | 6,165 | 26.72% | 29.09% | 50.88% | 95.7% |
| + other MERT probes (`L4/L14/L16/L21/L22`, .03 each) | 11,285 | 26.81% (+0.09±0.44 pp) | 28.54% | 51.27% | 94.8% |
| All 8 MERT probes, equal total budget | 12,309 | 26.67% (-0.05±0.35 pp) | 28.66% | 51.21% | 95.2% |
| All 24 MERT layers, equal total budget | 28,693 | 26.70% (-0.02±0.36 pp) | 28.05% | 51.38% | 94.3% |
| 7-source, AllMusicCaps `clap=.50` | 6,165 | 27.03% (+0.32±0.29 pp) | 29.05% | 51.11% | 95.4% |
| 7-source, AllMusicCaps segments concatenated | 7,701 | 27.36%* | 29.60%* | — | — |
| 7-source, `features=.05` | 6,171 | 26.93% (+0.22±0.33 pp) | 28.87% | 51.22% | 95.5% |

\*5-fold screen only; not worth another block.

Conclusions:
- Keep the 7-source folder head; it improves macro accuracy by ~1.3 pp over the old
  4-source recipe. Extra MERT probe layers and all 24 layers add width and CPU train time
  with no measurable gain — **not worth adding**.
- AllMusicCaps (`clap` cache key) is already in the head and is a strong standalone signal
  (`clap` only: 23.8% top-1 vs 27.3% full head). Raising its weight to .50 gives a small
  +0.3 pp (within ~1 SE) — keep .10; no need to retune.
- AllMusicCaps segment stacks (`clap_segments` concatenated) add nothing over the pooled
  vector. Text-embedding zero-shot folder-name prototypes (`allmusiccaps.generate_text_embeddings`
  over 220 folder paths) reach only 3.5% top-1, and blending them into head scores at
  α=.05 moves accuracy +0.2 pp; not useful for folder labels (names are noisy/irregular).
- AllMusicCaps' OMAR-RQ model exposes 12 intermediate layers via `extract_embeddings`,
  but the published `all_layers` checkpoint already learns a weighted sum over all 12
  (`proj_a`) and outputs the 512-D vector we cache; the model card's usage path is
  `forward_audio → (B, 512)`. No separate intermediate-layer cache is recommended.

## Offline genre benchmark (`data/genre-space/`)

Reproducible, read-only comparison of genre representations — MAEST versus MERT — over a
**frozen, labelled cohort** split by artist/release identity. It exists because broad-genre
purity cannot measure microgenre separation (see `TODO.md` → *Offline genre benchmark*).
All artifacts live under `data/genre-space/<set>/` (gitignored): `cohort.json`,
`vectors/`, `report/`, plus `directed-analysis.json`/`.md`, `layer7-performance.json`,
`logits-ab-report/`.

**Design (read before trusting a number):**

- **Folders are the weak labels.** A track's label is the first `--label-depth` path
  components under `--root` (depth 1 = broad genres; point `--root` at a subgenre folder
  for subgenre labels). The benchmark can only claim distinctions the labels encode.
- **Identity-disjoint 70/30 split** by artist / `artist::album`; no artist or release
  spans a split. Release needs the artist+album pair, which the real cache does not
  store, so on a real run only artist identity is available.
- **Frozen windows, deliberately different from production.** Extraction re-decodes the
  manifest's exact windows — **production cache outputs are never used** — so every model
  hears identical audio.
- **Complete-case scoring** on the intersection of tracks every recipe extracted; no
  zero-filling. Partial extraction coverage is reported; invalid provenance/checksums are
  rejected.
- **Dev-only tuning, retrieval eval.** PCA fitted / recipes selected on `dev` only;
  heldout tracks are the *queries*, candidates the whole cohort — retrieval, not a heldout
  classifier. A same-artist/release exclusion variant is scored for sanity.
- **`--limit 20` is compatibility-only** — a smoke check of plumbing, not quality; the CLI
  default is 500, and a real comparison uses a fresh scale-500 cohort and fresh directories.

```bash
# 1. Cohort — frozen manifest; read-only over the track cache (tracks must already be
#    scanned into data/track_cache.db and unchanged since; the cache is opened read-only)
python -m backend.experiments.genre_space cohort \
  --root /path/to/GENRES \
  --track-db data/track_cache.db \
  --output data/genre-space/smoke/cohort.json \
  --limit 20 --seed 42 --label-depth 1

# 2. Extract — re-decodes the manifest's exact windows, per model
python -m backend.experiments.genre_space extract \
  --manifest data/genre-space/smoke/cohort.json \
  --output data/genre-space/smoke/vectors \
  --model maest

# 2b. MERT — downloads/executes the pinned remote modeling code only with explicit flags
#     (trust_remote_code). Weights ~2.53 GB, CC-BY-NC 4.0; never auto-downloaded.
#     Both MERT loaders rebuild rotary frequencies from config before device dispatch
#     (guards against treating the pinned revision's non-persistent rotary buffer as
#     persistent). MERT extracts probe blocks L1/L4/L14/L16/L19/L23; scoring still
#     consumes only the genre blocks mert_l19/l23.
python -m backend.experiments.genre_space extract \
  --manifest data/genre-space/smoke/cohort.json \
  --output data/genre-space/smoke/vectors \
  --model mert --revision 0c0c8c6f6e04dcc39d96f94e0be9978a74848906 \
  --trust-remote-code --allow-download

# 3. Score — retrieval metrics over the complete-case intersection
python -m backend.experiments.genre_space score \
  --manifest data/genre-space/smoke/cohort.json \
  --artifacts data/genre-space/smoke/vectors \
  --output data/genre-space/smoke/report

# 4. (optional) Maps — one PCA50 -> openTSNE chart per --recipes id, for visual
#    inspection only. Transductive PCA fits ALL cohort rows (unlike score, which fits
#    PCA on dev rows only), so maps are display-only, not another scoring signal.
#    Writes coords_<id>.json; pass --gallery-output for a schema-1 blind-eval gallery
#    under data/layout-evaluation/genre (paths via --roots-file, default data/roots.json).
python -m backend.experiments.genre_space maps \
  --manifest data/genre-space/smoke/cohort.json \
  --artifacts data/genre-space/smoke/vectors \
  --output data/genre-space/smoke/maps \
  --gallery-output data/layout-evaluation/genre \
  --recipes 'maest_logits,maest_logits+maest@643-357'

#    Then open the gallery (production build):
#    http://127.0.0.1:5111/?layout_eval=1&set=genre
```

**Recipe sets.** `score` and `maps` take `--recipe-set baseline|directed|logits-ab`
(default `baseline`). `baseline` is the original 13-recipe set computed in `scoring.py`
(`baseline` maps still require an explicit `--recipes` list). The two fixed presets reuse
existing cached vectors (no new inference), require every source and never produce a
partial set:

```bash
# Directed — all five contrastive options (logits vs final hidden vs layer-7 vs MERT19),
# one PCA50 -> openTSNE map each; fits all five ids when --recipes is omitted.
# Blind-eval UI: set=genre-directed.
python -m backend.experiments.genre_space maps \
  --manifest data/genre-space/first/cohort.json \
  --artifacts data/genre-space/first/vectors \
  --output data/genre-space/first/directed-maps \
  --gallery-output data/layout-evaluation/genre-directed \
  --recipe-set directed

# Logits A/B — genre_full vs the same recipe with the logits removed; reuses the
# genre_full id/weights from the directed set (one source of truth). set=genre-logits-ab.
python -m backend.experiments.genre_space maps \
  --manifest data/genre-space/first/cohort.json \
  --artifacts data/genre-space/first/vectors \
  --output data/genre-space/first/logits-ab-maps \
  --gallery-output data/layout-evaluation/genre-logits-ab \
  --recipe-set logits-ab
```

The recipe weights/tables, quantitative results and recommended presets are single-sourced
in `audio_pipeline.md` → *Genre-space evaluation conclusions (October 2026)*. **A map is a
qualitative view of the chosen representation, not an equivalent of the quantitative
neighbourhood-retrieval scores** — for the numbers use `score --recipe-set directed` and
`data/genre-space/first/directed-analysis.json` / `.md`.

**Confidence intervals.** Any recipe comparison can report CIs directly from an
`evaluate` report through `scoring.py`, without a bespoke analysis pass:
`bootstrap_ci(values, labels=...)` for a single score vector,
`paired_bootstrap(a, b, labels=...)` for any two aligned score vectors, and
`compare_recipes(report, recipe_a, recipe_b, geometry=..., split=..., mode=...)`
for per-query precisions aligned by fingerprint. The `score` CLI exposes the same
comparison via repeatable `--compare recipe_a:recipe_b`, printing delta/CI/`p_gt0` and
writing them under `comparisons` in `report.json`. Defaults are 2000 percentile-bootstrap
draws, seed 42, 95% CI. Missing keys, `None`/NaN values and queries absent from either
recipe are dropped pairwise; empty input returns `n=0` and `None` statistics instead of
raising. Passing `labels` resamples within each label and reports the equal-weight
macro-per-label mean/delta, matching the retained L7/MERT analysis protocol; omit it for
a plain per-query mean. Passing `clusters` resamples whole clusters with replacement
(e.g. artist or release keys) and averages cluster means, matching
`search_eval.score.paired_delta` for splits where queries are correlated; `compare_recipes`
exposes this via `cluster_key="artist"|"release"` (per-query metadata), also as
`--cluster-key` on the `score` CLI.

**Operational notes.** MAEST runs on MPS as in production; **MERT ran on MPS too** — both
models completed the 499/500 extract on MPS — CPU/CUDA remain the alternative. Licenses:
`maest-infer` is AGPL; MERT weights are CC-BY-NC 4.0 (non-commercial). Offline tools do
not change production embedding defaults.
