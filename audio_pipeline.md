# Trackspace — Audio & ML pipeline

Fingerprinting through embeddings, projection and microgenre clustering, plus the
durable job queue that runs it. System shape in `architecture.md`; UI behaviour in
`ui_conventions.md`.

---

## Overview

Content-based audio similarity uses **chromaprint** fingerprinting plus embedding
models (**AllMusicCaps**, **MAEST**, **MERT**, **rhythm**, **librosa audio features**).
Expensive analysis runs through a durable SQLite-backed job queue. `genre_full` is the
default projection/clustering recipe.

```
scan      → ID3 tags + Chromaprint fingerprint
features  → classical 6-D + rhythm 14-D
structure → intro/drop/break timestamps (loudness envelope, no model)
maest     → MAEST embedding + 519 style logits + excerpt stack + layer-7 (single pass)
mert      → MERT all 24 hidden layers (pooled + per-excerpt stack)
clap      → AllMusicCaps audio embedding (text-direction column span; legacy key/flag)
supervise → folder-supervised 128-D projection head over cached vectors
cluster   → weighted blocks → PCA → cosine kNN → multi-resolution Leiden
layout    → warm per-lens 2-D projections (background, after cluster)
```

Models: AllMusicCaps (`mtg-upf/allmusiccaps_all_layers`), MAEST
(`discogs-maest-30s-pw-129e-519l`, with single-pass layer-7), MERT
(`m-a-p/MERT-v2-30s`), and the MAEST-trained supervised head.

---

## Fingerprinting (`backend/fingerprint.py`)

- Calls `fpcalc` (chromaprint CLI; `brew install chromaprint`) and SHA-256-hashes the
  raw fingerprint. `fpcalc` resolves via `shutil.which` at import time with
  homebrew/system fallbacks (npm/concurrently can strip `/opt/homebrew/bin` from PATH).
- Integrated into `_cached_read_all()` — computed once per file, stored with ID3 data
  in `TrackCache`. Legacy rows refresh ID3 display tags, key and BPM on first
  local read while preserving fingerprints. The metadata version is independent
  of DSP and MERT. [Harmony](musical-lenses.md#resolving-key-and-comparing-estimates)
  combines key evidence with L4 at projection time.
- Concurrency is capped by `fpcalc_slots()` (`TRACKSPACE_FPCALC_CONCURRENCY`, default
  `min(8, max(2, cpu_count))`); the scan thread pool is sized to those slots.
- **Cache poisoning guard:** `_cached_read_all` checks `cached.get("fingerprint")`
  (truthy), not key presence. A stored `null` (e.g. fpcalc missing) retries next run;
  never cache `None` as a permanent result.

---

## Audio decoding (`backend/decode_stderr.py`)

All decode goes through `librosa_load` / `librosa_get_duration`:

- **Silence native stderr.** libsndfile/libmpg123 print ID3/Xing/resync diagnostics
  straight to fd 2, bypassing logging, so fd 2 is `dup2`-ed to `/dev/null` (or
  `TRACKSPACE_DECODE_STDERR_LOG`) for the call.
- **Serialise the native MP3 open.** libsndfile's `mpeg_decoder_init` calls the global
  non-thread-safe `mpg123_init()` on every `sf_open`. Concurrent MP3 opens (features
  and maest decode in parallel) race in its layer-table init and kill the process with
  **SIGBUS**. `_DECODE_LOCK` is held only across the native open, never the expensive
  decode; a one-time warmup does not fix it (init runs every open).
  `tests/test_decode_stderr.py` pins the contract.

`librosa_load` hoists the open out of `librosa.load` (pre-opened `SoundFile`);
`librosa_get_duration` wraps only the `soundfile.info` open (or librosa's fallback
probe), not the whole call. It memoises results in a bounded in-process LRU keyed
`(path, mtime_ns, size)` (`_DURATION_CACHE_MAX = 8192`), so the
features/rhythm/AllMusicCaps/MAEST/MERT/structure stages pay the probe once and
duration probes no longer serialise other stages. The lock is per process (does not
serialise the features process pool).

**Probe and resilient reads.** `_probe_long_track_decode` reads a short opening window
(`PROBE_SECONDS = 2`) to detect a truncated start instead of discarding a segment
decode. libsndfile's full read can raise on valid MP3s whose metadata lies about frame
count while a windowed read succeeds; `audio_decode.load_resilient_full_mono` tries the
full read then falls back to fixed windows concatenated up to the metadata duration
(used by `structure`). The features stage decodes one 30 s excerpt per track and feeds
both the 14-D rhythm extractor and the 6-D features extractor (central 20 s crop),
instead of decoding the same file twice (`features_worker.compute_track_features_with_modules`).

---

## Two-cache architecture

| Cache | File | Key | Stores |
|-------|------|-----|--------|
| `TrackCache` | `data/track_cache.db` | `(path, mtime)` | ID3 metadata (artist/title), chromaprint fingerprint hash |
| `FeatureCache` | `data/audio_features.db` | `fingerprint` (SHA-256 of chromaprint) | one row per source: vectors + version |

Identical audio content shares one embedding entry across filenames. `TrackCache`
invalidates on mtime; `FeatureCache` is content-addressed and versioned.

---

## Embedding sources

`AVAILABLE_SOURCES` (`projection_config.py`) is all 14 consumable sources, including
all 24 MERT layers and the genre blocks. `FROZEN_SOURCES` is the frozen `default`
recipe's 6-source set (maest_logits, maest, rhythm, clap, supervised, features).
`GENRE_FULL_SOURCES` is the genre recipe's 8-source set (maest_logits, maest,
maest_layer7, mert_l19, mert_l23, rhythm, clap, supervised). The Options panel exposes
one slider per source; **Apply** sends the vector to both map and clusters. A request
may select a **subset** (`sources=`), used by per-source lenses; the combined lens
omits it. Each source set derives its own required sources and is part of
`layout_revision`.

| Source | Module | Dim | Model |
|--------|--------|-----|-------|
| MAEST logits | `embeddings/maest.py` | 519 | `discogs-maest-30s-pw-129e-519l` (primary genre signal) |
| MAEST embedding | `embeddings/maest.py` | 768 | same pass |
| MAEST layer-7 | `embeddings/maest.py` | 2304 | single-pass hook on block 6 |
| MERT layers | `embeddings/mert.py` | 1024 each | `m-a-p/MERT-v2-30s` (all 24; probe layers L4/L14/L16/L19/L21/L22/L23 have musical lens roles) |
| Rhythm | `embeddings/rhythm_features.py` | 14 | `librosa` DSP |
| AllMusicCaps | `embeddings/allmusiccaps.py` | 512 | `mtg-upf/allmusiccaps_all_layers` (legacy `clap.py` eval-only) |
| Audio features | `embeddings/feature_encoding.py` | 6 | perceptual re-encoding (Camelot + tempo spiral) |
| Supervised | `embeddings/supervised.py` | 128 | folder-labelled head (no encoder) |

`structure` is cached alongside vectors but is **not a source**: per-track metadata
(six timestamps + the seekbar RMS waveform), never projected or clustered.

### Independent versioning per source

| Source | Current version constant | Cache columns | Storage |
|--------|-----------------|---------------|---------|
| AllMusicCaps | `EMBEDDING_VERSION = 6` | `clap_embedding` + `clap_segments` + `clap_segment_pos`, `version` (legacy names) | float16 |
| Audio features | `FEATURES_VERSION = 9` | `features`, `features_version` | float32 |
| MAEST | `MAEST_VERSION = 2` | `maest_embedding` + `maest_logits` + `maest_excerpts` + `maest_excerpts_logits`, `maest_version` | float32 |
| MAEST layer-7 | `MAEST_LAYER7_VERSION = 2` | `maest_layer7` + `maest_excerpts_layer7`, `maest_layer7_version` | float16 |
| MERT layers | `MERT_VERSION = 7` | `mert_l1` … `mert_l24` + `mert_excerpts`, `mert_version` | float16 |
| Rhythm | `RHYTHM_VERSION = 2` | `rhythm`, `rhythm_version` | float32 |
| Supervised | training-run id | `supervised_embedding`, `supervised_version` | float32 |
| Structure | `STRUCTURE_VERSION = 2` | `structure`, `structure_version` | float32 |

Bumping one source's version invalidates only that source. `put_maest` writes the
embedding/logits/excerpts (and excerpt logits) under `maest_version` and
`maest_layer7`/`maest_excerpts_layer7` under `maest_layer7_version`.

**Store raw outputs, derive later.** Persist every vector an encoder computes in the
pass (per-excerpt, per-segment, per-layer), not just the pooled summary a consumer
uses. Re-running costs hours; extras cost bytes and let later pooling/search/experiment
changes cherry-pick without re-analysis (`clap_segments`, `maest_excerpts` + logits +
layer-7, all 24 MERT layers, `mert_excerpts`).

**Float16 blob storage.** `_SourceSpec.storage_dtype` stores large columns (AllMusicCaps
under legacy `clap` keys, layer-7, all 24 MERT layers) as float16 and decodes to
float32 on read; API/LRU/callers stay float32. Parity cosine ≥ 0.9999995. Small columns
(`rhythm`, `features`, `structure`, `supervised`) and `maest_*` pooled/excerpt columns
stay float32; per-excerpt stacks use float16. Purge blanks old blobs to empty; the file
shrinks only after `VACUUM`.

New columns are added via the `ALTER TABLE` migration loop in `FeatureCache._init_db`.
All sources are driven by the `_SOURCES` registry; the public API is
source-parameterised (`get`/`put`/`has`/`get_all`/`count`/`purge_old_versions`), and
`get_all` chunks `WHERE fingerprint IN (...)` at 500 ids.

**Purge writes empty blobs, not NULL.** A NULL purge on a `NOT NULL` column raised
`IntegrityError`, swallowed by a broad `except` (silent no-op). Purge overwrites blobs
with empty blobs and every read uses `length(blob) > 0` as its presence test. New reads
must use empty-blob-as-absent or they resurrect purged rows.

### Portable embedding bundles (`embeddings/embedding_bundle.py`)

Exports selected `(fingerprint, source, version, blob)` rows plus self-describing
provenance so another machine/copy skips cold analysis. Stdlib `json`/`struct`/`zlib`
only — no pickle.

```sh
python -m backend.embeddings.embedding_bundle export <db> <bundle> \
    [--fingerprints-file fps.txt] [--sources clap,maest,...] \
    [--include-supervised] [--current-only] [--no-compress]
python -m backend.embeddings.embedding_bundle import <db> <bundle> [--force]
```

**Format.** `BUNDLE_MAGIC` (`TSEMB1\n`) + uint32 BE header length + UTF-8 JSON header
+ uint64 body length + body. Body is raw or zlib level-6: `row_count` records of
`>HBqBI` (`fp_len`, `source_idx`, `version`, `encoding code`, `blob_len`) + UTF-8
fingerprint + stored blob bytes, encoding tagged (`float32`/`float16`). `_FLOAT16_SINCE`
labels legacy float32 rows (`clap`/`clap_segments` < 5, `maest_layer7`/
`maest_excerpts_layer7` < 2, `mert_l19` < 3, `mert_excerpts` < 7, other MERT layers < 5).
Header records format/version, compression, created time, counts, body/fingerprint-set
sha256, selection, and per-source rows/versions/encodings/storage_dtype/current_version.
Default sources are all registry sources except `supervised` (machine-local run id).

**Validation and import.** `import_bundle()` parses defensively (bounded sizes, known
sources/encodings, count consistency) and pre-validates the whole body: decompression
cap, exact lengths, record framing/dtype divisibility, no duplicates, tallies match
header, digests, no trailing bytes; any failure raises `BundleError` before the DB is
touched. Provenance mismatches (row version, export-time version constant, or storage
dtype differ from local code) are rejected unless `force=True`; force never rewrites
versions, so stale rows stay invisible to current reads. Import decodes to float32 and
writes in batches; current float16 round-trips byte-exact, forced legacy rows transcode
under their original version (archival only). Export reads `mode=ro`, creates no schema,
streams to temp files with atomic rename. Rows are keyed by fingerprint only, so mapping
files still pays `scan`/`fpcalc`. On the 15k-row cache, current-version export is ~200 MB
compressed for ~89k rows (~7 s export, ~4 s import) vs hours of cold analysis.

---

## AllMusicCaps embeddings (`backend/embeddings/allmusiccaps.py`)

- Model `mtg-upf/allmusiccaps_all_layers` @ pinned revision
  `57d0a28c37cffd715ce2419f9768eb496d702b7e`, loaded in a background thread at startup.
  Weights CC BY-NC-SA 4.0; deps `amclap==0.1.0`, `sentence-transformers>=5.1,<5.2`,
  `transformers>=4.57,<5.0`.
- Legacy LAION CLAP (`embeddings/clap.py`, v5) is kept **only as the offline eval
  baseline** for `backend.experiments.search_eval.extract clap`.
- **Inference lock:** `allmusiccaps.inference_lock` is the single process-wide
  accelerator lock serialising every MPS/CUDA forward: AllMusicCaps audio and text,
  MAEST's transformer, MERT, and mlx-vis. Only transfers and forwards run under it. Any
  path dispatching GPU work from request threads takes this exact lock or proves thread
  safety; never define a second lock.
- **Audio:** 24 kHz, three 10 s segments at 20/50/80 %, decoded via
  `load_resilient_audio_segments_with_positions`, padded/trimmed to 240000 samples.
  Segment embeddings are L2-normalised; pooled track vector is their mean. Per-segment
  vectors and centre fractions are cached as `clap_segments`/`clap_segment_pos` (legacy
  names); text search ranks against them so a hit auditions the best excerpt. Single-track
  `/api/tracks/describe` also scores its zero-shot phrases and non-structural semantic
  axes against the cached segments, keeping each phrase/axis's best-matching segment and
  tagging it with that segment's `section` fraction; the pooled mean is the fallback when
  segments are unavailable (and remains the basis for multi-track selection centroids and
  the structural repetitive/static axes). Single-track ranking also contrasts each
  phrase against the pooled AllMusicCaps vectors of the track's nearest composite
  neighbours (`neighbor_paths` in `services/similarity.py`): score is
  `cos(track, phrase) + 0.75 * (cos(track, phrase) - mean cos(neighbours, phrase))`,
  and selection is greedy MMR over phrase-vector similarity plus a small facet penalty,
  so generic neighbourhood terms lose to track-specific ones and near-synonyms do not
  fill the list. Describe candidates are the built-in caption
  bank plus library cluster style labels and optional user phrases; `PromptBankCache`
  caches assembled matrices per exact prompt tuple (bounded LRU) while sharing a bounded
  per-caption text-embedding LRU (`CaptionEmbeddingCache`), so adding/removing phrases
  encodes only new captions (including cue-blended captions). Caption entries are keyed
  by `allmusiccaps.text_checkpoint_identity()` (model id + revision + embedding version)
  plus the caption text: reloading or swapping to a different text checkpoint clears the
  old rows and rebuilds assembled prompt banks/axis directions, while the same checkpoint
  keeps reusing them; encoder failures are not cached and a reload drops the text-memo
  entries holding the old model. The app factory shares that
  same caption cache with `AxisDirections` for describe coordinates, steer suggestions,
  `/api/lenses/mood` axis pairs and `/api/search` query/free-text-steer encoding, so pole
  captions and repeated or overlapping queries reuse cached unit vectors instead of
  re-running the text tower. Offline axis validation and the musical-lenses experiment
  reuse a lazily created per-process cache for the same pole captions. A pooled row
  without segments is re-queued once.
- **Queue stage.** `KIND_CLAP` drains one job per track through `make_clap_handler`
  (label "AllMusicCaps analysis"). The handler calls
  `allmusiccaps.analyze_batch_segments` (one batched forward per chunk inside
  `inference_lock`) and writes the three columns/blobs (`clap`, `clap_segments`,
  `clap_segment_pos`) in one `put_many` transaction. A drain triggers a re-cluster.
- **Load-bearing block.** Its 512-D block is the column span semantic weighting projects
  tag/folder text onto; without cached rows tag weighting is silently inert. `--no-clap`
  keeps its legacy flag name but skips the AllMusicCaps stage/model.

### Embedding versioning

`EMBEDDING_VERSION` encodes the current semantic source; all `FeatureCache` reads filter
by version, so a bump auto-invalidates stale entries; old rows are purged on startup and
the backfill queues replacement. Versions 0–5 are historical LAION CLAP generations;
**6 is production AllMusicCaps** (purges v5 `clap` rows and queues backfill). The
AllMusicCaps loader also re-queues tracks still missing v6 rows once its model is ready
(`backfill_clap_analysis`), so rows blanked by a prior process or `--no-clap` run recover
on restart; terminally failed jobs stay failed. The source
key/columns remain `clap` / `clap_embedding` / `clap_segments` / `clap_segment_pos` for
schema compatibility; model identity lives in the version constant. Retrain the
`supervised` head after the v6 backfill (the head version-mismatch guard skips stale
heads).

### Text search (`backend/routes/api_search.py`)

`GET /api/search?q=…&limit=50` encodes the query with AllMusicCaps' text tower (legacy
`clap` key) and ranks cached per-segment AllMusicCaps audio vectors by cosine similarity.
Each track scores on its **best-matching segment**; the hit carries that segment's
centre as a `section` fraction, so hover preview auditions the matched part. Tracks
without segment vectors fall back to the pooled mean (no `section`). Read-only over
`FeatureCache`; returns top-N plus `searched`/`total_tracks`. The text forward runs on
the request thread under `allmusiccaps.inference_lock`. An optional `folder` query
parameter scopes the candidate list to a virtual folder prefix before pagination
(same prefix semantics as the frontend folder hover target: `""` is the whole library,
`a/b` matches `a/b/…`); it is validated (no `.`/`..`/empty components, no backslashes,
bounded length) and returned normalised, with `total`/`searched` counting only the
scoped ranked tracks while `total_tracks` stays the whole library. Whole-library scores
stay in a bounded LRU keyed by cache epoch + text-checkpoint identity + query, so a
text-tower swap never serves a ranking built from the previous tower's query vector,
while switching folder scope or returning to a recent distinct query under the same
identity reuses its ranking; query text vectors also live in
the shared per-caption `CaptionEmbeddingCache`, so a query overlapping an axis pole or
an evicted ranked entry still avoids a text forward. The frontend
merges semantic hits with local metadata text matching (`frontend/src/lib/track-search.ts`),
selects and highlights them, and lists them in the Search panel; clicking a result
selects it alone and fits the viewport. The panel also has a clear button and a
select-all-results action (see `ui_conventions.md` → *Search panel and map highlight*).

**Cached vectorised index (`services/search_index.py`).** `SearchIndex` stacks
L2-normalised segment rows (plus pooled-mean fallbacks) into a contiguous float32 matrix
with owner/start/position/valid masks, keyed on `(EMBEDDING_VERSION,
FeatureCache.write_epoch(), library signature or path+fingerprint token)`. Warm scoring
is one `matrix @ q` plus per-track max and winning segment position (millisecond scale),
matching the per-track path semantics (best segment, NaN-position segments never win,
pooled fallback without section, stable ties). The route resolves `infos` through the
shared signature-keyed cache, so a warm query touches no row decode and no tree walk.
Bumping write epoch, embedding version or track set rebuilds; pooled rows load lazily on
token miss.

`field=1` returns a ~128-point **landmark** sample (`field: [{path, score}]`) for the
canvas search field: representative tracks `landmark_projection._select_landmarks`
already selects over the L2-normalised pooled AllMusicCaps matrix, cached by content
token (~0.3 s k-means at 10k). The field is a local-density view, not a calibrated
similarity contour. Retrieval quality is measured in `backend/experiments/search_eval/`:
AllMusicCaps led CLAP, FIGMA and MuQ-MuLan on the 499-track benchmark and is the
production source.

---

## MAEST model management

MAEST (`discogs-maest-30s-pw-129e-519l`) is the **primary genre model**: trained on a
Discogs style taxonomy, its 519 logits describe a track as a fuzzy point in genre space —
often more useful for microgenre clustering than the hidden embedding. Checkpoints
auto-download to `~/.cache/torch/hub/checkpoints/`.

**Mel front end runs on CPU.** `torchaudio`'s STFT requires input and window on the same
device, and `model.to("mps")` drags the window to GPU (`stft input and window must be
on the same device`). `load_model()` detaches `model.melspectrogram`, forces it CPU and
sets the attribute to `None` so no path re-enters a GPU mel; inference runs
`model(mel, melspectrogram_input=True)`. Batched transformer inference is ~9× faster
than unbatched CPU.

Three 30 s excerpts at 20/50/80 % are embedded as one batch and mean-pooled.
Per-excerpt embeddings, style logits and layer-7 vectors are stored alongside pooled
outputs (`maest_excerpts`, `maest_excerpts_logits` under `maest_version`;
`maest_excerpts_layer7` under `maest_layer7_version`), so weak supervision mines hard
negatives, genre-spanning is detectable, and pooling can be ablated without re-running.
Pooled vectors are the arithmetic mean of excerpts.

**Adaptive excerpt count rejected (keep 3).** Fewer excerpts (2×/1×) degrade top-1 style
agreement (to ~86 %/67 %), retrieval-proxy kNN agreement and dispersion-based
genre-spanning flags (1× cannot compute dispersion). Keeping 3 preserves cached
embeddings, weak-supervision dispersion and the spanning flag; an opt-in switch is not
worth the mixed-cache/version surface. Evidence: `tests/profile_pipeline.py`.

**Layer-7 is single-pass.** `analyze_batch` also returns a pooled native 2304-D
`layer7` (`cat(cls, dist, patch-mean)` of block 6, one-based layer 7) in
`MaestAnalysis`, captured by a scoped forward hook on the same full forward —
no second pass. Bit-exact on MPS vs two-pass (`tests/test_maest_rhythm.py`,
`test_maest_layer7_parity_singlepass_vs_twopass`). `maest_layer7` has its own cache
version (written by the same MAEST job; float16); `genre_full` consumes it, and
`--no-genre-full` disables it.

**Inference mode and compile.** Every inference forward (MAEST, AllMusicCaps audio/text,
MERT, supervised validation/projection) runs under `torch.inference_mode()`, not
`no_grad()` — outputs go straight to numpy, so it is kept for correctness of intent
(measured speed-neutral). `torch.compile` on the MAEST transformer was measured twice
and **rejected**: interleaved same-process comparisons showed ~1.8–2.4× slowdown
(outputs match eager to ~3e-6; `dynamic=True` no better) — a kernel-speed regression.
Retry only on CUDA with paired measurement on an idle machine (harness does not call
`warmup`, so run 1 includes first-call/compile cost):

```sh
.venv/bin/python tests/profile_pipeline.py --root /path/to/music \
    --sample 48 --stages maest --repeat 3
```

**Offline genre benchmark.** Judged offline outside the server: frozen labelled cohort
split by artist/release identity (release needs artist+album, unavailable in the real
cache), re-decoded window-for-window from a manifest (production caches never used),
scored as heldout retrieval across MAEST logits/layer-7 and MERT L19/L23. Workflow,
recipes, licences: `research.md` → *Offline genre benchmark*.

---

## Genre-space evaluation

`genre_full` is the default production recipe: the frontend opens on the Genre map,
layer-7 is captured single-pass, and MERT runs as an independent gated worker (see
`research.md` → *Genre lens & Genre-full rebuild*). MERT needs `--trust-remote-code` (CC-BY-NC accepted
by default for this personal project) and weights fetch only with `--allow-download`.
Source analysis files: `data/genre-space/first/directed-analysis.json` / `.md`,
`layer7-performance.json`, `logits-ab-report/report.json`; galleries:
`data/layout-evaluation/genre-directed`, `genre-logits-ab`.

**Setup & caveats.** Frozen 500-track cohort (499 valid, 21 broad labels), 70/30 identity
split (356 dev / 143 held); heldout artists singletons, releases absent, so
related-exclusion ≡ unrestricted, and heldout was already inspected (comparison, not
untouched selection). Labels are weak folder structure. The October experiment ran no
MERT inference and no production layout; its recipe used `mert_l19` .15. Production
`genre_full` instead splits .15 evenly between L19 and L23 (.075 each) and renders with
the hierarchical layout — a documented divergence.

**Recipe presets** (ids match CLI); `genre_full` is default, lean variants fallbacks:

| id | logits | maest | layer7 | mert19 | note |
|----|--------|-------|--------|--------|------|
| `genre_full` | .40 | .20 | .25 | .15 | default production (splits .15 into .075 L19 + .075 L23); best subfolder point estimate |
| `genre_without_layer7` | .65 | .20 | – | .15 | layer-7 visually negligible |
| `genre_without_mert` | .55 | .20 | .25 | – | fewer encoder deps, strong broad score |

The MAEST genre-only 65/35 `baseline` is context, not a candidate.

**Findings** (corrected MERT; broad macro P@10 / micro P@5, heldout, post-PCA dev-fit):
control 46.38 % / 44.80 %; `genre_full` 47.72 % / 46.82 % (chance 25.2 %); no stable
winner across k, blends stay near the top.

- **Layer-7 and MERT add no statistically clear advantage** (paired bootstrap, k=10: L7
  +1.09 pp broad CI [−0.08, +2.26]; MERT +0.22 pp CI [−0.61, +1.09]; all span zero).
  Point differences only; keep `genre_full`. Any recipe comparison reports the same
  paired CI through the generic `scoring.paired_bootstrap` / `scoring.compare_recipes`
  helpers (per-label stratified macro resampling; these numbers are valid because the
  heldout artists are singletons — for multi-track artist/release splits use cluster
  resampling via `clusters=` / `cluster_key=`; see `research.md` → *Offline genre
  benchmark*).
- **Keep the logits.** A/B broad P@10 ~47.4 % vs ~47.3 % (negligible locally), but logits
  keep diffuse genres connected visually (map continuity).
- **MERT probes** (single-source macro P@10 / micro P@5): L23 best broad (40.45 % /
  38.22 %), L19 best microgenre (37.44 % / 43.11 %) — motivating the split budget.
- **Human read (pre-fix maps):** `genre_full` most expressive; layer-7 toggle visually
  negligible; MERT19 produced fewer genre islands than MERT23.

**Layer-7 cost.** Native 2304-D `(cls + dist + patch-mean)` at block 6 (one-based layer 7
of 12) — **not** Essentia tokenpool-768. Single-pass capture avoids a second pass; cost is
~60 % extra MAEST inference (~164 → ~263 ms per 3-excerpt batch on cached MPS) and a larger
composite/cache footprint (~2304 extra dims; ~9 KB pooled + ~27 KB for 3 excerpts/track).

**Licences.** MERT weights ~2.53 GB, CC-BY-NC 4.0; `maest-infer` is AGPL.

---

## Audio feature extraction (`librosa` + optional `madmom`)

**Feature vector (6D):** `[tempo_norm, key_cos, key_sin, mode, energy_norm,
danceability]`

- Tempo: **madmom** (`RNNBeatProcessor` + comb `TempoEstimationProcessor`) when
  importable, else `librosa.feature.tempo()` (`FEATURES_VERSION` 6+). Normalised to
  [0, 1] over **60–250 BPM** (`BPM_LO`/`BPM_HI` in `backend/tuning.py`; upper matches
  madmom's `MAX_BPM`). Excerpts stay 22.05 kHz for librosa; madmom gets a 44.1 kHz
  resample only. Default is **one BLSTM** (`_madmom_fast_enabled()`), ~4× faster than the
  8-network ensemble and within 1 BPM on almost all real tracks; on exact half/double
  disagreement, `reconcile_tempo_octave()` prefers librosa. `TRACKSPACE_MADMOM_FAST=0`
  selects the ensemble (pick one per library, or bump `FEATURES_VERSION`/purge when
  toggling). Profile: `.venv/bin/python tests/profile_madmom_tempo.py`.
- Key: Krumhansl-Schmuckler on `librosa.feature.chroma_stft()`
- Energy: `librosa.feature.rms()` (log-scaled)
- Danceability: onset strength autocorrelation regularity

**Shorter madmom tempo window rejected (keep 20 s).** 15 s windows shift ~8–12 % of
track tempos (10 s adds non-octave gross errors) and `reconcile_tempo_octave()` only
fixes exact half/double locks; tempo also feeds `_compute_danceability`, so adoption needs
a `FEATURES_VERSION` bump plus features+rhythm backfill for a stage cheaper than
MAEST/AllMusicCaps. `librosa.feature.tempo()` now receives the feature hop length
(`1024`, matching the onset envelope) in `FEATURES_VERSION` 9, fixing the fallback and
octave-reconcile reference.

Key is encoded on the **circle of fifths as a unit circle** (`key_cos`/`key_sin` =
cos/sin of `2π · fifths_pos / 12`), preserving harmonic topology and seamless wrap;
mode (major=1, minor=0) is a 3rd dimension.

### Perceptual re-encoding (`embeddings/feature_encoding.py`)

The cached vector is not perceptually uniform, so the composite `features` block is
re-encoded (pure function, no re-analysis):

- **Camelot wheel.** Major keys on an outer ring at their fifths angle; minor on an
  inner ring rotated 90° so a relative major/minor pair shares a radius (the old
  cos/sin + mode bit put relative pairs as far apart as unrelated keys).
- **Tempo spiral.** One turn per octave: angle is fractional octave of BPM, radius grows
  with log-BPM, so 60/120/240 land on the same ray (linear `tempo_norm` separated
  half/double-time siblings).

Six columns `[camelot_x, camelot_y, spiral_x, spiral_y, energy, danceability]` —
composite gather, PCA and t-SNE unchanged. `FEATURE_ENCODING_VERSION` is part of the
row-cache key and the recipe is bumped; raw rows untouched, so **no re-analysis**.
Default `features` weight is 0 so the combined map is unchanged until the slider rises.

**Rhythm vector (14-D)** — `onset_density`, `onset_strength_mean/std`,
`beat_confidence`, `pulse_clarity`, `syncopation`, `kick_periodicity`, `bass_ratio`,
`spectral_centroid_norm`, `spectral_rolloff_norm`, `spectral_flux`, `dynamic_range`,
`loudness`, `rhythmic_complexity`. Normalised to [0,1]; STFT/onset/beat track computed
once and reused. Separates rhythmically distinct neighbouring genres.

---

## Track structure (`backend/embeddings/structure.py`)

Cheap DSP, not a model: whole-track mono decode at **2205 Hz** → RMS envelope (~4 Hz
frames, ~3 s moving average); four sections thresholded against the track's own
95th-percentile level:

- **intro start** — first sustained crossing of 5 % of peak (≥ 1 s), skipping lead-in
  silence; 0 if immediate. Hover preview seeks here when cycling to intro.
- **intro end** — first sustained crossing of 80 % of peak (0 if loud start).
- **drop (peak)** — start of highest-energy 30 s window; hover preview seeks here.
- **break** — longest sustained dip below 60 % of peak (≥ 8 s) returning to full
  energy afterwards; a quiet opening/trailing fade touches an end and is not a break.

The same RMS envelope is downsampled to `WAVEFORM_BINS = 128` peak-normalised amplitude
samples stored after the timestamps for the seekbar waveform. `detect_sections` is pure
over the envelope, unit-tested without audio; boundaries compensate for smoothing lag
and the first max-energy window wins. Absent sections are `NaN` → `null` over the API.
`STRUCTURE_VERSION = 3` (RMS waveform appended); old blobs purged on startup and
refilled. Decode dominates cost; runs in a **thread** pool
(`TRACKSPACE_STRUCTURE_WORKERS`, default `min(8, max(4, cpu_budget // 2))`) —
soundfile reads release the GIL, so threads scale without a spawned child's backend
re-import.

**Structure gating rejected.** Deferring the structure worker behind vector producers
gave no time-to-vector-ready gain (it hides under MAEST) while increasing total drain
(~+29 %); it stays ungated.

**Genre-spanning flag.** Per-excerpt MAEST vectors give a free signal:
`supervised.is_genre_spanning` flags excerpts that disagree (mean pairwise cosine
dispersion ≥ `SPANNING_DISPERSION_THRESHOLD`). `/api/tracks/structure` returns the six
timestamps plus this flag, read-only over `FeatureCache`.

---

## Composite vector construction

`_gather_composite_vecs` in `embeddings/layout.py`: each enabled block is
**L2-normalised per row** before concatenation (so 768-D MAEST does not dominate 14-D
rhythm) then scaled by `sqrt(weight)` from the effective weights (same algebra as
clustering).

A track is included when it has every **required** source (`REQUIRED_SOURCES`, the
MAEST pair `("maest_logits", "maest")`); missing optional sources contribute a zero row.
Requiring all enabled sources would hide every track until the slowest model finished.
The optional-coverage digest in `layout_revision` records nonzero-weight optional source
presence over eligible tracks, so a layout fitted with zero-filled optional rows forks
its revision and refits when they arrive; `lensWaitSources` mirrors
`required_sources_for`, so `genre_full`/`combined` unblock at MAEST completion. The
legacy `clap` block is the AllMusicCaps columns.

**Reference-calibrated blocks make weights comparable across sources.** Raw blocks have
different global geometry (near-one-hot 519-D logits, 14-D DSP, 512-D AllMusicCaps), so
L2 normalisation alone doesn't make `0.5` mean the same per source.
`embeddings/source_normalization.py` fits one frozen transform per source+version from a
deterministic reference sample (the cache's canonical population for that source
version, independent of the requesting lens/folder scope): subtract reference mean
direction, L2-normalise the centred row, scale so the sample's mean pairwise squared
distance is 1. A weight then
reads as its share of typical squared distance (`d² = Σ w_s d_s²`). Centring removes the
shared mean; the scalar aligns dispersion with a `[0.25, 4]` guard. It deliberately does
**not** standardise columns or whiten (would distort cosine geometry and amplify sparse
logit columns). Stats live in `FeatureCache` metadata
(`source_norm:v1:<source>:sv<version>`), fitted at ≥64 rows and updated while growing
toward 512, then frozen so adding tracks never drifts. The transform token is part of
the composite/fit key; `features` keeps its own encoding (the shared
`layout.prepare_feature_row` Camelot/spiral re-encoding plus mask and blend used by
both the map and clustering). `clustering.build_weighted_matrix`
consumes the same frozen per-source transforms and presence masks — resolved through the
shared `source_normalization.resolve_source_transforms` / `SourceTransform.apply_block`
path — so clustering, similarity ranking and folder anchors share the map's weighted
block geometry. Missing optional source rows stay zero (never centred into a nonzero
vector), sources below the reference minimum use plain per-row L2, and the clustering
revision includes the transform tokens and, when the `features` block is active, the
features recipe token. The effective `features_blend`/`features_mask` is stored on the
cluster store (set alongside weights by `/api/clusters/rebuild`) so automatic
re-clusters and similarity ranking stay in the map's space for every slider state.
`CLUSTERING_VERSION` bumped to 4 for the recipe change. The inspection similarity index
(`services/similarity.py`) caches this same matrix keyed on `(clustering revision,
source weights, features recipe token, library mtime signature,
FeatureCache.write_epoch())` with no TTL, so a background analysis batch that fills in
embeddings for existing files invalidates the cached matrix on the next lookup; the
analysis drain handler eagerly re-warms it off the worker thread so the first
inspection after the run is a cache hit. The
same cached matrix serves single-track `/api/tracks/similar?path=…` rankings and
multi-selection centroid rankings (`?paths=…`, `POST /api/tracks/centroid` ordering):
both sum the selected unit rows in bounded batches into one mean vector, and the
similarity route ranks by cosine against that mean direction (excluding the selected
rows), which preserves the centroid endpoint's Euclidean ordering.

**Semantic weighting with composite vectors:** folder centroid decomposition uses the
**full** composite matrix. AllMusicCaps text directions (tags, folder fallbacks) go in
the **AllMusicCaps column span** (`clap_col_lo : clap_col_lo + clap_dim`, legacy `clap`
naming), which depends on *sources* order — `mat[:, :clap_dim]` was wrong when the block
was not first.

---

## Projection methods

`compute_projection()` projects cached embeddings to 2D. Backends live in
`embeddings/projection_backends.py`. The request carries the lens's `sources=` subset
and optional `w=` weights; both are part of `layout_revision`.

| Method | Backend function | Notes |
|--------|-----------------|-------|
| `"hierarchical"` (default; `DEFAULT_PROJECTION_METHOD`) | `_fit_hierarchical` → `layout_hierarchical` (`embeddings/hierarchical_layout.py`) | Production fit: recursive k-means cluster tree |
| `"tsne"` (opt-in flat) | `_fit_tsne` (`embeddings/multilevel_tsne.py`) | Flat multilevel chain; comparison/rollback (Advanced → Layout → t-SNE) |
| `"pca"` | `_project_pca` (numpy SVD) | Internal only: live preview during generation and 2–5-track fits |

**Production fit: hierarchical cluster-tree default.** For 2–5 tracks the projection
uses PCA directly, padding missing axes with zeros. Larger fits use the recursive
k-means hierarchy in `embeddings/hierarchical_layout.py`: coarsest cluster centroids are
laid out, child levels expand around parents with bounded seeded jitter (production uses
jitter, not experimental affinity guidance) and short openTSNE passes, then a short
full-data pass smooths seams. `_fit_hierarchical` finishes with an openTSNE
`TSNEEmbedding`, so the fit cache and `.transform` incremental placement are unchanged.
Scope refinement keeps the single PCA→t-SNE `local_focus` path. The hierarchy is exposed
in the eval gallery (`hierarchy-tree` set) and `backend/benchmark_hierarchical_layout.py`;
`backend/benchmark_production_projection.py` defaults to this hierarchical fit and keeps
the flat chain as the opt-in `flat` case / `--layout-mode tsne`. Its named `centroids-bh`
control forces Barnes-Hut on every hierarchical pass (`negative_gradient_method` seam in
`hierarchical_layout.py`/`projection_backends.py`) with the same input and seed as
`centroids`, isolating engine choice from basis/recipe changes. It ran faster than the
flat chain with similar recall (tables: `layout-evaluation.md` →
*Hierarchical cluster-tree prototype*).

**Flat t-SNE opt-in.** Barnes-Hut below 5,000 rows per level, FFT from 5,000
(`OPENTSNE_FFT_MIN_ROWS`). The openTSNE budget in `projection_config` is
`OPENTSNE_N_ITER = 250` / `OPENTSNE_EARLY_EXAGGERATION_ITER = 150` (Balanced profile)
for the final full-data fit. `_fit_tsne` runs `embeddings/multilevel_tsne.py`: 16
geometrically spaced fraction levels (1/256 to 1/16 of runtime n), a fixed **16 normal
iterations across the coarse chain** (early exaggeration 100 on coarsest only), coarse
perplexity `30 + 50·(1−t)^4` anchored at 1/256, each level expanded from the previous,
then the full-data fit at 250/150 with the production perplexity rule and late
exaggeration `OPENTSNE_FINAL_EXAGGERATION = 1.25` on the final fit only. The chain is
dimension-agnostic (same schedule in 3-D, pinned to Barnes-Hut) and size-adaptive.
Fallback cuML/mlx-vis/sklearn keep their own iteration defaults.

**Optional final perplexity.** `perplexity` (2–100, Advanced → Perplexity slider,
default 75) overrides the final-fit perplexity in both modes; omitted/`null` keeps
`min(75, max(5, (n−1)/3))` main / `min(8, max(3, (n−1)/3))` scope. Part of the layout
revision and fit-cache suffix. `PROJECTION_RECIPE_VERSION = 17`.

**User-tunable projection processing.** Advanced → Projection tuning exposes every
recipe knob as an optional query param; each is validated server-side, omitted from
the query at its production default, and encoded as a deviation in both the layout
revision and the fit-cache suffix: `final_exaggeration`, `pca_dim`, `features_blend`,
`features_mask` (6-bit), `folder_basis_mode`, `folder_boost`, `folder_depth_boost`,
`scale_folders`, `coarse_levels`, `coarse_min_fraction`, `coarse_max_fraction`,
`coarse_iteration_budget`, `coarse_early_exaggeration_iter`, `perplexity_gamma`, and
the hierarchy geometry/iteration/guidance fields (`hierarchy_top_k`,
`hierarchy_branching`, `hierarchy_leaf_size`, `hierarchy_coarse_n_iter`,
`hierarchy_coarse_early_iter`, `hierarchy_level_n_iter`,
`hierarchy_level_early_iter`, `hierarchy_guidance`, `hierarchy_alpha`,
`hierarchy_beta`, `hierarchy_knn_k`). Operational backend env vars (which t-SNE
backend, max points, refit fraction, FFT threshold) remain server configuration, not
request params. **Load defaults** in the same fold restores tuning, layout,
perplexity, iteration budget, 2-D, weights and rendering effects.

**Incremental t-SNE (openTSNE).** On by default (`TRACKSPACE_OPENTSNE=0` disables),
`_project_tsne` routes to `_project_tsne_incremental`: fit once per *vector config*, then
place new tracks via `TSNEEmbedding.transform` (~19× faster than a cold fit at ~9 %
neighbourhood-recall cost). Key facts:

- Fit cache keys on `_composite_config_token` (sources, mask, blend, weights, versions)
  plus semantic-basis params — **not the track set**; adding tracks reuses the fit,
  changing config refits. Namespaced with `PROJECTION_RECIPE_VERSION`
  (`|opentsne_recipe=…`), added once.
- `_semantic_basis_param_key` keys on folder *set*, not full path set: a track added to
  an existing folder reuses the chart, a new folder refits. Basis key uses
  `_composite_config_token`, never `_composite_param_key`.
- Existing tracks are sliced from cached coordinates and never move; new tracks are
  PCA-reduced with the *fit's* basis before `transform`. `transform` recentres in place,
  so cached coords are re-read after each transform. Additions above
  `TRACKSPACE_OPENTSNE_REFIT_FRACTION` (0.3) refit fully;
  `TRACKSPACE_OPENTSNE_MAX_POINTS` (20000) falls back to the non-incremental chain.
- CPU-only, so it does **not** take `inference_lock` (unlike mlx-vis).
- Persisted fit (`tsne_fit_cache`, same key, capped `_TSNE_FIT_KEEP = 6` rows) stores
  magic-prefixed deflated blobs (`TSF2` = zlib level 1; legacy raw `TSF1` read),
  unpickled defensively (bad/older blob = miss and refit). The `_TsneFit` records the
  openTSNE version it was produced with; a blob from another installed version (or one
  predating version tracking) is rejected on load and refit. A `transform` failure drops
  the in-memory fit and refits openTSNE rather than falling through to the
  non-incremental backend. At startup a background
  thread (`preload_tsne_fits`, exposed through `trackspace_lifecycle`) warms the
  in-memory cache from fits matching the current recipe, so the first projection
  after a restart transforms instead of refitting; it no-ops when openTSNE is
  unavailable, the cache is empty, or a blob is corrupt. DB is not auto-VACUUMed; run
  `sqlite3 data/audio_features.db 'VACUUM;'` while stopped to reclaim pages.
- In-memory fit cache holds `_OPENTSNE_FIT_CACHE_MAX = 24` entries and the disk tier
  keeps `_TSNE_FIT_KEEP = 24` — enough for every built-in lens in 2-D and 3-D
  plus custom-weight variants, so a full prefetch cycle never evicts a fit it
  will reuse.

**Streaming draft layouts during analysis.** An existing map no longer freezes until
analysis drains: as successful per-track jobs make tracks eligible (MAEST for multi-source
lenses, the lens's own source / MERT for single-source and musical lenses), the frontend
calls `GET /api/embeddings/projection?...&draft=1` on a throttled schedule (1.5 s after
the first eligible progress, at most every 5 s, debounced and superseded by any full
request). `draft=1` runs the same project → gauge path but never writes the revision
layout cache, `put_layout`, gauge-anchor pointer, or the other-lens prefetch sweep
(`compute_projection(draft=True)` / `compute_lens_projection(draft=True)`), so a partial
layout cannot masquerade as the complete one. The chart itself still evolves: existing
tracks are sliced from the config-keyed fit and stay put, newly eligible rows are placed
by openTSNE `.transform` (existing incremental semantics), and once the cumulative new
tracks exceed `TRACKSPACE_OPENTSNE_REFIT_FRACTION` (0.3) of the fitted chart the next
request refits — the coarse refinement tick, alongside the final full refetch on SSE
`done` (which also clears the client layout cache). The CSV upload/ingest path coalesces
clustering too: `should_enqueue_cluster_after_ingest` skips the per-file cluster enqueue
while per-track work is queued/running, so the normal stage-drain hook queues one cluster
pass (and its layout prefetch) once every vector producer is idle instead of a
library-wide cluster per committed file. Before the first layout exists, the empty-map
PCA preview path is unchanged.

**Layout fidelity harness (`embeddings/layout_fidelity.py`).** Shared metrics for
scoring any layout / weight-conditioned extension against its high-dimensional
reference. All accept a `sample` query budget (scored against the whole set) and the
scoring helpers return zeros on malformed/empty input rather than raising:

- `neighbourhood_recall` — fraction of each point's *k* high-dim neighbours kept in
  2-D; `boundary_recall` splits that recovery within vs across a fixed partition.
- `trustworthiness` — Venna & Kaski / sklearn definition (layout neighbours outside
  the high-dim kNN are penalised by their high-dim rank); identical to
  `sklearn.manifold.trustworthiness` with `sample=None`.
- `near_duplicate_collapse` — for high-dim near-duplicates at cosine ≥ `threshold`
  (default 0.999), reports the pair/track share and the fraction that collapse within
  `collapse_eps` in 2-D, plus the share of all points sharing a 2-D position.
- `weight_holdout_generalization` — builds the weighted reference from per-source
  blocks (`sqrt(w)` additive metric) on *held-out weight combinations*, scores a
  surface such as `LandmarkModel.evaluate`, and returns a stationary control
  (`surface(weights0)` for every combination). A stationary map is perfectly smooth
  and derivative-correct but loses recall here; the control is what catches it.
- `derivative_correctness` — evaluates `J·Δw` against the *same frozen mapping* at
  decreasing step sizes and reports the residual order; a correct nonlinear
  derivative leaves an O(h²) residual (`observed_order ≈ 2`), whereas a refit-based
  finite difference does not converge.
- Operational invariants are covered in `tests/test_layout_fidelity.py`: row
  permutation invariance of every metric, a 3,000-point synthetic scale check,
  insertion batches via `build_landmark_model(place_infos=…)`, and byte-stable old
  coordinates across batches.

Measured on the local 499-track `genre_full` genre-space map
(`data/genre-space/first/directed-maps/coords_genre_full.json`, cached weighted source
blocks): neighbourhood recall@10 0.477, trustworthiness@10 0.937. Re-measured
near-duplicate collapse at cosine ≥ 0.999, `collapse_eps=1e-4`: 4 near-duplicate pairs
covering 8 tracks (1.6 % of tracks, 0.0032 % of pairs), half the pairs collapsed
within 1e-4 (all within 1e-3), and 0.8 % of tracks shared a 2-D position within 1e-4.
This replaces the previously unrecorded “0.5 % at 0.999” figure, which had no cohort
or metric definition attached. Full-library trustworthiness / hold-out / 10k–20k
timings remain to be run (TODO).

**Scope-subset refinement.** A semantic scope (`POST /api/embeddings/projection` with
`{"paths": [...]}`) fits a fresh PCA→t-SNE on the subset.
`compute_projection(..., semantic_context_infos=…)` slices requested rows from the main
map's library-context matrix so the subset shares sources, weights, PCA pre-reduction,
recipe/budget and the global folder-direction semantic basis (rebuilding directions from
the small subset gave unstable elongated layouts). `fit_key_suffix` namespaces the fit
key with the track-set hash and disables caching/persistence, so it is an independent fit
while the library fit cache stays intact. `local_focus=True` skips the library-scale
multilevel sample-init chain for a single PCA-initialised t-SNE fit and lowers perplexity
cap to 8 / floor 3 (main: 20/5). A revision salt keeps these distinct from earlier subset
entries.

**scikit-learn fallback pre-reduction.** Final fallback (cuML absent, above
`TRACKSPACE_MLX_TSNE_MAX_POINTS`) runs scikit-learn t-SNE, which doesn't reduce dims;
~2,000-D Barnes-Hut is minutes-slow. It PCA-reduces to
`TRACKSPACE_SKLEARN_TSNE_PCA_DIM` (default 50) first; 0 disables. cuML/mlx-vis reduce
internally.

**3-D layouts (`dims=3`).** `GET /api/embeddings/projection?dims=3` returns
`{"path","x","y","z"}` fitting every visible track in one chart (external included — no
Nyström placement). openTSNE pins `negative_gradient_method="bh"` (auto fft is 2-D only)
with `|dims=3` cache namespace and revision payload. A 3-D layout is gauged *head-on*
(`gauge_layout_3d`): the route first computes the same lens's 2-D layout, then fits the
3-D layout with the least-squares linear map onto that served 2-D layout (absorbing
rotation and anisotropic display scale), z as orthogonal residual with sign pinned per
track-set family (`GAUGE_3D_VERSION` in the 3-D revision). x/y extents match, so per-axis
normalisation only normalises z; if the reference fails the layout returns ungauged.
Landmark extension/Jacobian are dimension-agnostic: `?dims=3&jacobian=1` serves
3-component rows with the same gauge projection. Fallback is scikit-learn Barnes-Hut only.

### Lens gauge (why a lens switch does not flip the map)

t-SNE is invariant to rotation/reflection/uniform scale, so lenses land in arbitrary
frames (6 of 10 real lens pairs differed by a reflection). `embeddings/lens_gauge.py`
fits a Procrustes (Kabsch) transform — rotation, reflection, translation, uniform scale
ignored — from each new layout onto a reference using shared tracks.
`compute_projection` normalises each axis to [0, 1], calls `gauge_layout()`, then
normalises each axis again for the served coordinate. The second per-axis stretch is
deliberately anisotropic (fills every axis, cost of distance ratios). The 3-D head-on
fit targets that served 2-D layout. Served coordinates span [0, 1] per axis and are
cached/persisted. Measured on five real lenses: mean pairwise RMSE 0.518 → 0.305
(−41 %), every pair improved, two reflections corrected.

The family key is `gauge-version | dims | gauge_scope | all-source-versions`. Scope is
the **configured library roots** (`library:<id>|<id>`), from the root registry (never
selected paths), passed by HTTP route and prefetch — so folder subsets, external views
and whole library share one frame. Same scope is part of coordinate `layout_revision`, so
re-rooting re-keys coordinates; the fit cache is unaffected. With no roots the scope
falls back to root prefixes present in paths (absolute scoped by common ancestor). The
version part deliberately covers projection sources, not the lens's own `sources`, so
lenses do not fork the family; sources/mask/weights stay out or every lens would anchor
itself and alignment would never fire (`track_set_key` is the explicit track-set key for
fit/placement caches).

**Known gap:** `_gauge_family` (`layout.py:212-233`) hard-codes
`_source_versions_token(feature_cache, sources=("maest_layer7", "mert_l19"))`, omitting
`mert_l23` (and other MERT layers). A `mert_l23` bump does not fork the gauge family; fix
by deriving the token from the full projection source set.

Alignment needs at least `MIN_SHARED` (8) shared tracks; disjoint pairs are excluded, not
forced into a frame. The first complete layout for a family becomes its reference (tiny
folders skipped), remembered in `FeatureCache` metadata (`gauge_anchor:<family>`) with
its persisted served, per-axis-normalised row as the restart reference. Cache hits
restore that reference; if the pruned anchor row disappears the pointer falls back to the
next complete layout. The finite-difference Jacobian fallback computes base and
perturbations **ungauged** in one frame, then maps the raw base onto the served base with
a least-squares 2-D affine fit and applies that transform to every perturbation before
differencing (translation cancels; derivative carries gauge rotation and display
stretch). Perturbations are never gauged individually. `_normalise_coords` does
independent min/max per axis into the unit box (degenerate axis centred at 0.5).

Rejected gauge alternatives: **anchor-free canonical gauge** (rotate each lens onto its
own PCA axes with a skew sign rule) was worse, 4 of 10 pairs worse (PCA axes unstable
near-isotropic); **axis flip/swap only** worse than Procrustes on every lens. The
reference lens barely matters (RMSE 0.299–0.316 across all five choices), so the first
registered layout wins; fitting is robust to partial overlap (5 % fit 0.3756 vs all
0.3723). This generalises the older `_pca_ref_cache` trick for the PCA preview.

**ICP refinement (evaluated, opt-in, off by default).** `linalg_utils.icp_align` adds a
deterministic nearest-neighbour ICP pass (KD-tree correspondences, point-to-point rigid
or affine least squares) on top of the Procrustes-aligned shared tracks, with an
iteration cap (50), convergence tolerance (1e-6), affine condition-number guard (4.0)
and a non-regression gate that discards any refinement whose nearest-neighbour RMSE is
not strictly lower than the initial Procrustes alignment. Measured on fresh t-SNE fits
of the five MERT musical lenses (`timbre`, `rhythm`, `mood`, `harmony`, `tagging`) over
the 14,427 shared tracks, pairwise Euclidean RMSE of served (per-axis-normalised)
coordinates: raw 0.502 → Procrustes **0.2481**; rigid ICP 0.2484 (slightly worse);
affine ICP 0.2471 (−0.4 %, within noise on per-pair results) while the minimum
distance-ratio correlation to each lens's raw layout drops from 0.9986 to 0.9955
(affine reshapes global geometry). A 2,000-track sample reproduces the published
benchmark scale: raw 0.5445 → Procrustes 0.3031, rigid 0.3089, affine 0.3044. ICP
minimises nearest-neighbour cloud distance, not track-identity pairwise RMSE, so it
cannot reliably tighten identity alignment; the Procrustes gauge stays the default
(`ICP_REFINEMENT_MODE = "none"`). Rigid/affine refinement remains available opt-in via
`align_to_reference(..., icp_mode=...)` or the module constant. No default coordinate
change, so `GAUGE_VERSION2` is unchanged; a default switch would require bumping it.

### Projection caching

Three cache levels:

**Server-side (revision-keyed LRU + disk).** `_revision_layout_cache` in
`embeddings/layout.py` is an `OrderedDict` bounded by 64 entries and a 160 MiB
estimated-bytes budget; misses read the persisted `layout_cache` table
(`get_layout`/`put_layout`, capped at 64 rows and 128 MiB serialized) — enough
for the 9-lens pre-bake in 2-D and 3-D plus recent view variants without a
prefetch sweep evicting the layout the user just opened. Stored path
lists are zlib+base64 compressed (`zlib:` prefix; legacy raw-JSON rows still
read), so repeated path lists no longer dwarf the float32 coordinate blobs. Key is `layout_revision` —
deterministic SHA-256 from `compute_layout_revision()` over sorted eligible paths,
configured gauge scope, sources, effective weights, recipe/budget deviations, cache
version constants, and an optional-coverage digest
(`services.layout_revision_for_status.optional_coverage_digest`): SHA-256 of a per-source
presence bitmask over eligible tracks for each nonzero-weight optional source in the
lens's source set (for `genre_full`: `maest_layer7`, `mert_l19`, `mert_l23`; omitted when
none). Status, route and prefetch all call `layout_revision_for_projection`; the key is
content-addressed and stable across restarts.

**Coverage/revision reads are presence-only.** `batch_fetch_maps` returns
`{fingerprint: True}` from `FeatureCache.presence()` (one query, boolean column per
source) instead of decoding blobs; only `_gather_composite_vecs` reads vectors, via
`_fetch_source_map`. `presence()` is memoised in-process keyed on write epoch + source
versions + fingerprint-set digest.

**Cache plumbing.** SQLite `synchronous=NORMAL`, batched `put_many` (one transaction per
batch; write epoch and `presence()` memo advance once per batch). Library infos prefetch
`TrackCache` in 500-path chunks so the 4,000-entry LRU does not evict the start; concurrent
reads of the same `(path, mtime)` share one `_cached_read_all` future.
`library_mtime_signature` is TTL-memoised and invalidated on watcher/folder changes, shared
by status/projection/generate/problems (search and route fan-outs resolve their track-info
lists through the same signature-keyed cache; the shared fallback helper lives in
`services/track_infos.py`). `_gather_composite_vecs`
skips zero-weight optional sources. `get_all` is bounded by the LRU byte budget
(`LIBRARY_MEMORY_BYTES` = 384 MiB, `LIBRARY_MEMORY_ENTRIES`); `layout.py` reads
`supervised_version` once per gather and its prepared source-row LRU is byte-bounded
(`_SOURCE_ROW_CACHE_BYTES_MAX` = 256 MiB).

**Request fits run off the request thread.** The HTTP projection route submits the fit and
Nyström placement to the shared `state.thread_pool` and awaits the future, so the Flask
request thread only orchestrates. A `dims=3` request holds one lazily acquired
`user_projection()` slot across its 2-D reference + 3-D fit (`projection_slot()`), preventing
a background prefetch from interleaving between them while still letting fully cached pairs
short-circuit before the slot; background lens prefetch uses the separate prefetch slot.

**Client-side (`_layoutCache`).** Maps `_projectionQueryString()` → `{ revision,
positions }`, cap 8 LRU; before fetching it compares the cached `revision` with the
server's current `layout_revision` and applies cached positions on match (A→B→A is free).

**openTSNE fit cache.** `_tsne_fit_cache` holds up to `_OPENTSNE_FIT_CACHE_MAX = 8` fits
keyed by vector config (not track set), with disk tier `tsne_fit_cache` below the revision
LRU: track additions change the revision, LRU misses, and the fit cache turns it into a
`transform` of new rows. Revision = "same exact view?", fit config = "same vector space?".
Both keys carry `PROJECTION_RECIPE_VERSION`; guarded by `_fit_cache_lock` and written only
for cached fits, so Jacobian perturbation fits never evict/persist the live fit. Both
caches invalidate on new embeddings (server: new revision; client:
`invalidateLayoutCache()` on SSE `done`).

**Deterministic ordering:** `_build_track_infos` sorts `infos` by path after the
`as_completed` gather loop — nondeterministic order would produce different composite keys,
t-SNE row ordering/layouts and revision misses. New code building track info lists must
maintain this sort invariant.

---

## Semantic weighting (context-aware projection)

Before projection the space can be **re-weighted** so directions reflecting folder
organisation and tag names get higher contrast.

| Source | Method | Rationale |
|--------|--------|-----------|
| Folders | Hierarchical centroid decomposition from track embeddings | Folders are manual curation — their tracks ARE the ground truth |
| Tags | AllMusicCaps text embedding of tag names (legacy `clap` column) | Tags are labels, not track collections |

**Hierarchical centroid decomposition** (`_build_folder_directions` in
`embeddings/semantic_weighting.py`): for each folder node the direction is
`centroid(all tracks under node) − centroid(all tracks under parent)`. The parent
centroid is the weighted mean of its children's centroids, so subtracting it strips the
shared component among siblings. Broad genre distinctions live shallow, microgenre
detail deeper. **Depth-increasing boost:** deeper levels get more weight
(`boost × depth_boost^(depth−1)`, production `boost = 2.4`, `depth_boost = 3.0`)
because broad axes are already separated in AllMusicCaps space while fine sibling
distinctions collapse; 2.4 is 40 % of the former 6.0 default, helper defaults
(3.0/1.5) remain for frozen eval/benchmark paths. Folders with fewer than 2 embedded
tracks fall back to AllMusicCaps text embedding of the leaf name.

**Flow:**
1. Frontend collects `model.contextTags` and `model.contextFolders` (unique full paths).
2. Sent as `context_tags` / `context_folders` on `GET /api/embeddings/projection`
   (legacy alias `/api/embeddings/umap`).
3. `_build_folder_directions()` infers the hierarchy from leaf paths, computes centroids
   per node (including descendants), derives one normalised contrast direction per node
   (intermediate parents inferred automatically).
4. `_build_semantic_basis()` combines folder directions, text fallbacks and tag
   directions into the low-rank basis `T_n` with weights `w`;
   `_apply_low_rank_semantic_weight()` applies `X_out = X @ (I + T_n^T diag(w) T_n)`.

Weighting is transparent — no context → raw embeddings unmodified. The text encoder is
the AllMusicCaps text tower behind the legacy `clap` column.

**Rank-deficient blocks and `gesdd`.** Nearly collinear folder tracks give a finite but
rank-deficient PCA block; `np.linalg.svd` (LAPACK `gesdd`) can raise *"SVD did not
converge"* and 500 the request. All SVDs in layout/clustering use
`embeddings/linalg_utils.svd_singular`, which retries with scipy's `gesvd` driver; the
folder PC helper also skips non-finite blocks outright.

**Basis solver modes.** `folder_basis_mode`: `centroids` is production
(`FROZEN_FOLDER_BASIS_MODE`, hierarchical contrast directions only, no within-folder PC
SVD), `full` is the legacy exact-SVD basis kept for frozen eval/benchmark paths,
`approx` solves the same PCs from a seeded sklearn randomized SVD. Non-default modes are
namespaced into the semantic-basis cache key and never exposed by HTTP; full keys,
results and basis version are unchanged, so a cached full basis cannot alias a centroid
one.

**Model-free folder directions.** Data-driven contrasts don't need AllMusicCaps. Without
an AllMusicCaps column or tags, `prepare_projection_input` applies them even if the text
tower has not loaded, so a cold `genre_full` map (weight 0) is not silently unweighted. A
positive AllMusicCaps column or explicit tags still require the model.

---

## Weak supervision (folder-supervised projection head)

`backend/embeddings/supervised.py` trains a small MLP over **cached** vectors and
exposes its 128-D output as a source block (`supervised`). Training reads only
`FeatureCache`; no encoder is re-run.

- **Labels:** leaf folder is a class; folders with fewer than `MIN_FOLDER_LABEL_SIZE`
  (8) tracks are noise/unlabelled; classes sorted.
- **Input recipe is stateless:** per-source blocks L2-normalised per row and scaled by
  `sqrt(weight)` (`SUPERVISED_INPUT_WEIGHTS`), **no column standardisation** (set-dependent
  statistics would drift as tracks are added). The head's own output is excluded from its
  input. The recipe consumes every genre-relevant production block — `maest_logits`,
  `maest`, `maest_layer7`, `mert_l19`, `mert_l23`, `rhythm`, `clap` — gathered through the
  same genre_full path as the Genre lens; layer-7/MERT are included only when their server
  stages are enabled, and the head records the subset it actually used in
  `input_sources`/`input_weights` so it stays projectable across recipe changes.
- **Loss:** SupCon with class-balanced batches plus hard-negative repulsion; positives
  are same-folder rows in a batch; early stopping on a per-class validation split.
- **Excerpts refine supervision** (`maest_excerpts`): hard-negative mining over excerpt
  centroids (or pooled MAEST when absent — same 768-D space) pushes hardest cross-folder
  pairs apart; loss weight decays with intra-track excerpt dispersion (disagreeing
  excerpts = noisy single-label example).
- **Training is CPU-only** (seconds): GPU paths serialise on
  `allmusiccaps.inference_lock`, and training holding it would stall embedding
  generation.
- **Run id is the cache version:** a retrain rewrites `supervised` rows in place under
  `version = run_id` (monotonic counter in the head sidecar and `feature_meta`).
  Layout/cluster revisions include it; openTSNE fit and composite caches include it via
  `_source_versions_token`. The run id is read once per gather and drives composite/row
  keys and the versions token.
- **Triggers:** library-wide singleton (`"library"` dedupe key), manually (*Train* in
  the *Folder head* section) or automatically once after the first MAEST drain while no
  head exists. New tracks get projected through the current head at the top of every
  cluster pass (cheap matmul). A retrain is explicit — folder reorganisation is invisible
  to the watcher.
- **Training scope:** `POST /api/supervised/train` takes optional `folders` (root id or
  subtree); only tracks under them become labelled examples, but the trained head is
  applied to the whole library in the same run (outside-selection labels stay `-1`).
  Empty trains on every root; recorded in head meta (`train_folders`).
- **Projection/fan-out reproduce the head:** both gather and assemble inputs from the
  installed head's recorded `input_sources`/`input_weights`, not the current default
  recipe. New tracks are projected only once every recorded input source is cached, so a
  half-analysed track is never placed from zero-filled blocks.

**Changed input space requires a retrain; stale heads are refused.**
`project_supervised_missing` refuses to project new tracks when the head's recorded
`source_versions` differ from current encoder versions via
`supervised.bundle_version_mismatches` (logs the mismatch, returns 0) — e.g. a head
trained on CLAP v5 is skipped after the AllMusicCaps v6 backfill until retrained. It
likewise refuses when gathered `input_sources`/`in_dim` mismatch the head meta. Any
`FROZEN_SOURCES` change needs one manual retrain before new tracks get supervised rows.

### Head bundles: export, import, compare, fan-out

The head is a **portable artifact**: training stores per-folder **centroids** in the
128-D space (`compute_centroids`) for nearest-centroid assignment (`predict_folders`).

- **Export** (`GET /api/supervised/export`): versioned self-describing bundle
  (`HEAD_BUNDLE_FORMAT`) with weights, meta sidecar, centroids.
- **Import** (`POST /api/supervised/import`): installs under a **fresh local run id** (the
  cache version for every `supervised` row). A bundle whose `source_versions` differ from
  running encoders is **refused** with 409 and `source_mismatches`; retry with `force=1`
  after acceptance.
- **Compare** (`POST /api/supervised/compare`): centroid-cosine per shared folder; reports
  `compatible: false` when `in_dim`, `input_sources` or `source_versions` differ.
- **Fan-out** (`POST /api/supervised/fanout`): nearest-centroid prediction and moves into
  subfolders of the target. Class names are virtual paths including the *training* root
  id; `folder_subpath` strips the first component, a root class maps to the target root
  and is skipped. Dry-run by default (`apply` moves files); collisions get a ` (n)` suffix.
- **Match floor:** training stores a per-class floor (`compute_match_thresholds`), the 5th
  percentile (`DEFAULT_MATCH_PERCENTILE`) of that class's training rows' cosine to its
  centroid, plus a compact per-class quantile grid (`class_match_quantiles`,
  `compute_match_quantiles` over `MATCH_PERCENTILE_GRID` = 0…100). A track moves only
  when winning similarity clears its class floor; else `unmatched` and left in place (old
  heads without floors match everything). `POST /api/supervised/fanout` accepts an optional
  `match_percentile` (0–100, validated with `opt_float`); the server re-derives the floors
  from the stored quantiles (`thresholds_for_quantiles`) without retraining. Omitting it
  keeps the trained floor (backwards compatible); old heads without quantiles accept only
  their stored percentile (`match_percentile`) and otherwise return a retrain error. The
  response echoes the effective `match_percentile`; the imprint dialog's **Match floor**
  slider previews the matched/unmatched counts by re-planning on change.
- **Predictions** (`GET /api/supervised/predictions`): nearest learned folder per track +
  floor-clearing subset from cached `supervised` rows (no projection/encoder work); drives
  *Predicted folder* colour mode (`model.colorMode === "head"`), with *Confident only* /
  *All nearest* select. The payload is cached on the analysis deps keyed on head run id +
  library-root filter + track-set token (paths/fingerprints) + feature-cache write epoch, and
  the route reuses the status cache's library walk, so repeats do not re-decode every row.
- **Unmatched by genre:** with *Sort unmatched into Generic/…* on, a track clearing no
  floor is filed as `Generic/<Genre>/<Style>` from its top Discogs label (MAEST's 519
  `Genre---Style` logits; `generic_subpath` mirrors taxonomy depth and sanitises; no-op if
  labels unavailable).
- **Journal + undo:** each move is written to `fanout_journal` (source, target, batch id)
  *before* moving; `POST /api/supervised/fanout/undo` restores the layout, records the
  *actual* target (including ` (n)` suffix), works once per batch. With `recursive`, nested
  files are gathered below the target root and each track's pre-move relative folder is
  kept in `origin_folders` (fingerprint-keyed); `apply` sweeps emptied subdirectories
  deepest-first within the root.
- **Imprint** registers an external folder as an **ephemeral root** and analyses its
  tracks for exactly the head's enabled input sources (recorded `input_sources` ∩ current
  server stages, or `SUPERVISED_INPUT_SOURCES` before a head exists), then runs
  ordinary fan-out against it. Endpoints: `imprint/analyze` (register + queue),
  `imprint/status`, `imprint/finish` (remove root), `imprint/temp_roots`,
  `imprint/discard`. Persisted in `roots.json` (`temp_roots`) for restart recovery, marked
  **external**; a target containing an existing library root is refused.

### Weight-aware preview: smooth landmark extension + ADR

A slider drag can't re-project without a full t-SNE refit, so
`compute_projection(..., with_jacobian=True)` returns a first-order finite-difference
Jacobian `d(position)/d(weight)` around current weights (`_weight_jacobian`: one
projection per source). The *Source weights* panel fetches it once per weight vector on
open and applies it linearly while dragging; the full re-cluster + refit runs on
**Apply**, base layout drawn first so the Jacobian's S+1 fits never contend.
Perturbation fits are uncached (`cache_fit=False`) so one-off configs don't evict the
live fit. `compute_projection` reports phases (`on_progress`): base layout first, then
per-source Jacobian, streamed as `layout_progress`. Valid only for small drag deltas
(sign/direction right, magnitude first-order); a source at weight 0 has no derivative.

**Why refit finite difference is not a derivative (measured).** t-SNE is non-convex with
data-dependent init, so a small weight change lands in a *different local optimum*: on
synthetic data refit-FD had `cos ≈ −0.17` with a step, PCA's own Jacobian `cos ≈
0.9998`. Refit-FD pins dots to the [0,1] corners.

**Smooth landmark extension.** `backend/embeddings/landmark_projection.py` is a *fixed,
smooth* function of the weights, differentiated in closed form. Landmarks `l` are actual
tracks; with unweighted per-source blocks `u_ls` and cached squared distances
`Delta_ils = ||u_is − u_ls||^2`:

```
D2_il(w) = sum_s w_s Delta_ils        (the same additive metric)
a_il(w)  = softmax_l(−D2_il(w) / tau) (normalised affinities)
g_i(w)   = sum_l a_il(w) c_l          (landmark coordinates)
dg_i/dw_s = −(1/tau) sum_l a_il Delta_ils (c_l − g_i)
```

- `c_l` is fitted once at `w0` against the base t-SNE layout (ridge least squares) and
  cached per `layout_revision` in `landmark_model_for`; refitting per drag would recompute
  a fitted quantity. The chart is persisted beyond the layout LRU so eviction cannot
  change an "identical" request.
- The derivative is **exact for this nonlinear `g`** and avoids differentiating
  `sqrt(w_s)` (squared distances are affine in `w`); verified against central
  differences (relative error < 1e-3).
- Preview is residual form `y~_i(w) = y_i^0 + g_i(w) − g_i(w0)`, exact at `w = w0`;
  frontend `y^0 + J dw` is its first-order truncation.
- **Gauge component projected out** of each source's Jacobian (`_remove_gauge`): fit
  `J_i ≈ α_k + β·(y_i^0 − centroid)` (one intercept per axis plus a shared uniform zoom,
  no rotation), keep the residual. A Jacobian that only offsets/scales the map carries no
  shape information and reads as "nothing happened"; only shape change is returned.
  Applies to 2-D and 3-D.
- Frontend **anchors every preview state on the base cloud's bounds per axis**, so zero
  delta is the identity and preview cannot drift/zoom/stretch on the first drag. Mirrors
  the backend display policy; does not preserve raw embedding distances or exact
  unnormalised shape.
- Cost `O(N*M*S)` after the `Delta` cache (128 landmarks: ~51 MB at 20k tracks). The
  route uses it for `?jacobian=1` and falls back to refit-FD when the 2-D chart cannot
  be fit; the 3-D fallback returns the exact base with an empty Jacobian (frontend
  reports preview unavailable and holds the baseline until release) to avoid S+1 full
  3-D fits. Fit-scope splitting only keeps externals placed when at least two library
  tracks exist to define the chart; with fewer, the visible tracks fit together so
  externals remain in the chart and its Jacobian.

**ADR — why the additive-metric kernel/landmark extension over neural weight-conditioned
encoders, Parametric UMAP or t-SNE distillation.** The landmark extension recomputes
affinities from the *new weighted metric on both sides* with a closed-form, cheap, exact
Jacobian requiring no training pipeline or new model dependency. Rejected alternatives:

- **Neural weight-conditioned encoders** (ParamRepulsor / weight-conditioned Parametric
  UMAP / t-SNE-distilled encoder): require training across weight settings and a new
  model/Training surface; quality on this music feature space is unvalidated, and
  differentiability alone does not establish that movement preserves newly requested
  neighbourhoods.
- **Parametric UMAP / parametric t-SNE distillation**: supervise at a single weight
  setting unless trained across weights; adds training/complexity for an unestablished
  fidelity gain.
- **Implicit differentiation of t-SNE**: conditioning and branch-stability risk from the
  non-convex data-dependent local optimum; research-grade implementation.
- **Refit-FD**: not a derivative (independent refit switches solutions).
- **Ordinary `.transform()` on a fixed estimator**: compares new weighted vectors against
  **old-weight reference vectors** (a different metric).
- **Anchor-free canonical gauge / axis flip-swap**: rejected gauge alternatives (see
  *Lens gauge*).

Known limits: frozen reference geometry cannot reorganise itself to match a radically
different metric (insertion and chart rebuilding stay different operations); `sqrt(w)` is
singular at zero (avoided by the affine squared-distance parameterisation; a source at 0
has no derivative); gauge removal leaves only shape change; 2-D fidelity across the
weight range is empirical. References (Nyström/kernel derivation, ParamRepulsor,
Parametric UMAP, implicit differentiation) live in the code/docstrings.

---

## Analysis pipeline: durable job queue

All expensive analysis runs through a **durable SQLite-backed job queue**
(`backend/jobs/`):

| Old behaviour | Queue behaviour |
|---|---|
| Progress in RAM — restart lost it | State is SQL rows; restart resumes |
| One global `running` flag; concurrent requests dropped | Per-job leases; work never silently discarded |
| Crash left `running = True` forever | Expired leases reclaimed to `pending` |
| Duplicate triggers queued duplicate work | `(kind, dedupe_key)` UNIQUE — enqueue idempotent |
| Transient decode error lost the track | Retry budget (`max_attempts`, default 3) |
| Hand-maintained counters could drift | `stats()` aggregates the table |

`stats()` / `stats_by_kind()` / `failed_keys_by_kind()` are memoised per queue epoch with
1 s TTL (`_STATS_MEMO_TTL`): the epoch only advances for this process's mutations, the
TTL caps staleness when another process writes the queue.

**Lease lifecycle.** Workers heartbeat while running (every `min(30 s, lease/3)`).
`complete`/`fail`/`renew` are guarded by `state='running'` and `lease_owner`, so an
expired worker cannot clobber the new owner. Startup calls `reclaim_all_running()` (one
server owns `jobs.db`), interrupting every `running` row from a previous process even if
its lease hasn't expired. The shared reclaimer only calls `reclaim_expired()` while a
local worker is busy (or a batch failed while settling), since one server owns `jobs.db`
and startup already recovered prior-process rows; an idle pool performs no query at all.
When it does run, `reclaim_expired()` takes a read-only pre-check for an expired running
lease before `BEGIN IMMEDIATE` (the UPDATE still re-checks under the lock). The same
pre-check covers `claim`, `retry_failed`, `purge_done`, and `drop_kind` when their
WHERE clause matches no rows. Reviving
a terminal row refreshes its payload, so a re-enqueued singleton (e.g. `supervise` with
different folders) doesn't run stale.

**Library-wide work waits for its inputs.** A per-track drain queues `cluster` only once
every clustering input kind (`features`, `maest`, `mert`, `clap`) is idle
(`should_enqueue_cluster`); first automatic `supervise` waits for `features`, `maest`,
`clap` (`should_enqueue_supervised`). Metadata-only `structure` drains don't trigger
clustering. Path-set changes queue a re-cluster even with no re-analysis. Enqueue
filtering uses `FeatureCache.presence()` rather than decoding blobs.

**One status picture.** `backend/services/status_payload.py` owns model readiness and
progress reduction; `/api/jobs/*` and `/api/embeddings/*` read it. `/api/jobs/stream`'s
initial `snapshot` carries models and clusters; the frontend folds worker `stats` events
in place instead of re-fetching after every batch. The coverage cache key includes the
queue epoch so a terminal failure while idle invalidates.

### Job kinds (pipeline order)

```
scan      → ID3 metadata + Chromaprint fingerprint   (CPU, batch max(8, 3×slots))
features  → classical 6-D + rhythm 14-D          (CPU, N processes, batch = 6×N)
structure → intro/drop/break timestamps          (CPU, N threads, batch = 3×N)
maest     → MAEST embedding + 519 logits + layer-7 + excerpts (GPU, batch 4, gated on model)
mert      → MERT all hidden layers + excerpt stack (GPU, batch 4, gated on model)
clap      → AllMusicCaps audio embedding          (GPU, batch 8, gated on model)
supervise → folder-supervised projection head    (CPU, singleton, whole-library)
cluster   → kNN graph + multi-resolution Leiden  (whole-library singleton)
layout    → warm each lens/view projection      (CPU/GPU, one job per view)
```

Names live in `backend/jobs/kinds.py` (`KIND_SCAN`, `KIND_FEATURES`, `KIND_STRUCTURE`,
`KIND_MAEST`, `KIND_MERT`, `KIND_CLAP`, `KIND_SUPERVISED`, `KIND_CLUSTER`,
`KIND_LAYOUT`) so enqueuers, workers and routes cannot drift. `mert` is its own
kind/worker (never a MAEST-stage flag), wired only when `genre_full_enabled && !--no-mert
&& trusted`; `clap` sits after `maest` so the primary genre signal lands first and the
map renders while the backfill continues. Startup loaders (AllMusicCaps under legacy
`clap`) prefer the local cached snapshot and move weights to the accelerator under
`inference_lock`. MERT rebuilds rotary frequencies from config at load and checks them
before dispatch; production captures all 24 hidden layers with scoped hooks
(`output_hidden_states=False`) through the final block and pools each layer on-device per
homogeneous length subgroup (masked mean in torch inside `_extract_layers`, only pooled
`(B, 1024)` copied to CPU under `inference_lock`). `MERT_VERSION` history: 1 → 2 changed
accumulation order; v3 float16; v4 rotary fix; v5 six probe layers; v6 all 24 hidden
layers; v7 per-excerpt stack `mert_excerpts` (float16 `(n_excerpts, 24, 1024)` in
`MERT_LAYER_BLOCKS` order). Pooled per-layer vectors are the arithmetic mean over
excerpts. Startup skips the bootstrap cluster when a version purge is about to backfill
(the drain hook clusters once), and when there are no MAEST rows.

**Layouts are pre-warmed behind the scenes.** Each lens has its own `layout_revision`, so
the first switch would otherwise wait for a fit.

- Once `cluster` drains (last consumer of cached vectors), the queue enqueues one
  low-priority default-2-D `layout` job per lens. `PROJECTION_LENSES`
  (`projection_config.py`, in step with `frontend/src/lib/lenses.ts`) holds 8 lenses:
  `combined`, `maest`, `timbre` (`mert_l14`, legacy id `clap`), `rhythm` (`mert_l21`),
  `mood` (`mert_l16`), `harmony` (`mert_l4`), `tagging` (`mert_l22`), `supervised`.
  `genre_full` is warmed first only when `genre_full_enabled` (kept outside
  `PROJECTION_LENSES` as `GENRE_FULL_LENS`). Order rationale: combined, MAEST genre pair,
  musical mappings, supervised.
- At startup, `prebake_layouts` queues the default 2-D view for **every built-in
  lens per library** at lower priority (400) instead of waiting for the first map
  to be opened. The layout worker gates on persisted openTSNE fits having loaded,
  the AllMusicCaps text tower being ready or failed (so semantic folder weighting
  is not skipped while the layout gets cached), and no outstanding per-track
  analysis.
- Serving a full projection request asks the queue to warm **every other built-in lens
  for that view** — `dims=2|3`, fit scope, external flag, iteration budget, tuning and
  the request's custom source weights (`weights_lens` names the one lens they apply
  to) — so switching views is a cache hit. Variant jobs use dedupe keys
  (`lens|d3|ext|n100|e100|w=…`), carry route options, and mirror the route's 3-D
  head-on reference and fit-scope split; terminal jobs are revived on new revisions.
  A view-request enqueue at priority 300 also raises a pending startup pre-bake job
  for the same key, so the map the user just opened is next.

Each job calls the same `compute_lens_projection` service as the HTTP route, computes the
same `layout_revision` and populates the revision cache; a cached revision is a no-op.
The status bar shows **Preparing views**.

**User projection preempts prefetch.** `services/projection_priority.py` serialises
projection fits and lets a waiting user request run before further prefetch starts: the
prefetch yields when a user request is active/waiting, and a user request waits at most
the one in-flight fit. That in-flight fit is never aborted, so its result and fitted
embedding stay in the caches and a later prefetch reuses them — preemption happens
between lenses, so no completed progress is thrown away. Route calls
`compute_lens_projection(..., user=True)`; prefetch passes `user=False`. The prefetch worker runs without waiting for the vector/supervision/
cluster tail; a cluster result with <2 tracks does not enqueue prefetches. The live PCA
preview skips semantic weighting (`prepare_projection_input(apply_semantic=False)` for
`method="pca"`), staying instant and never blocking on the AllMusicCaps text lock.

**Layout phase correlated with its request.** `layout_progress` echoes the request query;
the client ignores phases for other requests. The canvas pill shows the *target* lens plus
elapsed time; `layout` prefetch is background (status bar reports it, canvas hides it).

**Progress per job and phase.** Per-track jobs emit `progress` on `/api/jobs/stream`;
singletons emit `stage_progress` phases — `supervise`: `gather`, `mining`,
`training (epoch i/N)`, `projecting`; `cluster`: `vectors`, `pca`, `graph`,
`leiden (i/N)`; `layout`: `layout <lens>`. Latest phase echoes in `/api/jobs/status`
(`kind.stage`). The frontend reduces the snapshot to one summary (overall `finished/total`
+ running stage) in `frontend/src/lib/pipeline.ts`, shown in status bar and on canvas.

**Batch sizing and scan parallelism.** `features` claims ~6 waves (`6 × workers`) and
`structure` ~3 waves per batch so pools stay fed across completion tails. `scan` claims
`TRACKSPACE_SCAN_BATCH` (default `max(8, fpcalc_slots × 3)`) and runs its batch across a
thread pool sized to `fpcalc_slots()` (fpcalc releases the GIL). Handlers
batch-presence claimed tracks in one `presence()` query and analyse identical fingerprints
once per batch. The watcher enqueues new files through a bounded ingest thread pool
(4 workers; settle wait + read/fingerprint) and coalesces new-file enqueues into one batch
(`priority 0`, fresh drops jump ahead of backfill); move/delete hooks invalidate the
library signature and re-queue clustering.

**`features` parallelises across processes, not threads.** `features_worker.py` is the
pool child; the parent keeps cache writes and warning relay. madmom's BLSTM is GIL-bound
(threads convoy; a process pool scales near-linearly). `TRACKSPACE_FEATURES_WORKERS`
sets the process count (default `min(6, max(2, cpu_budget // 4))`). CPU-derived defaults
for both `features` and `structure` come from `os.cpu_count()` (or
`TRACKSPACE_CPU_BUDGET`), and explicit stage env vars win. The pool uses `spawn` (the
parent is multi-threaded; forking would hand children held locks). `_DECODE_LOCK` is
per-process, and madmom processors are per-thread per process (`embeddings/madmom_tempo.py`)
because the BLSTM carries hidden state across frames; `warm()` pins
`OMP/OPENBLAS/MKL/NUMEXPR/VECLIB` threads to 1 before importing numpy/librosa/madmom
in each child (avoiding N× native thread oversubscription), then builds each child's
processors on start.

### Open design: model-window scheduler + progressive draft map

Next optimization workstream (unbuilt; measured candidates only): cut
time-to-first-useful-analysis and keep the map usable progressively while analysis drains
— no new encoders, no risky concurrency. Current state: one worker thread per job kind (9
kinds); batch sizes scan = `max(8, 3 × fpcalc_slots)`; features = `6 × features_workers`;
structure = `3 × structure_workers`; MAEST batch 4 (`max_batch=12` excerpts); AllMusicCaps batch 8
(`max_batch=24` segments); supervise/cluster/layout singleton. Models load once and warm.
MAEST is the per-track bottleneck. A partial map already renders (MAEST pair required,
optional sources zero-fill, frontend gates on MAEST only, SSE streams progress), and an
existing map now streams newly eligible tracks as throttled draft layouts (see *Streaming
draft layouts during analysis* above) rather than waiting for the drain. A drained
per-track stage still triggers the final re-cluster then layout prefetch — measure the
first-draft latency and drain delay first.

**Gate: baseline harness first.** No scheduler/batching change without numbers:
full-throughput + per-stage breakdown; first-10/100 time to MAEST-ready/draft/final;
queue wait, GPU-lock wait, decode/infer/cache-write, warm-up, peak RSS/GPU, fairness and
p50/p95 latency; freeze the cache (cold/warm) and artifact versions for comparability.

**Model-centric scheduler.** A homogeneous batch scheduler reserves **one shared
accelerator slot across all model kinds** (MAEST, AllMusicCaps, MERT) with sequential time
windows and priority/fairness — selection order phase 1: MAEST, then AllMusicCaps/MERT —
so no model drains while leaving the library unresponsive. Interactive queries win via
the existing priority path. **Same-GPU parallel inference across models is NOT a default**;
the one slot stays sequential until proven safe. Encoder batches are one forward over the
whole excerpt (no LLM-style token-level continuous batching; vary-length windows can be
length-bucketed into bounded batches). CUDA streams / same-model multi-worker are a
possible future experiment only to prove parity, thread-safety, memory and fairness with a
single owner. No promised improvement — the harness decides; user ordering is a
scheduling benefit (GPU locality/priority), not a swap-cost claim.

**Fixed microbatch + bounded decode prefetch (not built).** Keep the current microbatch
(MAEST 4 → ≤12 excerpts; AllMusicCaps 8 → ≤24 segments), decode ahead on CPU bounded by a
**byte semaphore** (backpressure). No concurrent GPU threads; single `inference_lock`.

**Progressive draft refinement** (streaming placement is built, see *Streaming draft
layouts during analysis*). Remaining: add per-track source-level partial/final coverage,
select a usable provisional MAEST recipe + version, and let incremental MERT results
upgrade **without forcing missing zeros**; normalize weight availability / mark coverage
and use the existing policy for production decisions. Measure first-draft latency and
drain-triggered cluster/layout delay first.

**Acceptance, risks, constraints.** Acceptance: measured throughput/first-draft gain over
baseline; no SIGBUS/regression; interactive queries never starved; memory bounded by the
semaphore; draft responsive while MAEST/AllMusicCaps drain; no concurrent GPU dispatch;
single `inference_lock`. Risks: prefetch buffer bloat (byte semaphore); starvation
(priority path); shared slot serialises model stages (gain depends on harness); assuming
the first draft is already fast (gated by drain cluster/layout). Constraints: single
`inference_lock`; one shared accelerator slot (sequential across model kinds); no
concurrent GPU threads/same-model multi-worker until safe with one owner; no per-track
model reload; user ordering = scheduling only; byte-bounded backpressure. Rollback:
env-gated scheduler/batching, frozen-cache harness, single-lock invariant.
Files: `backend/jobs/queue.py`, `backend/jobs/worker.py`, `backend/app.py`,
`backend/services/analysis_pipeline.py`, `backend/embeddings/maest.py`,
`backend/embeddings/allmusiccaps.py`, `backend/decode_stderr.py`,
`backend/services/projection_priority.py`, `frontend/src/coordinators/embedding-coordinator.ts`,
the SSE handler, `frontend/src/lib/pipeline.ts`.

### Per-stage throughput

`tests/profile_pipeline.py` drives the real handlers through the durable queue over a
deterministic sample and reports s/track and tracks/min per stage. It shares one cache
across stages of a repeat (so `supervise`/`cluster` see rows) and rebuilds it per repeat,
while the features pool and models survive. Run on an **idle machine**:

```sh
.venv/bin/python tests/profile_pipeline.py --root /path/to/music --sample 64 --repeat 3
```

Historical measurements (old AllMusicCaps-v5 pipeline, no MERT) are **not current**
numbers; re-profile to compare. Two conclusions hold:

- **Decode is cheap.** A 15 s / 48 kHz segment decodes in ~14 ms and a whole 6-minute
  track at 2205 Hz in ~300–450 ms; `_DECODE_LOCK` contention is not a material fraction
  of any stage. The probe/duration dedup removes discarded probe decodes and repeated
  duration probes. The lock's cost is the SIGBUS it prevents, not throughput.
- **MAEST is the per-track bottleneck.** Its transformer forward, not decode, dominates
  end-to-end time; batch size is the remaining lever; `inference_mode()` is neutral and
  `torch.compile` is a measured MPS regression (*MAEST model management*).

### Rules when adding a stage

1. **Never raise for one bad track.** Return `JobResult.failure(...)`; rest of batch still
   commits and the queue owns retry.
2. **`retry=False` for permanent errors** (missing file, unsupported codec) so a dead
   track doesn't consume three attempts *and* three model runs.
3. **Batch only at the GPU boundary.** MAEST, MERT and AllMusicCaps batch across tracks.
   The CPU `features` stage claims a batch only to keep its process pool fed.
4. **Filter against the cache before enqueueing**, so the queue reflects *outstanding*
   work and progress numbers stay meaningful.
5. **Gate on model readiness** with `JobWorker(gate=...)` rather than failing jobs while a
   model loads.
6. **Library-wide work uses one dedupe key** (`"library"` for clustering) so event bursts
   collapse into at most one pending re-run.
7. **A `--no-*` flag must also skip its enqueue**, not just eager loading: a stage whose
   model never loads would leave jobs pending forever (`clap_enabled`, `maest_enabled`,
   `genre_full_enabled`/`mert_enabled` gates on `enqueue_library_work`). Flags:
   `--no-maest`, `--no-clap`, `--no-mert`, `--no-genre-full`.
8. **Revive `done` rows on automatic enqueues, `failed` rows only on explicit retries.**
   A version bump blanks stale cache rows while the queue calls the work `done`, so the
   backfill must revive those rows. A *failed* row is a broken file: reviving it on every
   keep-warm enqueue retries it forever. Only explicit retriggers (a stage, a track,
   `force`) and the startup version-purge backfill set `requeue_failed`.

**Terminal failures are not pending work.** Coverage reports `pending = fingerprinted −
analysed − terminally-failed` (per source, deduped by fingerprint), plus
`library_pending` restricted to library roots. The "analysis ready" gate keys on
`library_pending` for the lens's required sources: a permanently broken or external
track counted as pending would keep the gate closed and strand the frontend on the PCA
preview even though the default map fits library roots only. The broken-files panel
lists unreadable and terminally failed tracks.

All `--no-*` flags skip eager model loading and their enqueues. Flask runs with
`use_reloader=False` (the reloader would fork a second set of workers competing for the
queue).

---

## Microgenre clustering

Pipeline (`backend/embeddings/clustering.py`):

```
per-source blocks
   ↓  frozen source transform (plain L2 fallback), missing rows zero, scale by sqrt(weight)
weighted matrix
   ↓  PCA → ≤128 dims
reduced
   ↓  cosine kNN (k=20), bridged into one connected component
graph
   ↓  Leiden at 6 resolutions
multi-resolution cluster hierarchy
```

`CLUSTERING_VERSION = 4` is part of the clustering revision and invalidates cached runs
when bumped; the revision also carries the resolved source-transform tokens and (when
`features` has nonzero weight) the features blend/mask recipe token. The `genre_full` clustering recipe mirrors the projection recipe
(`CLUSTER_GENRE_FULL_WEIGHTS` aliases `GENRE_FULL_RECIPE_WEIGHTS`): MAEST logits .40 /
maest .20 / maest_layer7 .25 / mert_l19 .075 / mert_l23 .075, rhythm/clap/supervised
zero. MERT layer gathering is available, and the legacy `clap` block is AllMusicCaps over
those columns.

**Scope: library roots only + nearest-cluster assignment for externals.** Clustering
fits the same track scope as the default 2-D layout and the supervised head's labels:
the configured **library** roots. External roots are still scanned, embedded and
projected (Nyström-placed onto the library chart by default), and they do not enter the
weighted matrix, kNN graph or Leiden fit. After the fit, each external track with
MAEST + logits rows is built in the same weighted space, projected through the
library PCA fit, and assigned to the nearest library cluster centroid (Euclidean) at
every resolution. Cluster names, sizes, centroids and the tree remain library-only;
`/api/clusters` merges the external paths and their nearest-cluster labels into
`paths` / `level_labels` so colour, tooltip and bloom work unchanged. Externals
without MAEST data (or with unusable blocks) stay unclustered and the UI falls back
to folder colour as before. App wiring: `_clustering_track_infos` and
`_clustering_external_track_infos` in `backend/app.py` share the prefetch cache
(`include_external=False` / external-root slice of `include_external=True`).

**When it runs.** Re-cluster is queued whenever a per-track stage drains
(`_after_cluster_inputs_changed`, dirty-tracked per library), on
`POST /api/clusters/rebuild`, **once at startup per library** (`app.main`), and
automatically when `GET /api/clusters` finds no result — a restart with an analysed
library never strands the UI on "No clusters yet". Only a purge of a clustering input
(MAEST/CLAP/features/rhythm/supervised) defers startup clustering to the backfill
drains; a purge of metadata (e.g. `structure`) never blocks it. The per-library dedupe
key collapses startup/drain/manual requests, and a terminally failed cluster job is
revived by the next trigger. A cluster run that produces `None` (too few tracks / no
MAEST vectors yet — typically a transient scan or move) keeps the previous result rather
than wiping it. `ClusterStore` is still in-memory; persistence remains a deferred
optimisation (startup re-cluster takes seconds).

### Three decisions that are easy to get wrong

**Cluster in feature space, never in 2-D projection space.** 2-D projections distort
global geometry; they are for looking at, not grouping.

**`sqrt(weight)` per block, not blind concatenation.** Squared Euclidean distance is
additive over concatenated blocks, so scaling a block by `sqrt(w)` makes it contribute
exactly `w ×` its distance; weighted distance falls out of ordinary PCA/kNN.

**The kNN graph must be connected.** Leiden cannot merge vertices with no path between
them, so a fragmented graph pins cluster count to component count and makes the
resolution parameter silently inert (tight clusters with k=20 once fragmented into 9
components; every resolution returned the same 9). `build_knn_graph` bridges components
via their strongest cross-pair edge.

### Weights — `DEFAULT_WEIGHTS` / `FROZEN_SOURCE_WEIGHTS`

| Source | Weight | Role |
|---|---|---|
| `maest_logits` | 0.45 | Discogs genre/style space — primary signal |
| `maest` | 0.25 | Audio semantics from the hidden embedding |
| `rhythm` | 0.15 | Groove/BPM distinctions between neighbouring genres |
| `clap` | 0.10 | Complementary AllMusicCaps texture **+ the only text encoder** (legacy key) |
| `supervised` | 0.15 | Learned folder-organisation signal (absent until trained) |
| `features` | 0.00 | Off by default (subsumed by `rhythm`) |

`projection_config.FROZEN_SOURCE_WEIGHTS` mirrors `clustering.DEFAULT_WEIGHTS`
deliberately: a 2-D map disagreeing with clusters would be misleading. **Keep in sync.**

**Source ablation: keep the full blend.** In the user's blind ratings (single rater,
eval `ablation` set), the full default blend ranked first; dropping rhythm/AllMusicCaps
and then the supervised head did not win.

### Interactive weights

Defaults are overridable per request. The Options panel exposes one slider per source;
**Apply** sends the vector to both pipelines:

- `POST /api/clusters/rebuild` with `{"weights": {...}}` stores the vector on
  `ClusterStore` and queues a re-cluster. Weights live on the store (not the job payload)
  because automatic drain re-clusters would otherwise silently revert to defaults. Absent
  `weights` keeps the current setting (defaults on a fresh server), so "Rebuild clusters"
  is a re-run, not a reset.
- `GET /api/embeddings/projection?w=maest_logits:0.45,maest:0.25,…` applies the same
  vector to the layout. Unlisted sources fall back to frozen default; unknown sources and
  out-of-range values are a structured 400.
- **Source weights are part of `compute_layout_revision`**, so two configurations hash
  differently and caches never cross-serve. `w=` is omitted when weights equal defaults so
  default query keys stay stable.
- Applying a new vector costs a full refit (seconds; see *Projection methods*), so the UI
  commits on explicit Apply; the cluster re-run is a few seconds.

AllMusicCaps is retained at low weight because semantic folder/tag weighting in
`layout.py` projects *text* directions into the AllMusicCaps column span (legacy `clap`)
— dropping it removes that capability.

### Required vs optional sources

`REQUIRED_SOURCES = ("maest_logits", "maest")`. A track needs MAEST to be placed;
optional sources (including `supervised`) contribute a neutral zero row when missing, so
a partially analysed or untrained library still renders instead of hiding tracks. The
frontend gates the embedding view on **MAEST only** (gating on AllMusicCaps left the
canvas stuck under `--no-clap`).

### Resolutions

`DEFAULT_RESOLUTIONS = (0.15, 0.4, 0.8, 1.5, 3.0, 6.0)`, originally calibrated against
~9.5k pre-AllMusicCaps vectors (k=20) → roughly 2/3/6/12/25/60 clusters. That calibration
basis is **stale** for current AllMusicCaps/genre_full spaces; re-measure if tuning.
Below ~0.1 everything collapses to one cluster. **Validate resolution ranges against
real embeddings, not synthetic blobs** — synthetic Gaussians are far more separable and
make the sweep look broken.

### Cluster naming

`name_clusters` names a cluster by the *mode* of its members' predictions: each
track votes for its argmax style, styles rank by vote share (mean logit breaks ties),
and the name takes the leading style plus a secondary one only if it clears both
`CLUSTER_NAME_MIN_SHARE` (5%) and `CLUSTER_NAME_SECOND_RELATIVE` × the leading share
(20%). Names are the library's real predicted labels — no library-mean subtraction —
and style phrases are atomic (`Deep House` is never truncated to `Deep`). Duplicate
names within a level are disambiguated with contrastive sibling terms: single-name
duplicates get ` / <term>`, while double-name duplicates keep the strongest name and
flip the second label of the weaker ones; when no alternative style exists the
original name is left plain (no `(2)` suffixes).

Hierarchy display is separate from naming: `build_cluster_tree` keeps each node's
intrinsic, level-unique `name` and adds `display_name`, which omits whole labels already
shown on an ancestor. The tree renders `display_name` (full `name` in the row title),
avoiding repetition without ever replacing a cluster's real label with a low-support
tail style just to satisfy dedupe.

### Validated behaviour

On 150 tracks from 6 hand-curated genre folders, resolution 1.5 produced 6 clusters
matching the folders at 148/150 with correct generated names, and clusters appear as
spatially separated regions in the t-SNE layout.

## Audio formats & ingest

The library scanner accepts every extension in `backend/services/audio_formats.py`
(MP3; lossless FLAC/WAV/AIFF/ALAC/APE/WV/DSF/DFF/TTA; lossy M4A/AAC/OGG/Opus/WMA).
WMA is only scanned for existing library files; uploads reject it because browsers
cannot play it in the `<audio>` preview.
Uploaded lossless files are transcoded to 320 kbps CBR MP3 by the durable `ingest`
job (ahead of `scan`) and the lossless source is deleted only after ffprobe
verification; lossy non-MP3 files stay native. Decoding falls back from
soundfile/librosa to an `ffmpeg` pipe in `decode_stderr.py`, duration falls back to
mutagen/ffprobe, and `metadata.py` reads format-appropriate tags — so every stage
works on all formats with no cache-version bump. `fpcalc` handles these formats via
libav. The lossless→MP3 conversion changes the file path, so ingest calls
`_on_ingested` to enqueue the normal analysis chain for the new MP3; the fingerprint
(and therefore the content-addressed FeatureCache) is shared with the original audio.
