# Offline music-search evaluation and semantic steering

Read-only experiment on the fixed 499-track / 21-folder cohort
(`data/genre-space/first/cohort.json`). It compares text-to-music encoders on aligned
10 s excerpts and prototypes concept steering over the winning baseline. No production
code, cached library vectors, music files or weights in Trackspace are modified.

## Model comparison (December 2026)

| Model | Pinned revision | License | Role |
|---|---|---|---|
| LAION CLAP `laion/larger_clap_music_and_speech` | `195c3a3e68faebb3e2088b9a79e79b43ddbda76b` | check upstream | Current production baseline |
| AllMusicCaps `mtg-upf/allmusiccaps_all_layers` | `57d0a28c37cffd715ce2419f9768eb496d702b7e` | CC BY-NC-SA 4.0 | New descriptive/genre candidate |
| FIGMA `nishitanand/FIGMA` | `ed03b15ada20dc77f7b75d338176bec8b0f42b0a` | CC BY-NC 4.0 | New fine-grained candidate |
| MuQ-MuLan `OpenMuQ/MuQ-MuLan-large` | `2e01c796b71dca71b45251384c04cd7b237c9020` | CC BY-NC 4.0 | Existing candidate |

All three new weights are non-commercial; this is an evaluation/prototype only and is
not a production replacement decision. CLAP retriever/processor/text parity was checked
between the scratch environment and Trackspace's `.venv` (cosine ≥ 0.99999988; identical
prompt similarity matrix). Cached CLAP audio vectors were spot-checked against fresh
production inference (cosine ≥ 0.9995 per segment).

### Protocol

- **Audio:** 499 tracks, three 10 s excerpts each (centres 0.2/0.5/0.8), sample-aligned
  to the cached CLAP segment positions, 24 kHz for the three new models and 48 kHz for
  CLAP. One cohort track had fewer than three usable excerpts and was excluded for
  every model.
- **Prompts (`queries.py`, fixed before scoring):** 21 short genre tags + 21
  descriptive genre prompts. Compound prompts pair each tag with both directions of
  three acoustically measured axes (brightness, bass, tempo): 21 × 3 × 2 = 126.
  Seven additional standalone axes (including mood, texture, space and voice) have
  prompts but no objective ground truth, so they are not scored as search relevance.
- **Scoring:** best matching excerpt per track; cosine similarity. Genre queries are
  graded by folder label (`NDCG@10`, `P@5`, `Recall@10`). Compound queries treat
  same-genre tracks matching the requested side of the measured proxy as doubly
  relevant. Metrics are macro-averaged over genres. `summary.json` also has the
  acoustic-proxy splits.
- **Uncertainty:** 95% percentile bootstrap CIs resample the 21 genre folders as
  clusters (2,000 draws), paired across compared models. This reflects genre variation
  in this cohort, not listening-judged relevance.
- **Fusion:** equal-weight average of per-query z-scored segment scores, before
  choosing the best segment per track. No weights were fitted to this cohort.

### Results

Values are NDCG@10 / P@5 / Recall@10 (%). `All` averages all 168 scored queries.

| Model | Short tags | Descriptive | Compound | All |
|---|---|---|---|---|
| CLAP (production) | 12.22 / 11.43 / 4.82 | 15.77 / 15.24 / 6.23 | 8.51 / 7.62 / 5.67 | 9.88 / 9.05 / 5.63 |
| **AllMusicCaps** | **41.42 / 40.95 / 16.20** | **41.64 / 40.00 / 17.24** | **25.66 / 20.63 / 15.32** | **29.62 / 25.60 / 15.67** |
| FIGMA | 8.71 / 10.48 / 3.60 | 8.86 / 6.67 / 3.81 | 5.31 / 3.33 / 3.39 | 6.18 / 4.64 / 3.47 |
| MuQ-MuLan | 5.26 / 7.62 / 1.79 | 32.49 / 34.29 / 11.97 | 12.81 / 9.84 / 8.23 | 14.33 / 12.62 / 7.89 |

AllMusicCaps beats CLAP by +19.74 NDCG@10 overall (95% CI +9.20 to +30.47) and beats
FIGMA by +23.45 (+13.69 to +33.04). It also leads every slice. On the descriptive
slice, AllMusicCaps vs MuQ-MuLan is +9.15 but the CI crosses zero (-3.76 to +21.14);
the short-tag (+36.15, CI +23.50 to +50.23) and compound (+12.84, CI +4.77 to +21.06)
advantages are clearer. MuQ-MuLan is the strongest runner-up on descriptive prompts.

**Fusion decision: not supported.** Equal-weight `allmusic+figma` scores 22.21 NDCG@10
overall, below AllMusicCaps alone (29.62). Its paired deltas vs AllMusicCaps are
-6.13 short (CI -12.87 to +0.77), -8.96 descriptive (-19.58 to -0.09) and -7.37 compound
(-12.61 to -2.37). `clap+allmusic` likewise adds nothing (27.88 vs 29.62); all-four
fusion scores 21.88. No production fusion is recommended.

### Cost (Apple Silicon MPS, 499 tracks = 1,497 excerpts)

| Model | Load (s) | Text median (ms) | Audio extraction (s) | Peak RSS (GB) |
|---|---|---|---|---|
| CLAP | 0.60 | 14.7 | not re-run (cached vectors; docs ~0.14 s/track) | 0.64 text-only |
| AllMusicCaps | 7.9 | 19.1 | 29.0 | 1.10 |
| FIGMA | 5.1 | 55.5 | 177.3 | 7.94 |
| MuQ-MuLan | 2.9 | 24.4 | 213.2 | 5.74 |

Text timing is one prompt per call (182 prompts), so it includes per-call overhead;
the p95 values in `summary.json` are noisy with this sample. FIGMA and MuQ-MuLan are
several times slower and larger for worse retrieval on this cohort. AllMusicCaps is
both the strongest and the cheapest of the three new candidates here.

### Limits

- Folder labels are a proxy for genre relevance, not a listening test; the measured
  brightness/bass/tempo proxies are not ground truth for production intent. No tracked
  positive labels exist for mood/texture/space/voice, and preview accuracy/top-five
  audition was not judged by a human.
- The cohort is electronic-music-heavy and its folders are user curation. Re-test on a
  second collection before generalising.
- Licenses are non-commercial; a production semantic swap still needs an explicit
  license/product decision and versioned embedding storage.

### Reproduce

```sh
# baseline extraction (one process per model, shared GPU lock)
python -m backend.experiments.search_eval.prepare data/genre-space/first/cohort.json \
    data/audio_features.db /tmp/trackspace-search/aligned
python -m backend.experiments.search_eval.extract clap /tmp/trackspace-search /tmp/trackspace-search/aligned --noncommercial
python -m backend.experiments.search_eval.extract allmusic /tmp/trackspace-search /tmp/trackspace-search/aligned --noncommercial
python -m backend.experiments.search_eval.extract figma /tmp/trackspace-search /tmp/trackspace-search/aligned --noncommercial
python -m backend.experiments.search_eval.extract muq /tmp/trackspace-search /tmp/trackspace-search/aligned --noncommercial
python -m backend.experiments.search_eval.score /tmp/trackspace-search/aligned
```

The three new encoders ran in a separate scratch environment (`torch 2.8.0`,
`torchvision 0.23.0`, `torchaudio 2.8.0`, `transformers 4.57.6`, `muq 0.1.0`,
`amclap 0.1.0`, `sentence-transformers 5.1.2`); CLAP used the project `.venv`.
Models were downloaded explicitly and staged offline under `/tmp/trackspace-search`;
nothing is fetched during scoring.

## Semantic steering prototype (AllMusicCaps)

`steering.py` edits a base query in the shared embedding space:
`q' = unit(q + alpha * d)`, where `d = unit(e_pos - e_neg)` is the contrast between the
two text prompts of an axis (`AXES`). It evaluates both text-query steering and
track-to-track steering from 100 sampled seed excerpts (every fifth track, self
excluded). Positive `alpha` amplifies the positive prompt; negative suppresses it.
The report averages the amplify and suppress runs after sign-correcting the target
shift, so positive values mean movement in the requested direction.

Metrics: `proxy` = top-10 mean shift in z-scored acoustic proxy (only brightness, bass,
tempo); `cross` = average top-10 concept-direction shift measured independently in the
other three encoders (`cross_model_shift`); `NDCG@10`/`purity` measure preservation of
the base genre; `overlap` is top-10 Jaccard with the unsteered result. Baseline:
query genre NDCG@10 = 0.415, seed genre purity@10 = 0.427.

| Axis | alpha | Query proxy | Query cross | Query NDCG@10 | Query overlap | Seed proxy | Seed cross | Seed purity | Seed overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| brightness | 0.5 | +0.08 | +0.14 | 0.388 | 0.606 | +0.07 | +0.11 | 0.410 | 0.558 |
| brightness | 1.0 | +0.21 | +0.34 | 0.323 | 0.368 | +0.13 | +0.22 | 0.352 | 0.339 |
| bass | 0.5 | -0.03 | +0.13 | 0.393 | 0.563 | -0.04 | +0.13 | 0.400 | 0.529 |
| bass | 1.0 | -0.03 | +0.26 | 0.336 | 0.346 | -0.07 | +0.25 | 0.340 | 0.312 |
| bpm | 0.5 | +0.12 | +0.22 | 0.374 | 0.489 | +0.09 | +0.11 | 0.397 | 0.486 |
| bpm | 1.0 | +0.44 | +0.55 | 0.258 | 0.236 | +0.28 | +0.34 | 0.305 | 0.233 |
| mood | 0.5 | n/a | +0.11 | 0.380 | 0.550 | n/a | +0.06 | 0.401 | 0.540 |
| texture | 0.5 | n/a | +0.09 | 0.398 | 0.546 | n/a | +0.08 | 0.400 | 0.507 |
| space | 0.5 | n/a | +0.03 | 0.401 | 0.574 | n/a | +0.07 | 0.406 | 0.575 |
| voice | 0.5 | n/a | +0.11 | 0.390 | 0.526 | n/a | +0.09 | 0.399 | 0.510 |

`steering.json` also stores alpha 0.25/2.0 and the separate amplify/suppress rows.
**Reading:** alpha around 0.25–0.5 is the useful initial range: attribute movement is
visible while genre NDCG/seed purity stay close to baseline. Alpha 1 doubles movement
but loses roughly 0.06–0.16 NDCG and most top-10 overlap; alpha 2 is too destructive.
Brightness and tempo move in the correct measured acoustic direction. **Bass does not
move its measured proxy** even while independent models agree the concept direction
changed, so bass steering needs a human listening check and better proxy calibration
before claiming control. Mood/texture/space/voice have only cross-model support, not
objective verification.

### Official sparse-autoencoder cross-check (MuQ-MuLan only)

The published Sparse Steerable Retrieval repo (`Pliploop/sparse-steer-retrieval`,
MIT) and SAE weights (`Pliploop/steerable-retrieval-sae`, L0-10, `fista`, K=10,
default Music4All prior) were checked on the same MuQ-MuLan cohort using the seven
axis-positive concepts and precomputed MuQ text embeddings. Slider construction was
~0.04 s/concept on CPU. On this cohort it was **not usable as a drop-in search
slider**: query genre NDCG@10 went from 0.189 unsteered to 0.11–0.14 for alpha
0.25–2.0 with only 0.10–0.13 top-10 overlap, and seed genre purity fell from 0.393 to
0.06–0.08 with 0.02–0.03 overlap (suppression was often a no-op when the text query's
sparse code lacked the target features). This is one config on a weaker baseline
(MuQ), not a verdict on the method; tuning prior/sparsity/Adam would be needed if
pursued. For Trackspace, the AllMusicCaps additive steering above is the better
initial prototype and has no extra runtime dependency.

## Decision and follow-ups

1. Use **AllMusicCaps** as the offline semantic-search baseline and steering base for
   further experiments; keep CLAP in production until a human listening audit and a
   license/product decision happen.
2. Do not add FIGMA/MuQ fusion based on this evidence.
3. Next, audition top-five results for AllMusicCaps and the seven steering axes, and
   calibrate a bass-sensitive proxy; only then design a UI slider around alpha 0–1
   (initial default ~0.5).
