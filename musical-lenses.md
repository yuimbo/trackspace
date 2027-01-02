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
| **Rhythm** (`rhythm`) | projection | `MUSICAL_PROJECTIONS["rhythm"]` → `mert_l21` (Beat) | L21 plus optional library-trained groove vectors and timing descriptors |
| **Mood** (`mood`) | projection | `MUSICAL_PROJECTIONS["mood"]` → `mert_l16` (Mood/theme) | t-SNE fit over the MERT L16 similarity space |
| **Character** (`mood_axes`) | deterministic | pooled AllMusicCaps vectors (legacy cache key `clap`) | `/api/lenses/mood`: two AllMusicCaps-v6-calibrated contrasts, fixed percentiles |
| **Harmony** (`harmony`) | projection | `MUSICAL_PROJECTIONS["harmony"]` → `mert_l4` (Key) | Calibrated L4 with a source-weighted key vector |
| **Key** (`camelot`) | deterministic | file tag, local model or DSP | client-side Camelot wheel (`camelot_xy`); same-key points spread radially from Harmony map positions |
| **Tagging** (`tagging`) | projection | `MUSICAL_PROJECTIONS["tagging"]` → `mert_l22` (Tagging) | t-SNE fit over the MERT L22 similarity space |
| **Tempo** (`tempo`) | deterministic | resolved BPM | client-side spiral; same-BPM points spread radially from Rhythm map positions |

The unified **Genre** map (`genre_full`) combines the genre blocks: MAEST
logits/embedding/layer-7, **MERT L19 + L23** (the .15 MERT budget split .075/.075),
and the tunable rhythm/AllMusicCaps/supervised blocks (legacy source key `clap`). The old single-layer Genre L23 lens
migrates to Genre.

Projection requests use `?lens=timbre|rhythm|mood|harmony|tagging`; the
backend rejects combining `lens` with `recipe`, `sources` or `w`. The prefetch job
keeps its durable ids (`clap` for Timbre, `rhythm`, plus the named ids) and warms
the same `ProjectionLens` specs; legacy `sources=clap`/`sources=rhythm` requests
still parse as source-block projections.

**Harmony** combines learned similarity with key proximity. **Key**
gives fixed, labelled positions, and **Tempo** fixed tempo positions.
Tracks sharing a key (Camelot class) or rounded BPM class take their per-class
mean embedding position out of the Harmony/Rhythm map coordinates. The nearest
populated classes on either side of the ordered key/tempo axis provide a
contrastive Fisher lateral axis (`Sw⁻¹` centroid difference in the same embedding
map, between the two neighbour sets or the class and its sole neighbour); the
orthogonal embedding axis carries subjective variation. Both orthogonal axes are
rank-normalised across the class with the same empirical mid-rank spread as the
Mood axes (`lib/mood-spread.ts`), filling the local class cell in 2D instead of
a thin tendril. The lateral signed rank maps onto the angular interval, reaching
up to 50 % of the distance to the neighbour marker on each side (the full Voronoi
half-gap between adjacent key/BPM markers, so neighbouring classes meet without
overlapping); the orthogonal rank maps onto the radial subjective spread of
±`0.05` Camelot / ±`0.04` tempo in map space. Every populated class uses the full
range, so an outlier class cannot flatten the rest. When a track's map position is
missing (or Harmony/Rhythm is unavailable, e.g. MERT disabled), its class uses a
deterministic per-class orbit over the same local axes and neighbour steps;
singleton classes keep the fixed marker. **Character** uses the AllMusicCaps-v6-calibrated fixed contrast
view (legacy cache key `clap`). The guide's all-layer Emotion and Chords MLPs
remain separate research options.

### Rhythm and resolved tempo

**Rhythm** represents beat and groove, while **Tempo** places recordings on a
BPM spiral. Rhythm always requires MERT L21. The optional personal model adds
predictions from audio, including for previously unsorted tracks.

Run `python -m backend.benchmark_rhythm --export mlp` from the repo root and
restart the backend. The command compares L21, timing fusion, logistic regression
and a 64-unit ReLU network. It saves derived vectors in `data/rhythm_head.npz`.
Use `--skip-map` to omit the flat 2D comparison. Without a compatible snapshot
the app uses the original L21 map. New fingerprints have no extra evidence until
the next export. Re-export after large additions or folder reorganisations.

Training uses the first folder under the GENRES root as a weak label. Deep House
and Tech House form House. Dub Techno remains separate. Ambiguous fingerprints
and files without an artist stay out of training. The five target families need
at least five named artists each. Exact case-folded artist strings group the five
folds. Aliases, collaborations and related mixes can still cross folds. Tracks
never receive their own folder label as a coordinate. Each gets scores from a
model that excluded its artist. Unseen artists use an average across folds.

Inputs combine centred, normalised L21 with eight standardised timing descriptors
(onsets, beat confidence, pulse clarity, syncopation, kick periodicity and
complexity). The map appends square roots of class probabilities scaled by 0.55
and a small timing block scaled by 0.20. The soft scores allow intermediate
grooves. A snapshot digest versions the composite, incremental fit and layout.
The original audio caches remain unchanged.

**Local benchmark.** The export covered 15,598 recordings. In a first split
with 4,481 training and 1,120 test tracks, average same-family share among ten
neighbours in flat openTSNE was 40.6% for L21, 38.8% with timing alone added,
52.5% for the linear head and 53.2% for the MLP. This small difference between
heads does not establish a general winner.

For the five-fold check, run the hierarchical 2D projection separately on each
held-out fold with fresh calibration and no folder weighting. Compare the same
ten-neighbour metric before and after the exported head, averaging each family
equally across folds. All labelled genres compete for neighbour positions.

| Family | Original L21 | MLP blend |
|---|---:|---:|
| Techno | 69.1% | 79.9% |
| House | 42.0% | 50.7% |
| Garage | 10.6% | 22.5% |
| Drum and bass | 71.2% | 82.8% |
| Dubstep | 26.6% | 43.5% |
| Five-family mean | 43.9% | 55.9% |

Original high-dimensional L21 neighbour retention fell from 28.7% to 24.6%.
Mean neighbour distance in the timing descriptors fell from 0.776 to 0.753.
Both the labels and descriptors influenced training. These measures cannot
establish that every region has a perceptually distinct drum pattern.

**Percussion features.** The current optional refinement adds 12 frequency-band
onset, periodicity and beat-phase statistics at a weight of 0.12. Across five
artist-held-out folds (5,597 of 5,601 recordings analysed), mean same-family
share among 10 neighbours in the hierarchical 2D map went from 55.96% to 56.37%.
Garage moved from 23.08% to 23.29%, drum and bass from 82.96% to 84.02%, and
Dubstep from 43.17% to 43.97%. House fell slightly from 50.62% to 50.56%.
Raw-space macro fell from 55.87% to 55.74%. Retraining the MLP with the same
features yielded 55.15% in 2D. The direct append preserves the existing
predictions and made the larger gain on the map in this comparison.
The released snapshot has percussion evidence for 15,508 of 15,598 recordings.

To refresh or reproduce this comparison:

```sh
python -m backend.benchmark_tempo_grid --limit 20000 --window 16 --positions .5 --output data/rhythm_percussion.json --reuse
python -m backend.benchmark_rhythm --percussion data/rhythm_percussion.json --percussion-output data/rhythm_head_percussion.npz
```

The second command requires the baseline `rhythm_head.npz` and compares its
map to both percussion variants. Restart the backend after export. Fingerprints
without descriptors retain their baseline vectors. The optional percussion
snapshot also falls back to baseline after a baseline export changes its hash.

**Tempo** chooses a valid matched catalogue reading unless the local detectors
agree within 2% and contradict it. Without a match, multi-section consensus takes
priority over the beat tracker. When the section estimate is near two-thirds
or four-thirds of the tracker, the latter wins to avoid triplet errors. A file
tag can settle half/double conflicts or provide a last resort. Valid candidates
span 60–250 BPM. The original measurements remain available. The spiral, colour,
selection and BPM navigation use the same fractional estimate.

Refresh with `python -m backend.benchmark_tempo --limit 20000 --include-untagged --export`
and check with `python -m backend.benchmark_resolved_tempo`. The latter hides tags
from the resolver, then uses them as references. The full run analysed 15,598
recordings and accepted 15,057 section estimates. On 5,555 tagged tracks, the
fraction within 4% rose from 75.6% to 83.6% (522 gains, 78 losses). Allowing
half/double BPM gave 91.5% and 96.4%. Below 105 BPM exact agreement slipped
from 36.5% to 34.9%. At 160 BPM and above it rose from 38.2% to 47.9%.
The triplet rule was tuned on this library, so this is a local comparison.
The live resolver additionally used tags to settle 194 octave choices.

### Beat grids and tempo ranking

The longer grid analysis uses three local 32-second windows. It measures
onsets in separate low, mid and high frequency bands, compares periodicities
across several beats and adjusts fractional BPM using phase drift. It retains
competing pulse rates and per-window evidence. On a stratified pilot of 540
tagged recordings, the grid plus the previous resolver offered a candidate
within 4% on 535 tracks. Taking the strongest grid pulse with fallback matched
291, compared with 337 for the previous resolver. For tags below 105 BPM the
strongest grid pulse matched 90/180, up from 66/180.

The full pass produced usable BPM candidates for 15,520 of 15,598 recordings.
On 5,498 in-range tagged tracks, the previous resolver matched 4,643 within 4%.
The strongest grid pulse with fallback matched 3,566 overall and 424/822 slow
tracks (previously 306/822). The combined candidate set contained a match for
5,457 tracks. That last count uses tags to choose the nearest candidate and
measures how much room the resolver has to improve.

The tempo ranker uses candidates from the original beat tracker, the
multi-excerpt detector, the longer grid and any available Beat This!, madmom or
Essentia runs. It considers whole, half and double pulses, agreement across
excerpts, stability and cached rhythm descriptors. File BPM tags supply
training targets and benchmark references. File tags, catalogue BPM and
genre folder names are absent from the model inputs. Catalogue evidence
continues to use the existing resolver, and a matching file tag can settle an
octave dispute. The original measurements remain available in the inspector.

Compare logistic regression, gradient boosting and a small MLP on
artist-disjoint development folds. Select the model and cutoff on those folds,
then verify them on a separate artist split. Export runs keep each known
artist's tracks out of their own model. Files without a compatible snapshot
entry use the previous resolver. These benchmarks measure tag agreement.
Artist aliases and mixed credits can still connect related recordings across
folds.

On the final 910-track artist holdout, gradient boosting won development
selection. The released settings use a 0.50 candidate score cutoff and 0.90
grid stability for small fractional refinements. The comparisons use the same
reference tags and artist split.

| Metric | Previous resolver | Cached audio ranking | Add longer grids | Add optional trackers |
|---|---:|---:|---:|---:|
| Within 4% | 788 | 810 | 822 | 826 |
| Within 1% | 783 | 804 | 820 | 823 |
| Within 0.1 BPM | 558 | 553 | 614 | 622 |
| Within 4% allowing half or double | 877 | 881 | 893 | 894 |

The full resolver matched 56/63 tags at 160 BPM and above, up from 27/63.
Below 105 BPM it matched 47/117, down from 48/117. The optional tracker
outputs covered 297 recordings, including only 33 in the final holdout.
The export changes or refines the fallback tempo for 9,112 fingerprints.
Across the 4,726 cross-fitted reference tracks, agreement within 4% went
from 4,153 to 4,299. The development folds contributed to model selection,
so the 910-track holdout is the independent score for the shipped settings.

The optional comparison reads local audio only. Install the detector packages
in the benchmark environment and supply a local checkpoint for Beat This!.
Trackspace itself can load the exported scores without those packages.
[Beat This! setup](https://github.com/CPJKU/beat_this),
[madmom downbeat documentation](https://madmom.readthedocs.io/en/latest/modules/features/downbeats.html),
[Essentia installation](https://essentia.upf.edu/installing.html).

The standalone comparison used the same 300 local recordings, including
225 valid tags divided evenly across slow, middle and fast ranges. Where a
detector lacked excerpt consensus, the score uses the previous resolver.

| Candidate source | Within 4% | Allowing half or double tempo |
|---|---:|---:|
| Previous resolver | 129/225 | 208/225 |
| Beat This! | 131/225 | 215/225 |
| madmom joint beat and downbeat | 136/225 | 214/225 |
| Essentia MultiFeature | 117/225 | 205/225 |
| Essentia Percival | 111/225 | 207/225 |

Madmom matched 44/75 fast tracks versus 29/75 for the previous resolver.
Beat This! matched 31/75 slow tracks and Essentia Percival matched 33/75,
compared with 25/75. Essentia often selected half tempo on fast material.

| Command | Purpose |
|---|---|
| `python -m backend.benchmark_tempo_grid --limit 20000 --workers 8 --export --reuse` | Refresh local grid candidates and percussion descriptors. |
| `python -m backend.benchmark_beat_trackers --help` | Run an optional detector and export its local results to `data/beat_trackers.json`. |
| `python -m backend.benchmark_tempo_ranker --evidence cached` | Measure candidate ranking with the existing audio caches. |
| `python -m backend.benchmark_tempo_ranker --evidence grid` | Add longer beat grids and exclude optional tracker outputs. |
| `python -m backend.benchmark_tempo_ranker --export` | Compare the full candidate set and write `data/ranked_tempo.json` if held-out agreement improves. Restart the backend to load it. |

### Independent key checks

Run `python -m backend.validate_keys --per-group 48 --review` to sample tagged
major, tagged minor and untagged recordings. A separate madmom CNN listens to
ten seconds at 20%, 50% and 80% of each file. Two sections must agree.
This measures agreement between methods, without assuming either is correct.

On 144 recordings (48 per group), the CNN reached consensus on 107 and
abstained on 37. The displayed key matched 49/107, compared with 41/107 for
the original audio detector. For tagged major tracks the displayed key matched
9/35 versus 12/35, for tagged minor 23/42 versus 14/42, and for untagged
17/30 versus 15/30. The displayed key follows the tag in both tagged groups.
The low major-key agreement warrants listening before changing key priorities.

For human validation, open the private local `data/key_review.html` in a browser,
listen without visible predictions, record a key or uncertainty and export your
answers. Use `python -m backend.validate_keys --score /path/to/key_reviews.json`
before replacing the sample. The review page links to local files. Keep it
private. The scorer excludes uncertain answers from exact-key agreement.

### Resolving key and comparing estimates

With Key colouring active, open **Key colours** in the footer to see all 12
Camelot pairs. Relative major and minor keys share a hue. Major keys are brighter.

The map, key colour, navigation and inspector prefer a valid ID3 key, followed
by an accepted multi-excerpt key, a pooled MERT prediction, then the audio estimate. Trackspace reads
standard, Camelot and Open Key notation without writing to music files. The
inspector preserves disagreements for review. The Tempo lens uses the resolved BPM described below.

Harmony requires MERT L4. After reference calibration, the backend appends the
unit direction of (cos θ, sin θ, ±0.45), with θ on the Camelot wheel and the
last coordinate separating modes. Length is 0.26 for tags, 0.20 for local model
estimates, 0.12 for DSP and zero without a key. These are design weights.
The map can rotate and local neighbourhoods can cross key boundaries.
This applies to single-source `mert_l4` projections, including prefetch.
The revision, composite and incremental fit account for path-specific keys.
Raw embeddings and cached audio features are unchanged.

To evaluate a library with cached MERT v7 and ID3 metadata, run
`python -m backend.benchmark_keys`. Add `--export` to replace
`data/key_predictions.json` with scores for untagged fingerprints, then restart
the backend. Use `TRACKSPACE_DATA_DIR` for a different library. Repeat after
significant library changes. Removing both key snapshots and restarting restores
DSP fallback for all untagged files. No training runs on the request path.

Add `--map-size 1000` for a controlled comparison of three fresh openTSNE
projections on the same held-out artists. The L4 baseline uses sound alone.
The hidden-tag condition uses training-only predictions and DSP fallback.
The visible-tag condition measures visual consistency with the labels supplied
to the map. All three report exact and compatible neighbours at k=10 and the
fraction of original calibrated L4 neighbours retained. This comparison uses
flat t-SNE to isolate the key vectors from the production hierarchy.

| January run, 1,000 artist-held-out tracks | Exact | Compatible | L4 retention |
|---|---:|---:|---:|
| L4 | 30.1% | 49.9% | 37.6% |
| Hidden tags, predictions with DSP fallback | 35.2% | 57.0% | 37.1% |
| Visible file tags | 52.7% | 79.3% | 31.4% |

The hidden-tag row evaluates transfer to artists absent from training. Actual
untagged tracks may differ systematically from tagged tracks.

The CLI groups by trimmed, case-folded artist string (seed 42, 25% of groups
held out), skipping missing artists for evaluation. Each recording contributes
one file in sorted path order. Training requires all 24 keys. The class-balanced
logistic model uses unit L4 rows. Export refits using all tagged rows. A unique
top score of at least 0.5 selects a prediction. Scores are uncalibrated.
The weighted metric credits exact (1), either fifth (0.5), relative (0.3) and
parallel (0.2) keys. BPM tolerance is 4%.

January run on 14,245 files with current L4 included 11,391 ID3 key labels and
5,055 BPM values. Among 2,188 held-out recordings (291 major), exact label
agreement was 40.3% DSP, 56.6% model, 54.8% model with DSP fallback. For the
1,607 accepted predictions agreement was 66.9%. With fallback, major agreement
was 26.1% and minor 59.3%. Artist aliases and remixes can cross the split.
The production ID3 parser and file ordering differ from the earlier exploratory
metadata scan below.

In a separate 1,000-track check (first tagged fingerprints from the shuffled
sample below, fresh calibration, hierarchical 2D), exact key agreement across
ten neighbours rose from 31.4% to 60.6%, compatible agreement from 52.1% to
86.9%. The fraction of original high-dimensional L4 neighbours retained in 2D
fell from 28.4% to 22.7%. This measures visual grouping using the tags supplied
to the layout. It cannot establish tag accuracy.

### Catalogue and multi-excerpt comparison

These commands run offline unless explicitly given `--fetch`. Run from the
project root with the backend environment active. Restart the backend after
replacing snapshots. Hover the BPM or key chip in the inspector to compare sources.
Only the local key estimates participate in fallback for untagged tracks.
The tempo spiral and BPM navigation share the same resolved estimate.

| Command | Result |
|---|---|
| `python -m backend.benchmark_keys --fusion --map-size 1000 --export` | Tests the local key combiner and writes untagged scores to `fused_keys.json`. Keep `key_predictions.json` for fallback. |
| `python -m backend.benchmark_tempo --limit 15000 --workers 8 --export` | Analyses up to 15,000 BPM-tagged tracks and replaces `fused_tempo.json` with accepted section estimates. Add `--include-untagged` to include unlabelled files. |
| `python -m backend.catalogue --fetch` | Sends validated ID3 recording codes to ReccoBeats and saves matches and misses to `reccobeats.json`. |
| `python -m backend.catalogue` | Re-evaluates the local catalogue snapshot without network requests. |

**Catalogue privacy and matching.** [ReccoBeats](https://reccobeats.com/docs/apis/get-audio-features)
receives up to 40 ISRCs per request. This reveals which recordings are being
queried. No audio, file names, fingerprints, user credentials or paths are sent.
The app never syncs on startup. The CLI uses exact recording IDs from TSRC or
TXXX:ISRC and discards conflicting results for a given code. It checkpoints
each batch with UTC retrieval times, waits between batches and handles rate
limits. Repeat with `--fetch --refresh` to replace known results. See the
[provider terms](https://reccobeats.com/docs/documentation/terms-of-service)
before redistribution. The catalogue labels and file tags can both contain
algorithmic estimates and may share sources.

**Key.** The classifier scores each candidate key using pooled MERT L4,
mean/min/max across up to three cached L4 excerpts, and agreement with the DSP
estimate or a musically related key. A second artist split within the training
set teaches the combiner how much to trust the sources. The outer artist test
set stays unseen. The fusion snapshot uses the same 0.5 minimum score as the
pooled model, which remains the fallback before DSP. On 2,188 held-out tracks,
exact agreement moved from 54.84% to 55.30% (15 gains, 5 losses). Major-key
agreement fell from 26.12% to 25.77%. In the hidden-tag map check, exact
neighbours rose from 35.22% to 35.88% while compatible neighbours fell from
56.97% to 56.00%. This is a small, mixed change. The snapshots together cover
1,619 untagged recordings, including 29 additional predictions.

**Tempo.** Three windows of up to 20 seconds centred at 20%, 50% and 80% of
the track vote using spectral flux and autocorrelation. Two windows must agree
within 2% of the median. A prior favours tempos near 125 BPM. Tracks under
36 seconds, weak pulses and disputed votes can abstain. Comparisons use the
original estimate on abstention. The export currently covers the selected
sample only. Smaller exports replace earlier runs.

**Matched catalogue benchmark.** The library contained 1,903 unique ISRCs
across 1,912 of 14,245 recordings. The service supplied both fields for 1,549.
On the 1,512 with key tags, the catalogue matched 13.96% exactly and the
original chroma detector matched 43.06%. On the 384 matched tracks within the
artist holdout, all three methods were scored against the same hidden labels.
BPM uses the 1,388 recordings with both an embedded BPM and a catalogue BPM.

| Comparison | Previous approach | Multi-excerpt with fallback | ReccoBeats |
|---|---:|---:|---:|
| Exact key, held-out artists | 53.65% | 53.91% | 14.32% |
| BPM within 4% | 83.07% | 91.14% | 92.36% |
| BPM allowing half/double | 91.64% | 96.76% | 98.34% |

Across **all 5,055** tagged tempos, section voting accepted 4,941 recordings.
Agreement rose from 74.58% to 81.15%, or 91.26% to 92.34% allowing half/double.
Half-tempo disagreements fell from 355 to 112. These figures measure label
agreement. The catalogue subset already had stronger baseline BPM agreement
and its results should not be extrapolated to the rest of the library.

### Character

Character defaults to two calibrated `AXES` contrasts:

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
`Axis.neg` still points right/up. The Character View options fold exposes X/Y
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
the Character map stays whole-track pooled while the inspector's single-track
coordinates localize onto the best segment.
`/api/lenses/mood` returns `503` until the semantic model is ready; it reads one
batched cache query and encodes only previously unseen pole prompts of each
selected axis pair per process.

## Compatibility

Legacy ids migrate in the frontend wherever lens state is read: `clap → timbre`,
including saved active lens, scope lens, scope chips and per-view t-SNE iteration
keys. `camelot` and `harmony` pass through unchanged (`camelot` stays the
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

### Current-source run and lens A/B (January 2027)

Re-run with `python -m backend.experiments.musical_lenses data/genre-space/rotary-v4`.
The script now also reads `mert_l22` (and the other production v7 pooled layer rows are
already in the exported artifact) read-only from `data/audio_features.db`, adds
production-style cosine blends (each source L2-normalised, scaled by `sqrt(weight)`,
concatenated), held-out folder-genre retrieval (143 held-out queries against the 356 dev
candidates, same dev-centring as the descriptor metric), and a FACET_BANK audit.
Cohort intersection is unchanged: 356 dev / 143 heldout, 0 cache exclusions.

Metric definitions: descriptor = distance reduction (%) to the 441-dimensional
AllMusicCaps cosine profile over `FACET_BANK` (self-proxy for AllMusicCaps, so its
AllMusicCaps/blend rows are a ceiling, not independent evidence); timbre/mood are the
same DSP and AllMusicCaps-v6 mood-axis proxies as above (mood is also self-referential
for AllMusicCaps/blend). Genre is Macro P@5 and binary NDCG@10 against top-level folder
labels. All values are percentages.

| Source | Timbre proxy | Mood proxy | Descriptor proxy | Genre P@5 macro | Genre NDCG@10 |
|---|---:|---:|---:|---:|---:|
| MERT L14 | 23.57 | 41.81 | 34.55 | 41.95 | 37.64 |
| MERT L16 | 23.75 | 41.14 | 33.34 | 40.48 | 37.45 |
| MERT L23 | 21.93 | 42.60 | 34.93 | 42.74 | 40.60 |
| MERT L22 | 21.95 | 39.94 | 32.23 | 39.37 | 37.50 |
| AllMusicCaps (clap) | 20.35 | 60.96* | 54.01* | 46.62 | 43.91 |
| L14 + clap 70/30 | 23.64 | 55.94* | 49.27* | 49.23 | 45.40 |
| L14 + clap 50/50 | 22.42 | 58.40* | 52.19* | 49.93 | 46.48 |
| L14 + clap 30/70 | 22.34 | 59.25* | 53.63* | 49.52 | 45.94 |
| L16 + clap 70/30 | 23.14 | 56.72* | 49.16* | 47.46 | 45.36 |
| L16 + clap 50/50 | 22.76 | 58.54* | 52.36* | 50.39 | 46.22 |
| L16 + clap 30/70 | 21.70 | 59.70* | 53.58* | 49.05 | 45.85 |
| L23 + clap 70/30 | 20.78 | 59.26* | 53.51* | 49.66 | 46.44 |
| L23 + clap 50/50 | 21.12 | 60.55* | 53.85* | 47.69 | 45.48 |
| L22 + clap 70/30 | 22.06 | 58.10* | 52.39* | 49.02 | 46.19 |
| L22 + clap 50/50 | 20.80 | 60.00* | 53.70* | 48.12 | 45.88 |

\* Self-proxy/ceiling for the AllMusicCaps/blend rows (mood target is calibrated from
AllMusicCaps v6, descriptor target is AllMusicCaps cosine to FACET_BANK). MERT rows on
those columns remain cross-model but are still descriptors, not listening labels.
Mood axis correlation is unchanged at 0.412; p10/p50/p90 are [[0.101, 0.116],
[0.528, 0.447], [0.913, 0.916]].

**Reading and decisions (no production lens changed).**

- **Timbre.** L14 is still the strongest MERT layer on the DSP timbre proxy (23.57);
  AllMusicCaps alone is weaker there (20.35). The 70/30 blend is essentially tied
  (23.64) and the 50/50 blend dips (22.42), while both blends gain roughly 7-8 points of
  held-out genre P@5 and lift the (AllMusicCaps-biased) descriptor/mood columns. This
  justifies a human listening pass comparing L14 against L14+clap 70/30 (and 50/50) on
  instrument/texture/brightness, not a production switch now.
- **Mood.** L16 alone is 41.14 on the mood proxy; L23 alone is 42.60 and also leads on
  genre/descriptor among MERT-only layers. Blends clear L16 on the mood proxy
  (56.72-59.70) but that target is AllMusicCaps-derived, so this is not independent
  evidence that a clap blend is perceptually moodier. Keep L16 production and run a
  listening/holdout mood check for L16 vs L16+clap 70/30 vs L23/L23+clap if desired.
- **Tagging.** L22+clap 50/50 lifts the (clap-derived) descriptor proxy from 32.23 to
  53.70 and genre P@5 from 39.37 to 48.12, but clap alone remains slightly higher on the
  descriptor proxy (54.01) and the blend edges clap on genre (48.12 vs 46.62, 45.88 vs
  43.91 NDCG@10). Not decisive without a listening/tag audit; keep L22 production.
- **FACET_BANK audit (pooled AllMusicCaps cosine, 441 prompts).** At
  `MIN_SIMILARITY=0.35`, 98.2% of tracks have their top-1 prompt above the floor and
  the median track has 16 eligible prompts; only 4.17% of track-prompt pairs pass.
  Top-1 matches are heavily concentrated: Genre is 374/499 (75%) of top facets, and the
  single prompt `a future house track` is top-1 for 77/499 tracks (15.4%), followed by
  `a trance-inducing track` (62) and `a dubstep track` (46). Exact short-tag agreement
  between the top Genre-facet prompt and the folder label is only 80/499 (16.0%),
  22/143 (15.4%) held out. The audit uses pooled similarity (not the endpoint's
  neighbour contrast/segments), but it shows the 0.35 floor is permissive and top
  matches skew toward generic high-frequency prompts; keep the threshold and judge with
  the listening/contrast audit.

## Limits and open tweaks

These are descriptor-agreement measurements on one cohort, not listening tests and
without confidence intervals. The semantic-model mood score is a proxy, not ground truth;
the table above is the pre-swap legacy CLAP v5 run, not the production AllMusicCaps v6
source. The proxy evaluation only covered six probe layers; L21/L22 were never measured,
so that study did not evaluate the current Rhythm map. Production stores all 24 layers
(MERT v7) and maps the guide's specific layers to lenses; Character and Camelot wheel
remain available as the earlier deterministic views. The guide's supervised probe heads
(Emotion/Chords all-layer MLPs, Tagging/Genre/Instrument probe training and their
learning rates) are not implemented; the optional Rhythm classifier is trained separately on local examples.
The earlier layer-proxy evaluation still reported DSP rhythm stronger than MERT on its
rhythm descriptor proxy. The newer comparison above evaluates the combined Rhythm representation. A key-labelled Harmony map would need a separate alignment fit;
no key → embedding-position map is assumed. Top-50 (L13) has no lens; L13 is stored only
as part of the full 24-layer capture.

Character uses AllMusicCaps v6 reference means/stds refitted on the 499-track / 21-genre
evaluation cohort (`AXES`). With melody and groove captions the held-out percentile
correlation is 0.393. See `research.md` for the prompt comparison and limitations.

Tests: `tests/test_musical_lenses.py`, `tests/test_mert.py`,
`tests/test_genre_full_stage.py`, `tests/test_feature_cache.py`,
`tests/test_embedding_bundle.py`, `tests/test_supervised.py` (stale-head layout/cluster
invalidation guard), `frontend/src/lib/lenses.test.ts`, `frontend/src/model.test.ts`,
`frontend/src/coordinators/embedding-coordinator.test.ts`.

## Earlier Harmony experiments (January 2027)

For predictable key geography, use **Camelot**. The original Harmony used MERT L4 similarity
(`backend/embeddings/projection_config.py:522`). Colouring used the independently
estimated key (`frontend/src/components/canvas-view.ts:2803`). The standalone DSP
path targets a centred 20 s excerpt at 22.05 kHz. The shared path takes a supplied
excerpt. Both average STFT chroma over time and pick the strongest correlation with
24 rotated Krumhansl–Kessler profiles (`backend/embeddings/librosa_audio_features.py:93`).
This discards the winning margin and any changes between sections. Even a flat
profile can fall through to C major. Sparse percussion, tuning drift and competing
tonal centres deserve an uncertain state.

### Local experiment

14,427 fingerprints with MERT v7 and features v9, sorted by fingerprint then
shuffled with NumPy default_rng(42). First 3,000 for neighbourhoods. Each track
votes equally over ten nearest other tracks. Compatible means exact, adjacent
fifth in the same mode, or relative major/minor. Both columns use DSP estimates.

| Representation | Exact | Compatible incl. exact |
|---|---:|---:|
| Random uniform 2D | 6.0% | 19.7% |
| Unit L1 | 18.8% | 35.6% |
| Unit L4 | 19.6% | 37.2% |
| Unit L14 | 8.5% | 21.7% |
| Unit L21 | 12.0% | 27.7% |
| L4 projected | 17.9% | 35.7% |
| 5% key projected | 50.3% | 86.5% |
| 20% key projected | 93.0% | 100.0% |

Euclidean openTSNE, perplexity 30, seed 42, four jobs. This is a standalone
simulation. Production preprocessing, track selection and saved coordinates can
differ. Concatenate sqrt(1-w) times unit L4 with sqrt(w) times a unit vector
formed from (cos θ, sin θ, ±0.45), with θ advancing by fifths, minor shifted
back three steps and mode setting the sign. Weights depend on embedding spread.
The 20% run nearly partitions the library by construction. A free t-SNE fit
cannot promise wheel order even when neighbourhoods agree.

Across all 14,427 tracks, five contiguous folds after shuffle, RidgeClassifier
(alpha 0.1) on unit embeddings predicted exact DSP labels at 43.8% L1, 43.3%
L4, 38.6% L14 and 41.7% L21 (most frequent class 11.1%). Different mixes may
cross folds. A learned readout can recover information that raw distances obscure.
Training on DSP predictions also learns their mistakes.

### Detector and reference design

Compare the existing path, [madmom CNN](https://madmom.readthedocs.io/en/v0.16.1/modules/features/key.html)
and [Essentia HPCP](https://essentia.upf.edu/reference/streaming_KeyExtractor.html)
with tuning correction and EDM profiles. Use identical windows first, then test
three tonal sections per track. Preserve per-window scores, tuning and abstentions
in an independently versioned cache. Check model redistribution terms first.
[Published AllConv results, Table 2](https://ismir2018.ircam.fr/doc/pdfs/7_Paper.pdf#page=5)
vary from 67.9% exact on GiantSteps to 79.9% on Billboard and 95.2% on classical.
These figures describe the paper's model and splits. [GiantSteps](https://github.com/GiantSteps/giantsteps-key-dataset)
is especially relevant for dance music, but its original labels come from corrections.

Use artist and mix-family holdouts. Report exact key, [weighted key score](https://mir-eval.readthedocs.io/latest/api/key.html),
coverage and calibration separately by reference source. Keep a manually checked
subset including disagreements. Fit a small regularised classifier over cached
L1–L4 excerpts and compare its calibrated probabilities with DSP and CNN outputs.
For mapping, average Camelot vectors over the predicted probabilities, allowing
ambiguous tracks to exert less pull. Compare key agreement **against held-out
references** alongside original L4 neighbour retention and listening tests.

[ReccoBeats](https://reccobeats.com/docs/apis/get-audio-features) accepts ISRC
and Spotify IDs. The external-library snapshot has 717 distinct nonempty ISRCs,
with unknown local overlap. [GetSongBPM](https://getsongbpm.com/api) requires
a backlink. Make lookup opt-in, verify mix title and duration, store provenance
and retrieval date subject to provider terms, and preserve manual overrides.
Never evaluate a fusion using the same metadata as both input and reference.

### Embedded metadata check

Read one accessible local file per cached fingerprint under configured roots,
matching modification time within 10 ms and skipping unallocated files. Of
14,245 files, 11,415 supplied a key (standard notation, Camelot or Open Key)
and 5,024 had a positive numeric BPM. TKEY/initialkey and equivalent fields
do not establish who supplied the value. No publisher verification or remote
lookup was performed. Different releases of a fingerprint can carry other tags.

* Cached DSP matched 4,523 keys exactly (39.6%) and 5,684 tonics (49.8%).
  BPM agreed within 4% for 3,754 (74.7%), or 4,577 (91.1%) allowing half/double.
* 9,965 key references were minor. A five-fold ridge model trained directly on
  these tags scored 63.9%, 64.2%, 58.4% and 62.2% on L1, L4, L14 and L21.
  **None got a single major key exactly right.** Report mode-specific recall.
* On the first 3,000 tagged fingerprints in shuffled order, before projection,
  L4 neighbours shared the embedded key 36.8% of the time (55.9% compatible).
  Adding 5% DSP key gave 38.5% (58.2% compatible), and 20% gave 38.5% (57.3%).
  The large improvement in colour agreement overstates the independent benefit.

Using those same 3,000 as a fixed test set and training on the remaining 8,415
(unit L4, logistic regression C=100), exact agreement was:

| Method | Overall | Major (381) | Minor (2,619) |
|---|---:|---:|---:|
| Cached DSP | 39.0% | 22.6% | 41.4% |
| Logistic | 62.8% | 19.2% | 69.1% |
| Class-balanced logistic | 57.9% | 33.9% | 61.4% |

Using balanced predictions in the 5% and 20% blends yielded 42.8% and 47.3%
exact neighbour agreement with tags (63.8% and 65.1% compatible) before
projection. The test tags were excluded from training. These exploratory splits
do not control for artist or remixes. On a separate sampling procedure (first
1,000 readable tagged-header MP3s in cache order, first 100 key-labelled matches
in shuffled fingerprint order), madmom CNN on the standalone excerpt matched
46 tags vs 42 for cached DSP. Samples can overlap. This small difference does
not establish a winner.
