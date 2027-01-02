# Layout evaluation (offline precomputed maps)

Generates reproducible 2-D maps — plus explicitly registered 3-D siblings in the
paired sets — over the *same* cached library embeddings for the browser eval
gallery. It is **read-only** over the production caches: it gathers
the composite matrix exactly like the interactive projection, fits its own
openTSNE/UMAP models, and writes JSON artifacts under `data/layout-evaluation/<set>/`
(gitignored with the rest of `data/`). It never writes to the production layout
cache, the t-SNE fit cache, or MP3 tags. The projection machinery it reuses is in
`audio_pipeline.md` → *Projection methods* / *Composite vector construction*.

**Baseline.** `baseline` is the original gallery control: openTSNE over PCA50 with
the production perplexity/seed, the frozen default source weights, feature mask and
blend, at a **frozen 500/250 budget** — the original openTSNE library default. It is
fully **unsupervised**: it fits the raw composite matrix with no folder/tag
supervision, and the other base recipes are fitted over that same fixed input and
aligned onto the baseline by an orthogonal rotation/reflection only (no warp). The
label says "production default" because recipes and labels are frozen artifact
identity (`label` is hashed into the revision); the current production default fit
is the hierarchical k-means cluster tree (`DEFAULT_PROJECTION_METHOD="hierarchical"`,
described in `audio_pipeline.md` → *Projection methods* and below). Treat the
500/250 baseline as a historical control, not a production measurement.

The opt-in flat path (`method=tsne`) uses the 16-level fraction chain with
`OPENTSNE_MULTILEVEL_FRACTIONS` / `OPENTSNE_COARSE_ITERATION_BUDGET` /
`OPENTSNE_PERPLEXITY_GAMMA` in `backend/embeddings/projection_config.py` (the
wide-fraction `wide_gamma4` schedule; see the decision note below).

Each output artifact holds the `{path, x, y}` positions for the whole evaluated
cohort; an artifact whose recipe is 3-D adds a finite `z` to every position. Paired
groups carry a 2-D base and an explicit `_3d` sibling with `dims` / `group`
metadata; the two are aligned onto **dimension-specific** references, so their x/y
are not guaranteed to coincide.

**Cohort.** The built-in generator (`precompute_layout_evaluation`) uses
`load_infos(scope="library")`: the configured **library roots only**, external
roots excluded (the same cohort the interactive library-only fit uses). On this
library that is **7,153 tracks** — a frozen historical cohort, not the all-roots
production set. The all-roots production benchmark measures a different,
**15,571-track** eligible set (15,574 fingerprinted); the hierarchy-tree full-catalog
run below measured **15,715 eligible rows** (15,719 fingerprinted at run time). The
counts differ because the runs were taken at different times on the mutable track
cache; do not compare counts across cohorts without noting which run they came from.
Artifacts are keyed by their own dataset fingerprint/revision, so a regenerated set
with a changed cohort is a new rating identity.

**The sets.** A set is a directory of artifacts generated with one recipe list;
the gallery serves only names in the authoritative
`backend/embeddings/layout_evaluation.py` `GALLERY_SETS` registry. A new built-in
set is registered there once and the CLI, allowlist and `?set=` resolution derive
from it. **Recipe parameters (weights, perplexities, budgets, fractions) live in
`layout_evaluation.py`; this document does not duplicate them.**

| Set | Recipes | Purpose |
|-----|---------|---------|
| `base` (default) | baseline, pca2, pca25, tsne_budget, umap2_n15, umap2_n60, umap_tsne, tsne_umap_init | original eight-map gallery: dimensionality, iteration budget, UMAP variants |
| `budget` | baseline + tsne_budget100, tsne_budget150, tsne_budget | total t-SNE iteration count; the 500/250 baseline is the reference |
| `scale` | tsne_budget100 (control) + tsne_p60, tsne_p120, tsne_multiscale30_120 | the perplexity axis |
| `early` | tsne_budget100 (control) + tsne_early150, tsne_early100 | early-exaggeration phase length at the frozen 100-iteration control budget |
| `mixes` | tsne_budget100 (control) + tsne_rhythm_forward, tsne_texture_style | source weights: rhythm-led vs timbre/semantics-led |
| `ablation` | tsne_budget100 (control) + tsne_maest_supervised, tsne_maest_only | dropping whole blocks (rhythm+CLAP, then supervised) |
| `hierarchy` | tsne_early100 (control) + tsne50_plain + six `tsne_sample*` maps | two-level sample-initialisation: coarse fit on a sample, then a full refinement from it |
| `hierarchy-budget` | tsne_early100 / tsne50_plain / sample1000_early0 controls + seven coarse-budget `tsne_sample1000_*` maps | coarse budget swept at fixed final 100/0 |
| `hierarchy-depth` | two-level small samples (100/250) + three `tsne_chain*` maps | how deep the sample hierarchy can go: nested multilevel chains |
| `hierarchy-tuning` | tsne_chain50_250_1000 + four chain variants | isolate the global-shape budget around the shallow 50→250→1000 chain |
| `hierarchy-distribution` | tsne_chain50_250_1000_final50 + four variants | where the normal-iteration budget is spent across the chain's levels |
| `hierarchy-heuristic` | tsne_chain50_250_1000_final50 + six `tsne_geo*_*` geometric chains | exponential level sizes, sqrt normal-iteration schedule, per-level perplexities |
| `hierarchy-fractions` | tsne_geo8_combined + three `tsne_fraction_g*` maps | size-adaptive fraction chains (`round(n·f)` level sizes) |
| `hierarchy-density` | tsne_geo8_combined + `tsne_density2/4/8/16` + `tsne_continuous16` | how deep a fixed 541-normal fraction chain can go, plus a 1-iteration-per-stage stress |
| `hierarchy-gamma` | `tsne_density4` (flat-30 control) + `tsne_gamma0/05/1/2/4` | per-level perplexity schedule (gamma exponent) over the density4 geometry |
| `hierarchy-combination` | `tsne_continuous16` / `_wide` / `_wide_gamma4` and their three explicit `_3d` siblings | continuous 16-stage vs wider 1/256→1/16 span vs gamma-4 schedule; paired 2-D/3-D groups |
| `hierarchy-tree` | `tsne_early100` (matched-budget reference) + `hierarchy_tree_jitter` + `hierarchy_tree_guided` | recursive k-means cluster-tree prototype: jitter vs affinity guidance, then a 100/100 full-data smoothing pass |
| `genre`, `genre-directed`, `genre-logits-ab` | externally generated (`backend.experiments.genre_space maps --gallery-output …`) | genre representations over the offline cohort (schema-1, virtual paths); see `research.md` → *Offline genre benchmark* |
| `folder-separation` | externally generated (`backend.benchmark_production_projection --gallery-output …`), paired 2-D/3-D | historical `genre_full` map with semantic folder weighting on vs off |
| `folder-cheap` | externally generated, six paired 2-D/3-D groups | cheap folder-basis comparison: unweighted vs centroid-only and randomized-SVD bases, plus late-exaggeration variants |

Each set's **first recipe is its alignment reference** (derived from
`GALLERY_SETS`): judge the maps by ear and ratings, not by which looks more spread
out. For paired sets, the base is the alignment reference of its own dimension and
the `_3d` siblings align onto that base's `_3d` map. A 2-D recipe and its
`_3d` sibling inherit everything except identity/dimension/group, so a pair differs
only by output dimensionality (`dims=3`, `group=<base id>`).

### Generate

`--set` selects a built-in set's recipes, reference and default output directory
from `GALLERY_SETS`; `--recipes` remains available for an ad-hoc list. The two are
mutually exclusive, and `--output` / `--reference` override the set defaults.

```bash
# Base eight-map gallery → <data-dir>/layout-evaluation (the default the server serves)
python -m backend.precompute_layout_evaluation --set base

# Every other built-in set → <data-dir>/layout-evaluation/<set>
python -m backend.precompute_layout_evaluation --set budget
python -m backend.precompute_layout_evaluation --set hierarchy-tree

# Common options
python -m backend.precompute_layout_evaluation --set base --data-dir data \
  --root /path/to/music --limit 200 --seed 42 --threads 8 -v
```

`run_generation` writes an `in_progress` manifest **before** the first fit (so an
older `complete` manifest cannot masquerade as this run), rewrites it after each
recipe, and ends `complete` / `partial` / `failed`. Per-recipe `status`/`reason`
and the dataset fingerprint, seed, source/version environment and timings are in
the manifest and each artifact, so an interrupted or partial run is inspectable.

Other options: `--data-dir` is the cache dir (`TRACKSPACE_DATA_DIR` or `data/`);
`--root` overrides `roots.json` with one library root; `--limit` caps tracks for a
smoke run; `--sources` selects a source subset (single-lens weights, not the frozen
default mix); `--reference` overrides the set's alignment reference; `--seed` is
the fit/PCA/order seed (default 42); `--threads` is `n_jobs` (-1 = all cores).

The `genre*` and `folder-*` sets are **externally generated**: `--set <name>` is
accepted by the gallery route but rejected by this CLI with a pointer to the owning
tool. Use:

```bash
# Genre-space maps (see `research.md` → Offline genre benchmark for cohort/extract/score)
python -m backend.experiments.genre_space maps \
  --manifest data/genre-space/first/cohort.json \
  --artifacts data/genre-space/first/vectors \
  --gallery-output data/layout-evaluation/genre-directed \
  --output data/genre-space/first/directed-maps \
  --recipe-set directed

# Folder on/off / cheap folder-basis comparison
python -m backend.benchmark_production_projection \
  --data-dir data --scope all --recipe genre_full \
  --cases native,folders-off --dims 2,3 \
  --gallery-output data/layout-evaluation/folder-separation
```

See `backend/benchmark_production_projection.py` for the case names and full
`folder-cheap` invocation.

**Provenance warning (`folder-*`).** The recorded `folder-separation` artifacts are
historical: they were fitted with the **legacy exact-SVD `full` folder basis at
folder boost 6 / depth 3**, before production adopted the centroid-only basis at
boost 2.4 (`FROZEN_FOLDER_BOOST`). Regenerating now produces a **new** gallery with
different labels/revisions, not the frozen artifacts — keep the old artifacts to
inspect the historical comparison. There is no CLI knob for a historical boost.
`folder-cheap` compares cheap folder-basis solvers (centroids, randomized-SVD
approx) and late-exaggeration variants; its relative basis comparison was measured
at the historical boost 6 and is not a claim about current production at 2.4. All
its maps are scored against the same unweighted PCA matrix; prepare is measured once
per basis (not per repeat), so cold/warm prepare timings are not apples-to-apples.
Folder weighting is a soft semantic basis (`backend/embeddings/semantic_weighting.py`),
not a hard folder boundary. Per-artifact timings are the first measured fit in its
first measured round; `seed` is the CLI sampling/order/metric seed and `fit_seed` is
the production optimizer seed (42), which `--seed` never changes.

### Hierarchy set catalogue and invariants

The `hierarchy*` sets are nested random-landmark / sample-initialisation
explorations (distinct from the k-means tree below). Recipe ids, level sizes,
budgets, fractions, schedules and references live in `GALLERY_SETS` /
`RECIPES_BY_ID` in `layout_evaluation.py`; run any set via `--set <name>`.

Key invariants across them:

- **Budgets are written normal/early** (e.g. `100 / 0` = 100 normal iterations, no
  early-exaggeration phase).
- **Two-level sample init** fits a coarse t-SNE on a deterministic uniform sample,
  expands full rows onto nearest landmarks (+ deterministic jitter), then refines.
  A map's artifact timings record the whole pipeline under `tsne` plus
  informational `tsne_coarse` / `tsne_expand` / `tsne_refine` keys (not summed again
  into `total`).
- **Multilevel chains** nest sample levels (coarsest → … → full) with per-level
  `normal/early` budgets stored in the artifact's `recipe` record; timings add
  informational `tsne_level0`/…, `tsne_expand`, `tsne_final` keys.
- **Size-adaptive fraction chains** name level sizes as fractions of the runtime
  dataset (`round(n·f)`) and resolve schedules from actual `n`; normal budgets come
  from an automatic `round(50·√(n/count))` formula on the fraction sets, or a fixed
  total budget split by inverse-sqrt-of-fraction weight on the density sets.
- **Perplexity gamma schedule**: `p(t) = 30 + 50·(1 − t)^gamma`, `t` log-scaled
  between the chain's bottom fraction and `n` (clamped 0..1); gamma 4 keeps coarse
  levels low for longer.
- **Effective perplexity clipping**: openTSNE caps perplexity at `(count − 1) / 3`,
  so small levels get a lower **effective** perplexity than requested. Labels name
  the requested schedule; read each artifact's `effective_schedules` (exact
  `(count, normal, early, perp)` stages per size) when the schedule matters.
- **3-D siblings**: paired sets fit the same input matrix in 2-D and 3-D and align
  each onto its own dimension's reference, so x/y need not coincide between a pair;
  compare by ear, ratings and the scaling benchmark.
- `hierarchy-tree` recipes use method `hierarchical` (recursive k-means cluster
  tree) with jitter vs affinity-guided expansion plus a 100/100 full-data
  smoothing pass; `tsne_early100` is the matched-budget flat reference.

> **Decision — default flat schedule scope.** The `wide_gamma4` schedule
> (`1/256→1/16`, 16 levels, gamma 4, final 50/0) was the visual winner on this
> library's frozen default-recipe composite vectors. Its schedule depends only on
> the runtime row count and output dimensionality, never on source weights, so it
> was adopted on that weight/genre-agnostic basis as the **opt-in flat
> `method=tsne` production schedule** (the constants in `projection_config.py`),
> used for every source mix including the genre lens on that path. This adoption
> applies **only to the opt-in flat t-SNE method** — the production default is now the hierarchical
> k-means cluster tree, not the flat chain. The adoption decision did **not** rate or
> benchmark genre vectors themselves; reading it as evidence of genre-lens quality
> would be an extrapolation. No further selection experiment is planned.

### Scaling benchmark (`backend/benchmark_layout_scaling.py`)

A reproducible **wall-clock** benchmark for how `fit_recipe` scales with library
size, from a small subset up to the full eligible track set — reusing the same
canonical composite input the interactive projection uses (frozen
sources/weights/mask/blend, `prepare_projection_input`). It writes no layout,
fit-cache, gallery, or MP3 data (the cache constructors may still create
schema/metadata/WAL) and writes one JSON artifact. Its cohort is the
**library-root** selection (`load_infos` scope `library`, external roots
excluded — 7,153 tracks here); it is **not** the all-roots production cohort.
**Below ~10k tracks** openTSNE auto-selects its Barnes-Hut engine, so the whole
`500 → full-library` range runs BH — no gradient-method or FFT branch is
implemented, so a library-root cohort of `>= 10k` eligible tracks is **refused**
rather than measured on the wrong engine. Use
`backend/benchmark_production_projection.py` for the 15,571-track all-roots set.
The numbers are timings on this machine/this data, not cross-library speedup
claims. Its per-recipe local metric uses `layout_fidelity.neighbourhood_recall`
(sample 256); the shared fidelity harness also provides trustworthiness,
near-duplicate collapse, weight hold-out and derivative checks documented in
`audio_pipeline.md` → *Layout fidelity harness*.

```bash
# Default recipes × sizes 500,1000,2000,4000 (+ the full eligible set, always last)
.venv/bin/python -m backend.benchmark_layout_scaling \
  --data-dir data --sizes 500,1000,2000,4000 --repeats 3 --threads 8 --seed 42
# → data/layout-evaluation/hierarchy-scaling.json

# Any recipe subset over the full eligible set (always appended/deduped)
.venv/bin/python -m backend.benchmark_layout_scaling \
  --data-dir data --sizes 7153 \
  --recipes tsne_density4,tsne_gamma0,tsne_gamma05,tsne_gamma1,tsne_gamma2,tsne_gamma4 \
  --repeats 3 --threads 8 --seed 42 \
  --output data/layout-evaluation/hierarchy-gamma-timings.json

# Paired hierarchy-combination run: 2-D bases + explicit 3-D siblings
.venv/bin/python -m backend.benchmark_layout_scaling \
  --data-dir data --sizes 1000,2000,4000,7153 \
  --recipes tsne_continuous16,tsne_continuous16_wide,tsne_continuous16_wide_gamma4,tsne_continuous16_3d,tsne_continuous16_wide_3d,tsne_continuous16_wide_gamma4_3d \
  --repeats 3 --threads 8 --seed 42 \
  --output data/layout-evaluation/hierarchy-combination-timings.json
```

The recipe ids in each benchmark invocation mirror the corresponding `GALLERY_SETS`
entry; pairing a 2-D base with its registered `_3d` sibling in one invocation shares
sizes, seed, threads and distance pairs. Each size is a seeded nested prefix of one
row permutation (a size's tracks are a superset of every smaller size's). Per size,
every recipe gets one **warmup** fit (excluded from timings and scoring), then
`--repeats` measured **rounds** — each round visits every recipe in its own
deterministic shuffle, so no recipe systematically runs first/last. Because the
benchmark gathers one canonical PCA50 t-SNE input, it **accepts only** recipes with
`pca_dim=50`, no source mix, and a `tsne` / `tsne_sample_init` /
`tsne_multilevel_init` method — a UMAP or source-mix recipe would
fit a different input geometry and is rejected up front, before the gather. Output
dimension is **not** a compatibility axis: a 2-D recipe and its explicit 3-D sibling
fit the same matrix and are scored by the same metrics, so a paired run lists both.
The numerical BLAS/OpenMP threads are bound with **threadpoolctl** around each
size's whole fit block, and each fit's wall-clock is taken *inside* that context
immediately before the call, excluding threadpoolctl setup.

The JSON records the actual per-round recipe orders, raw wall-clock samples of the
whole `fit_recipe` (its own PCA + t-SNE) plus the per-stage keys, median/min/max
summaries, the recipe params + revision, and three **untimed** quality metrics for
the first measured map of each recipe: neighbourhood recall @10 (the back-compat
`fidelity` field) and @100 (`fidelity100`, both Euclidean over the canonical PCA50),
and a broad-distance **Spearman** rank correlation (`broad_distance_spearman`, 2048
seeded random pair distances — PCA50 Euclidean vs the map's low-dimensional
Euclidean distance, 2-D or 3-D, the same pairs for every recipe at a size). The
Spearman is a rank-correlation **proxy** of whether the layout keeps broad pairwise
distances ranked like the high-dim space — NOT proof that t-SNE distances are
globally meaningful; a degenerate layout records it as a null score rather than a
fabricated zero. These are indicative, not proof of global quality. For
size-adaptive multilevel recipes each size's entry also records an
`effective_schedules` map: the exact `(count, normal, early, perp)` coarse stages
the recipe resolved at that size (from the actual subset size, not the full
library), so a run tracks what each measured fit actually did. The JSON is written
with `complete: false` **before** the expensive gather and checkpointed after each
size, so a bounded run keeps its partial results.

**Paired 2-D/3-D report.** Pair a base and its registered `_3d` sibling by `group`
(never by string suffix) and report the speed ratio plus same-size matched metrics:

```bash
.venv/bin/python - <<'PY'
import json
from backend.embeddings.layout_evaluation import RECIPES_BY_ID

pairs = {}
for rid, recipe in RECIPES_BY_ID.items():
    pairs.setdefault(recipe.group or rid, {})[recipe.dims or 2] = rid

report = json.load(open("data/layout-evaluation/hierarchy-combination-timings.json"))
for size, block in report["results"].items():
    for group, by_dims in sorted(pairs.items()):
        if 2 not in by_dims or 3 not in by_dims:
            continue
        if by_dims[2] not in block["recipes"] or by_dims[3] not in block["recipes"]:
            continue
        two, three = (block["recipes"][by_dims[d]] for d in (2, 3))
        ratio = three["timings"]["total"]["median"] / two["timings"]["total"]["median"]
        print(
            f"{size:>5} {group:<34} 3D/2D speed {ratio:.2f}x  "
            f"recall@10 {two['fidelity']:.3f}/{three['fidelity']:.3f}  "
            f"broad rho {two['broad_distance_spearman']:.3f}/"
            f"{three['broad_distance_spearman']:.3f}"
        )
PY
```

The 2-D recipe's params omit `dims`/`group` (`None` means 2-D / its own id); the
3-D sibling records `dims: 3` and `group: <base id>`. A ratio is only meaningful
when both rows come from the **same** benchmark invocation, size and seed.

### Artifact fidelity scoring (`backend/score_layout_evaluation.py`)

Scores **already-generated** gallery artifacts without refitting any map: it reads
each completed recipe's stored `positions`, re-gathers the canonical PCA50
reference of that artifact's own source weights from the current caches, and applies
the shared fidelity harness (`neighbourhood_recall` @10/@100, `trustworthiness`,
`near_duplicate_collapse`) plus the scaling benchmark's `broad_distance_spearman`.
Sample 256, seed 42, 2,048 broad pairs (pair seed 1042, matching a single-size
scaling run). Writes `data/layout-evaluation/artifact-fidelity.json`.

```bash
.venv/bin/python -m backend.score_layout_evaluation --data-dir data \
  --output data/layout-evaluation/artifact-fidelity.json
```

**Reference-drift caveat.** Artifacts do not store their original high-dimensional
matrix, so the reference is re-gathered from the current cache. The scored cohorts
are the 7,153 artifact paths, but the current cache now has 7,166 tracks and its
vectors changed since the artifacts were generated: the archived fingerprints
(`94bf0a81…` for `base`/`budget`/`scale`/`early`/`mixes`/`ablation`, `d2a8c7f6…`
for `hierarchy*`) do not match the current reference fingerprint. Absolute values
here are therefore **not** comparable to the earlier scaling/ramps reports (e.g.
`tsne_early100` scores recall@10 `0.2672` here vs `0.4242` on the October cache);
relative comparisons within this table are the usable signal. The JSON records
both fingerprints and counts per set.

Scores for the nine previously unscored sets (`f@10` = `fidelity`, `f@100` =
`fidelity100`, `rho` = broad-distance Spearman, `trust` = trustworthiness,
`collapse` = `collapsed_track_share`):

| Set | Map | f@10 | f@100 | rho | trust | collapse |
|-----|-----|------|-------|-----|-------|----------|
| base | baseline | 0.2719 | 0.3830 | 0.623 | 0.9739 | 0.1016 |
| base | pca2 | 0.0402 | 0.1406 | 0.739 | 0.8128 | 0.0469 |
| base | pca25 | 0.2512 | 0.3714 | 0.628 | 0.9749 | 0.0820 |
| base | tsne_budget | 0.2648 | 0.3813 | 0.614 | 0.9729 | 0.0820 |
| base | umap2_n15 | 0.1844 | 0.3654 | 0.668 | 0.9584 | 0.0039 |
| base | umap2_n60 | 0.1680 | 0.3608 | 0.672 | 0.9518 | 0.0000 |
| base | umap_tsne | 0.2051 | 0.3680 | 0.577 | 0.9713 | 0.0117 |
| base | tsne_umap_init | 0.2699 | 0.3784 | 0.622 | 0.9753 | 0.0898 |
| budget | baseline | 0.2719 | 0.3830 | 0.623 | 0.9739 | 0.1016 |
| budget | tsne_budget100 | 0.2563 | 0.3788 | 0.608 | 0.9727 | 0.0508 |
| budget | tsne_budget150 | 0.2637 | 0.3821 | 0.609 | 0.9739 | 0.0625 |
| budget | tsne_budget | 0.2648 | 0.3813 | 0.614 | 0.9729 | 0.0820 |
| scale | tsne_budget100 | 0.2563 | 0.3788 | 0.608 | 0.9727 | 0.0508 |
| scale | tsne_p60 | 0.2461 | 0.3889 | 0.628 | 0.9731 | 0.0625 |
| scale | tsne_p120 | 0.2277 | 0.4018 | 0.648 | 0.9740 | 0.0664 |
| scale | tsne_multiscale30_120 | 0.2324 | 0.4005 | 0.638 | 0.9732 | 0.0469 |
| early | tsne_budget100 | 0.2563 | 0.3788 | 0.608 | 0.9727 | 0.0508 |
| early | tsne_early150 | 0.2648 | 0.3807 | 0.612 | 0.9745 | 0.0469 |
| early | tsne_early100 | 0.2586 | 0.3810 | 0.607 | 0.9756 | 0.0352 |
| mixes | tsne_budget100 | 0.2563 | 0.3788 | 0.608 | 0.9727 | 0.0508 |
| mixes | tsne_rhythm_forward | 0.2336 | 0.3170 | 0.516 | 0.9571 | 0.0391 |
| mixes | tsne_texture_style | 0.2234 | 0.3752 | 0.663 | 0.9712 | 0.0352 |
| ablation | tsne_budget100 | 0.2563 | 0.3788 | 0.608 | 0.9727 | 0.0508 |
| ablation | tsne_maest_supervised | 0.3082 | 0.4306 | 0.580 | 0.9855 | 0.0312 |
| ablation | tsne_maest_only | 0.3223 | 0.4223 | 0.534 | 0.9810 | 0.0586 |
| hierarchy | tsne_early100 | 0.2672 | 0.3847 | 0.607 | 0.9771 | 0.0625 |
| hierarchy | tsne50_plain | 0.2520 | 0.3767 | 0.605 | 0.9696 | 0.0352 |
| hierarchy | tsne_sample500 | 0.2594 | 0.3815 | 0.598 | 0.9739 | 0.0352 |
| hierarchy | tsne_sample1000 | 0.2617 | 0.3842 | 0.602 | 0.9760 | 0.0391 |
| hierarchy | tsne_sample2000 | 0.2598 | 0.3805 | 0.601 | 0.9735 | 0.0391 |
| hierarchy | tsne_sample1000_early0 | 0.2637 | 0.3838 | 0.616 | 0.9754 | 0.0352 |
| hierarchy | tsne_sample1000_final50 | 0.2469 | 0.3785 | 0.608 | 0.9697 | 0.0273 |
| hierarchy | tsne_sample1000_coarse50 | 0.2602 | 0.3861 | 0.607 | 0.9753 | 0.0312 |
| hierarchy-budget | tsne_early100 | 0.2672 | 0.3847 | 0.607 | 0.9771 | 0.0625 |
| hierarchy-budget | tsne50_plain | 0.2520 | 0.3767 | 0.605 | 0.9696 | 0.0352 |
| hierarchy-budget | tsne_sample1000_early0 | 0.2637 | 0.3838 | 0.616 | 0.9754 | 0.0352 |
| hierarchy-budget | tsne_sample1000_coarse10e100 | 0.2664 | 0.3818 | 0.616 | 0.9756 | 0.0430 |
| hierarchy-budget | tsne_sample1000_coarse25e100 | 0.2621 | 0.3798 | 0.616 | 0.9728 | 0.0469 |
| hierarchy-budget | tsne_sample1000_coarse50e100 | 0.2555 | 0.3822 | 0.617 | 0.9752 | 0.0547 |
| hierarchy-budget | tsne_sample1000_coarse500e100 | 0.2625 | 0.3841 | 0.613 | 0.9761 | 0.0430 |
| hierarchy-budget | tsne_sample1000_coarse100e0 | 0.2625 | 0.3811 | 0.610 | 0.9741 | 0.0430 |
| hierarchy-budget | tsne_sample1000_coarse100e25 | 0.2598 | 0.3794 | 0.630 | 0.9728 | 0.0312 |
| hierarchy-budget | tsne_sample1000_coarse100e50 | 0.2574 | 0.3829 | 0.638 | 0.9753 | 0.0430 |
| hierarchy-depth | tsne_early100 | 0.2672 | 0.3847 | 0.607 | 0.9771 | 0.0625 |
| hierarchy-depth | tsne50_plain | 0.2520 | 0.3767 | 0.605 | 0.9696 | 0.0352 |
| hierarchy-depth | tsne_sample1000_early0 | 0.2637 | 0.3838 | 0.616 | 0.9754 | 0.0352 |
| hierarchy-depth | tsne_sample100_early0 | 0.2668 | 0.3881 | 0.637 | 0.9757 | 0.0391 |
| hierarchy-depth | tsne_sample250_early0 | 0.2664 | 0.3808 | 0.612 | 0.9756 | 0.0430 |
| hierarchy-depth | tsne_chain100_500_2000_final100 | 0.2590 | 0.3804 | 0.599 | 0.9751 | 0.0391 |
| hierarchy-depth | tsne_chain100_500_2000_final50 | 0.2484 | 0.3802 | 0.598 | 0.9709 | 0.0508 |
| hierarchy-depth | tsne_chain50_250_1000 | 0.2602 | 0.3779 | 0.551 | 0.9755 | 0.0508 |

**Conclusions (on this current reference; relative differences are small):**

- **Do 500/1000/2000 coarse landmarks survive refinement?** No measurable benefit
  at the matched 100/100 final budget: sample1000 is the best sample
  (`f@10 0.2617`, `f@100 0.3842`) but still trails the flat `tsne_early100`
  control (`0.2672`/`0.3847`/`rho 0.607` vs `0.602`); sample500 and sample2000 are
  slightly lower. All three are within ~0.008 recall of each other and of the
  control — refinement erases the coarse-sample advantage more than it preserves
  landmarks.
- **Is there a coarse-budget floor?** No meaningful one. At fixed final 100/0,
  a coarse 10/100 pass (`coarse10e100` `0.2664`/`0.3818`/`rho 0.616`) already
  matches the coarse 100/100 control (`tsne_sample1000_early0`
  `0.2637`/`0.3838`/`rho 0.616`); 25/50/100/500 normal iterations show no ramp
  (coarse500 `0.2625`/`0.3841`). The coarse-early sweep (0/25/50/100 at coarse
  100 normal) is also flat, with only `rho` drifting up with early iterations
  (`0.610 → 0.638`). A minimal ~10-iteration coarse pass suffices; extra coarse
  budget buys no local fidelity.
- **Does multilevel depth beat a two-level map at the same final budget?** No.
  `chain100_500_2000_final100` (three-level chain, final 100/0) scores
  `0.2590`/`0.3804`/`rho 0.599`, below the two-level `tsne_sample1000_early0`
  (`0.2637`/`0.3838`/`rho 0.616`); `chain50_250_1000` scores
  `0.2602`/`0.3779`/`rho 0.551` vs `tsne_sample250_early0`
  (`0.2664`/`0.3808`/`rho 0.612`). `chain100_500_2000_final50` is roughly even
  with plain 50/50 on recall (`0.2484` vs `0.2520`) but lower on `rho`. Deeper
  nesting does not help at equal final budget.
- Other sets: UMAP variants lose local recall vs t-SNE (`f@10 0.168–0.205` vs
  `0.26–0.27`) with slightly higher broad `rho`; `pca2` is far worse locally
  (`f@10 0.040`) but ranks broad distances best (`rho 0.739`), as expected for a
  global linear projection. Mix and ablation recipes are scored against their
  **own** weighted input, not the default control's reference: `rhythm_forward`
  preserves its own input poorly (`f@100 0.317`, `rho 0.516`), while
  `texture_style` keeps broad rank order well (`rho 0.663`) but lower local recall
  (`f@10 0.223`). The ablations (`maest_supervised`,
  `maest_only`) score high against their own reduced input (`f@10 0.308/0.322`)
  but lower broad `rho` (`0.580/0.534`) — dropping blocks makes the smaller input
  easier to preserve locally while changing the global geometry. Perplexity
  `p60/p120` trades `f@10` down for `f@100`/`rho` up (`0.246→0.228`, `0.389→0.402`,
  `rho 0.628→0.648`).

Requires **openTSNE** (the t-SNE recipes); the four UMAP recipes need
**umap-learn**. **threadpoolctl** (already installed via scikit-learn) is declared
as a direct dependency for the thread-cap. All are in `requirements.txt`. Any
missing dependency is reported as a clear per-recipe error status, never silently
skipped.

### Production projection benchmark (`backend/benchmark_production_projection.py`)

Bounded benchmark of the **production projection fit** at any library size: canonical
recipe → composite gather + folder-semantic weighting → production PCA50 → the
production hierarchical cluster-tree layout (`_fit_hierarchical`, the app default).
The flat multilevel `_fit_tsne` chain stays available through `--cases flat` or
`--layout-mode tsne`; dynamic engine/theta cases (`bh`, `fft`, `thetaNN`) always run
flat. The named `centroids-bh` control keeps the hierarchical layout and forces
Barnes-Hut on every openTSNE pass (coarse, per-level and full-data final) while
using the exact same `centroids` input, recipe and seed as `centroids`; compare the
pair to separate engine selection from basis/recipe changes before setting recall
tolerances. (The hierarchy is also benchmarked separately by
`backend/benchmark_hierarchical_layout.py` below.) It records weighted/unweighted
prepare, `basis_estimate` (a difference estimate, not an isolated timer), PCA,
per-stage fit timings, resolved engines, threadpool settings and fidelity. Gallery
artifacts and manifests carry the forced `engine`/`theta` provenance alongside
`folder_basis_mode` and `layout_mode`. It
writes no MP3 tags, production layouts, or in-flight fits; cache constructors may
create schema/metadata/WAL. `pipeline_estimate = prepare + PCA + fit` excludes
HTTP, queue wait, Nyström placement, the weight Jacobian, and the 3-D reference fit.
The `native` case still uses the legacy `full` folder basis; pass `--cases
centroids` (or the production folder params) for today's centroid-only input.

```bash
.venv/bin/python -m backend.benchmark_production_projection \
  --cases native,centroids,flat,folders-off,bh,theta07,theta09,exag2,exag4 \
  --dims 2,3 --scope all --recipe genre_full --repeats 3 \
  --output data/layout-evaluation/production-axes.json
```

Historical full-scope artifacts on this library (`production-axes.json`:
15,574 fingerprinted → **15,571 eligible**; `production-benchmark.json`: earlier
pilot with an old double-counted `end_to_end_cold` field) timed the benchmark's
`native` case — the **legacy exact-SVD `full` folder basis at folder boost 6 /
depth 3**, recorded in their `recipe_params`. They are historical full-basis
numbers, not the current centroid-only 2.4 production prepare; do not quote their
prepare time as today's production cost. For current engine selection and prepare
costs see `audio_pipeline.md` → *Projection methods*.

Use `centroids` for production inputs: the benchmark's `native` and `bh`
cases use the full folder basis. `centroids-bh` is the paired Barnes-Hut engine
control for `centroids` (`--cases centroids,centroids-bh`); it shares the same
input preparation, so the extra case costs only fits. Crossover timings are
hardware-dependent.

### Hierarchical cluster-tree prototype

This is distinct from the `hierarchy*` eval sets above: those are nested *random
landmark* chains, while `backend/embeddings/hierarchical_layout.py` builds a real
recursive k-means tree in PCA50, lays out the coarsest cluster centroids, expands
each child level around its parent with bounded seeded jitter (or a clipped
cross-parent affinity pull), refines each level with a short openTSNE pass, then
finishes with a short full-data openTSNE smoothing pass. **It is now the production
default** (`method=hierarchical`); the flat multilevel chain stays available as
`method=tsne` through the API / Advanced → Layout switch and through the
`hierarchy-tree` comparison set + benchmark below. The production hierarchy uses
jitter expansion and the existing incremental-transform/cache path; the perplexity
slider overrides the final-fit perplexity (2–100) in both modes.

**Discovery.** Trackspace's projection input is one point per track (no frames or
segments), a composite of weighted source blocks: currently `1941` columns (the
legacy `production-benchmark.json` 4615-column matrix is historical), PCA50 for
every t-SNE eval recipe, with folder centroid weighting applied to the CLAP span.
Similarity/NN evaluation uses neighborhood recall on the PCA input (native
retrieval is not a separate ANN index here), and broad-distance Spearman is the
global proxy. The interactive library has ~7.2k tracks and the all-roots production
cohort ~15.7k; preparation (composite gather + centroid basis) is ~0.5 s warm and
PCA is ~0.05 s, so the expensive leg is the t-SNE fit. The existing checks use 7151
eligible rows in the seeded `--limit 7153` cohort; the full catalog run below uses
all eligible rows.

```bash
# Full benchmark + side-by-side query-neighborhood HTML report
.venv/bin/python -m backend.benchmark_hierarchical_layout \
  --limit 7153 --repeats 1 \
  --output data/layout-evaluation/hierarchy-tree-benchmark.json \
  --html-output data/layout-evaluation/hierarchy-tree-report.html

# The same recipes are available to the existing eval gallery CLI
python -m backend.precompute_layout_evaluation --set hierarchy-tree
```

**Why adopted.** On the 7,151-track seeded cohort (default recipe, centroid basis,
seed 42, one measured round after warmup, recall sample 512, Spearman 8,192 pairs)
the k-means tree was ~41% faster than the flat multilevel fit at similar local
recall, slightly beat the matched-budget plain and landmark references on
recall@30/@100 and broad Spearman, and jitter gave the best cross-boundary recall
(0.369 vs 0.356 flat). Affinity guidance was not a consistent win: it helped
cross-boundary recall on the full catalog but trailed jitter on the 7,151 cohort and
cost ~1.3 s extra, so jitter became the production default and guidance stays an
experimental switch. On the **15,715-row full-catalog run** (15,719 fingerprinted at
run time) the speedup shrank (~32% jitter, ~13% guided) and the flat fit stayed
ahead on recall@10 and broad Spearman, with recall@30/@100 close; the hierarchy was
still adopted for its speed and local structure. The remaining explorer work is
viewport-driven detail/local refinement, not choosing between the two offline maps.
Recorded results/reports: `hierarchy-tree-benchmark.json`,
`hierarchy-tree-benchmark-full.json`, `hierarchy-tree-report.html`,
`hierarchy-tree-report-full.html` (self-contained side-by-side query-neighborhood
review aids, not a substitute for listening or replay tests).

The server serves the same directory it stores eval artifacts in:
`<data-dir>/layout-evaluation` (default `data/layout-evaluation`). Keep the
generator's `--output` in step with the server's `TRACKSPACE_DATA_DIR` so the
gallery reads what you generated. Set directories are generated artifacts and are
not checked in; a set has no gallery until you run its generation command.

Read-only GET routes (no write/upload surface):

- `GET /api/layout-evaluation` — the manifest: dataset fingerprint, sources/weights,
  versions, backend, and every recipe's status, timing, `dims` and paired `group`.
- `GET /api/layout-evaluation/<id>` — one recipe's `positions` (`{path, x, y}`, plus a
  finite `z` on 3-D artifacts), revision, `dims`/`group`, and timing. Only recipes the
  current manifest marks `complete` are served; traversal and unknown ids are rejected,
  and missing/corrupt/non-finite artifacts (including a 3-D artifact without a finite
  `z` on every position) return a JSON error.
- `?set=<name>` on either route selects a **named set**: the fixed subdirectory
  derived from `GALLERY_SETS` (`<data-dir>/layout-evaluation/<set>`, or the base
  dir for `base`). Accepted names are the `GALLERY_SETS` keys — `base`, `budget`,
  `scale`, `early`, `mixes`, `ablation`, `hierarchy`, `hierarchy-budget`,
  `hierarchy-depth`, `hierarchy-tuning`, `hierarchy-distribution`,
  `hierarchy-heuristic`, `hierarchy-fractions`, `hierarchy-density`,
  `hierarchy-gamma`, `hierarchy-combination`, `hierarchy-tree`, `genre`,
  `genre-directed`, `genre-logits-ab`, `folder-separation`, `folder-cheap`.
  Without it, the base (eight-map) gallery is served. Anything not on the allowlist
  is a 400.

### Browser gallery (blind eval)

Run the app normally (dev or production), then open it with the eval query param:

```
http://localhost:5173/?layout_eval=1          # dev (Vite)
http://127.0.0.1:5111/?layout_eval=1          # production build
http://localhost:5173/?layout_eval=1&layout=pca2   # open on a specific map
http://localhost:5173/?layout_eval=1&set=budget    # a named set (any GALLERY_SETS name)
http://localhost:5111/?layout_eval=1&set=hierarchy-tree # k-means tree vs flat reference
http://localhost:5111/?layout_eval=1&set=hierarchy-combination # paired 2-D/3-D
http://localhost:5111/?layout_eval=1&set=folder-separation # folder weighting on/off
http://localhost:5173/?layout_eval=1&set=genre     # the genre-space maps gallery
```

The gallery is a **read-only, single-bundle** mode: the same controller, canvas and
hover-audio path run, with a compact toolbar overlay. Maps are shown as **Map A, Map B,
…** (blind — the recipe name stays hidden until you toggle *Reveal recipe & timings*,
so first impressions are not coloured by the algorithm). A **navigation group** gets
one letter: a 2-D recipe and its explicit 3-D sibling share the letter (ratings stay
per artifact), so a paired set exposes one step per recipe rather than one per
dimensionality. Letters follow the **manifest order of a group's first recipe** (the
API serialises the manifest's JSON keys sorted, so `baseline` is always Map A). The
view is restricted to the artifact's own tracks and nothing is computed on demand:
no projection fetch, no analysis SSE, no lens/scope/weight work.

From the toolbar you can:

- **Select / ‹ ›** — switch groups; positions animate on the shared canvas frame and
  selection, colour and filters stay stable.
- **3** — for a paired group, switch between its 2-D and 3-D artifact. The 3-D map
  rotates on the existing camera blend; the toolbar reads *2D/3D · 3 to toggle*.
  An unpaired group stays 2-D and the key is a no-op.
- **Reset view** — return the camera to the full map.
- **Reveal recipe & timings** — surface each group's base algorithm name and the
  selected artifact's fit timings (PCA/t-SNE/UMAP/alignment seconds) from the
  manifest.
- **Ratings** — per **artifact** (the 2-D and 3-D sibling are rated separately), four
  1–5 scores (musical neighbours, global organisation, crowding, overall) plus a
  free-text note, persisted in `localStorage` keyed by the **dataset fingerprint +
  artifact revision** so re-runs and re-reveals stay isolated. Clicking the current
  score clears it.
- **Export ratings** — downloads this dataset's ratings as a JSON file
  (`layout-eval-<first 8 chars of the dataset fingerprint>.json`). Records keep the
  **artifact** recipe id, not the group id. Keep the
  exports under `data/layout-evaluation/ratings-exports/` if you collect them
  with the artifacts.
- **Exit ↺** — reloads the app without the eval query, returning to normal mode.

Eval mode is **session-only and separate from production settings**: it never
persists view settings (`Model.saveLS` is a no-op while it is active) and the
ratings live under their own localStorage key, so browsing the gallery cannot
touch normal-mode preferences.

Audio works exactly as in the main app (hover preview → `/api/audio`). Because the
browser blocks autoplay until a trusted gesture, click anywhere in the toolbar or map
once before the first hover playback. The mode is enforced read-only: every owned
write path (`lib/api.ts` POST/PATCH/DELETE/PUT) and every lens/scope/weight compute
entry point is inert while it is active, so no write can reach the server.

> Regenerating the maps (e.g. after a cache change or a new recipe set) is the CLI
> above — the gallery reads whatever `<data-dir>/layout-evaluation` currently holds.
> Ratings are keyed by fingerprint + revision, so a regenerated dataset gets a fresh
> rating sheet even under the same maps.
