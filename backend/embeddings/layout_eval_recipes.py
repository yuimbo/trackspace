"""Layout-evaluation recipe definitions and gallery registry.

Recipes capture the reproducible identity of one precomputed map; the gallery
registry binds named sets to their fixed artifact directories and generation
order. No heavy ML libraries are imported here.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

from .projection_config import FROZEN_SOURCES

#: Below this many tracks the baseline map (an openTSNE t-SNE fit) cannot be
#: produced: its perplexity clamp (min 5) cannot hold, and the gallery aligns
#: every other recipe onto that baseline. A PCA-only recipe could still fit on
#: fewer tracks, but without the baseline there is nothing to align onto, so one
#: shared floor applies to the whole gallery.
MIN_TRACKS = 6

#: Reference recipe everything else is aligned onto. It must be present in
#: :data:`RECIPES`.
BASELINE_ID = "baseline"

@dataclass(frozen=True)
class Recipe:
    """One precomputed map. Fields form the recipe's reproducible identity."""

    id: str
    label: str
    pca_dim: int
    method: str  # "pca" | "tsne" | "umap" | "umap_tsne" | "tsne_umap_init" | "tsne_sample_init" | "tsne_multilevel_init" | "hierarchical"
    tsne_n_iter: int = 500
    tsne_early_exaggeration_iter: int = 250
    #: Perplexity for the t-SNE methods. ``None`` keeps the production scalar
    #: rule (:func:`backend.embeddings.projection_backends._tsne_perplexity`);
    #: a one-element tuple fixes a scalar
    #: perplexity; two or more selects openTSNE's multiscale affinity mixture.
    #: ``None`` is omitted from the recipe's identity so the pre-existing recipes
    #: keep their exact revisions/artifacts.
    perplexities: tuple[float, ...] | None = None
    #: Explicit per-source mix for this map, as named ``(source, weight)`` pairs
    #: covering every source in :data:`FROZEN_SOURCES` (a complete vector, so the
    #: order is never positional). ``None`` means the gallery's default
    #: (control) source weights are used — the existing recipes all keep ``None``
    #: and their exact revisions. A non-``None`` value gives the recipe its own
    #: composite matrix and a distinct input fingerprint / revision.
    source_weights: tuple[tuple[str, float], ...] | None = None
    #: Two-level sample init (method ``"tsne_sample_init"``): coarse t-SNE on
    #: ``tsne_sample_n`` sampled rows (the ``tsne_sample_*`` budget), expand every
    #: full row onto its nearest landmark (tiny jitter), then refine a full-data
    #: t-SNE (this recipe's own ``tsne_*`` budget). ``None`` = plain recipe; each
    #: omitted from the identity so pre-existing recipes keep their revisions.
    tsne_sample_n: int | None = None
    tsne_sample_n_iter: int | None = None
    tsne_sample_early_exaggeration_iter: int | None = None
    #: Multilevel nested sample init (method ``"tsne_multilevel_init"``): a
    #: ``(size, normal, early)`` tuple per level, sizes strictly increasing; one
    #: seeded permutation's ascending prefixes make each level a nested superset of
    #: the previous. First level = coarse fit; each next expands+refines a full
    #: t-SNE at that size; the final full-data fit uses this recipe's own budget.
    #: ``None`` for a plain/two-level recipe; omitted from the identity.
    tsne_sample_levels: tuple[tuple[int, int, int], ...] | None = None
    #: Per-level perplexity override for the multilevel method: one explicit
    #: scalar per level of ``tsne_sample_levels``, matched *by position* against
    #: the original (pre-size-filter) levels so a tiny dataset never mis-pairs.
    #: ``None`` = every level uses the production scalar rule. Each value must be
    #: positive and finite. This never touches the *final* full-data fit, which
    #: keeps using ``perplexities``. Omitted from the identity when ``None``.
    tsne_level_perplexities: tuple[float, ...] | None = None
    #: Size-adaptive multilevel chains (fraction mode, method
    #: ``"tsne_multilevel_init"``): instead of fixed absolute level sizes, this is
    #: a strictly-increasing tuple of fractions ``0 < f < 1`` that resolves to
    #: level counts ``round(n·f)`` for the *actual* dataset size ``n`` (each at
    #: least 2, deduped strictly increasing, a level at/above ``n`` dropped).
    #: Mutually exclusive with ``tsne_sample_levels``. ``None`` = not fraction
    #: mode; omitted from the identity.
    tsne_sample_fractions: tuple[float, ...] | None = None
    #: Fraction mode only: the TOTAL normal-iteration budget shared across all
    #: coarse levels, split by inverse-sqrt-of-fraction weight (largest remainder,
    #: at least 1 each, deterministic). ``None`` = the automatic per-level formula
    #: ``round(50·√(n/count))``. Omitted from the identity when ``None``.
    tsne_coarse_iteration_budget: int | None = None
    #: Fraction mode only: per-level perplexity schedule exponent. ``None`` =
    #: every coarse level uses perplexity 30. A nonnegative finite gamma schedules
    #: each level's perplexity ``p(t)=30+50·(1−t)^gamma`` where ``t`` is the
    #: log-scaled position of the level's count between ``n/64`` and ``n``
    #: (clamped 0..1), so gamma 0 pins the coarse levels at 80. Omitted from the
    #: identity when ``None``.
    tsne_perplexity_gamma: float | None = None
    #: Fraction mode only: bottom anchor of the gamma perplexity schedule as a
    #: fraction of the dataset size. ``None`` keeps the original hard-coded
    #: ``n/64`` anchor (log span 64); ``1/256`` anchors at ``n/256`` with a log
    #: span of 256, so the curve stays low for longer on a wider level range.
    #: Requires a non-``None`` :attr:`tsne_perplexity_gamma`. Omitted from the
    #: identity when ``None``.
    tsne_perplexity_start_fraction: float | None = None
    #: k-means tree prototype (method ``"hierarchical"``): expansion guidance,
    #: hierarchy geometry and coarse/level iteration budgets. Omitted from the
    #: identity when ``None`` so old recipes keep their exact revisions.
    hierarchy_guidance: bool | None = None
    hierarchy_top_k: int | None = None
    hierarchy_branching: int | None = None
    hierarchy_leaf_size: int | None = None
    hierarchy_coarse_iters: tuple[int, int] | None = None
    hierarchy_level_iters: tuple[int, int] | None = None
    #: Output dimensionality. ``None`` = 2 (every pre-existing recipe), so the
    #: optional field never changes an old identity. Only the explicitly
    #: registered 3-D siblings set ``3``; only the multilevel t-SNE method
    #: supports it.
    dims: int | None = None
    #: Paired-family id for the gallery (2-D base and 3-D sibling share it).
    #: ``None`` = the recipe id itself; only the new 3-D siblings set it.
    group: str | None = None
    umap_n_components: int = 2
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1


#: The frozen gallery control: openTSNE over PCA50 with the production
#: perplexity/seed. Its label and 500/250 budget are frozen artifact identity
#: (``label`` is hashed into the recipe revision), so they keep the historical
#: "production default" wording even though production is now the multilevel
#: 50/0 chain.
BASELINE_RECIPE: Recipe = Recipe(
    "baseline",
    "PCA50 → openTSNE (production default)",
    pca_dim=50,
    method="tsne",
)

#: The 250-iteration budget control. Also part of the ``budget`` gallery set,
#: hence a named constant rather than an inline tuple entry.
TSNE_BUDGET: Recipe = Recipe(
    "tsne_budget",
    "PCA50 → openTSNE (n_iter=250, early phase unchanged)",
    pca_dim=50,
    method="tsne",
    tsne_n_iter=250,
    tsne_early_exaggeration_iter=250,
)


#: The eight eval maps. The baseline is a *frozen control*: openTSNE over PCA50
#: with the production perplexity/seed and the recipe's own budget (default
#: 500/250 — the openTSNE library default), fully unsupervised; the rest probe
#: dimensionality, budget, and neighbours. This tuple is the *default*
#: generation; the extras below are selectable through :data:`GALLERY_SETS`
#: but are not part of the default eight.
#:
#: Production fits its own separate budget (the ``projection_config.OPENTSNE_*``
#: iteration constants); these eval recipes and their labels/revisions are
#: intentionally left frozen.
RECIPES: tuple[Recipe, ...] = (
    BASELINE_RECIPE,
    Recipe("pca2", "PCA-only 2D", pca_dim=2, method="pca"),
    Recipe("pca25", "PCA25 → openTSNE", pca_dim=25, method="tsne"),
    TSNE_BUDGET,
    Recipe(
        "umap2_n15",
        "PCA50 → UMAP2 (n_neighbors=15, min_dist=0.1)",
        pca_dim=50,
        method="umap",
        umap_n_neighbors=15,
        umap_min_dist=0.1,
    ),
    Recipe(
        "umap2_n60",
        "PCA50 → UMAP2 (n_neighbors=60, min_dist=0.1)",
        pca_dim=50,
        method="umap",
        umap_n_neighbors=60,
        umap_min_dist=0.1,
    ),
    Recipe(
        "umap_tsne",
        "PCA50 → UMAP15 (n_neighbors=30) → tSNE2",
        pca_dim=50,
        method="umap_tsne",
        umap_n_components=15,
        umap_n_neighbors=30,
    ),
    Recipe(
        "tsne_umap_init",
        "PCA50 → tSNE2 (UMAP2 initialization)",
        pca_dim=50,
        method="tsne_umap_init",
        umap_n_neighbors=15,
    ),
)

#: The shared 100-normal / 250-early control of the ``scale``, ``early``,
#: ``mixes`` and ``ablation`` sets (perplexity 30 via the production rule).
#: Identity-identical to the ``budget`` set's 100-iteration recipe.
TSNE_BUDGET100: Recipe = Recipe(
    "tsne_budget100",
    "PCA50 → openTSNE (n_iter=100, early phase unchanged)",
    pca_dim=50,
    method="tsne",
    tsne_n_iter=100,
    tsne_early_exaggeration_iter=250,
)

#: The t-SNE extras (the ``budget``, ``scale`` and ``early`` gallery sets), all
#: over the same default unsupervised composite input (PCA50, default weights,
#: seed 42, production perplexity rule). Kept out of :data:`RECIPES` so the
#: default generation stays the original eight; :data:`GALLERY_SETS` is the
#: authoritative set membership.
BUDGET_RECIPES: tuple[Recipe, ...] = (
    TSNE_BUDGET100,
    Recipe(
        "tsne_budget150",
        "PCA50 → openTSNE (n_iter=150, early phase unchanged)",
        pca_dim=50,
        method="tsne",
        tsne_n_iter=150,
        tsne_early_exaggeration_iter=250,
    ),
)

#: ``scale``: n_iter=100 with early 250 over PCA50, probing the perplexity axis.
#: The control is :data:`TSNE_BUDGET100`; the rest raise the neighbourhood scale
#: or blend several via openTSNE's multiscale mixture.
SCALE_RECIPES: tuple[Recipe, ...] = (
    Recipe(
        "tsne_p60",
        "PCA50 → openTSNE (perplexity 60, n_iter=100, early 250)",
        pca_dim=50,
        method="tsne",
        tsne_n_iter=100,
        tsne_early_exaggeration_iter=250,
        perplexities=(60.0,),
    ),
    Recipe(
        "tsne_p120",
        "PCA50 → openTSNE (perplexity 120, n_iter=100, early 250)",
        pca_dim=50,
        method="tsne",
        tsne_n_iter=100,
        tsne_early_exaggeration_iter=250,
        perplexities=(120.0,),
    ),
    Recipe(
        "tsne_multiscale30_120",
        "PCA50 → openTSNE multiscale (perplexities 30 & 120, n_iter=100, early 250)",
        pca_dim=50,
        method="tsne",
        tsne_n_iter=100,
        tsne_early_exaggeration_iter=250,
        perplexities=(30.0, 120.0),
    ),
)

#: The reference for the ``hierarchy``, ``hierarchy-budget`` and
#: ``hierarchy-depth`` two-level sets: production's own iteration budget at
#: 100 normal / 100 early, over PCA50.
TSNE_EARLY100: Recipe = Recipe(
    "tsne_early100",
    "PCA50 → openTSNE (early phase 100, final 100)",
    pca_dim=50,
    method="tsne",
    tsne_n_iter=100,
    tsne_early_exaggeration_iter=100,
)

#: ``early``: production's iteration budget over PCA50, probing the
#: early-exaggeration phase length. The control is :data:`TSNE_BUDGET100`; the
#: variants shorten the early phase to 150 and 100 iterations.
EARLY_RECIPES: tuple[Recipe, ...] = (
    Recipe(
        "tsne_early150",
        "PCA50 → openTSNE (early phase 150, final 100)",
        pca_dim=50,
        method="tsne",
        tsne_n_iter=100,
        tsne_early_exaggeration_iter=150,
    ),
    TSNE_EARLY100,
)

#: The source-mix extras (the ``mixes`` and ``ablation`` gallery sets). All share
#: the control geometry — PCA50, production scalar perplexity rule (30 at library
#: scale), n_iter=100/early 250, seed 42, unsupervised,
#: ``tsne_budget100`` as the alignment reference — and differ only in how the six
#: sources are weighted. The weights are explicit named pairs over
#: ``FROZEN_SOURCES`` (maest_logits, maest, rhythm, clap, supervised, features);
#: each source contributes ``sqrt(w)``× its block exactly as in production, and
#: ``features`` is always 0. Kept out of
#: :data:`RECIPES` so the default generation stays the original eight, but the
#: recipes are fully selectable through :data:`RECIPES_BY_ID`.
#:
#: The ``mixes`` recipes (``tsne_rhythm_forward``, ``tsne_texture_style``)
#: redistribute weight among the four learned sources with ``supervised`` fixed at
#: .15 and a total of 1.10, matching the production control weights
#: (``FROZEN_SOURCE_WEIGHTS`` also sums to 1.10) with no normalization.
#:
#: The ``ablation`` recipes drop whole blocks: ``tsne_maest_supervised`` keeps only
#: maest_logits, maest and supervised (sum .85); ``tsne_maest_only`` keeps only
#: maest_logits and maest (sum .70). The retained weights are preserved exactly
#: (.45/.25 and the supervised .15) — never renormalized — so the relative
#: contribution of the kept blocks matches the control; the *uniform* distance
#: factor simply adapts to the smaller column count. A zero-weight source drops
#: its columns from the composite matrix (the shared ``layout.prepare_projection_input``
#: skips weight<=0 blocks), so these variants are intentionally narrower than the
#: control: 1415 and 1287 columns versus the control's 1941 (maest_logits 519 +
#: maest 768 + supervised 128; the control adds rhythm 14 and clap 512). The track
#: universe is unchanged — every variant still gates on the same required sources
#: (maest_logits, maest) and places the identical path set.
#:
#: The labels state the *hypothesis* each mix is built to probe — they describe
#: the intended weighting, not a guarantee about the perceived semantics.
MIX_RECIPES: tuple[Recipe, ...] = (
    Recipe(
        "tsne_rhythm_forward",
        "PCA50 → openTSNE (rhythm-forward: rhythm .40, maest_logits .30)",
        pca_dim=50,
        method="tsne",
        tsne_n_iter=100,
        tsne_early_exaggeration_iter=250,
        source_weights=(
            ("maest_logits", 0.30),
            ("maest", 0.20),
            ("rhythm", 0.40),
            ("clap", 0.05),
            ("supervised", 0.15),
            ("features", 0.0),
        ),
    ),
    Recipe(
        "tsne_texture_style",
        "PCA50 → openTSNE (texture-style: maest .35, clap .30)",
        pca_dim=50,
        method="tsne",
        tsne_n_iter=100,
        tsne_early_exaggeration_iter=250,
        source_weights=(
            ("maest_logits", 0.25),
            ("maest", 0.35),
            ("rhythm", 0.05),
            ("clap", 0.30),
            ("supervised", 0.15),
            ("features", 0.0),
        ),
    ),
)

ABLATION_RECIPES: tuple[Recipe, ...] = (
    Recipe(
        "tsne_maest_supervised",
        "PCA50 → openTSNE (ablation: maest_logits .45, maest .25, supervised .15)",
        pca_dim=50,
        method="tsne",
        tsne_n_iter=100,
        tsne_early_exaggeration_iter=250,
        source_weights=(
            ("maest_logits", 0.45),
            ("maest", 0.25),
            ("rhythm", 0.0),
            ("clap", 0.0),
            ("supervised", 0.15),
            ("features", 0.0),
        ),
    ),
    Recipe(
        "tsne_maest_only",
        "PCA50 → openTSNE (ablation: maest_logits .45, maest .25)",
        pca_dim=50,
        method="tsne",
        tsne_n_iter=100,
        tsne_early_exaggeration_iter=250,
        source_weights=(
            ("maest_logits", 0.45),
            ("maest", 0.25),
            ("rhythm", 0.0),
            ("clap", 0.0),
            ("supervised", 0.0),
            ("features", 0.0),
        ),
    ),
)

#: The plain 50/50 t-SNE control of the two-level ``hierarchy`` sets (shared by
#: ``hierarchy``, ``hierarchy-budget`` and ``hierarchy-depth``).
TSNE50_PLAIN: Recipe = Recipe(
    "tsne50_plain",
    "PCA50 → openTSNE (control: 50 iters normal / 50 early, plain)",
    pca_dim=50,
    method="tsne",
    tsne_n_iter=50,
    tsne_early_exaggeration_iter=50,
)

def _sample_recipe(
    rid: str,
    n: int,
    *,
    coarse: tuple[int, int],
    final: tuple[int, int],
    coarse_words: bool = False,
) -> Recipe:
    """One two-level sample-init recipe of a gallery set.

    A coarse t-SNE runs on *n* sampled rows at the ``coarse (normal, early)``
    budget, then the full-data refinement uses the ``final`` budget. Every such
    recipe is PCA50 with the production perplexity rule, so only these budgets
    vary and the label derives from them — it is part of the recipe's hashed
    identity, so the wording must stay stable. *coarse_words* selects the
    coarse-budget sweep's ``N normal / E early`` wording.
    """
    cn, ce = coarse
    fn, fe = final
    coarse_txt = f"{cn} normal / {ce} early" if coarse_words else f"{cn}/{ce}"
    return Recipe(
        rid,
        f"PCA50 → sample{n} (coarse {coarse_txt}, refine {fn}/{fe})",
        pca_dim=50,
        method="tsne_sample_init",
        tsne_n_iter=fn,
        tsne_early_exaggeration_iter=fe,
        tsne_sample_n=n,
        tsne_sample_n_iter=cn,
        tsne_sample_early_exaggeration_iter=ce,
    )


#: The sample1000 / final-100/0 anchor of the two-level coarse-budget sweeps
#: (shared by ``hierarchy``, ``hierarchy-budget`` and ``hierarchy-depth``).
TSNE_SAMPLE1000_EARLY0: Recipe = _sample_recipe(
    "tsne_sample1000_early0", 1000, coarse=(100, 100), final=(100, 0)
)

#: The two-level sample-init ``hierarchy`` gallery set. Every ``tsne_sample*``
#: map: coarse t-SNE on a sample, NN-expand, full refinement (the recipe's own
#: budgets). All PCA50, production perplexity rule, seed 42, reference the plain
#: 100/100 ``tsne_early100`` control. Out of :data:`RECIPES` so the default eight
#: stay the same.
HIERARCHY_RECIPES: tuple[Recipe, ...] = (
    TSNE50_PLAIN,
    _sample_recipe("tsne_sample500", 500, coarse=(100, 100), final=(100, 100)),
    _sample_recipe("tsne_sample1000", 1000, coarse=(100, 100), final=(100, 100)),
    _sample_recipe("tsne_sample2000", 2000, coarse=(100, 100), final=(100, 100)),
    TSNE_SAMPLE1000_EARLY0,
    _sample_recipe(
        "tsne_sample1000_final50", 1000, coarse=(100, 100), final=(50, 50)
    ),
    _sample_recipe(
        "tsne_sample1000_coarse50", 1000, coarse=(50, 50), final=(100, 100)
    ),
)

#: Coarse-budget sweep of the ``hierarchy-budget`` set. Every map is sample1000
#: with the final refinement held at 100 normal / 0 early (the
#: ``tsne_sample1000_early0`` anchor geometry); only the **coarse** budget moves
#: (coarse normal 10/25/50/500 at early 100, then coarse early 0/25/50 at normal
#: 100). The plain 100/100 coarse of the anchor is reused, not duplicated. Budgets
#: written ``coarse{N}e{E}`` in the ids. All PCA50, production perplexity rule,
#: seed 42, reference ``tsne_early100``; only existing ``tsne_sample_init`` fields.
HIERARCHY_BUDGET_RECIPES: tuple[Recipe, ...] = (
    _sample_recipe(
        "tsne_sample1000_coarse10e100", 1000,
        coarse=(10, 100), final=(100, 0), coarse_words=True,
    ),
    _sample_recipe(
        "tsne_sample1000_coarse25e100", 1000,
        coarse=(25, 100), final=(100, 0), coarse_words=True,
    ),
    _sample_recipe(
        "tsne_sample1000_coarse50e100", 1000,
        coarse=(50, 100), final=(100, 0), coarse_words=True,
    ),
    _sample_recipe(
        "tsne_sample1000_coarse500e100", 1000,
        coarse=(500, 100), final=(100, 0), coarse_words=True,
    ),
    _sample_recipe(
        "tsne_sample1000_coarse100e0", 1000,
        coarse=(100, 0), final=(100, 0), coarse_words=True,
    ),
    _sample_recipe(
        "tsne_sample1000_coarse100e25", 1000,
        coarse=(100, 25), final=(100, 0), coarse_words=True,
    ),
    _sample_recipe(
        "tsne_sample1000_coarse100e50", 1000,
        coarse=(100, 50), final=(100, 0), coarse_words=True,
    ),
)

#: The shallowest multilevel chain (50→250→1000): coarse 100/100, intermediate
#: levels 100/0, final 100/0. Kept as a named constant so the
#: ``hierarchy-tuning`` variants derive from it by ``dataclasses.replace``,
#: changing only the intended field, id and label.
TSNE_CHAIN50_250_1000: Recipe = Recipe(
    "tsne_chain50_250_1000",
    "PCA50 → multilevel 50→250→1000 (coarse 100/100, levels 100/0, final 100/0)",
    pca_dim=50,
    method="tsne_multilevel_init",
    tsne_n_iter=100,
    tsne_early_exaggeration_iter=0,
    tsne_sample_levels=(
        (50, 100, 100),
        (250, 100, 0),
        (1000, 100, 0),
    ),
)

#: The shallow chain's final-fit halved: identical to :data:`TSNE_CHAIN50_250_1000`
#: except the final full-data fit runs 50 normal / 0 early. Kept as a named
#: constant so the ``hierarchy-distribution`` variants derive from it by
#: ``dataclasses.replace`` and the ``hierarchy-tuning`` set shares the same
#: reference object.
TSNE_CHAIN50_250_1000_FINAL50: Recipe = replace(
    TSNE_CHAIN50_250_1000,
    id="tsne_chain50_250_1000_final50",
    label="PCA50 → multilevel 50→250→1000 (coarse 100/100, levels 100/0, final 50/0)",
    tsne_n_iter=50,
)

#: Aggressive depth gallery (``hierarchy-depth``): how far down the sample
#: hierarchy can you go? Two new two-level maps (sample 100/250) plus three
#: **multilevel** chain recipes (method ``tsne_multilevel_init``): a single seeded
#: nested sample hierarchy — coarse fit on the smallest level, expand+refine up
#: each level (intermediates 100/0), then a full-data fit at the recipe's own
#: final budget. All PCA50, production perplexity rule, seed 42, reference the
#: plain 100/100 ``tsne_early100`` control. Out of :data:`RECIPES`.
HIERARCHY_DEPTH_RECIPES: tuple[Recipe, ...] = (
    _sample_recipe("tsne_sample100_early0", 100, coarse=(100, 100), final=(100, 0)),
    _sample_recipe("tsne_sample250_early0", 250, coarse=(100, 100), final=(100, 0)),
    Recipe(
        "tsne_chain100_500_2000_final100",
        "PCA50 → multilevel 100→500→2000 (coarse 100/100, levels 100/0, final 100/0)",
        pca_dim=50,
        method="tsne_multilevel_init",
        tsne_n_iter=100,
        tsne_early_exaggeration_iter=0,
        tsne_sample_levels=(
            (100, 100, 100),
            (500, 100, 0),
            (2000, 100, 0),
        ),
    ),
    Recipe(
        "tsne_chain100_500_2000_final50",
        "PCA50 → multilevel 100→500→2000 (coarse 100/100, levels 100/0, final 50/0)",
        pca_dim=50,
        method="tsne_multilevel_init",
        tsne_n_iter=50,
        tsne_early_exaggeration_iter=0,
        tsne_sample_levels=(
            (100, 100, 100),
            (500, 100, 0),
            (2000, 100, 0),
        ),
    ),
    TSNE_CHAIN50_250_1000,
)

#: ``hierarchy-tuning`` gallery: isolate the global-shape budget around the
#: shallow ``50→250→1000`` chain. Every map shares the reference chain's coarse
#: 100/100 and intermediate 100/0 levels and differs only in the final fit (or,
#: for the ``coarse10`` variants, in the coarse budget too). All PCA50,
#: production perplexity rule, seed 42, reference ``tsne_chain50_250_1000``.
#: Deriving each via ``replace`` from the named constant guarantees only the
#: intended fields, id and label differ. Out of :data:`RECIPES`.
HIERARCHY_TUNING_RECIPES: tuple[Recipe, ...] = (
    TSNE_CHAIN50_250_1000_FINAL50,
    replace(
        TSNE_CHAIN50_250_1000,
        id="tsne_chain50_250_1000_coarse10",
        label="PCA50 → multilevel 50→250→1000 (coarse 10/100, levels 100/0, final 100/0)",
        tsne_sample_levels=((50, 10, 100), (250, 100, 0), (1000, 100, 0)),
    ),
    replace(
        TSNE_CHAIN50_250_1000,
        id="tsne_chain50_250_1000_coarse10_final50",
        label="PCA50 → multilevel 50→250→1000 (coarse 10/100, levels 100/0, final 50/0)",
        tsne_sample_levels=((50, 10, 100), (250, 100, 0), (1000, 100, 0)),
        tsne_n_iter=50,
    ),
    replace(
        TSNE_CHAIN50_250_1000,
        id="tsne_chain50_250_1000_final2000",
        label="PCA50 → multilevel 50→250→1000 (coarse 100/100, levels 100/0, final 2000/0)",
        tsne_n_iter=2000,
    ),
)

#: ``hierarchy-distribution`` gallery: where the *normal-iteration* budget is
#: spent across the levels of the shallow ``50→250→1000`` chain. Every map keeps
#: the final fit fixed at 50 normal / 0 early (the ``tsne_chain50_250_1000_final50``
#: geometry) and moves **only** the per-level normal counts, keeping the early
#: phases unchanged (100 on the first level, 0 elsewhere) and the total added
#: normal iterations fixed at exactly 900. The reference
#: ``tsne_chain50_250_1000_final50`` contributes 100+100+100=300 normal
#: iterations; each variant redistributes a 900-iteration surplus over one level
#: (``early1000``/``middle1000``/``late1000``) or evenly across all three
#: (``spread400``: 400 each), so all four total the same 1200. All PCA50,
#: production perplexity rule, seed 42, method ``tsne_multilevel_init``. Each
#: label spells the per-level budget as ``level{size} {normal}/{early}`` so a
#: level size (50/250/1000) is never confused with a normal-iteration count.
#: Deriving via ``replace`` from the final50 constant guarantees only the
#: intended field, id and label differ. Out of :data:`RECIPES`.
HIERARCHY_DISTRIBUTION_RECIPES: tuple[Recipe, ...] = (
    replace(
        TSNE_CHAIN50_250_1000_FINAL50,
        id="tsne_chain50_250_1000_early1000_final50",
        label="PCA50 → multilevel 50→250→1000 (level50 1000/100, level250 100/0, level1000 100/0, final 50/0)",
        tsne_sample_levels=((50, 1000, 100), (250, 100, 0), (1000, 100, 0)),
    ),
    replace(
        TSNE_CHAIN50_250_1000_FINAL50,
        id="tsne_chain50_250_1000_middle1000_final50",
        label="PCA50 → multilevel 50→250→1000 (level50 100/100, level250 1000/0, level1000 100/0, final 50/0)",
        tsne_sample_levels=((50, 100, 100), (250, 1000, 0), (1000, 100, 0)),
    ),
    replace(
        TSNE_CHAIN50_250_1000_FINAL50,
        id="tsne_chain50_250_1000_late1000_final50",
        label="PCA50 → multilevel 50→250→1000 (level50 100/100, level250 100/0, level1000 1000/0, final 50/0)",
        tsne_sample_levels=((50, 100, 100), (250, 100, 0), (1000, 1000, 0)),
    ),
    replace(
        TSNE_CHAIN50_250_1000_FINAL50,
        id="tsne_chain50_250_1000_spread400_final50",
        label="PCA50 → multilevel 50→250→1000 (level50 400/100, level250 400/0, level1000 400/0, final 50/0)",
        tsne_sample_levels=((50, 400, 100), (250, 400, 0), (1000, 400, 0)),
    ),
)

def _geo_heuristic_recipe(
    rid: str,
    label: str,
    levels: tuple[tuple[int, int, int], ...],
    level_perps: tuple[float, ...],
) -> Recipe:
    """One frozen multilevel chain of the ``hierarchy-heuristic`` set.

    Every recipe is PCA50, ``tsne_multilevel_init``, final fit 50 normal / 0
    early at an explicit final perplexity 30 (``perplexities=(30.0,)``), with the
    given geometric level sizes/budgets and a per-level perplexity per level.
    """
    return Recipe(
        rid,
        label,
        pca_dim=50,
        method="tsne_multilevel_init",
        tsne_n_iter=50,
        tsne_early_exaggeration_iter=0,
        tsne_sample_levels=levels,
        tsne_level_perplexities=level_perps,
        perplexities=(30.0,),
    )


#: ``hierarchy-heuristic`` gallery: discrete **geometric** multilevel chains that
#: spend compute across exponentially growing levels (rather than rebuilding
#: affinities on every gradient iteration — the t-SNE gradient step keeps one
#: fixed affinity matrix, so the cost driver is the number and size of *separate*
#: optimisation stages). All PCA50, seed 42, final fit 50/0 at perplexity 30
#: (``perplexities=(30.0,)``). This tuple holds only the **six** new geometric
#: variants; the existing fast ``tsne_chain50_250_1000_final50`` is the gallery's
#: alignment reference but is *not* duplicated here — the gallery command lists it
#: explicitly alongside these six (production perplexity rule, unchanged).
#:
#: Level normal-iteration counts are the **source-of-truth** frozen schedule
#: ``round(50 · sqrt(7153 / level_size))`` calibrated for the 7153-track library
#: (``geo4``: 256→1024→4096 → 264/132/66; ``geo8`` shares the 256 and 2048 rows →
#: 264/93). The values are written as explicit constants so the schedule never
#: depends on a runtime ``n``:
#:
#: * ``tsne_geo4_fixed`` — fixed 100-normal levels, all perplexity 30 (the axis
#:   baseline for the other geo4 maps).
#: * ``tsne_geo4_sqrt`` — the sqrt schedule (264/132/66), all perplexity 30
#:   (isolates the normal-iteration axis against ``tsne_geo4_fixed``).
#: * ``tsne_geo4_perplexity`` — fixed 100-normal levels, per-level perplexities
#:   80/40/30 (isolates the perplexity axis against ``tsne_geo4_fixed``).
#: * ``tsne_geo4_combined`` — sqrt schedule + per-level perplexities 80/40/30
#:   (both axes at once, against ``tsne_geo4_fixed``).
#: * ``tsne_geo8_combined`` — coarser geo×8 levels (256→2048), sqrt schedule,
#:   per-level perplexities 80/30 (fewer, bigger stages).
#: * ``tsne_geo4_combined_double`` — the combined geometry with normal counts
#:   doubled (528/264/132); final stays 50/0 (not doubled).
#:
#: The 80 perplexity on the 256-row first level is valid (80 < 256, and the
#: existing ``_clamp_perplexity`` guards smaller datasets), so no clamp fires on
#: the first stage. Out of :data:`RECIPES` so the default eight stay the same.
#: The fixed 256→2048 geometric chain: the alignment reference of the
#: ``hierarchy-fractions`` and ``hierarchy-density`` sets.
TSNE_GEO8_COMBINED: Recipe = _geo_heuristic_recipe(
    "tsne_geo8_combined",
    "PCA50 → multilevel geo×8 256→2048 (coarse 264/100, perps 80/30, final 50/0, p30)",
    ((256, 264, 100), (2048, 93, 0)),
    (80.0, 30.0),
)

HIERARCHY_HEURISTIC_RECIPES: tuple[Recipe, ...] = (
    _geo_heuristic_recipe(
        "tsne_geo4_fixed",
        "PCA50 → multilevel geo×4 256→1024→4096 (coarse 100/100, levels 100/0, perps 30/30/30, final 50/0, p30)",
        ((256, 100, 100), (1024, 100, 0), (4096, 100, 0)),
        (30.0, 30.0, 30.0),
    ),
    _geo_heuristic_recipe(
        "tsne_geo4_sqrt",
        "PCA50 → multilevel geo×4 256→1024→4096 (coarse 264/100, levels 132/0, perps 30/30/30, final 50/0, p30)",
        ((256, 264, 100), (1024, 132, 0), (4096, 66, 0)),
        (30.0, 30.0, 30.0),
    ),
    _geo_heuristic_recipe(
        "tsne_geo4_perplexity",
        "PCA50 → multilevel geo×4 256→1024→4096 (coarse 100/100, levels 100/0, perps 80/40/30, final 50/0, p30)",
        ((256, 100, 100), (1024, 100, 0), (4096, 100, 0)),
        (80.0, 40.0, 30.0),
    ),
    _geo_heuristic_recipe(
        "tsne_geo4_combined",
        "PCA50 → multilevel geo×4 256→1024→4096 (coarse 264/100, levels 132/0, perps 80/40/30, final 50/0, p30)",
        ((256, 264, 100), (1024, 132, 0), (4096, 66, 0)),
        (80.0, 40.0, 30.0),
    ),
    TSNE_GEO8_COMBINED,
    _geo_heuristic_recipe(
        "tsne_geo4_combined_double",
        "PCA50 → multilevel geo×4 256→1024→4096 (coarse 528/100, levels 264/0, perps 80/40/30, final 50/0, p30)",
        ((256, 528, 100), (1024, 264, 0), (4096, 132, 0)),
        (80.0, 40.0, 30.0),
    ),
)


def _fraction_recipe(
    rid: str,
    label: str,
    fractions: tuple[float, ...],
    *,
    budget: int | None = None,
    gamma: float | None = None,
    start_fraction: float | None = None,
) -> Recipe:
    """One size-adaptive fraction-mode multilevel recipe of a gallery set.

    Every recipe is PCA50, ``tsne_multilevel_init``, final fit 50 normal / 0
    early at an explicit final perplexity 30 (``perplexities=(30.0,)``), with
    the given size-adaptive ``tsne_sample_fractions``. ``budget`` optionally
    fixes the TOTAL normal budget shared across the coarse levels; ``gamma``
    optionally schedules the per-level perplexity and ``start_fraction`` moves
    the schedule's bottom anchor from the default ``n/64``. (All default to
    ``None`` — the flat auto-budget galleries.)
    """
    return Recipe(
        rid,
        label,
        pca_dim=50,
        method="tsne_multilevel_init",
        tsne_n_iter=50,
        tsne_early_exaggeration_iter=0,
        tsne_sample_fractions=fractions,
        tsne_coarse_iteration_budget=budget,
        tsne_perplexity_gamma=gamma,
        tsne_perplexity_start_fraction=start_fraction,
        perplexities=(30.0,),
    )


#: Geometrically log-spaced fractions from 1/64 to 1/8 for the ``hierarchy-density``
#: depth gallery. Frozen as explicit literals (``np.geomspace(1/64, 1/8, num)``
#: float64 output, no runtime numpy dependency) so each recipe's identity is stable
#: across runs and JSON round-trips. ``density4`` lands on the exact powers
#: 1/64, 1/32, 1/16, 1/8; the ×8 and ×16 sets are the same geometric range more
#: finely sampled.
_FRACTIONS_DENSITY4: tuple[float, ...] = (1.0 / 64.0, 1.0 / 32.0, 1.0 / 16.0, 1.0 / 8.0)
_FRACTIONS_DENSITY8: tuple[float, ...] = (
    0.015625,
    0.021029690509880565,
    0.02830386450824708,
    0.038094176693889856,
    0.051270959750477366,
    0.06900559460461328,
    0.09287464307105926,
    0.125,
)
_FRACTIONS_DENSITY16: tuple[float, ...] = (
    0.015625,
    0.017948411796828673,
    0.020617311105826472,
    0.023683071351724972,
    0.02720470510300388,
    0.03125,
    0.03589682359365735,
    0.041234622211652944,
    0.04736614270344994,
    0.05440941020600776,
    0.06249999999999999,
    0.07179364718731468,
    0.0824692444233059,
    0.09473228540689989,
    0.10881882041201552,
    0.125,
)
#: Geometrically log-spaced fractions from 1/256 to 1/16 (``np.geomspace`` float64
#: literals) for the wide continuous-stress comparison. The wider bottom anchor
#: (``n/256`` instead of ``n/64``) makes the first coarse level ~28 rows on the
#: 7153-track library and exposes the gamma curve's low-count clipping.
_FRACTIONS_DENSITY256_16: tuple[float, ...] = (
    0.00390625,
    0.004699316547195768,
    0.005653395458751476,
    0.006801176275750969,
    0.008181985334536145,
    0.009843133202303695,
    0.011841535675862483,
    0.014245663883722134,
    0.017137890307728526,
    0.020617311105826465,
    0.024803141437003108,
    0.029838800122200505,
    0.03589682359365735,
    0.04318477749899301,
    0.051952368508924235,
    0.0625,
)


def _three_d(recipe: Recipe) -> Recipe:
    """Explicit 3-D sibling of a registered 2-D recipe.

    The id/label append ``_3d`` / `` (3D)``, ``dims`` is 3, and ``group`` pins the
    pairing back to the base id. Everything else (fractions, budgets, gamma,
    perplexities) is inherited unchanged, so the pair differs only by dimension.
    """
    return replace(
        recipe,
        id=f"{recipe.id}_3d",
        label=f"{recipe.label} (3D)",
        dims=3,
        group=recipe.id,
    )


#: ``hierarchy-fractions`` gallery: size-ADAPTIVE multilevel chains. Instead of
#: fixed absolute level sizes (the ``hierarchy-heuristic`` recipes), each recipe
#: names level sizes as FRACTIONS of the actual dataset — ``round(n·f)`` at
#: runtime — so the same recipe adapts to any library size while keeping its
#: count-axis geometry. Every map is PCA50, seed 42, final fit 50/0 at an
#: explicit perplexity 30, flat per-level perplexity 30 (no gamma), and the
#: per-level normal budgets come from the automatic ``round(50·√(n/count))``
#: formula (NO fixed total budget), so the normal-iteration axis is deliberately
#: sqrt-linked to the count axis. The existing ``tsne_geo8_combined`` (fixed
#: 256→2048, perps 80/30) is the gallery's alignment reference but is *not*
#: duplicated here — the gallery command lists it explicitly alongside these
#: three. On this 7153-track library the counts/normals resolve to g4 447/1788 →
#: 200/100, g8 112/894 → 400/141, g16 28/447 → 799/200. ``tsne_fraction_g16``'s
#: 28-row first level clamps its requested perplexity 30 down to 27. Out of
#: :data:`RECIPES`.
HIERARCHY_FRACTION_RECIPES: tuple[Recipe, ...] = (
    _fraction_recipe(
        "tsne_fraction_g4",
        "PCA50 → multilevel fractions 1/16→1/4 (auto 200/100, perps 30/30, final 50/0, p30)",
        (1.0 / 16.0, 1.0 / 4.0),
    ),
    _fraction_recipe(
        "tsne_fraction_g8",
        "PCA50 → multilevel fractions 1/64→1/8 (auto 400/141, perps 30/30, final 50/0, p30)",
        (1.0 / 64.0, 1.0 / 8.0),
    ),
    _fraction_recipe(
        "tsne_fraction_g16",
        "PCA50 → multilevel fractions 1/256→1/16 (auto 799/200, perps 30/30, final 50/0, p30)",
        (1.0 / 256.0, 1.0 / 16.0),
    ),
)


#: ``hierarchy-density`` gallery: how deep a fixed-budget fraction chain can go.
#: Every map is PCA50, seed 42, final fit 50/0 at an explicit perplexity 30, flat
#: per-level perplexity 30, and shares a fixed TOTAL normal budget of 541 across
#: all coarse levels (split by inverse-sqrt-of-fraction weight, largest
#: remainder, first level early 100) — the same allocation policy at every depth.
#: ``tsne_density2`` (1/64→1/8, 2 levels) is the 2-level baseline and reproduces
#: the auto ``tsne_fraction_g8`` budget (400/141); ``density4/8/16`` log-space the
#: same 1/64→1/8 range into 4/8/16 levels; ``continuous16`` keeps density16's 16
#: fractions but gives the whole chain a total-normal budget of 16 (so 1 normal
#: iteration per stage, early 100 on the first) to isolate what a *dense rebuild*
#: of many tiny stages costs vs the full-budget density16 — a stress of the
#: per-stage affinity-rebuild overhead, NOT a literal continuous (per-iteration
#: affinity update) fit. The existing ``tsne_geo8_combined`` is the gallery's
#: alignment reference (fixed 256→2048, perps 80/30) but is *not* duplicated
#: here — the gallery command lists it explicitly. Out of :data:`RECIPES`.
CONTINUOUS16_RECIPE = _fraction_recipe(
    "tsne_continuous16",
    "PCA50 → multilevel continuous-stress ×16 (budget 16 → 1/level, perps 30×16, final 50/0, p30)",
    _FRACTIONS_DENSITY16,
    budget=16,
)

#: The 4-level, 541-normal density chain: the flat-30 control/reference of the
#: ``hierarchy-gamma`` set.
TSNE_DENSITY4: Recipe = _fraction_recipe(
    "tsne_density4",
    "PCA50 → multilevel density 1/64→1/8 ×4 (budget 541 → 211/149/106/75, perps 30×4, final 50/0, p30)",
    _FRACTIONS_DENSITY4,
    budget=541,
)

HIERARCHY_DENSITY_RECIPES: tuple[Recipe, ...] = (
    _fraction_recipe(
        "tsne_density2",
        "PCA50 → multilevel density 1/64→1/8 ×2 (budget 541 → 400/141, perps 30/30, final 50/0, p30)",
        (1.0 / 64.0, 1.0 / 8.0),
        budget=541,
    ),
    TSNE_DENSITY4,
    _fraction_recipe(
        "tsne_density8",
        "PCA50 → multilevel density 1/64→1/8 ×8 (budget 541 → 107/93/80/69/59/51/44/38, perps 30×8, final 50/0, p30)",
        _FRACTIONS_DENSITY8,
        budget=541,
    ),
    _fraction_recipe(
        "tsne_density16",
        "PCA50 → multilevel density 1/64→1/8 ×16 (budget 541 → 54/50/47/44/41/38/36/33/31/29/27/25/24/22/21/19, perps 30×16, final 50/0, p30)",
        _FRACTIONS_DENSITY16,
        budget=541,
    ),
    CONTINUOUS16_RECIPE,
)

#: ``hierarchy-gamma`` gallery: how the per-level perplexity *schedule* (the
#: ``tsne_perplexity_gamma`` exponent) shapes an otherwise-identical fixed-budget
#: 4-level fraction chain. Every map is the ``tsne_density4`` geometry — PCA50,
#: seed 42, final fit 50/0 at explicit perplexity 30, fractions 1/64→1/8 ×4, and
#: a fixed TOTAL normal budget of 541 split the same inverse-sqrt way
#: (211/149/106/75, first level early 100) — so the only thing that differs is
#: the per-level perplexity schedule ``p(t)=30+50·(1−t)^gamma`` with ``t`` the
#: log-scaled position of the level's count between ``n/64`` and ``n``. Gamma 0
#: pins every coarse level at 80 (a deliberate flat-high-coarse / final-30
#: discontinuity); higher gamma pulls the coarse levels down towards the final 30
#: faster. The existing ``tsne_density4`` (gamma ``None`` = flat 30 per level) is
#: the gallery's flat-30 control and is *not* duplicated here — the gallery
#: command lists it explicitly as the reference. Out of :data:`RECIPES`.
HIERARCHY_GAMMA_RECIPES: tuple[Recipe, ...] = (
    _fraction_recipe(
        "tsne_gamma0",
        "PCA50 → multilevel gamma0 1/64→1/8 ×4 (budget 541 → 211/149/106/75, perps 80×4 const, final 50/0, p30)",
        _FRACTIONS_DENSITY4,
        budget=541,
        gamma=0.0,
    ),
    _fraction_recipe(
        "tsne_gamma05",
        "PCA50 → multilevel gamma0.5 1/64→1/8 ×4 (budget 541 → 211/149/106/75, perps ~80/76/71/65, final 50/0, p30)",
        _FRACTIONS_DENSITY4,
        budget=541,
        gamma=0.5,
    ),
    _fraction_recipe(
        "tsne_gamma1",
        "PCA50 → multilevel gamma1 1/64→1/8 ×4 (budget 541 → 211/149/106/75, perps ~80/72/63/55, final 50/0, p30)",
        _FRACTIONS_DENSITY4,
        budget=541,
        gamma=1.0,
    ),
    _fraction_recipe(
        "tsne_gamma2",
        "PCA50 → multilevel gamma2 1/64→1/8 ×4 (budget 541 → 211/149/106/75, perps ~80/65/52/42, final 50/0, p30)",
        _FRACTIONS_DENSITY4,
        budget=541,
        gamma=2.0,
    ),
    _fraction_recipe(
        "tsne_gamma4",
        "PCA50 → multilevel gamma4 1/64→1/8 ×4 (budget 541 → 211/149/106/75, perps ~80/54/40/33, final 50/0, p30)",
        _FRACTIONS_DENSITY4,
        budget=541,
        gamma=4.0,
    ),
)

#: ``hierarchy-combination`` gallery: the continuous-stress winner against a
#: *wider* fraction span and the same span with a gamma-4 schedule. Every recipe
#: keeps the 16-level, 1-normal-per-stage continuous-stress budget and the
#: explicit final 50/0 at perplexity 30. The two new 2-D maps widen the levels
#: from 1/64→1/8 to 1/256→1/16; ``wide_gamma4`` also schedules the coarse
#: perplexity with the same ``p(t)=30+50·(1−t)^gamma`` curve but anchors ``t`` at
#: ``n/256`` (log span 256) instead of the hard-coded ``n/64``. The existing
#: ``tsne_continuous16`` is reused unchanged as the control, then each of the
#: three gains an explicit 3-D sibling (:data:`COMBINATION_3D_RECIPES`).
COMBINATION_RECIPES: tuple[Recipe, ...] = (
    CONTINUOUS16_RECIPE,
    _fraction_recipe(
        "tsne_continuous16_wide",
        "PCA50 → multilevel continuous-wide ×16 1/256→1/16 (budget 16 → 1/level, perps 30×16, final 50/0, p30)",
        _FRACTIONS_DENSITY256_16,
        budget=16,
    ),
    _fraction_recipe(
        "tsne_continuous16_wide_gamma4",
        "PCA50 → multilevel continuous-wide gamma4 ×16 1/256→1/16 (budget 16 → 1/level, perps 30+50(1−t)^4, final 50/0, p30)",
        _FRACTIONS_DENSITY256_16,
        budget=16,
        gamma=4.0,
        start_fraction=1.0 / 256.0,
    ),
)

#: Explicit 3-D counterparts of :data:`COMBINATION_RECIPES` (same groups). Not a
#: suffix parser: every id is registered here, and only these recipes are 3-D.
COMBINATION_3D_RECIPES: tuple[Recipe, ...] = tuple(
    _three_d(recipe) for recipe in COMBINATION_RECIPES
)

#: Cluster-tree hierarchy prototypes. Unlike the ``hierarchy*`` sets above
#: (nested random landmark chains), these build a recursive k-means tree and
#: expand it top-down. The plain 100/100 map is the matched-budget reference.
HIERARCHY_TREE_RECIPES: tuple[Recipe, ...] = (
    Recipe(
        "hierarchy_tree_jitter",
        "PCA50 → k-means tree (jitter, final 100/100)",
        pca_dim=50,
        method="hierarchical",
        tsne_n_iter=100,
        tsne_early_exaggeration_iter=100,
        hierarchy_guidance=False,
        hierarchy_top_k=32,
        hierarchy_branching=4,
        hierarchy_leaf_size=24,
        hierarchy_coarse_iters=(100, 100),
        hierarchy_level_iters=(30, 0),
    ),
    Recipe(
        "hierarchy_tree_guided",
        "PCA50 → k-means tree (affinity-guided, final 100/100)",
        pca_dim=50,
        method="hierarchical",
        tsne_n_iter=100,
        tsne_early_exaggeration_iter=100,
        hierarchy_guidance=True,
        hierarchy_top_k=32,
        hierarchy_branching=4,
        hierarchy_leaf_size=24,
        hierarchy_coarse_iters=(100, 100),
        hierarchy_level_iters=(30, 0),
    ),
)


@dataclass(frozen=True)
class GallerySet:
    """One named gallery set the reader (and the CLI) can address.

    ``directory`` is the fixed child of the layout-evaluation base dir the set's
    artifacts live in (``None`` = the base dir itself). ``recipes`` is the exact
    generation order for a set this CLI can build — the first recipe is the
    alignment reference. ``None`` marks a set produced by another tool (the
    genre-space and production-folder benchmark CLIs), so it is served by the
    gallery but never claimed as a built-in generation here.
    """

    directory: str | None
    recipes: tuple[Recipe, ...] | None


#: The authoritative gallery-set registry. ``RECIPES_BY_ID`` and the route's
#: ``SET_SUBDIRS`` are both derived from this, so a new built-in set is
#: registered in exactly one place.
GALLERY_SETS: dict[str, GallerySet] = {
    "base": GallerySet(None, RECIPES),
    "budget": GallerySet(
        "budget", (BASELINE_RECIPE, *BUDGET_RECIPES, TSNE_BUDGET)
    ),
    "scale": GallerySet("scale", (TSNE_BUDGET100, *SCALE_RECIPES)),
    "early": GallerySet("early", (TSNE_BUDGET100, *EARLY_RECIPES)),
    "mixes": GallerySet("mixes", (TSNE_BUDGET100, *MIX_RECIPES)),
    "ablation": GallerySet("ablation", (TSNE_BUDGET100, *ABLATION_RECIPES)),
    "hierarchy": GallerySet("hierarchy", (TSNE_EARLY100, *HIERARCHY_RECIPES)),
    "hierarchy-budget": GallerySet(
        "hierarchy-budget",
        (
            TSNE_EARLY100,
            TSNE50_PLAIN,
            TSNE_SAMPLE1000_EARLY0,
            *HIERARCHY_BUDGET_RECIPES,
        ),
    ),
    "hierarchy-depth": GallerySet(
        "hierarchy-depth",
        (
            TSNE_EARLY100,
            TSNE50_PLAIN,
            TSNE_SAMPLE1000_EARLY0,
            *HIERARCHY_DEPTH_RECIPES,
        ),
    ),
    "hierarchy-tuning": GallerySet(
        "hierarchy-tuning", (TSNE_CHAIN50_250_1000, *HIERARCHY_TUNING_RECIPES)
    ),
    "hierarchy-distribution": GallerySet(
        "hierarchy-distribution",
        (TSNE_CHAIN50_250_1000_FINAL50, *HIERARCHY_DISTRIBUTION_RECIPES),
    ),
    "hierarchy-heuristic": GallerySet(
        "hierarchy-heuristic",
        (TSNE_CHAIN50_250_1000_FINAL50, *HIERARCHY_HEURISTIC_RECIPES),
    ),
    "hierarchy-fractions": GallerySet(
        "hierarchy-fractions", (TSNE_GEO8_COMBINED, *HIERARCHY_FRACTION_RECIPES)
    ),
    "hierarchy-density": GallerySet(
        "hierarchy-density", (TSNE_GEO8_COMBINED, *HIERARCHY_DENSITY_RECIPES)
    ),
    "hierarchy-gamma": GallerySet(
        "hierarchy-gamma", (TSNE_DENSITY4, *HIERARCHY_GAMMA_RECIPES)
    ),
    "hierarchy-combination": GallerySet(
        "hierarchy-combination",
        (*COMBINATION_RECIPES, *COMBINATION_3D_RECIPES),
    ),
    "hierarchy-tree": GallerySet(
        "hierarchy-tree",
        (TSNE_EARLY100, *HIERARCHY_TREE_RECIPES),
    ),
    # Externally generated sets: served here, but their artifacts come from the
    # genre-space ``maps --gallery-output`` and production-projection benchmark
    # CLIs, so this module must not pretend to know fixed recipe ids for them.
    "genre": GallerySet("genre", None),
    "genre-directed": GallerySet("genre-directed", None),
    "genre-logits-ab": GallerySet("genre-logits-ab", None),
    "folder-separation": GallerySet("folder-separation", None),
    "folder-cheap": GallerySet("folder-cheap", None),
}

#: Selectable registry, derived from :data:`GALLERY_SETS`: the original eight
#: plus every built-in extras recipe, keyed by id. An explicit recipe list may
#: address any of them, while an unspecified generation still runs the original
#: eight (:data:`RECIPES`).
RECIPES_BY_ID: dict[str, Recipe] = {
    recipe.id: recipe
    for gallery_set in GALLERY_SETS.values()
    for recipe in (gallery_set.recipes or ())
}


def recipe_params(recipe: Recipe) -> dict[str, Any]:
    """Deterministic dict of a recipe's fields, for the artifact record.

    Fields left at their ``None`` default are omitted so the optional
    ``perplexities`` field does not alter an existing recipe's recorded params.
    """
    return {
        f.name: getattr(recipe, f.name)
        for f in fields(recipe)
        if getattr(recipe, f.name) is not None
    }


def resolve_recipe_set(
    recipe_ids: list[str] | None,
    reference_id: str,
) -> list[str]:
    """The effective ordered recipe set for one generation.

    ``None`` selects the original eight (:data:`RECIPES`); an explicit list is
    kept in caller order. Either way the reference is auto-included first (every
    other map aligns onto it) when absent. ``reference_id`` must already be a
    registered id — the caller validates that before calling.
    """
    if recipe_ids is None:
        chosen = [r.id for r in RECIPES]
    else:
        unknown = [rid for rid in recipe_ids if rid not in RECIPES_BY_ID]
        if unknown:
            raise ValueError(f"unknown recipe id(s): {', '.join(unknown)}")
        chosen = list(recipe_ids)
    return [reference_id] + [rid for rid in chosen if rid != reference_id]


def validate_recipe_sources_for(
    chosen: list[str],
    sources: tuple[str, ...],
) -> None:
    """Reject a mix recipe that needs a source absent from the run's ``sources``.

    A source-mix recipe (:attr:`Recipe.source_weights` set) declares a complete
    weight vector over ``FROZEN_SOURCES``, but the composite gather only ever
    contributes the enabled ``sources``: a positive-weight source outside the
    subset would be silently dropped, so the fitted map would record a mix it
    never used. Only positive-weight sources matter — dropping a zero-weight
    block (``features`` at 0.0) cannot change the matrix.
    """
    for rid in chosen:
        pairs = RECIPES_BY_ID[rid].source_weights
        if pairs is None:
            continue
        missing = [
            src for src, w in pairs
            if float(w) > 0.0 and src not in sources
        ]
        if missing:
            raise ValueError(
                f"recipe {rid!r} needs source(s) absent from the run sources: "
                f"{', '.join(missing)} "
                f"(run sources: {', '.join(sources) or 'none'})"
            )
