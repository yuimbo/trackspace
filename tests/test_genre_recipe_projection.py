"""Opt-in genre_full recipe: layout revision, cache-version, and budget propagation.

The default recipe keys on its sources/weights and recipe version; the opt-in
genre_full recipe must key its own revision/fit on the genre block cache
generations and its 250/150 openTSNE budget (encoded absolutely so a default never
aliases a legacy budget), and a user-chosen iteration budget must never share a
fit with the recipe default.

Synthetic data only — no models, no inference, no cache writes.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.embeddings.coverage import (
    CachedSourceMaps,
    SourceVersions,
    eligible_paths_for_projection,
)
from backend.embeddings.layout_revision import compute_layout_revision
from backend.embeddings.projection_config import (
    GENRE_FULL_RECIPE_WEIGHTS,
    GENRE_FULL_SOURCES,
    recipe_for,
    required_sources_for,
    tsne_iteration_suffix,
)
from backend.services.layout_revision_for_status import (
    layout_revision_for_projection,
    optional_coverage_digest,
)
from backend.services.lens_layout import versions_tuple
from backend.services.projection_request import (
    effective_source_weights,
    parse_projection_params,
)


class _Req:
    def __init__(self, args: dict[str, str]):
        self.args = args


_INFOS = [
    {"path": "a.mp3", "fingerprint": "f1"},
    {"path": "b.mp3", "fingerprint": "f2"},
]
_MAPS = CachedSourceMaps(
    clap={},
    features={},
    maest={"f1": True, "f2": True},
    maest_logits={"f1": True, "f2": True},
)
_CV = (1, 2, 3, 4, 5)


def _versions() -> SourceVersions:
    return SourceVersions(
        clap=1,
        features=2,
        maest=3,
        rhythm=4,
        supervised=5,
        structure=6,
        maest_layer7=7,
        mert_l19=8,
    )


def _revision(proj, versions=None) -> str:
    versions = versions or _versions()
    return layout_revision_for_projection(
        _INFOS, _MAPS, proj,
        cache_versions=versions_tuple(versions, getattr(proj, "recipe_id", None)),
    )


def _coverage(proj, infos=None, maps=None) -> str | None:
    infos = infos if infos is not None else _INFOS
    maps = maps if maps is not None else _MAPS
    eligible = eligible_paths_for_projection(
        infos, maps, proj.sources, proj.required_sources
    )
    weights = effective_source_weights(proj)
    optional = tuple(
        s for s in proj.sources
        if s not in proj.required_sources and float(weights.get(s, 0.0)) != 0.0
    )
    return optional_coverage_digest(infos, maps, eligible, optional)


# ── default recipe byte-identity ────────────────────────────


def test_default_recipe_revision_matches_direct_payload():
    """A default-request proj hashes exactly like the direct payload form.

    ``layout_revision_for_projection`` adds no recipe/tsne fields for the default
    recipe, but does include the optional-coverage digest for its optional sources
    (so zero-filled block rows appearing invalidates the cached layout).
    """
    proj = parse_projection_params(_Req({}))
    rev = _revision(proj)
    assert rev == compute_layout_revision(
        eligible_paths=eligible_paths_for_projection(
            _INFOS, _MAPS, proj.sources, proj.required_sources
        ),
        cache_versions=_CV,
        weights=proj.source_weights,
        sources=proj.sources,
        optional_coverage_digest=_coverage(proj),
    )
    # The default recipe's cache_versions are the original 5-tuple (no genre blocks).
    assert versions_tuple(_versions()) == _CV
    assert versions_tuple(_versions(), None) == _CV


def test_default_recipe_tsne_suffix_is_empty():
    recipe = recipe_for(None)
    assert (recipe.tsne_n_iter, recipe.tsne_early_exaggeration_iter) == (250, 150)
    assert tsne_iteration_suffix(250, 150, recipe) == ""
    # A deviating budget is encoded, so it refits rather than reusing the default.
    assert tsne_iteration_suffix(100, 100, recipe) == "n100|e100"


# ── genre_full recipe revision ──────────────────────────────


def test_genre_full_revision_includes_genre_cache_versions():
    """The genre recipe extends cache_versions with layer-7 + MERT generations."""
    proj = parse_projection_params(_Req({"recipe": "genre_full"}), genre_full_enabled=True)
    versions = _versions()
    assert versions_tuple(versions, "genre_full") == _CV + (7, 8)
    # A different MERT generation must produce a different genre revision.
    other = SimpleNamespace(**_versions().__dict__)
    other.mert_l19 = 99
    assert _revision(proj) != _revision(proj, other)


def test_genre_full_revision_differs_from_default():
    default_proj = parse_projection_params(_Req({}))
    genre_proj = parse_projection_params(_Req({"recipe": "genre_full"}), genre_full_enabled=True)
    assert _revision(genre_proj) != _revision(default_proj)


def test_genre_full_weights_are_exact_and_other_sources_zero():
    recipe = recipe_for("genre_full")
    assert recipe.sources == GENRE_FULL_SOURCES
    assert recipe.weights["maest_logits"] == pytest.approx(0.40)
    assert recipe.weights["maest"] == pytest.approx(0.20)
    assert recipe.weights["maest_layer7"] == pytest.approx(0.25)
    assert recipe.weights["mert_l19"] == pytest.approx(0.075)
    assert recipe.weights["mert_l23"] == pytest.approx(0.075)
    assert recipe.weights["mert_l19"] + recipe.weights["mert_l23"] == pytest.approx(0.15)
    # A pure genre lens: non-genre sources are explicitly zero (no budget blending).
    for src in ("rhythm", "clap", "supervised", "features"):
        assert recipe.weights[src] == 0.0
    assert GENRE_FULL_RECIPE_WEIGHTS == recipe.weights


def test_genre_recipe_keeps_maest_pair_required_and_others_optional():
    """A track needs the MAEST pair to appear; layer-7/MERT are optional zero-fill."""
    required = required_sources_for(GENRE_FULL_SOURCES)
    assert required == ("maest_logits", "maest")
    assert "maest_layer7" not in required
    assert "mert_l19" not in required
    assert "mert_l23" not in required


# ── openTSNE budget propagation ─────────────────────────────


def test_layout_method_and_perplexity_fork_revisions_and_cache_suffixes():
    default_proj = parse_projection_params(_Req({}))
    tsne_proj = parse_projection_params(_Req({"method": "tsne"}))
    perplexity_proj = parse_projection_params(_Req({"perplexity": "35"}))
    assert default_proj.method == "hierarchical"
    assert tsne_proj.method == "tsne"
    assert perplexity_proj.perplexity == pytest.approx(35.0)
    assert _revision(tsne_proj) != _revision(default_proj)
    assert _revision(perplexity_proj) != _revision(default_proj)
    recipe = recipe_for(None)
    assert tsne_iteration_suffix(250, 150, recipe) == ""
    assert tsne_iteration_suffix(250, 150, recipe, 35.0) == "p35"
    assert tsne_iteration_suffix(250, 150, recipe, 35.0) != (
        tsne_iteration_suffix(250, 150, recipe, 40.0)
    )


def test_tsne_budget_deviation_changes_the_layout_revision():
    default_proj = parse_projection_params(_Req({}))
    same_proj = parse_projection_params(_Req({}))
    fast_proj = parse_projection_params(_Req({"tsne_n_iter": "100"}))
    balanced_proj = parse_projection_params(_Req({"tsne_n_iter": "250", "tsne_early_exaggeration_iter": "150"}))
    # An omitted budget is the recipe default → same revision.
    assert _revision(same_proj) == _revision(default_proj)
    # The default Balanced profile encoded explicitly is still the default.
    assert _revision(balanced_proj) == _revision(default_proj)
    # A deviating budget gets its own revision (a different fit).
    assert _revision(fast_proj) != _revision(default_proj)


def test_tsne_budget_deviation_changes_the_fit_cache_key():
    recipe = recipe_for(None)
    assert tsne_iteration_suffix(250, 150, recipe) == ""
    assert "n100" in tsne_iteration_suffix(100, 100, recipe)
    genre = recipe_for("genre_full")
    # The genre recipe encodes its effective budget *absolutely*, so its 250/150
    # default never aliases a legacy default fit under a bare key.
    assert tsne_iteration_suffix(250, 150, genre) == "n250|e150"
    assert tsne_iteration_suffix(500, 250, genre) == "n500|e250"
    assert tsne_iteration_suffix(250, 150, genre) != tsne_iteration_suffix(500, 250, genre)
    # A user override of the genre budget still encodes absolutely.
    assert tsne_iteration_suffix(100, 100, genre) == "n100|e100"


def test_early_exaggeration_zero_deviates_from_the_default_budget():
    """``early=0`` is an explicit deviation from the Balanced 150 default.

    ``layout_revision_for_projection`` uses explicit ``is None`` checks, so an
    explicit 0 is encoded rather than swallowed as falsy; an explicit 150 remains
    the recipe default.
    """
    default_proj = parse_projection_params(_Req({}))
    early0_proj = parse_projection_params(_Req({"tsne_early_exaggeration_iter": "0"}))
    assert early0_proj.tsne_early_exaggeration_iter == 0
    assert early0_proj.tsne_n_iter == 250  # n_iter unchanged by the early override
    assert _revision(early0_proj) != _revision(default_proj)
    assert _revision(early0_proj) == compute_layout_revision(
        eligible_paths=eligible_paths_for_projection(
            _INFOS, _MAPS, early0_proj.sources, early0_proj.required_sources
        ),
        cache_versions=_CV,
        weights=early0_proj.source_weights,
        sources=early0_proj.sources,
        tsne_early_exaggeration_iter=0,
        optional_coverage_digest=_coverage(early0_proj),
    )
    # The default early budget encoded explicitly matches the omitted default.
    early150_proj = parse_projection_params(_Req({"tsne_early_exaggeration_iter": "150"}))
    assert _revision(early150_proj) == _revision(default_proj)


def test_genre_full_budget_propagates_to_effective_params():
    proj = parse_projection_params(_Req({"recipe": "genre_full"}), genre_full_enabled=True)
    # The effective budget the projection runs at is the recipe's 250/150 default.
    assert proj.tsne_n_iter == 250
    assert proj.tsne_early_exaggeration_iter == 150
    # The genre recipe encodes its effective budget absolutely, so the default
    # 250/150 and the gallery 500/250 override never share a revision.
    assert tsne_iteration_suffix(250, 150, recipe_for("genre_full")) == "n250|e150"
    default_proj = parse_projection_params(_Req({}))
    assert _revision(proj) != _revision(default_proj)


def test_genre_default_and_gallery_budget_revisions_differ():
    """The 250/150 default must never read the gallery 500/250 fit/layout: the
    genre recipe encodes its effective budget absolutely, so the two budgets fork
    their layout revisions (and fit keys)."""
    default_genre = parse_projection_params(
        _Req({"recipe": "genre_full"}), genre_full_enabled=True
    )
    gallery = parse_projection_params(
        _Req({
            "recipe": "genre_full",
            "tsne_n_iter": "500",
            "tsne_early_exaggeration_iter": "250",
        }),
        genre_full_enabled=True,
    )
    assert _revision(default_genre) != _revision(gallery)


# ── optional-coverage revision token ────────────────────────


def test_genre_full_revision_changes_when_optional_rows_appear():
    """A zero-filled layout must fork when optional rows arrive for eligible tracks."""
    proj = parse_projection_params(_Req({"recipe": "genre_full"}), genre_full_enabled=True)
    base = _revision(proj)
    with_layer7 = CachedSourceMaps(
        clap={},
        features={},
        maest={"f1": True, "f2": True},
        maest_logits={"f1": True, "f2": True},
        maest_layer7={"f1": True},
    )
    layer7_rev = layout_revision_for_projection(
        _INFOS, with_layer7, proj,
        cache_versions=versions_tuple(_versions(), "genre_full"),
    )
    assert layer7_rev != base
    with_mert = CachedSourceMaps(
        clap={}, features={},
        maest={"f1": True, "f2": True},
        maest_logits={"f1": True, "f2": True},
        mert_l19={"f2": True},
    )
    mert_rev = layout_revision_for_projection(
        _INFOS, with_mert, proj,
        cache_versions=versions_tuple(_versions(), "genre_full"),
    )
    assert mert_rev != base
    assert mert_rev != layer7_rev


def test_optional_coverage_ignores_rows_for_ineligible_tracks():
    """Only optional rows for eligible (required-covered) tracks affect the token."""
    proj = parse_projection_params(_Req({"recipe": "genre_full"}), genre_full_enabled=True)
    infos = [*_INFOS, {"path": "c.mp3", "fingerprint": "f3"}]
    maps_with_ineligible = CachedSourceMaps(
        clap={}, features={},
        maest={"f1": True, "f2": True},
        maest_logits={"f1": True, "f2": True},
        mert_l19={"f3": True},  # c lacks the required MAEST pair
    )
    assert _coverage(proj, infos=infos, maps=maps_with_ineligible) == _coverage(proj)
    maps_with_eligible = CachedSourceMaps(
        clap={}, features={},
        maest={"f1": True, "f2": True},
        maest_logits={"f1": True, "f2": True},
        mert_l19={"f1": True},
    )
    assert _coverage(proj, infos=infos, maps=maps_with_eligible) != _coverage(
        proj, infos=infos, maps=maps_with_ineligible
    )


def test_single_source_lens_has_no_optional_coverage_token():
    proj = parse_projection_params(_Req({"sources": "clap"}))
    assert _coverage(proj) is None


def test_optional_coverage_digest_is_order_independent():
    proj = parse_projection_params(_Req({"recipe": "genre_full"}), genre_full_enabled=True)
    maps = CachedSourceMaps(
        clap={}, features={},
        maest={"f1": True, "f2": True},
        maest_logits={"f1": True, "f2": True},
        maest_layer7={"f1": True},
    )
    proj_a = parse_projection_params(_Req({"recipe": "genre_full"}), genre_full_enabled=True)
    assert _coverage(proj, infos=_INFOS, maps=maps) == _coverage(
        proj_a, infos=list(reversed(_INFOS)), maps=maps
    )
