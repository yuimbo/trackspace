"""openTSNE incremental projection: fit-cache reuse and transform semantics.

The prototype fits once per *vector config* (sources/mask/blend/weights — not the
track set), so a layout update after a generation batch transforms only the new
tracks instead of refitting the library. These tests pin that behaviour down with
small matrices; the timing comparison lives in ``test_profiling_embeddings.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("openTSNE")

import backend.embeddings.projection_backends as pb


def _matrix(n_rows: int, n_cols: int = 24, seed: int = 42) -> np.ndarray:
    rng = np.random.RandomState(seed)
    return rng.standard_normal((n_rows, n_cols)).astype(np.float32)


@pytest.fixture(autouse=True)
def _enable_opentsne(monkeypatch):
    monkeypatch.setenv("TRACKSPACE_OPENTSNE", "1")
    pb.reset_projection_backend_cache()
    pb.reset_tsne_fit_cache()
    yield
    pb.reset_projection_backend_cache()
    pb.reset_tsne_fit_cache()


def _paths(n: int, offset: int = 0) -> list[str]:
    return [f"t{offset + i}.mp3" for i in range(n)]


def test_cold_fit_populates_cache():
    mat = _matrix(120)
    out = pb._project_tsne(mat, paths=_paths(120), config_key="cfg")
    assert out.shape == (120, 2)
    assert np.isfinite(out).all()
    assert pb.tsne_fit_stats() == {"fit": 1, "transform": 0, "reuse": 0, "evict": 0}


def test_subset_reuses_cached_coordinates_without_compute():
    mat = _matrix(120)
    full = pb._project_tsne(mat, paths=_paths(120), config_key="cfg")
    subset = pb._project_tsne(mat[:60], paths=_paths(60), config_key="cfg")
    assert np.allclose(subset, full[:60])
    assert pb.tsne_fit_stats()["reuse"] == 1
    assert pb.tsne_fit_stats()["fit"] == 1


def test_superset_transforms_only_new_tracks():
    mat = _matrix(120)
    full = pb._project_tsne(mat, paths=_paths(120), config_key="cfg")

    added = _matrix(10, seed=7)
    sup_paths = _paths(120) + _paths(10, offset=1000)
    extended = pb._project_tsne(
        np.vstack([mat, added]), paths=sup_paths, config_key="cfg",
    )

    assert extended.shape == (130, 2)
    assert np.isfinite(extended).all()
    # Known tracks are sliced from the cached embedding — they must not move.
    assert np.array_equal(extended[:120], full)
    assert pb.tsne_fit_stats()["transform"] == 1
    assert pb.tsne_fit_stats()["fit"] == 1


def test_config_change_refits():
    mat = _matrix(120)
    pb._project_tsne(mat, paths=_paths(120), config_key="cfg-a")
    pb._project_tsne(mat, paths=_paths(120), config_key="cfg-b")
    assert pb.tsne_fit_stats()["fit"] == 2
    assert pb.tsne_fit_stats()["reuse"] == 0


def test_too_many_new_tracks_refits(monkeypatch):
    monkeypatch.setenv("TRACKSPACE_OPENTSNE_REFIT_FRACTION", "0.3")
    mat = _matrix(100)
    pb._project_tsne(mat, paths=_paths(100), config_key="cfg")

    added = _matrix(60, seed=9)
    sup_paths = _paths(100) + _paths(60, offset=1000)
    pb._project_tsne(np.vstack([mat, added]), paths=sup_paths, config_key="cfg")

    stats = pb.tsne_fit_stats()
    assert stats["fit"] == 2
    assert stats["transform"] == 0


def test_fit_cache_evicts_past_cap():
    mat = _matrix(60)
    for i in range(pb._OPENTSNE_FIT_CACHE_MAX + 1):
        pb._project_tsne(mat, paths=_paths(60), config_key=f"cfg-{i}")
    assert pb.tsne_fit_stats()["evict"] == 1
    assert len(pb._tsne_fit_cache) == pb._OPENTSNE_FIT_CACHE_MAX


def test_uncached_fits_do_not_evict_the_live_fit():
    """The Jacobian's throwaway fits must not evict the map's own fit.

    Each perturbation is a one-off config; caching it would evict the base fit past
    the LRU cap and make the next real layout a full refit.
    """
    mat = _matrix(120)
    pb._project_tsne(mat, paths=_paths(120), config_key="base")
    for i in range(pb._OPENTSNE_FIT_CACHE_MAX + 2):
        pb._project_tsne(
            mat, paths=_paths(120), config_key=f"pert-{i}", cache_fit=False
        )
    assert pb.tsne_fit_stats()["evict"] == 0
    pb._project_tsne(mat, paths=_paths(120), config_key="base")
    assert pb.tsne_fit_stats()["reuse"] == 1


def test_disabled_flag_uses_fallback(monkeypatch):
    monkeypatch.setenv("TRACKSPACE_OPENTSNE", "0")
    pb.reset_projection_backend_cache()
    mat = _matrix(60)
    out = pb._project_tsne(mat, paths=_paths(60), config_key="cfg")
    assert out.shape == (60, 2)
    assert pb.tsne_fit_stats()["fit"] == 0
    assert len(pb._tsne_fit_cache) == 0


def test_no_paths_or_key_uses_fallback():
    mat = _matrix(60)
    out = pb._project_tsne(mat)
    assert out.shape == (60, 2)
    assert len(pb._tsne_fit_cache) == 0


def test_dims3_fit_returns_3d_coords():
    mat = _matrix(120)
    out = pb._project_tsne(mat, paths=_paths(120), config_key="cfg", dims=3)
    assert out.shape == (120, 3)
    assert np.isfinite(out).all()
    assert pb.tsne_fit_stats()["fit"] == 1


def test_dims2_and_dims3_fits_share_no_cache_key():
    """A 2-D and a 3-D embedding for the same vector config must not reuse each
    other: the fit cache key carries ``|dims=3`` for 3-D."""
    mat = _matrix(120)
    pb._project_tsne(mat, paths=_paths(120), config_key="cfg")
    out3 = pb._project_tsne(mat, paths=_paths(120), config_key="cfg", dims=3)
    assert out3.shape == (120, 3)
    assert pb.tsne_fit_stats()["fit"] == 2
    # The 2-D fit is still cached under its own (unchanged) key.
    out2 = pb._project_tsne(mat, paths=_paths(120), config_key="cfg")
    assert out2.shape == (120, 2)
    assert pb.tsne_fit_stats()["reuse"] == 1


def test_dims3_transform_places_new_tracks():
    mat = _matrix(120)
    full = pb._project_tsne(mat, paths=_paths(120), config_key="cfg", dims=3)
    assert full.shape == (120, 3)

    added = _matrix(10, seed=7)
    sup_paths = _paths(120) + _paths(10, offset=1000)
    extended = pb._project_tsne(
        np.vstack([mat, added]), paths=sup_paths, config_key="cfg", dims=3,
    )

    assert extended.shape == (130, 3)
    assert np.isfinite(extended).all()
    # Known tracks are sliced from the cached embedding — they must not move.
    assert np.array_equal(extended[:120], full)
    assert pb.tsne_fit_stats()["transform"] == 1
    assert pb.tsne_fit_stats()["fit"] == 1


class _FakeFitStore:
    """Minimal stand-in for FeatureCache's fit-blob sidecar."""

    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def tsne_fit_keys(self) -> list[str]:
        return list(self.blobs)

    def get_tsne_fit(self, key: str) -> bytes | None:
        return self.blobs.get(key)

    def put_tsne_fit(self, key: str, blob: bytes) -> None:
        self.blobs[key] = blob


def test_fit_survives_a_restart_via_disk():
    """A restart must transform, not refit, when the blob is on disk."""
    store = _FakeFitStore()
    mat = _matrix(120)
    pb._project_tsne(
        mat, paths=_paths(120), config_key="cfg", feature_cache=store
    )
    assert pb.tsne_fit_stats()["fit"] == 1

    # Simulate a restart: the in-process cache is empty, the disk is not.
    pb.reset_tsne_fit_cache()
    out = pb._project_tsne(
        mat, paths=_paths(120), config_key="cfg", feature_cache=store
    )
    assert out.shape == (120, 2)
    stats = pb.tsne_fit_stats()
    assert stats["fit"] == 0
    assert stats["reuse"] == 1


def test_persisted_fit_transforms_new_tracks_after_restart():
    store = _FakeFitStore()
    mat = _matrix(120)
    pb._project_tsne(
        mat, paths=_paths(120), config_key="cfg", feature_cache=store
    )

    pb.reset_tsne_fit_cache()
    added = _matrix(10, seed=7)
    sup_paths = _paths(120) + _paths(10, offset=1000)
    out = pb._project_tsne(
        np.vstack([mat, added]),
        paths=sup_paths,
        config_key="cfg",
        feature_cache=store,
    )
    assert out.shape == (130, 2)
    assert pb.tsne_fit_stats()["transform"] == 1
    assert pb.tsne_fit_stats()["fit"] == 0


def test_unreadable_persisted_fit_refits():
    store = _FakeFitStore()
    store.blobs["cfg"] = b"not a fit"
    mat = _matrix(120)
    out = pb._project_tsne(
        mat, paths=_paths(120), config_key="cfg", feature_cache=store
    )
    assert out.shape == (120, 2)
    assert pb.tsne_fit_stats()["fit"] == 1


def test_cached_fit_has_full_affinities_and_reuses_after_warm():
    """A cold multilevel fit stores the final full-data embedding (N×N affinities,
    so ``transform`` sees the whole library) and a warm same-set request is a pure
    coordinate slice with no compute."""
    mat = _matrix(120)
    full = pb._project_tsne(mat, paths=_paths(120), config_key="cfg")
    fit = next(iter(pb._tsne_fit_cache.values()))
    assert fit.paths == _paths(120)
    assert fit.embedding.affinities.P.shape == (120, 120)
    assert fit.coords.shape == (120, 2)
    assert fit.opentsne_version == pb._opentsne_version()

    again = pb._project_tsne(mat, paths=_paths(120), config_key="cfg")
    assert np.array_equal(again, full)
    assert pb.tsne_fit_stats() == {"fit": 1, "transform": 0, "reuse": 1, "evict": 0}


def test_persisted_fit_with_different_opentsne_version_refits(monkeypatch):
    """A fit pickled by another openTSNE version is a miss, not a transform crash."""
    store = _FakeFitStore()
    mat = _matrix(120)
    pb._project_tsne(
        mat, paths=_paths(120), config_key="cfg", feature_cache=store
    )
    pb.reset_tsne_fit_cache()

    monkeypatch.setattr(pb, "_opentsne_version", lambda: "0.0.0-other")
    assert pb.preload_tsne_fits(store) == 0
    assert len(pb._tsne_fit_cache) == 0

    out = pb._project_tsne(
        mat, paths=_paths(120), config_key="cfg", feature_cache=store
    )
    assert out.shape == (120, 2)
    assert pb.tsne_fit_stats()["fit"] == 1
    assert pb.tsne_fit_stats()["reuse"] == 0
    loaded = pb._load_persisted_fit(store, next(iter(store.blobs)))
    assert loaded is not None
    assert loaded.opentsne_version == "0.0.0-other"


def test_transform_failure_drops_fit_and_refits_opentsne():
    """A broken cached embedding refits openTSNE instead of falling back to the
    non-incremental backend."""
    mat = _matrix(120)
    pb._project_tsne(mat, paths=_paths(120), config_key="cfg")
    fit = next(iter(pb._tsne_fit_cache.values()))

    class _BrokenEmbedding:
        def transform(self, rows):
            raise RuntimeError("incompatible pickle")

    fit.embedding = _BrokenEmbedding()
    added = _matrix(10, seed=7)
    sup_paths = _paths(120) + _paths(10, offset=1000)
    out = pb._project_tsne(
        np.vstack([mat, added]), paths=sup_paths, config_key="cfg"
    )
    assert out.shape == (130, 2)
    assert np.isfinite(out).all()
    stats = pb.tsne_fit_stats()
    assert stats["fit"] == 2
    assert stats["transform"] == 0
    # The replacement fit is healthy and usable for the next update.
    refit = next(iter(pb._tsne_fit_cache.values()))
    assert refit.embedding is not fit.embedding
    more = _matrix(5, seed=11)
    out2 = pb._project_tsne(
        np.vstack([mat, added, more]),
        paths=sup_paths + _paths(5, offset=2000),
        config_key="cfg",
    )
    assert out2.shape == (135, 2)
    assert pb.tsne_fit_stats()["transform"] == 1


def test_preload_warms_fit_cache_so_first_request_reuses():
    store = _FakeFitStore()
    mat = _matrix(60)
    pb._project_tsne(mat, paths=_paths(60), config_key="cfg", feature_cache=store)
    pb.reset_tsne_fit_cache()

    assert pb.preload_tsne_fits(store) == 1
    out = pb._project_tsne(
        mat, paths=_paths(60), config_key="cfg", feature_cache=store
    )
    assert out.shape == (60, 2)
    stats = pb.tsne_fit_stats()
    assert stats["fit"] == 0
    assert stats["reuse"] == 1


def test_preload_empty_cache_or_missing_store_is_noop():
    assert pb.preload_tsne_fits(None) == 0
    assert pb.preload_tsne_fits(object()) == 0
    assert pb.preload_tsne_fits(_FakeFitStore()) == 0
    assert len(pb._tsne_fit_cache) == 0


def test_preload_ignores_stale_recipe_fits():
    store = _FakeFitStore()
    stale_key = f"cfg|opentsne_recipe={pb.PROJECTION_RECIPE_VERSION - 1}"
    store.blobs[stale_key] = b"stale"
    assert pb.preload_tsne_fits(store) == 0
    assert len(pb._tsne_fit_cache) == 0
    assert store.blobs[stale_key] == b"stale"


def test_preload_skips_corrupt_blob_without_raising():
    store = _FakeFitStore()
    key = f"cfg|opentsne_recipe={pb.PROJECTION_RECIPE_VERSION}"
    store.blobs[key] = b"not a fit"
    assert pb.preload_tsne_fits(store) == 0
    assert len(pb._tsne_fit_cache) == 0

    mat = _matrix(60)
    out = pb._project_tsne(
        mat, paths=_paths(60), config_key="cfg", feature_cache=store
    )
    assert out.shape == (60, 2)
    assert pb.tsne_fit_stats()["fit"] == 1


def test_preload_is_noop_when_opentsne_unavailable(monkeypatch):
    store = _FakeFitStore()
    mat = _matrix(60)
    pb._project_tsne(mat, paths=_paths(60), config_key="cfg", feature_cache=store)
    pb.reset_tsne_fit_cache()

    real_find_spec = pb.importlib.util.find_spec
    monkeypatch.setattr(
        pb.importlib.util,
        "find_spec",
        lambda name: None if name == "openTSNE" else real_find_spec(name),
    )
    pb.reset_projection_backend_cache()
    assert pb.preload_tsne_fits(store) == 0
    assert len(pb._tsne_fit_cache) == 0


def test_preload_reads_from_real_feature_cache(tmp_path):
    from backend.embeddings.feature_cache import FeatureCache

    fc = FeatureCache(str(tmp_path / "features.db"))
    mat = _matrix(60)
    pb._project_tsne(mat, paths=_paths(60), config_key="cfg", feature_cache=fc)
    pb.reset_tsne_fit_cache()
    assert fc.tsne_fit_keys() == [
        f"cfg|opentsne_recipe={pb.PROJECTION_RECIPE_VERSION}"
    ]
    assert pb.preload_tsne_fits(fc) == 1
    out = pb._project_tsne(mat, paths=_paths(60), config_key="cfg", feature_cache=fc)
    assert out.shape == (60, 2)
    assert pb.tsne_fit_stats()["fit"] == 0
    assert pb.tsne_fit_stats()["reuse"] == 1


def test_stale_persisted_fit_ignored_after_recipe_change():
    """A blob written before the recipe bump (old, un-namespaced key) is a miss.

    The fit cache key carries the ``|opentsne_recipe=…`` namespace, so an
    embedding fitted under an older iteration budget must never be loaded after a
    ``PROJECTION_RECIPE_VERSION`` bump — it refits and persists under the new key
    without touching the stale blob.
    """
    store = _FakeFitStore()
    stale_key = "cfg"  # the pre-namespace key
    store.blobs[stale_key] = b"stale blob from an older recipe"
    mat = _matrix(120)
    out = pb._project_tsne(
        mat, paths=_paths(120), config_key="cfg", feature_cache=store
    )
    assert out.shape == (120, 2)
    assert pb.tsne_fit_stats()["fit"] == 1
    # The stale blob is left untouched; the fresh fit lives under the namespaced key.
    assert store.blobs[stale_key] == b"stale blob from an older recipe"
    ns_key = f"cfg|opentsne_recipe={pb.PROJECTION_RECIPE_VERSION}"
    assert ns_key in store.blobs


def test_recipe_bump_invalidates_previous_persisted_fit():
    store = _FakeFitStore()
    old_key = f"cfg|opentsne_recipe={pb.PROJECTION_RECIPE_VERSION - 1}"
    store.blobs[old_key] = b"previous fit"
    mat = _matrix(120)
    out = pb._project_tsne(
        mat, paths=_paths(120), config_key="cfg", feature_cache=store
    )
    assert out.shape == (120, 2)
    assert pb.tsne_fit_stats()["fit"] == 1
    assert store.blobs[old_key] == b"previous fit"
    assert f"cfg|opentsne_recipe={pb.PROJECTION_RECIPE_VERSION}" in store.blobs


@pytest.mark.parametrize("n", range(2, 6))
@pytest.mark.parametrize("dims", [2, 3])
def test_tiny_libraries_use_pca_before_backend_selection(n, dims, monkeypatch):
    monkeypatch.setattr(pb, "_use_opentsne", lambda: pytest.fail("selected t-SNE"))
    mat = _matrix(n)
    coords = pb._project_tsne(mat, paths=_paths(n), config_key="tiny", dims=dims)
    assert coords.shape == (n, dims)
    assert np.isfinite(coords).all()
    assert np.linalg.norm(coords[0] - coords[1]) > 0
    np.testing.assert_array_equal(coords, pb._project_tsne(mat, dims=dims))


def test_fit_uses_production_iter_budget(monkeypatch):
    """The production chain's FINAL fit passes the configured budget; the coarse
    levels run one normal iteration each with early exaggeration only first."""
    import openTSNE

    from backend.embeddings.projection_config import (
        OPENTSNE_EARLY_EXAGGERATION_ITER,
        OPENTSNE_FINAL_EXAGGERATION,
        OPENTSNE_N_ITER,
    )

    calls: list[dict] = []

    class _RecordingTSNE:
        def __init__(self, **kwargs):
            calls.append(dict(kwargs))

        def fit(self, x, initialization=None):
            dims = calls[-1]["n_components"]
            if isinstance(initialization, np.ndarray):
                assert initialization.shape == (len(x), dims)
            return np.zeros((len(x), dims), dtype=np.float32)

    monkeypatch.setattr(openTSNE, "TSNE", _RecordingTSNE)
    pb._fit_tsne(_matrix(120))

    # Multilevel: a coarse chain then the full-data final fit.
    assert len(calls) > 1
    assert calls[-1]["n_iter"] == OPENTSNE_N_ITER == 250
    assert calls[-1]["early_exaggeration_iter"] == OPENTSNE_EARLY_EXAGGERATION_ITER == 150
    assert calls[-1]["exaggeration"] == pytest.approx(OPENTSNE_FINAL_EXAGGERATION)
    assert calls[-1]["perplexity"] == pytest.approx(pb._tsne_perplexity(120))
    assert pb._tsne_perplexity(1000) == pytest.approx(75.0)
    assert pb._tsne_perplexity(1000) == pytest.approx(pb.MAIN_TSNE_PERPLEXITY_CAP)
    assert pb._tsne_perplexity(1000, cap=pb.SCOPE_TSNE_PERPLEXITY_CAP,
                               floor=pb.SCOPE_TSNE_PERPLEXITY_FLOOR) == 8.0
    # Fewer than 16 coarse levels survive at this n, so the fixed 16-iteration
    # budget spreads across them (one or more each), never into the final fit.
    assert sum(c["n_iter"] for c in calls[:-1]) == 16
    assert all(c["n_iter"] >= 1 for c in calls[:-1])
    assert calls[0]["early_exaggeration_iter"] == 100
    assert all(c["early_exaggeration_iter"] == 0 for c in calls[1:-1])


def test_production_fitter_multilevel_both_dims(monkeypatch):
    """The production fitter is multilevel in 2-D and 3-D; the 3-D final fit keeps
    ``n_components=3`` and a 3-column coordinate matrix."""
    import openTSNE

    calls: list[dict] = []

    class _RecordingTSNE:
        def __init__(self, **kwargs):
            calls.append(dict(kwargs))

        def fit(self, x, initialization=None):
            dims = calls[-1]["n_components"]
            return np.zeros((len(x), dims), dtype=np.float32)

    monkeypatch.setattr(openTSNE, "TSNE", _RecordingTSNE)

    _emb2, coords2 = pb._fit_tsne(_matrix(120), dims=2)
    assert coords2.shape == (120, 2)
    assert calls[-1]["n_components"] == 2
    assert len(calls) > 1

    calls.clear()
    _emb3, coords3 = pb._fit_tsne(_matrix(120), dims=3)
    assert coords3.shape == (120, 3)
    assert calls[-1]["n_components"] == 3
    assert calls[-1]["negative_gradient_method"] == "bh"
    assert len(calls) > 1


def test_local_focus_fit_uses_single_pca_init_and_lower_perplexity(monkeypatch):
    """Scope refinement skips the library landmark chain and lowers perplexity."""
    import openTSNE

    calls: list[dict] = []
    inits: list[object] = []

    class _RecordingTSNE:
        def __init__(self, **kwargs):
            calls.append(dict(kwargs))

        def fit(self, x, initialization=None):
            inits.append(initialization)
            dims = calls[-1]["n_components"]
            return np.zeros((len(x), dims), dtype=np.float32)

    monkeypatch.setattr(openTSNE, "TSNE", _RecordingTSNE)
    _emb, coords = pb._fit_tsne(_matrix(120), local_focus=True)
    assert coords.shape == (120, 2)
    assert len(calls) == 1
    assert calls[0]["perplexity"] <= pb.SCOPE_TSNE_PERPLEXITY_CAP
    assert inits == ["pca"]


def test_fit_receives_requested_iter_budget(monkeypatch):
    """A requested budget flows through ``_project_tsne`` to the final openTSNE
    fit only (the coarse schedule stays fixed)."""
    import openTSNE

    calls: list[dict] = []

    class _RecordingTSNE:
        def __init__(self, **kwargs):
            calls.append(dict(kwargs))

        def fit(self, x, initialization=None):
            dims = calls[-1]["n_components"]
            return np.zeros((len(x), dims), dtype=np.float32)

    monkeypatch.setattr(openTSNE, "TSNE", _RecordingTSNE)
    pb._project_tsne(
        _matrix(60), paths=_paths(60), config_key="cfg",
        tsne_n_iter=250, tsne_early_exaggeration_iter=150,
    )
    assert calls[-1]["n_iter"] == 250
    assert calls[-1]["early_exaggeration_iter"] == 150
    assert sum(c["n_iter"] for c in calls[:-1]) == 16


def test_budget_override_refits_instead_of_reusing():
    """A non-default budget must never reuse the default-budget fit (incremental
    eligibility: the fit key carries the budget deviation)."""
    mat = _matrix(60)
    pb._project_tsne(mat, paths=_paths(60), config_key="cfg")
    assert pb.tsne_fit_stats()["fit"] == 1

    pb._project_tsne(
        mat, paths=_paths(60), config_key="cfg",
        tsne_n_iter=250, tsne_early_exaggeration_iter=150,
        tsne_key_suffix="n250|e150",
    )
    stats = pb.tsne_fit_stats()
    assert stats["fit"] == 2
    assert stats["reuse"] == 0

    # The default budget still reuses the original fit.
    pb._project_tsne(mat, paths=_paths(60), config_key="cfg")
    assert pb.tsne_fit_stats()["reuse"] == 1


def test_fit_tsne_receives_perplexity_override(monkeypatch):
    import openTSNE

    calls: list[dict] = []

    class _RecordingTSNE:
        def __init__(self, **kwargs):
            calls.append(dict(kwargs))

        def fit(self, x, initialization=None):
            dims = calls[-1]["n_components"]
            return np.zeros((len(x), dims), dtype=np.float32)

    monkeypatch.setattr(openTSNE, "TSNE", _RecordingTSNE)
    pb._fit_tsne(_matrix(120), perplexity=35.0)
    assert calls[-1]["perplexity"] == pytest.approx(35.0)


def test_fit_tsne_receives_tuning_knobs(monkeypatch):
    import openTSNE

    calls: list[dict] = []

    class _RecordingTSNE:
        def __init__(self, **kwargs):
            calls.append(dict(kwargs))

        def fit(self, x, initialization=None):
            dims = calls[-1]["n_components"]
            return np.zeros((len(x), dims), dtype=np.float32)

    monkeypatch.setattr(openTSNE, "TSNE", _RecordingTSNE)
    pb._fit_tsne(
        _matrix(120),
        final_exaggeration=2.0,
        coarse_fractions=(0.05, 0.1),
        coarse_iteration_budget=4,
        coarse_early_exaggeration_iter=7,
        perplexity_gamma=1.0,
    )
    assert calls[-1]["exaggeration"] == pytest.approx(2.0)
    # Coarse chain uses the overridden schedule/budget/early exaggeration.
    assert len(calls[:-1]) == 2
    assert sum(c["n_iter"] for c in calls[:-1]) == 4
    assert calls[0]["early_exaggeration_iter"] == 7
    assert all(c["early_exaggeration_iter"] == 0 for c in calls[1:-1])
    # gamma=1 anchors the coarsest level at the curve top (80), clipped to
    # openTSNE's small-level ceiling (count - 1) / 3 for a 6-row level.
    assert calls[0]["perplexity"] == pytest.approx(5.0 / 3.0)


def test_fit_hierarchical_receives_tuning_knobs(monkeypatch):
    from backend.embeddings import hierarchical_layout as hl

    seen: dict = {}

    def _fake(reduced, **kwargs):
        seen.update(kwargs)
        return hl.HierarchyLayoutResult(
            coords=np.zeros((len(reduced), kwargs["dims"]), dtype=np.float32),
            timings={"tsne_final": 0.1, "total": 0.1},
            tree=None,
            embedding=object(),
        )

    monkeypatch.setattr(hl, "layout_hierarchical", _fake)
    pb._fit_hierarchical(
        _matrix(60),
        final_exaggeration=2.0,
        hierarchy_top_k=8,
        hierarchy_branching=2,
        hierarchy_leaf_size=10,
        hierarchy_coarse_n_iter=11,
        hierarchy_coarse_early_iter=12,
        hierarchy_level_n_iter=13,
        hierarchy_level_early_iter=14,
        hierarchy_guidance=True,
        hierarchy_alpha=0.4,
        hierarchy_beta=0.3,
        hierarchy_knn_k=7,
    )
    assert seen["top_k"] == 8
    assert seen["branching"] == 2
    assert seen["leaf_size"] == 10
    assert seen["coarse_iters"] == (11, 12)
    assert seen["level_iters"] == (13, 14)
    assert seen["guidance"] is True
    assert seen["alpha"] == pytest.approx(0.4)
    assert seen["beta"] == pytest.approx(0.3)
    assert seen["knn_k"] == 7
    assert seen["final_exaggeration"] == pytest.approx(2.0)


def test_fit_hierarchical_forwards_perplexity_and_returns_embedding(monkeypatch):
    from backend.embeddings import hierarchical_layout as hl

    class _MarkerEmbedding:
        pass

    seen: dict = {}
    marker = _MarkerEmbedding()

    def _fake(reduced, **kwargs):
        seen.update(kwargs)
        return hl.HierarchyLayoutResult(
            coords=np.zeros((len(reduced), kwargs["dims"]), dtype=np.float32),
            timings={"tsne_final": 0.1, "total": 0.1},
            tree=None,
            embedding=marker,
        )

    monkeypatch.setattr(hl, "layout_hierarchical", _fake)
    emb, coords = pb._fit_hierarchical(
        _matrix(60),
        tsne_n_iter=250,
        tsne_early_exaggeration_iter=150,
        perplexity=35.0,
    )
    assert emb is marker
    assert coords.shape == (60, 2)
    assert seen["guidance"] is False
    assert seen["final_perplexity"] == pytest.approx(35.0)
    assert seen["final_iters"] == (250, 150)


def test_hierarchical_layout_mode_is_incremental():
    mat = _matrix(60)
    out = pb._project_tsne(
        mat,
        paths=_paths(60),
        config_key="cfg-hier",
        layout_mode="hierarchical",
        tsne_n_iter=5,
        tsne_early_exaggeration_iter=1,
    )
    assert out.shape == (60, 2)
    assert pb.tsne_fit_stats()["fit"] == 1
    added = _matrix(3, seed=99)
    extended = pb._project_tsne(
        np.vstack([mat, added]),
        paths=_paths(63),
        config_key="cfg-hier",
        layout_mode="hierarchical",
        tsne_n_iter=5,
        tsne_early_exaggeration_iter=1,
    )
    assert extended.shape == (63, 2)
    assert pb.tsne_fit_stats()["fit"] == 1
    assert pb.tsne_fit_stats()["transform"] == 1


def test_disk_fit_not_written_for_jacobian_fits():
    """The Jacobian's throwaway fits must not touch the persisted blob."""
    store = _FakeFitStore()
    mat = _matrix(60)
    pb._project_tsne(
        mat,
        paths=_paths(60),
        config_key="pert",
        cache_fit=False,
        feature_cache=store,
    )
    assert store.blobs == {}
