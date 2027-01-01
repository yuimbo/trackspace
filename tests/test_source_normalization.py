"""Reference-calibrated source normalisation for composite projection rows."""

from __future__ import annotations

import numpy as np
import pytest

import backend.embeddings.layout as layout
import backend.embeddings.source_normalization as sn


class _MetaCache:
    """Minimal staging cache with metadata + source maps."""

    def __init__(self, maps: dict[str, dict[str, np.ndarray]]) -> None:
        self._maps = maps
        self.meta: dict[str, str] = {}

    def get_all(self, source: str, fingerprints: list[str], version: int = 0):
        del version
        m = self._maps.get(source, {})
        return {fp: m[fp] for fp in fingerprints if fp in m}

    def source_fingerprints(self, source: str, version: int = 0) -> list[str]:
        del version
        return sorted(self._maps.get(source, {}))

    def get_meta(self, key: str):
        return self.meta.get(key)

    def set_meta(self, key: str, value: object) -> None:
        self.meta[key] = str(value)


def _rows(n: int, d: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)).astype(np.float32)


def test_fit_transform_centers_and_calibrates_reference_dispersion():
    rows = _rows(200, 8)
    t = sn.fit_source_transform(rows, source_version=7)
    assert t is not None and t.count == 200
    assert t.source_version == 7
    out = np.stack([t.apply(r) for r in rows])
    # Every non-degenerate row has norm equal to the calibrated scale.
    assert np.allclose(np.linalg.norm(out, axis=1), t.scale, atol=1e-5)
    # Mean pairwise squared distance of the reference sample is calibrated to 1.
    summed = out.astype(np.float64).sum(axis=0)
    k = len(out)
    mp = 2.0 * (
        k * float(np.sum(out.astype(np.float64) ** 2)) - float(summed @ summed)
    ) / (k * (k - 1))
    assert mp == pytest.approx(1.0, abs=1e-4)


def test_get_transform_fits_once_and_freezes_at_reference_max(monkeypatch):
    sn.reset_source_normalization_cache()
    monkeypatch.setattr(sn, "REFERENCE_MIN_ROWS", 8)
    monkeypatch.setattr(sn, "REFERENCE_MAX_ROWS", 12)
    fps = [f"fp{i:03d}" for i in range(20)]
    rows = _rows(len(fps), 4)
    clap = {fp: rows[i] for i, fp in enumerate(fps[:7])}
    cache = _MetaCache({"clap": clap})
    key = sn._meta_key("clap", 3)

    # Below the minimum -> no artifact, plain L2 path.
    t0 = sn.get_source_transform("clap", 3, fps[:7], clap, cache)
    assert t0 is None and key not in cache.meta

    # At/above the minimum -> fitted and persisted.
    clap[fps[7]] = rows[7]
    t1 = sn.get_source_transform("clap", 3, fps[:8], clap, cache)
    assert t1 is not None and t1.count == 8 and key in cache.meta
    # Same sample -> exact reuse.
    t1_again = sn.get_source_transform("clap", 3, fps[:8], clap, cache)
    assert t1_again is not None and t1_again.digest == t1.digest
    # A larger canonical population below the max updates the reference.
    for i in range(8, 12):
        clap[fps[i]] = rows[i]
    t2 = sn.get_source_transform("clap", 3, fps[:8], clap, cache)
    assert t2 is not None and t2.count == 12 and t2.digest != t1.digest
    # At the max the reference is frozen: more rows no longer change it.
    for i in range(12, len(fps)):
        clap[fps[i]] = rows[i]
    t3 = sn.get_source_transform("clap", 3, fps, clap, cache)
    assert t3 is not None and t3.count == 12 and t3.digest == t2.digest


def test_reference_sample_is_scope_independent(monkeypatch):
    """Subset consumers cannot define or shift the canonical reference."""
    sn.reset_source_normalization_cache()
    monkeypatch.setattr(sn, "REFERENCE_MIN_ROWS", 8)
    monkeypatch.setattr(sn, "REFERENCE_MAX_ROWS", 12)
    fps = [f"fp{i:03d}" for i in range(16)]
    rows = _rows(len(fps), 4)
    cache = _MetaCache({"clap": {fp: rows[i] for i, fp in enumerate(fps)}})
    # Folder-anchor subset first: the canonical 12-row sample still fits.
    subset = fps[:10]
    t_subset = sn.get_source_transform("clap", 2, subset, cache._maps["clap"], cache)
    assert t_subset is not None and t_subset.count == 12
    # A different scope (reordered, with rows outside the subset) reuses the
    # same frozen transform instead of refitting from its own bigger scope.
    t_wide = sn.get_source_transform(
        "clap", 2, list(reversed(fps)), cache._maps["clap"], cache
    )
    assert t_wide is not None and t_wide.digest == t_subset.digest
    # The sample matches fitting directly from the canonical sorted population.
    canonical_fps = sorted(fps)
    idx = np.linspace(
        0, len(canonical_fps) - 1, sn.REFERENCE_MAX_ROWS
    ).astype(np.int64)
    expected = sn.fit_source_transform(
        np.stack([rows[int(fp[2:])] for fp in [canonical_fps[i] for i in idx]]),
        source_version=2,
    )
    assert expected is not None
    assert t_subset.digest == expected.digest


def test_features_and_meta_less_caches_use_plain_l2():
    rows = _rows(80, 6)
    cache = _MetaCache({"features": {f"f{i}": rows[i] for i in range(80)}})
    fps = [f"f{i}" for i in range(80)]
    assert sn.get_source_transform(
        "features", 1, fps, cache._maps["features"], cache
    ) is None
    # No rows for the source, and a cache without metadata support, both skip.
    assert sn.get_source_transform("clap", 1, fps, {}, cache) is None
    assert sn.get_source_transform(
        "clap", 1, fps, cache._maps["features"], object()
    ) is None


def test_composite_gather_uses_the_frozen_transform(monkeypatch):
    sn.reset_source_normalization_cache()
    monkeypatch.setattr(sn, "REFERENCE_MIN_ROWS", 8)
    layout._composite_cache.clear()
    layout._source_row_cache_clear()
    n = 12
    rows = _rows(n, 6)
    fps = [f"fp{i:02d}" for i in range(n)]
    infos = [{"path": f"lib/t{i}.mp3", "fingerprint": fp} for i, fp in enumerate(fps)]
    cache = _MetaCache({"clap": {fp: rows[i] for i, fp in enumerate(fps)}})

    _, mat, *_ = layout._gather_composite_vecs(
        infos, cache, sources=("clap",), source_weights={"clap": 1.0}
    )
    key = sn._meta_key("clap", layout._static_source_version("clap"))
    assert key in cache.meta
    # The gathered block is the transformed rows, not plain L2-normalised rows.
    t = sn.get_source_transform(
        "clap", layout._static_source_version("clap"), fps, cache._maps["clap"], cache
    )
    expected = np.stack([t.apply(r) for r in rows])
    assert np.allclose(mat, expected, atol=1e-5)
    plain = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    assert not np.allclose(mat, plain)
    # The composite cache key carries the transform token, so it cannot alias
    # a plain-L2 matrix.
    _, _mat2, _, _, comp_key, comp_config, _ = layout._gather_composite_vecs(
        infos, cache, sources=("clap",), source_weights={"clap": 1.0}
    )
    assert t.token() in comp_config
    assert _mat2 is mat
    assert comp_key  # non-empty stable key


def test_clustering_weighted_matrix_matches_composite_gather(monkeypatch):
    """Clustering and the map consume the same transforms and agree row-for-row."""
    import backend.embeddings.clustering as clustering
    from backend.services.analysis_pipeline import AnalysisDeps, gather_source_blocks

    sn.reset_source_normalization_cache()
    monkeypatch.setattr(sn, "REFERENCE_MIN_ROWS", 8)
    layout._composite_cache.clear()
    layout._source_row_cache_clear()

    n = 12
    rng = np.random.default_rng(4)
    fps = [f"fp{i:02d}" for i in range(n)]
    infos = [{"path": f"lib/t{i}.mp3", "fingerprint": fp} for i, fp in enumerate(fps)]
    maps = {
        "maest": {fp: rng.normal(size=8).astype(np.float32) * 3.0 for fp in fps},
        "maest_logits": {fp: rng.normal(size=10).astype(np.float32) for fp in fps},
        # Leave one clap row missing: both paths must keep it as a zero row.
        "clap": {
            fp: rng.normal(size=6).astype(np.float32) for fp in fps[:-1]
        },
    }
    cache = _MetaCache(maps)
    sources = ("maest", "maest_logits", "clap")
    weights = {"maest": 0.5, "maest_logits": 0.35, "clap": 0.15}

    comp_paths, comp_mat, *_ = layout._gather_composite_vecs(
        infos,
        cache,
        sources=sources,
        source_weights=weights,
        required_sources=("maest_logits", "maest"),
    )
    assert comp_paths == [t["path"] for t in infos]

    # Clustering's real gather path resolves the same frozen transforms/masks.
    deps = AnalysisDeps(
        feature_cache=cache,
        track_cache=None,
        cached_read_all=lambda _p: {},
        resolve_virtual_path=lambda p: p,
        virtual_from_abs=lambda a: a,
        list_mp3s=lambda _f, _r: [],
        maest_mod=None,
        rhythm_mod=None,
        audio_features_mod=None,
        maest_version=layout._static_source_version("maest"),
        rhythm_version=layout._static_source_version("rhythm"),
        features_version=layout._static_source_version("features"),
        clap_version=layout._static_source_version("clap"),
    )
    paths, blocks, _logits, prep = gather_source_blocks(
        deps,
        infos,
        clap_version=deps.clap_version,
        weights=weights,
        with_source_prep=True,
    )
    assert paths == comp_paths
    assert prep.transforms["maest"] is not None
    cl_mat, used, effective = clustering.build_weighted_matrix(
        blocks,
        weights,
        source_transforms=prep.transforms,
        source_present=prep.present,
    )
    assert used == list(sources)
    assert effective == weights
    assert np.allclose(cl_mat, comp_mat, atol=1e-5)
    # The transform (not column standardisation) shaped both matrices.
    assert not np.allclose(comp_mat, comp_mat / np.linalg.norm(comp_mat, axis=1, keepdims=True))
    # Missing clap row is zero in both spaces.
    assert np.all(cl_mat[-1, -6:] == 0.0)
    assert np.all(comp_mat[-1, -6:] == 0.0)


def test_features_block_matches_composite_gather_for_tuned_recipe():
    """Clustering and the map agree on a tuned features blend/mask."""
    import backend.embeddings.clustering as clustering

    layout._composite_cache.clear()
    layout._source_row_cache_clear()
    rng = np.random.default_rng(9)
    n = 10
    fps = [f"fp{i:02d}" for i in range(n)]
    infos = [{"path": f"lib/t{i}.mp3", "fingerprint": fp} for i, fp in enumerate(fps)]
    raw = rng.uniform(size=(n, 6)).astype(np.float32)
    cache = _MetaCache({"features": {fp: raw[i] for i, fp in enumerate(fps)}})
    mask = np.array([1, 0, 1, 1, 0, 1], dtype=np.float32)
    weights = {"features": 0.4}

    comp_paths, comp_mat, *_ = layout._gather_composite_vecs(
        infos,
        cache,
        sources=("features",),
        source_weights=weights,
        feature_mask=mask,
        features_blend=0.7,
    )
    cl_mat, used, effective = clustering.build_weighted_matrix(
        {"features": raw},
        weights,
        feature_mask=mask,
        features_blend=0.7,
    )
    assert comp_paths == [t["path"] for t in infos]
    assert used == ["features"] and effective == weights
    assert np.allclose(cl_mat, comp_mat, atol=1e-5)
    assert np.all(cl_mat[:, [1, 4]] == 0.0)
    # A different recipe describes a different block.
    other, _, _ = clustering.build_weighted_matrix(
        {"features": raw},
        weights,
        feature_mask=np.ones(6, dtype=np.float32),
        features_blend=0.42,
    )
    assert not np.allclose(cl_mat, other)
