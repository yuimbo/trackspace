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
    cache = _MetaCache({"clap": {fp: rows[i] for i, fp in enumerate(fps)}})
    key = sn._meta_key("clap", 3)

    # Below the minimum -> no artifact, plain L2 path.
    t0 = sn.get_source_transform("clap", 3, fps[:7], cache._maps["clap"], cache)
    assert t0 is None and key not in cache.meta

    # At/above the minimum -> fitted and persisted.
    t1 = sn.get_source_transform("clap", 3, fps[:8], cache._maps["clap"], cache)
    assert t1 is not None and t1.count == 8 and key in cache.meta
    # Same sample -> exact reuse.
    t1_again = sn.get_source_transform(
        "clap", 3, fps[:8], cache._maps["clap"], cache
    )
    assert t1_again is not None and t1_again.digest == t1.digest
    # A larger sample below the max updates the reference.
    t2 = sn.get_source_transform("clap", 3, fps[:12], cache._maps["clap"], cache)
    assert t2 is not None and t2.count == 12 and t2.digest != t1.digest
    # At the max the reference is frozen: more rows no longer change it.
    t3 = sn.get_source_transform("clap", 3, fps, cache._maps["clap"], cache)
    assert t3 is not None and t3.count == 12 and t3.digest == t2.digest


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
