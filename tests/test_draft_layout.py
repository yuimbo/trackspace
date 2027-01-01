"""Streaming draft layouts: returned live, never persisted as the full layout."""

from __future__ import annotations

import numpy as np
import pytest

from backend.embeddings import layout, lens_gauge


class _Cache:
    def __init__(self, clap: dict[str, np.ndarray]) -> None:
        self._clap = clap
        self.meta: dict[str, str] = {}
        self.layouts: dict[str, list[dict]] = {}

    def get_all(self, source: str, fps: list[str], version: int = 0):
        del source, version
        return {fp: self._clap[fp] for fp in fps if fp in self._clap}

    def get_meta(self, key: str) -> str | None:
        return self.meta.get(key)

    def set_meta(self, key: str, value: object) -> None:
        self.meta[key] = str(value)

    def get_layout(self, revision: str) -> list[dict] | None:
        rows = self.layouts.get(revision)
        return [dict(p) for p in rows] if rows is not None else None

    def put_layout(self, revision: str, positions: list[dict]) -> None:
        self.layouts[revision] = [dict(p) for p in positions]


@pytest.fixture(autouse=True)
def _clean_caches():
    lens_gauge.reset_gauge_cache()
    with layout._cache_lock:
        layout._revision_layout_cache.clear()
    yield
    lens_gauge.reset_gauge_cache()
    with layout._cache_lock:
        layout._revision_layout_cache.clear()


def _setup(monkeypatch, n: int = 12):
    rng = np.random.default_rng(11)
    clap = {f"fp{i}": rng.standard_normal(4).astype(np.float32) for i in range(n)}
    infos = [{"path": f"lib/t{i}.mp3", "fingerprint": f"fp{i}"} for i in range(n)]
    cache = _Cache(clap)

    def project(mat, **_kw):
        return np.random.default_rng(mat.shape[0]).normal(size=(mat.shape[0], 2))

    monkeypatch.setattr(layout, "_project_tsne", project)
    return infos, cache


def _project(infos, cache, revision: str, *, draft: bool):
    return layout.compute_projection(
        infos,
        cache,
        method="tsne",
        sources=("clap",),
        source_weights={"clap": 1.0},
        layout_revision=revision,
        gauge_scope="library:lib",
        draft=draft,
    )


def test_draft_projection_returns_positions_without_persisting_or_anchoring(monkeypatch):
    infos, cache = _setup(monkeypatch)
    positions = _project(infos, cache, "rev-draft", draft=True)
    assert len(positions) == len(infos)
    assert "rev-draft" not in cache.layouts
    assert "rev-draft" not in layout._revision_layout_cache
    assert not any(k.startswith("gauge_anchor:") for k in cache.meta)


def test_draft_projection_never_overwrites_an_existing_anchor(monkeypatch):
    infos, cache = _setup(monkeypatch)
    _project(infos, cache, "rev-full", draft=False)
    assert "rev-full" in cache.layouts
    assert "rev-full" in layout._revision_layout_cache
    anchor_keys = [k for k in cache.meta if k.startswith("gauge_anchor:")]
    assert anchor_keys and cache.meta[anchor_keys[0]] == "rev-full"

    _project(infos, cache, "rev-draft", draft=True)
    assert "rev-draft" not in cache.layouts
    assert "rev-draft" not in layout._revision_layout_cache
    assert all(cache.meta[k] == "rev-full" for k in anchor_keys)
