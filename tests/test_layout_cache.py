"""Bounds for the in-memory revision layout cache tier."""

from __future__ import annotations

import pytest

from backend.embeddings import layout


@pytest.fixture(autouse=True)
def _clean_revision_layout_cache():
    with layout._cache_lock:
        layout._revision_layout_cache.clear()
        layout._revision_layout_cache_sizes.clear()
        layout._revision_layout_cache_bytes = 0
    yield
    with layout._cache_lock:
        layout._revision_layout_cache.clear()
        layout._revision_layout_cache_sizes.clear()
        layout._revision_layout_cache_bytes = 0


def _positions(tag: str, n: int) -> list[dict]:
    return [
        {"path": f"{tag}/genre/track-{i}.mp3", "x": 0.25, "y": 0.75}
        for i in range(n)
    ]


def test_revision_layout_cache_evicts_by_bytes(monkeypatch):
    monkeypatch.setattr(layout, "_REVISION_LAYOUT_CACHE_BYTES_MAX", 20_000)
    layout._revision_layout_cache_put("rev-1", _positions("a", 100))
    layout._revision_layout_cache_put("rev-2", _positions("b", 100))
    # Two ~30 KB entries exceed the byte budget well under the 32-entry cap.
    assert list(layout._revision_layout_cache) == ["rev-2"]
    assert layout._revision_layout_cache_bytes == (
        layout._layout_positions_bytes(layout._revision_layout_cache["rev-2"])
    )


def test_revision_layout_cache_keeps_newest_oversized_entry(monkeypatch):
    monkeypatch.setattr(layout, "_REVISION_LAYOUT_CACHE_BYTES_MAX", 1)
    layout._revision_layout_cache_put("rev-1", _positions("a", 20))
    layout._revision_layout_cache_put("rev-2", _positions("b", 20))
    assert list(layout._revision_layout_cache) == ["rev-2"]


def test_revision_layout_cache_reconciles_direct_clear_and_injection(monkeypatch):
    monkeypatch.setattr(layout, "_REVISION_LAYOUT_CACHE_BYTES_MAX", 10_000_000)
    layout._revision_layout_cache_put("rev-1", _positions("a", 5))
    # Direct mutation (as tests/fixtures do) must not corrupt the byte accounting.
    with layout._cache_lock:
        layout._revision_layout_cache.clear()
        layout._revision_layout_cache["rev-direct"] = _positions("d", 5)
    layout._revision_layout_cache_put("rev-2", _positions("b", 5))
    expected = layout._layout_positions_bytes(
        layout._revision_layout_cache["rev-direct"]
    ) + layout._layout_positions_bytes(layout._revision_layout_cache["rev-2"])
    assert layout._revision_layout_cache_bytes == expected
