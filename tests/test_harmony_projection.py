"""Harmony keeps path-specific keys separate from reusable fingerprint vectors."""

from types import SimpleNamespace

import numpy as np
import pytest

from backend import key_predictions
from backend.embeddings import layout
from backend.embeddings.coverage import CachedSourceMaps
from backend.embeddings.harmony import HARMONY_SOURCES, harmony_block
from backend.services.layout_revision_for_status import layout_revision_for_projection
from backend.services.projection_request import parse_projection_params


def test_tonal_geometry_and_fallback_order(monkeypatch):
    labels = ["C", "G", "8A", "F#", None, None, None, None]
    infos = [
        {"fingerprint": str(i), "embedded_key": k} for i, k in enumerate(labels)
    ]
    monkeypatch.setattr(key_predictions, "lookup", lambda fp: {"0": "F#", "4": "C"}.get(fp))

    def fetch(missing):
        assert missing == ["5", "6", "7"]
        return {"5": np.array([0, 1, 0, 1, 0, 0]), "6": np.array([0, np.nan, 0, 1])}

    c, g, am, fs, model, dsp, corrupt, absent = harmony_block(infos, fetch)
    norm = np.linalg.norm
    assert norm(c - g) < norm(c - fs)
    assert norm(c - am) < norm(c - fs)
    assert c[:2] == pytest.approx(am[:2])
    assert c[2] == pytest.approx(-am[2])
    assert norm(c) > norm(model) > norm(dsp) > 0
    assert c / norm(c) == pytest.approx(model / norm(model))
    assert c / norm(c) == pytest.approx(dsp / norm(dsp))
    assert not corrupt.any() and not absent.any()


def test_revision_tracks_preferred_key_and_dsp_arrival(monkeypatch):
    predictions = {}
    monkeypatch.setattr(key_predictions, "lookup", predictions.get)
    infos = [
        {"path": "b", "fingerprint": "fp"},
        {"path": "a", "fingerprint": "fp", "embedded_key": "Am"},
        {"path": "pending", "fingerprint": "pending"},
    ]
    features = {}
    maps = CachedSourceMaps({}, features, mert_layers={"mert_l4": {"fp": True}})
    params = parse_projection_params(SimpleNamespace(args={"lens": "harmony"}))

    def revision():
        return layout_revision_for_projection(infos, maps, params, cache_versions=(1,))

    original = revision()
    infos.reverse()
    infos[0]["embedded_key"] = "D"
    assert revision() == original
    features["fp"] = True
    assert revision() != original
    predictions["fp"] = "C"
    predicted = revision()
    features.clear()
    assert predicted == revision() != original
    infos[1]["embedded_key"] = "8A"
    assert revision() == predicted
    infos[1]["embedded_key"] = "Em"
    assert revision() != predicted


def test_retag_forks_composite_and_incremental_row_without_changing_paths(monkeypatch):
    cache = SimpleNamespace(
        get_all=lambda source, fps, version: {"harmony-test": np.array([1., 0.])}
    )
    infos = [
        {"path": p, "fingerprint": "harmony-test", "embedded_key": "C"}
        for p in ("one", "two")
    ]
    fits = []

    def project(mat, paths, **kwargs):
        fits.append((mat, paths, kwargs["config_key"]))
        return np.eye(2)

    monkeypatch.setattr(layout, "_project_tsne", project)
    for label in ("C", "G"):
        infos[1]["embedded_key"] = label
        result = layout.compute_projection(infos, cache, sources=HARMONY_SOURCES)
        assert [row["path"] for row in result] == ["one", "two"]
    before, after = fits
    assert before[0][0] == pytest.approx(before[0][1])
    assert not np.array_equal(after[0][0], after[0][1])
    assert before[1][0] == after[1][0]
    assert before[1][1] != after[1][1]
    assert before[2] == after[2]
    # Other single-layer lenses must still project the raw block alone.
    _, mat, *_ = layout._gather_composite_vecs(infos, cache, sources=("mert_l14",))
    assert mat.shape == (2, 2)
