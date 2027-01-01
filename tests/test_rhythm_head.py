from types import SimpleNamespace

import numpy as np
import pytest

from backend import benchmark_rhythm as bench
from backend.embeddings import layout, rhythm_head as head


def test_artist_folds_and_unknown_labels():
    y = np.array([*bench.TARGETS] * 10 + ["", "House"])
    groups = np.array([f"a{i // 5}" for i in range(50)] + ["mystery", ""])
    tested = []
    for train, test in bench.split(y, groups):
        assert not set(groups[train]).intersection(groups[test])
        tested.extend(test)
    assert sorted(tested) == list(range(50))
    with pytest.raises(ValueError, match="five"):
        next(bench.split(y[:5], groups[:5]))


def test_export_scopes_prediction_to_unseen_artists(monkeypatch, tmp_path):
    y = np.array([*bench.TARGETS] * 10 + ["", ""])
    groups = np.array([f"a{i // 5}" for i in range(50)] + ["a1", "unknown"])
    rng = np.random.default_rng(42)
    x = rng.normal(size=(len(y), 4))
    t = rng.normal(size=(len(y), 8))
    fps = np.array([str(i) for i in range(len(y))])
    def predict(features, y, train, test, method):
        assert not set(groups[train]).intersection(groups[test])
        return np.full((len(test), 5), .2)
    monkeypatch.setattr(bench, "predict", predict)
    monkeypatch.setattr(bench, "neighbors", lambda x: np.tile(np.arange(len(x)), (len(x), 1)))
    monkeypatch.setenv("TRACKSPACE_DATA_DIR", str(tmp_path))
    report = bench.export(tmp_path, fps, x, t, y, groups, "mlp")
    assert report["rows"] == len(y)
    block, token = head.block(["2", "none", "2"])
    assert block.shape == (3, 13)
    assert np.array_equal(block[0], block[2]) and not block[1].any()
    assert token and np.isfinite(block).all()


def test_rhythm_revision_and_projection_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("TRACKSPACE_DATA_DIR", str(tmp_path))
    path = tmp_path / head.FILENAME
    cache = SimpleNamespace(get_all=lambda source, fps, version: {
        fp: np.array([1., 0.], dtype="f") for fp in fps})
    infos = [dict(path="a", fingerprint="groove-a"), dict(path="b", fingerprint="groove-b")]
    def matrix():
        return layout._gather_composite_vecs(infos, cache, sources=head.SOURCES)[1]
    assert matrix().shape == (2, 2)
    np.savez(path, fps=["groove-a"], vectors=[[.25, .75]],
             versions=[head.VERSION, head.MERT_VERSION, head.RHYTHM_VERSION])
    head._load.cache_clear()
    assert matrix()[:, -2:].tolist() == [[.25, .75], [0, 0]]
    old = head.revision(infos, ["a", "b"])
    assert head.revision(infos[::-1], ["a", "b"]) == old
    infos[0]["fingerprint"] = "groove-b"
    assert head.revision(infos, ["a", "b"]) != old
    assert not matrix()[:, -2:].any()
    np.savez(path, fps=["groove-a"], vectors=[[.25, .75]], versions=[0, 0, 0])
    head._load.cache_clear()
    assert head.snapshot() is None
    path.write_bytes(b"partial")
    head._load.cache_clear()
    assert head.snapshot() is None
