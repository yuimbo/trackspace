import json
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from backend import benchmark_keys as bench
from backend import key_predictions as keys
from backend.embeddings.versions import FEATURES_VERSION, MERT_VERSION


def test_metrics_distinguish_relative_parallel_and_fifth():
    score = bench.metrics(np.zeros(6, int), np.array([0, 1, 11, 15, 12, -1]))
    assert score == dict(n=5, exact=.2, major=.2, minor=None, weighted=.5)
    assert bench.metrics(np.array([1]), np.array([-1]))["exact"] is None


def test_snapshot_rejects_bad_scores_and_stale_version(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACKSPACE_DATA_DIR", str(tmp_path))
    path = tmp_path / keys.FILENAME
    scores = {"confident": [0] * 15 + [1] + [0] * 8,
              "tie": [.5, .5] + [0] * 22, "flat": [1 / 24] * 24,
              "bad": [float("nan")] * 24, "broken": [1]}
    for version in (keys.VERSION - 1, keys.VERSION):
        path.write_text(json.dumps(dict(version=version, mert=MERT_VERSION, scores=scores)))
        keys._load.cache_clear()
        assert keys.lookup("confident") == ("Am" if version == keys.VERSION else None)
        assert all(keys.lookup(fp) is None for fp in ("tie", "flat", "bad", "broken", "missing"))


def test_cohort_uses_current_rows_and_keeps_unknown(tmp_path):
    with closing(sqlite3.connect(tmp_path / "audio_features.db")) as db:
        db.execute("CREATE TABLE audio_features(fingerprint, mert_version, mert_l4, features, features_version)")
        for fp, version in (("a", MERT_VERSION), ("b", MERT_VERSION), ("c", 0)):
            db.execute("INSERT INTO audio_features VALUES (?,?,?,?,?)",
                       (fp, version, np.ones(1024, np.float16).tobytes(),
                        np.array([0, 0, 1, 0, 0, 0], np.float32).tobytes(), FEATURES_VERSION))
        db.commit()
    fps, x, y, dsp, groups, ratios = bench.cohort(tmp_path, {
        "a": dict(artist=" Artist ", embedded_key="8A", embedded_bpm=120), "b": {}, "c": {}})
    assert fps.tolist() == ["a", "b"]
    assert y.tolist() == [15, -1]
    assert dsp.tolist() == [15, 15]
    assert groups.tolist() == ["artist", ""]
    assert ratios.tolist() == [.5]
    assert np.array_equal(x, np.ones((2, 1024)))


def test_artist_holdout_and_export(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACKSPACE_DATA_DIR", str(tmp_path))
    y = np.tile(np.arange(24), 8)
    x = np.eye(24)[y]
    groups = np.repeat(list("abcdefgh"), 24)
    report = bench.evaluate(x, y, y, groups, np.array([.5, 1, 2]))
    assert report["test"] == 48
    assert report["mert"]["exact"] == 1
    assert report["bpm"]["octave_allowed"] == 3
    with pytest.raises(ValueError, match="24 keys"):
        bench.fit(x[:4], y[:4])
    y[-1] = -1
    assert bench.export(tmp_path, np.arange(len(y)).astype(str), x, y) == 1
    assert keys.lookup(str(len(y) - 1)) == "Fm"
    assert keys.lookup("0") is None


def test_map_check_does_not_read_exported_scores(monkeypatch):
    from openTSNE import TSNE
    monkeypatch.setattr(keys, "lookup", lambda _: pytest.fail("snapshot leaked into evaluation"))
    monkeypatch.setattr(TSNE, "fit", lambda self, rows: rows[:, :2])
    raw = np.random.default_rng(42).normal(size=(100, 8))
    unknown = np.full(100, -1)
    report = bench.map_check(raw, np.zeros(100, int), unknown, unknown, unknown)
    assert report["n"] == 100
    assert report["l4"] == report["hidden_tags"] == report["hidden_tags_fusion"]
    assert report["visible_tags"]["exact"] == 1


def test_excerpt_alignment_version_and_corruption(tmp_path):
    with closing(sqlite3.connect(tmp_path / "audio_features.db")) as db:
        db.execute("CREATE TABLE audio_features(fingerprint, mert_version, mert_excerpts)")
        raw = np.ones((3, 24, 1024), np.float16)
        raw[:, 3, 0] = [2, np.nan, 3]
        db.executemany("INSERT INTO audio_features VALUES (?,?,?)", [
            ("valid", MERT_VERSION, raw.tobytes()), ("empty", MERT_VERSION, None),
            ("stale", MERT_VERSION - 1, raw.tobytes()), ("truncated", MERT_VERSION, b"x"),
        ])
        db.commit()
    rows = bench.load_excerpts(tmp_path, np.array(["empty", "valid", "stale", "truncated"]))
    assert rows.shape == (4, 3, 1024)
    assert rows[1, :, 0].tolist() == [2, 3, 0]
    assert not rows[[0, 2, 3]].any()


def test_fusion_holdout_and_separate_snapshot(tmp_path):
    y = np.tile(np.arange(24), 8)
    x = np.eye(24)[y]
    groups = np.repeat(list("abcdefgh"), 24)
    dsp = y.copy()
    dsp[0::7] = -1
    excerpts = np.repeat(x[:, None], 3, axis=1)
    excerpts[::2] = 0
    report = bench.evaluate(x, y, dsp, groups, np.array([]), excerpts=excerpts)
    assert report["fusion"]["excerpt_counts"] == [96, 0, 0, 96]
    assert report["fusion"]["fallback"]["exact"] == 1
    assert report["fusion"]["improved"] == report["fusion"]["regressed"] == 0
    y[-1] = -1
    (tmp_path / keys.FILENAME).write_text("unchanged")
    assert bench.export(tmp_path, np.arange(len(y)).astype(str), x, y,
                        excerpts=excerpts, dsp=dsp, groups=groups) == 1
    assert (tmp_path / keys.FILENAME).read_text() == "unchanged"
    payload = json.loads((tmp_path / bench.fusion.FILENAME).read_text())
    assert payload["features"] == FEATURES_VERSION
    assert payload["fusion_version"] == bench.fusion.VERSION
    assert list(payload["scores"]) == ["191"]
    assert np.argmax(payload["scores"]["191"]) == 23
    assert sum(payload["scores"]["191"]) == pytest.approx(1)
