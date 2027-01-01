import json
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from backend import validate_keys as validation


def test_abstain_without_two_equal_votes():
    assert validation.consensus([]) is None
    assert validation.consensus([{"key": "G"}]) is None
    assert validation.consensus([{"key": k} for k in ("C", "Am", "G")]) is None
    assert validation.consensus([{"key": k} for k in ("C", "G", "C")]) == "C"


def test_audio_uses_only_three_windows_and_handles_bad_section(monkeypatch):
    attempted = []
    def load(path, *, offset, **kwargs):
        attempted.append(offset)
        if offset == 45:
            raise OSError()
        return np.ones(441000, dtype="f"), 44100
    monkeypatch.setattr(validation.decode_stderr, "librosa_get_duration", lambda path: 100)
    monkeypatch.setattr(validation.decode_stderr, "librosa_load", load)
    monkeypatch.setattr(validation, "_processor", lambda: (lambda a: np.eye(24)[15], validation.keys.LABELS))
    rows = validation.analyse("fixture")
    assert attempted == [15, 45, 75]
    assert validation.consensus(rows) == "Am"
    assert len(rows[0]["scores"]) == 24


def test_human_review_uses_only_reviewed_rows_and_hides_predictions(tmp_path):
    p = tmp_path / "answer.json"
    rows = [dict(fp=str(i), group="no_tag", path=str(tmp_path / "<a>.mp3"),
                 current="Em", dsp="Am", cnn=None, tag=None) for i in range(3)]
    p.write_text(json.dumps({"0": "8A", "1": "?"}))
    answers = validation.read_reviews(p, rows)
    assert answers == {"0": "Am", "1": "?"}
    result = validation.summarize(rows, answers)["no_tag"]
    assert result["sample"] == 3 and result["labelled"] == 1
    assert result["dsp"]["agreement"] == 1 and result["current"]["agreement"] == 0
    assert result["cnn"]["n"] == 0 and result["cnn"]["agreement"] is None
    validation.write_review(tmp_path / "page.html", rows)
    page = (tmp_path / "page.html").read_text()
    assert "%3Ca%3E.mp3" in page and "__TRACK_LIST__" not in page
    assert '"current"' not in page and '"dsp"' not in page
    for bad in ({"4": "C"}, {"0": "wrong"}, {}):
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            validation.read_reviews(p, rows)


def test_scoped_sample_deduplicates_and_skips_stale_rows(tmp_path, monkeypatch):
    lib = tmp_path / "library"
    lib.mkdir()
    (tmp_path / "roots.json").write_text(json.dumps(dict(roots=[str(lib)])))
    with closing(sqlite3.connect(tmp_path / "track_cache.db")) as tracks, \
            closing(sqlite3.connect(tmp_path / "audio_features.db")) as features:
        tracks.execute("CREATE TABLE track_cache(path, mtime, data)")
        features.execute("CREATE TABLE audio_features(fingerprint, features, features_version)")
        for name in ("local", "copy", "outside", "stale"):
            p = (tmp_path if name == "outside" else lib) / name
            p.write_text("test")
            fp = "local" if name == "copy" else name
            tracks.execute("INSERT INTO track_cache VALUES (?,?,?)",
                           (str(p), p.stat().st_mtime - int(name == "stale"), json.dumps(dict(fingerprint=fp))))
            features.execute("INSERT INTO audio_features VALUES (?,?,?)",
                             (fp, np.array([0, 0, 1, 0, 0, 0], np.float32).tobytes(), validation.FEATURES_VERSION))
        tracks.commit()
        features.commit()
    monkeypatch.setattr(validation.metadata, "read_all", lambda _: {"embedded_key": "C"})
    row, = validation.sample(tmp_path, 5, 42)
    assert row["fp"] == "local" and row["current"] == "C" and row["dsp"] == "Am"
