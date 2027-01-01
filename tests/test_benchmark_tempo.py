import json
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from backend import benchmark_tempo as tempo


@pytest.mark.parametrize("bpm", (90, 120, 146))
def test_pulse_train(bpm):
    audio = np.zeros(tempo.SR * 16, np.float32)
    audio[np.arange(0, len(audio), tempo.SR * 60 / bpm).astype(int)] = 1
    assert tempo.section_bpm(audio) == pytest.approx(bpm, abs=.6)


def test_quiet_short_and_disputed_tracks_abstain():
    assert tempo.section_bpm(np.zeros(tempo.SR * 15, np.float32)) is None
    assert tempo.section_bpm(np.ones(tempo.SR * 3, np.float32)) is None
    assert tempo.consensus([None, 90, 180]) is None
    assert tempo.consensus([None, None, 90]) is None
    assert tempo.consensus([60, 120, 121]) == dict(bpm=120.5, votes=2, excerpts=[60, 120, 121])


def test_windowed_decode_recovers_from_one_bad_section(monkeypatch):
    offsets = []
    monkeypatch.setattr(tempo.decode_stderr, "librosa_get_duration", lambda **kw: 100)
    def load(path, *, offset, **kwargs):
        offsets.append(offset)
        if offset == 40:
            raise OSError("broken section")
        return np.ones(8), tempo.SR
    monkeypatch.setattr(tempo.decode_stderr, "librosa_load", load)
    monkeypatch.setattr(tempo, "section_bpm", lambda _: 120)
    assert tempo.analyse("local")["excerpts"] == [120, None, 120]
    assert offsets == [10, 40, 70]


def test_fair_paired_metrics_and_fallback(monkeypatch):
    rows = [("a", "1", 120, 60), ("b", "2", 120, 240), ("c", "3", None, 80)]
    monkeypatch.setattr(tempo, "analyse", lambda p: None if p == "2" else {"bpm": 120})
    tracks, report = tempo.benchmark(rows, 1)
    assert set(tracks) == {"a", "c"}
    assert report["cached"] == dict(n=2, within_4pct=0, octave_allowed=2, half=1, double=1)
    assert report["with_fallback"]["within_4pct"] == 1
    assert report["accepted_cached"]["n"] == report["accepted_fusion"]["n"] == 1
    assert tempo.metrics([])["n"] == 0


def test_sample_deduplicates_and_skips_stale_or_outside_roots(tmp_path, monkeypatch):
    root = tmp_path / "music"
    root.mkdir()
    (tmp_path / "roots.json").write_text(json.dumps({"roots": [str(root)]}))
    with closing(sqlite3.connect(tmp_path / "track_cache.db")) as db:
        db.execute("CREATE TABLE track_cache(path, mtime, data)")
        for name, fp in [("a", "track"), ("b", "track"), ("old", "old"), ("../outside", "outside")]:
            p = (root / name).resolve()
            p.write_bytes(b"test")
            db.execute("INSERT INTO track_cache VALUES (?,?,?)",
                       (str(p), p.stat().st_mtime if name != "old" else 0, json.dumps({"fingerprint": fp})))
        db.commit()
    with closing(sqlite3.connect(tmp_path / "audio_features.db")) as db:
        db.execute("CREATE TABLE audio_features(fingerprint, features_version, features)")
        for fp in ("track", "old", "outside"):
            db.execute("INSERT INTO audio_features VALUES (?,?,?)",
                       (fp, tempo.FEATURES_VERSION, np.zeros(6, np.float32).tobytes()))
        db.commit()
    monkeypatch.setattr(tempo.metadata, "read_all", lambda _: {"embedded_bpm": 125})
    assert tempo.sample(tmp_path, 10, 42, False) == [("track", str(root / "a"), 125, tempo.BPM_LO)]
    with closing(sqlite3.connect(tmp_path / "track_cache.db")) as db:
        db.execute("UPDATE track_cache SET data=? WHERE path=?", (
            json.dumps(dict(fingerprint="track", metadata_version=tempo.metadata.METADATA_VERSION)),
            str(root / "a"),
        ))
        db.commit()
    monkeypatch.setattr(tempo.metadata, "read_all", lambda _: pytest.fail("unexpected ID3 read"))
    assert tempo.sample(tmp_path, None, 42, False) == []
