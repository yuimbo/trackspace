"""Embedded musical metadata, migration and projection/display handoff."""
import os

import numpy as np
import pytest
from mutagen.id3 import ID3, TBPM, TKEY, TIT2, TXXX

from backend import key_predictions
from backend.metadata import METADATA_VERSION, key_fifths_mode, normalize_key, read_all
from backend.services.track_payload import track_dict_from_read


@pytest.mark.parametrize(("label", "expected"), [
    (" 8A ", "Am"), ("8B", "C"), ("1m", "Am"), ("01d", "C"),
    ("12A", "Dbm"), ("12d", "F"), ("4B", "Ab"), ("F♯ minor", "F#m"),
    ("G#min", "Abm"), ("B♭ Major", "Bb"), ("E#m", "Fm"), ("CM", "C"),
    ("0A", None), ("13B", None), ("Cm / G", None), ("off", None), (None, None),
])
def test_key_normalisation(label, expected):
    assert normalize_key(label) == expected


def test_all_wheel_positions():
    for pos in range(12):
        for major, camelot, open_key in [(0, "A", "m"), (1, "B", "d")]:
            tonic = ((pos + (0 if major else 3)) % 12, major)
            assert key_fifths_mode(f"{1+(pos+7)%12}{camelot}") == tonic
            assert key_fifths_mode(f"{1+pos}{open_key}") == tonic


def test_invalid_tags_and_fallbacks(tmp_path):
    p = tmp_path / "test.mp3"
    tags = ID3()
    tags.add(TKEY(text=["X"]))
    tags.add(TBPM(text=["inf"]))
    tags.save(p)
    assert read_all(str(p)) == {"artist": "", "title": "", "metadata_version": METADATA_VERSION}
    tags.add(TXXX(desc="INITIALKEY", text=["F#"]))
    tags.add(TXXX(desc="BPM", text=["124.5"]))
    tags.save(p)
    data = read_all(str(p))
    assert data["embedded_key"] == "F#"
    assert data["embedded_bpm"] == 124.5


def test_payload_preserves_analysis_and_distinguishes_prediction(monkeypatch):
    monkeypatch.setattr(key_predictions, "lookup", lambda fp: "Am")
    def payload(**kwargs):
        return track_dict_from_read(
            "/song.mp3", kwargs, virtual_from_abs=lambda p: p,
            display_bpm_key=lambda a: (100, "C"),
            get_audio_features=lambda fp: np.array([.2, 1, 0, 1, .2, .5]),
        )
    t = payload(fingerprint="fp", embedded_key="F#m", embedded_bpm=105.5)
    assert (t["musical_key"], t["audio_features"]["key"], t["bpm"]) == ("C", .5, 100)
    assert (t["embedded_key_turns"], t["embedded_bpm"]) == (0, 105.5)
    assert "predicted_key" not in t
    t = payload(fingerprint="fp")
    assert (t["predicted_key"], t["predicted_key_turns"]) == ("Am", .75)
    assert payload(embedded_key="C")["embedded_key_turns"] == .5


def test_migrate_once_without_recomputing_fingerprint(tmp_path, monkeypatch):
    from backend import app
    from backend.trackspace_state import TrackspaceState

    lib = tmp_path / "library"
    lib.mkdir()
    p = str(lib / "test.mp3")
    tags = ID3()
    tags.add(TIT2(text=["Test Track"]))
    tags.add(TKEY(text=["8A"]))
    tags.add(TBPM(text=["120"]))
    tags.save(p)
    state = TrackspaceState.create(data_dir=str(tmp_path / "data"))
    try:
        state.roots = {"r1": str(lib)}
        mtime = os.path.getmtime(p)
        state.track_cache.put(p, mtime, {"title": "Test Track", "fingerprint": "fp"})
        monkeypatch.setattr(app, "compute_fingerprint", lambda _: pytest.fail("unexpected fpcalc"))
        client = app.build_app(state).test_client()
        url = "/api/tracks?folder=r1&recursive=1"
        row, = client.get(url).get_json()
        assert (row["embedded_key"], row["embedded_bpm"], row["fingerprint"]) == ("Am", 120, "fp")
        assert state.track_cache.get(p, mtime)["metadata_version"] == METADATA_VERSION
        monkeypatch.setattr(app, "read_all", lambda _: pytest.fail("unexpected re-read"))
        assert client.get(url).get_json() == [row]
    finally:
        state.thread_pool.shutdown(wait=True)


def test_migration_defers_unallocated_files(tmp_path, monkeypatch):
    from backend import app
    from backend.trackspace_state import TrackspaceState

    lib = tmp_path / "library"
    lib.mkdir()
    track = lib / "sparse.mp3"
    with track.open("wb") as file:
        file.truncate(1024 * 1024)
    if getattr(track.stat(), "st_blocks", None) != 0:
        pytest.skip("Filesystem does not report unallocated files")
    state = TrackspaceState.create(data_dir=str(tmp_path / "data"))
    try:
        state.roots = {"r1": str(lib)}
        mtime = track.stat().st_mtime
        state.track_cache.put(str(track), mtime, {"title": "Original", "fingerprint": "fp"})
        reads = []
        monkeypatch.setattr(app, "read_all", lambda path: reads.append(path) or {})
        client = app.build_app(state).test_client()
        row, = client.get("/api/tracks?folder=r1&recursive=1").get_json()
        assert row["title"] == "Original"
        assert not reads
    finally:
        state.thread_pool.shutdown(wait=True)
