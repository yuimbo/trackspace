"""Library-scoped manual BPM corrections."""

from __future__ import annotations

from backend.app import build_app
from backend.services.tempo_corrections import TempoCorrectionStore
from backend.trackspace_state import TrackspaceState


def test_store_is_library_scoped_and_removes_on_null(tmp_path):
    store = TempoCorrectionStore(tmp_path)
    store.set("lib-a", "fp1", 128.5)
    store.set("lib-b", "fp1", 64.0)
    store.set("lib-a", "fp2", 140.0)
    assert store.snapshot("lib-a") == {"fp1": 128.5, "fp2": 140.0}
    assert store.snapshot("lib-b") == {"fp1": 64.0}

    store.set("lib-a", "fp1", None)
    assert store.snapshot("lib-a") == {"fp2": 140.0}
    assert store.snapshot("lib-b") == {"fp1": 64.0}


def test_manual_bpm_route_roundtrip_and_fingerprint_guard(tmp_path, monkeypatch):
    state = TrackspaceState.create(data_dir=str(tmp_path / "data"))
    root = tmp_path / "music"
    root.mkdir()
    song = root / "song.mp3"
    song.write_bytes(b"ID3")
    state.roots["r1"] = str(root)
    monkeypatch.setattr(
        "backend.app.read_all",
        lambda path: {"fingerprint": "fp1"} if path == str(song) else {},
    )
    app = build_app(
        state,
        clap_enabled=False,
        genre_full_enabled=False,
        maest_autoload=False,
    )
    try:
        client = app.test_client()
        res = client.post(
            "/api/tracks/bpm",
            json={"path": "r1/song.mp3", "fingerprint": "fp1", "bpm": 128.5},
        )
        assert res.status_code == 200
        assert res.get_json() == {"ok": True, "manual_bpm": 128.5}
        store = app.extensions["trackspace_tempo_corrections"]
        assert store.snapshot("legacy") == {"fp1": 128.5}

        res = client.post(
            "/api/tracks/bpm",
            json={"path": "r1/song.mp3", "fingerprint": "stale", "bpm": 130},
        )
        assert res.status_code == 409

        res = client.post(
            "/api/tracks/bpm",
            json={"path": "r1/song.mp3", "fingerprint": "fp1"},
        )
        assert res.status_code == 400

        res = client.post(
            "/api/tracks/bpm",
            json={"path": "r1/song.mp3", "fingerprint": "fp1", "bpm": None},
        )
        assert res.status_code == 200
        assert res.get_json() == {"ok": True, "manual_bpm": None}
        assert store.snapshot("legacy") == {}
    finally:
        state.thread_pool.shutdown(wait=False)
