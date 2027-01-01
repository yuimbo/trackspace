import json
from urllib.error import HTTPError

import pytest
from mutagen.id3 import ID3, TSRC

from backend import catalogue, key_predictions as keys, metadata
from backend.embeddings.versions import FEATURES_VERSION, MERT_VERSION
from backend.services.track_payload import track_dict_from_read


def test_recording_id_and_tonal_conversion(tmp_path):
    p = tmp_path / "example.mp3"
    tags = ID3()
    tags.add(TSRC(text=["us-abc-24-00001"]))
    tags.save(p)
    assert metadata.read_all(str(p))["isrc"] == "USABC2400001"
    codes = [f"USABC24{i:05}" for i in range(12)]
    rows = [dict(isrc=code, key=i, mode=0, tempo=123.25) for i, code in enumerate(codes)]
    expected = "Cm Dbm Dm Ebm Em Fm F#m Gm Abm Am Bbm Bm".split()
    found = catalogue.parse_batch({"content": rows[::-1]}, codes)
    assert [found[c]["key"] for c in codes] == expected
    assert found[codes[0]]["bpm"] == 123.25
    with pytest.raises(ValueError):
        catalogue.fetch(["private/path.mp3"])


def test_partial_results_and_ambiguous_release():
    rows = [
        dict(isrc="a", key=-1, mode=1, tempo=120),
        dict(isrc="b", key=0, mode=1, tempo=float("nan")),
        dict(isrc="c", key=1, mode=0), dict(isrc="c", key=2, mode=0),
        dict(isrc="d", key=1, mode=1), dict(isrc="e", key=2),
    ]
    assert catalogue.parse_batch({"content": rows}, ["a", "b", "c", "e"]) == {
        "a": {"bpm": 120}, "b": {"key": "C"}}
    with pytest.raises(ValueError):
        catalogue.parse_batch({}, [])


def test_checkpoint_resume_and_negative_results(tmp_path, monkeypatch):
    codes = [f"USABC24{i:05}" for i in range(41)]
    calls = []
    def fetch(batch):
        calls.append(batch)
        if len(calls) == 2:
            raise OSError("timeout")
        return {batch[0]: {"key": "C"}}
    monkeypatch.setattr(catalogue, "fetch", fetch)
    monkeypatch.setattr(catalogue.time, "sleep", lambda _: None)
    tags = {str(i): {"isrc": c} for i, c in enumerate(codes)}
    path = tmp_path / catalogue.FILENAME
    with pytest.raises(OSError):
        catalogue.sync(path, tags)
    catalogue.sync(path, tags)
    assert calls == [codes[:40], codes[40:], codes[40:]]
    assert len(catalogue.read(path)["records"]) == 41


def test_rate_limit_respects_retry_after(monkeypatch):
    import io
    calls = []
    class Sender:
        def open(self, request, timeout):
            assert request.full_url == catalogue.ENDPOINT + "USABC2400001"
            if not calls:
                raise HTTPError(request.full_url, 429, "slow", {"Retry-After": "9"}, None)
            return io.BytesIO(b'{"content":[]}')
    monkeypatch.setattr(catalogue, "build_opener", lambda _: Sender())
    monkeypatch.setattr(catalogue.time, "sleep", calls.append)
    assert catalogue.fetch(["USABC2400001"]) == {}
    assert calls == [9]


def test_enrichment_keeps_sources_separate(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACKSPACE_DATA_DIR", str(tmp_path))
    def write(name, data):
        (tmp_path / name).write_text(json.dumps(data))
    write(catalogue.FILENAME, dict(version=1, by_fp={"fp": "id"},
                                   records={"id": {"bpm": 124.3, "key": "Bm"}}))
    write("fused_tempo.json", dict(version=1, features_version=FEATURES_VERSION,
                                   tracks={"fp": {"bpm": 125, "votes": 3}}))
    base = dict(version=keys.VERSION, mert=MERT_VERSION)
    write(keys.FILENAME, dict(base, scores={"fp": [1] + [0]*23}))
    write(keys.FUSED_FILENAME, dict(base, fusion_version=1, features=FEATURES_VERSION,
                                    scores={"fp": [0, 1] + [0]*22}))
    row = track_dict_from_read("/x", {"fingerprint": "fp"}, virtual_from_abs=str,
                               display_bpm_key=lambda _: (None, None), get_audio_features=lambda _: None)
    assert row["predicted_key"] == "G" and row["key_fused"]
    assert row["catalogue_key"] == "Bm" and row["catalogue_bpm"] == 124.3
    assert row["fused_bpm"] == 125 and row["bpm"] is None
    write(keys.FUSED_FILENAME, dict(base, fusion_version=1, features=FEATURES_VERSION-1,
                                    scores={"fp": [0, 1] + [0]*22}))
    keys._load.cache_clear()
    assert keys.lookup("fp") == "C"
