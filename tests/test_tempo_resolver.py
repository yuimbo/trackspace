"""Tempo selection, tag-blind evaluation and HTTP track payload integration."""
import numpy as np
import pytest

from backend import catalogue, key_predictions
from backend.benchmark_resolved_tempo import compare
from backend.services.track_payload import track_dict_from_read
from backend.tempo_resolver import Tempo, resolve_tempo


@pytest.mark.parametrize(("values", "expected"), [
    ({}, None),
    (dict(audio=0, catalogue=400, sections=float("nan"), tag=12700), None),
    (dict(audio=92.5, catalogue=float("inf")), Tempo(92.5, "audio")),
    (dict(tag=173), Tempo(173, "tag")),
    (dict(audio=87, sections=116), Tempo(87, "audio")),
    (dict(audio=174, sections=116), Tempo(174, "audio")),
    (dict(audio=174, sections=116, catalogue=116), Tempo(116, "catalogue")),
    (dict(audio=87, sections=116, tag=174), Tempo(174, "tag")),
    (dict(audio=174, sections=116, tag=87), Tempo(87, "tag")),
    (dict(audio=87, sections=116, tag=125), Tempo(87, "audio")),
    (dict(audio=90, sections=174), Tempo(174, "sections")),
    (dict(audio=87, sections=174, catalogue=174.25), Tempo(174.25, "catalogue")),
    (dict(audio=87, sections=174, catalogue=87.5), Tempo(87.5, "catalogue")),
    (dict(audio=174, sections=174.5, catalogue=87), Tempo(174.5, "sections")),
    (dict(audio=87, sections=174, tag=87), Tempo(87, "audio")),
    (dict(audio=87, sections=174, tag=96), Tempo(174, "sections")),
    (dict(audio=87, tag=174), Tempo(87, "audio")),
    (dict(audio=174, sections=174.5, catalogue=87, tag=87), Tempo(87, "catalogue")),
])
def test_resolve_tempo(values, expected):
    assert resolve_tempo(**values) == expected


def test_comparison_hides_tags_even_on_octave_disagreement():
    rows = [("a", "", 87, 87), ("b", "", 128, 64), ("c", "", None, 100)]
    report = compare(rows, {"a": 174}, {"b": 128})
    assert report["all"]["resolved"]["n"] == 2
    assert report["all"]["resolved"]["within_4pct"] == 1
    assert report["all"]["improved"] == report["all"]["regressed"] == 1
    assert report["under_105"]["resolved"]["within_4pct"] == 0
    assert report["catalogue_available"]["resolved"]["within_4pct"] == 1
    assert report["live_octave_decisions"] == 1


def test_track_payload_keeps_original_estimates_and_fractional_precision(monkeypatch):
    monkeypatch.setattr(catalogue, "lookup", lambda _: {"bpm": 174.125})
    monkeypatch.setattr(key_predictions, "tempo_snapshot", lambda _: {"fp": 174.5})
    raw = np.array([(87.25 - 60) / 190, 1, 0, 1, .2, .5])
    def payload(**info):
        return track_dict_from_read(
            "/song.mp3", info, virtual_from_abs=str, display_bpm_key=lambda _: (87, "C"),
            get_audio_features=lambda _: raw,
        )

    row = payload(fingerprint="fp", embedded_bpm=174)
    assert row["bpm"] == 87 and row["audio_features"]["tempo"] == raw[0]
    assert row["fused_bpm"] == 174.5 and row["embedded_bpm"] == 174
    assert row["catalogue_bpm"] == row["resolved_bpm"] == 174.125
    assert row["tempo_source"] == "catalogue"
    assert payload(embedded_bpm=126.25)["resolved_bpm"] == 126.25
    assert "resolved_bpm" not in payload()
    monkeypatch.setattr(catalogue, "lookup", lambda _: {})
    assert payload(fingerprint="other")["resolved_bpm"] == pytest.approx(87.25)


def test_other_library_does_not_inherit_owner_estimates(monkeypatch):
    from backend.embeddings import rhythm_head
    from backend.services import track_payload
    from backend.services.library_context import library_context

    def unexpected(*args):
        pytest.fail("A user library must not read personal snapshots")

    monkeypatch.setattr(key_predictions, "_load", unexpected)
    monkeypatch.setattr(key_predictions, "tempo_snapshot", unexpected)
    monkeypatch.setattr(catalogue, "lookup", unexpected)
    monkeypatch.setattr(track_payload, "ranked_snapshot", unexpected)
    monkeypatch.setattr(rhythm_head, "_load", unexpected)
    with library_context("second-library"):
        assert rhythm_head.snapshot() is None
        row = track_dict_from_read("/song.mp3", {"fingerprint": "fp", "embedded_bpm": 130},
                                   virtual_from_abs=str, display_bpm_key=lambda _: (None, None),
                                   get_audio_features=lambda _: None)
        assert row["resolved_bpm"] == 130 and row["tempo_source"] == "tag"
        assert "predicted_key" not in row


def test_ranked_candidate_respects_catalogue_and_tag():
    assert resolve_tempo(audio=88, sections=112, ranked=176) == Tempo(176, "ranked")
    assert resolve_tempo(audio=88, sections=112, ranked=176, tag=88) == Tempo(88, "audio")
    assert resolve_tempo(audio=88, sections=112, ranked=176, catalogue=115) == Tempo(115, "catalogue")
    assert resolve_tempo(audio=88, sections=112, ranked=float("nan")) == Tempo(112, "sections")


def test_ranked_snapshot_checks_version_and_range(tmp_path):
    import json
    from backend.embeddings.versions import FEATURES_VERSION
    from backend.tempo_resolver import ranked_snapshot

    (tmp_path / "ranked_tempo.json").write_text(json.dumps({
        "version": 1, "features_version": FEATURES_VERSION,
        "tracks": {"fast": 174.13, "out_of_range": 300, "bad": "125"},
    }))
    assert ranked_snapshot(tmp_path) == {"fast": 174.13}


def test_ranked_candidate_reaches_track_payload(monkeypatch):
    from backend.services import track_payload

    monkeypatch.setattr(track_payload, "ranked_snapshot", lambda _: {"fp": 174.13})
    monkeypatch.setattr(catalogue, "lookup", lambda _: {})
    row = track_dict_from_read(
        "/song.mp3", {"fingerprint": "fp"}, virtual_from_abs=str,
        display_bpm_key=lambda _: (87, "C"),
        get_audio_features=lambda _: np.array([(87 - 60) / 190, 1, 0, 1, .2, .5]),
    )
    assert row["bpm"] == 87
    assert row["resolved_bpm"] == 174.13 and row["tempo_source"] == "ranked"
