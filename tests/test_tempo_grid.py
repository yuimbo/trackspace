import json

import numpy as np
import pytest

from backend import catalogue, key_predictions, tempo_grid
from backend.benchmark_tempo_grid import band, benchmark
from backend.embeddings.versions import FEATURES_VERSION


def _transients(times, seconds=30):
    audio = np.zeros(seconds * tempo_grid.SAMPLE_RATE, dtype=np.float32)
    envelope_time = np.arange(600) / tempo_grid.SAMPLE_RATE
    pulse = np.exp(-100 * envelope_time) * np.sin(2 * np.pi * 90 * envelope_time)
    for position in times:
        index = round(position * tempo_grid.SAMPLE_RATE)
        audio[index:index + len(pulse)] += pulse
    return audio


def test_fractional_grid_keeps_alternate_beat_level():
    expected = 127.34
    audio = _transients(np.arange(.15, 29.8, 60 / expected))
    result = tempo_grid.rank_sections([tempo_grid._section(audio)], [128])
    assert result["bpm"] == pytest.approx(expected, abs=.05)
    assert result["stability"] > .95
    assert any(candidate["bpm"] == pytest.approx(expected / 2, abs=.5)
               for candidate in result["candidates"])
    assert np.isfinite(result["descriptors"]).all()
    assert len(result["descriptors"]) == len(tempo_grid.DESCRIPTORS)
    assert sum(result["descriptors"][:3]) == pytest.approx(1.)


def test_timing_instability_reduces_grid_stability():
    bpm = 120
    constant = np.arange(.15, 29.8, 60 / bpm)
    variable = constant + .13 * np.sin(constant * .44)
    stabilities = []
    for onsets in (constant, variable):
        result = tempo_grid.rank_sections([tempo_grid._section(_transients(onsets))], [bpm])
        candidate = min(result["candidates"], key=lambda row: abs(row["bpm"] - bpm))
        stabilities.append(candidate["stability"])
    assert stabilities[0] > .99
    assert stabilities[1] < .99


def test_silent_short_and_invalid_sections_abstain():
    assert tempo_grid._section(np.zeros(15 * tempo_grid.SAMPLE_RATE)) is None
    assert tempo_grid._section(np.ones(tempo_grid.SAMPLE_RATE)) is None
    assert tempo_grid._section(np.full(15 * tempo_grid.SAMPLE_RATE, np.nan)) is None
    assert tempo_grid.rank_sections([]) is None


@pytest.mark.parametrize(("tag", "group"), [(87, "slow"), (128, "middle"), (174, "fast"),
                                            (None, "untagged"), (12700, "untagged")])
def test_benchmark_reference_bands_skip_invalid_tags(tag, group):
    assert band(tag) == group


def test_report_only_keeps_existing_snapshot_and_pairs_available_grid(tmp_path, monkeypatch):
    monkeypatch.setattr(catalogue, "read", lambda _: {"records": {}, "by_fp": {}})
    monkeypatch.setattr(key_predictions, "tempo_snapshot", lambda _: {})
    monkeypatch.setattr(tempo_grid, "analyse", lambda *_args, **_kwargs: pytest.fail("unexpected decode"))
    snapshot = tmp_path / "tempo_grid.json"
    payload = json.dumps(dict(
        version=tempo_grid.VERSION, features_version=FEATURES_VERSION,
        tracks={"a": {"bpm": 120., "candidates": [{"bpm": 120.}]}},
    ))
    snapshot.write_text(payload)
    rows = [("a", "missing", 120., 122.), ("b", "missing", 174., 87.)]
    stats = benchmark(rows, tmp_path, 1, {}, snapshot, report_only=True)
    assert snapshot.read_text() == payload
    assert stats["all"]["current"]["n"] == 2
    assert stats["grid_paired"]["current"]["n"] == 1
    assert stats["grid_paired"]["grid_with_fallback"]["within_point_1_bpm"] == 1
