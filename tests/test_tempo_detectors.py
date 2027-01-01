import json

import numpy as np
import pytest

from backend import benchmark_beat_trackers, tempo_detectors


def test_beat_intervals_report_fractional_tempo_and_consistency():
    beats = np.arange(12) * 60 / 127.4
    beats[-1] += .2
    result = tempo_detectors.beat_result(beats, beats[::4])
    assert result["bpm"] == pytest.approx(127.4)
    assert result["confidence"] == pytest.approx(10 / 11)
    assert len(result["downbeats"]) == 3


@pytest.mark.parametrize("beats", [[], [0, .5, 1, 1.5], [0, .5, .5, 1, 1.5], [0, .5, 1, 1.5, np.nan]])
def test_unusable_beat_sequence_abstains(beats):
    assert tempo_detectors.tempo_from_beats(beats) == (None, None)


def test_scoring_keeps_abstentions_in_fallback_denominator():
    rows = [("a", "path", 174., 87.), ("b", "path", 127., 127.), ("bad", "path", 12700., 127.)]
    tracks = {"a": {"test": {"bpm": 174.}}, "b": {"test": {"bpm": None}}}
    report = benchmark_beat_trackers._report(rows, tracks, ["test"], {"a": 174., "b": 130.})["all"]
    assert report["cached"]["n"] == 2
    assert report["resolved"]["within_4pct"] == 2
    assert report["test"]["accepted"]["n"] == 1
    assert report["test"]["with_cached_fallback"]["within_4pct"] == 2
    assert report["test"]["paired_resolved"]["within_4pct"] == 1


def test_snapshot_can_merge_a_second_detector(tmp_path):
    path = tmp_path / "beats.json"
    benchmark_beat_trackers._export(path, {"a": {"first": {"bpm": 174.}}}, {"first"})
    benchmark_beat_trackers._export(path, {"a": {"second": {"bpm": 87.}}}, {"second"})
    snapshot = json.loads(path.read_text())
    assert snapshot["version"] == tempo_detectors.VERSION
    assert snapshot["tracks"]["a"] == {"first": {"bpm": 174.}, "second": {"bpm": 87.}}

    benchmark_beat_trackers._export(path, {"b": {"first": {"bpm": 128.}}}, {"first"})
    assert json.loads(path.read_text())["tracks"]["a"] == snapshot["tracks"]["a"]
