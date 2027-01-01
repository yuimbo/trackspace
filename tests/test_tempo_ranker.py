"""New local detector evidence can supply tempo candidates without encoding file tags."""
import numpy as np

from backend.benchmark_tempo_ranker import compare, recording


def test_candidate_features_ignore_file_tags_and_catalogue():
    grid = {
        "bpm": 174.13, "confidence": .5, "stability": .9, "descriptors": [.7] * 12,
        "candidates": [{"bpm": 174.13, "score": .5, "stability": .9}],
    }
    trackers = {"beat_this": {"bpm": 115.3}}
    left = recording("x", 87., "artist", "Dnb", 82., None, 94., grid, trackers)
    right = recording("x", 177., "artist", "Dnb", 82., None, 177., grid, trackers)
    assert np.array_equal(left.features, right.features)
    assert np.array_equal(left.candidates, right.candidates)
    assert 174.13 in left.candidates and 115.3 in left.candidates
    assert left.baseline == 94. and right.baseline == 177.


def test_benchmark_gates_candidates_like_the_resolver():
    rows = [
        recording("a", 174., "artist", "Dnb", 87., None, None, {}, {}),
        recording("b", 174., "artist", "Dnb", 87., None, 87., {}, {}),
    ]
    report = compare(rows, {0: (174., .8), 1: (174., .99)}, .75)["all"]
    assert report["changed"] == 1
    assert report["baseline"]["within_4pct"] == 0
    assert report["ranked"]["within_4pct"] == 1


def test_stable_grid_can_refine_an_existing_pulse_without_switching_octaves():
    from backend.benchmark_tempo_ranker import refine

    grid = {
        "bpm": 174.13, "segments": 3,
        "candidates": [
            {"bpm": 87.1, "score": .55, "stability": .97},
            {"bpm": 174.13, "score": .42, "stability": .91},
        ],
    }
    row = recording("x", 174., "artist", "Dnb", 174., None, None, grid, {})
    assert refine(row, 174., .90) == 174.13
    assert refine(row, 174., .95) == 174.
    assert refine(row, 116., .90) == 116.
