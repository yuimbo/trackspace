"""Fixture-based validation for the semantic-axis harness (no live library/model)."""

from __future__ import annotations

import json
import sqlite3

import numpy as np
import pytest

from backend.embeddings.axis_validation import (
    AxisExpectation,
    PairCheck,
    axis_stats,
    cohens_d,
    load_cohort,
    load_vectors,
    project_vectors,
    refit_axes,
    validate_axes,
)
from backend.embeddings.clap_describe import Axis


def _fixture_axes() -> tuple[Axis, ...]:
    return (
        Axis("dark", "bright", mean=0.0, std=1.0, reliability=1.0),
        Axis("beatless", "beat-driven", mean=0.0, std=1.0, reliability=1.0),
        Axis("warm", "cold", mean=0.0, std=1.0, reliability=1.0),
    )


def _fixture_projections() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = np.repeat(np.array(["Techno", "Ambient", "Dnb"]), 8)
    splits = np.tile(
        np.array(["dev"] * 4 + ["heldout"] * 4), 3
    )
    # (dark, beatless, warm); Techno/Ambient and Dnb/Ambient separate strongly.
    centres = {
        "Techno": (-0.6, -1.0, -0.5),
        "Ambient": (0.6, 1.0, 0.5),
        "Dnb": (-0.6, -1.2, -0.4),
    }
    noise = np.random.default_rng(7).normal(0.0, 0.04, size=(labels.size, 3))
    base = np.array([centres[label] for label in labels])
    return base + noise, labels, splits


def _fixture_pairs() -> tuple[PairCheck, ...]:
    return (
        PairCheck(
            "Techno",
            "Ambient",
            expected=(
                AxisExpectation("dark", -1),
                AxisExpectation("beatless", -1),
            ),
            min_separating_axes=2,
        ),
        PairCheck(
            "Dnb",
            "Ambient",
            expected=(
                AxisExpectation("beatless", -1),
                AxisExpectation("warm", -1),
            ),
            min_separating_axes=2,
        ),
    )


def test_cohens_d_matches_hand_calculation():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([0.0, 1.0, 2.0])
    # Means differ by 1, both sample variances are 1 -> pooled SD 1.
    assert cohens_d(a, b) == pytest.approx(1.0)
    assert cohens_d(b, a) == pytest.approx(-1.0)
    assert cohens_d([1.0], [2.0, 3.0]) == 0.0


def test_valid_axes_pass_pair_and_split_replication_checks():
    projections, labels, splits = _fixture_projections()
    report = validate_axes(
        projections,
        labels,
        _fixture_axes(),
        splits=splits,
        pair_checks=_fixture_pairs(),
    )
    assert report.ok, report.failures
    assert all(r.ok for r in report.axis_results)
    assert all(r.ok for r in report.pair_results)
    assert all(r.split_replicated for r in report.axis_results)
    assert report.skipped_pairs == ()


def test_constant_junk_axis_fails_instead_of_shipping():
    projections, labels, splits = _fixture_projections()
    junk = np.zeros((projections.shape[0], 1))
    axes = _fixture_axes() + (
        Axis("vibe", "anti-vibe", mean=0.0, std=1.0, reliability=1.0),
    )
    report = validate_axes(
        np.hstack([projections, junk]),
        labels,
        axes,
        splits=splits,
        pair_checks=_fixture_pairs(),
    )
    assert not report.ok
    junk_result = next(r for r in report.axis_results if r.pos == "vibe")
    assert not junk_result.ok
    assert any("max |d|" in msg for msg in junk_result.failures)


def test_wrong_expected_pole_fails_known_pair_check():
    projections, labels, splits = _fixture_projections()
    pairs = (
        PairCheck(
            "Techno",
            "Ambient",
            expected=(AxisExpectation("beatless", 1),),  # wrong direction
        ),
    )
    report = validate_axes(
        projections,
        labels,
        _fixture_axes(),
        splits=splits,
        pair_checks=pairs,
    )
    assert not report.ok
    assert any("expected Techno on positive pole" in f for f in report.failures)


def test_split_replication_catches_axis_that_flips_on_heldout():
    projections, labels, splits = _fixture_projections()
    # Correlate the extra axis with label on dev, invert it on heldout; the
    # pooled column looks near-zero while the split check rejects it.
    sign = np.where(labels == "Ambient", 1.0, -1.0)
    sign = np.where(splits == "heldout", -sign, sign)
    flipped = np.hstack([projections, sign[:, None] * 0.2])
    axes = _fixture_axes() + (
        Axis("fake", "inverse", mean=0.0, std=1.0, reliability=1.0),
    )
    report = validate_axes(
        flipped,
        labels,
        axes,
        splits=splits,
        pair_checks=_fixture_pairs(),
    )
    result = next(r for r in report.axis_results if r.pos == "fake")
    assert not result.ok
    assert result.split_replicated is False


def test_project_vectors_unit_normalises_and_refit_axes():
    vectors = np.array(
        [
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 2.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    directions = np.eye(3, dtype=np.float32)
    proj = project_vectors(vectors, directions)
    np.testing.assert_allclose(proj[0], [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(
        np.linalg.norm(vectors, axis=1) / np.linalg.norm(vectors, axis=1),
        1.0,
    )
    axes = (
        Axis("a", "b", mean=9.0, std=9.0, reliability=2.5),
        Axis("repetitive", "evolving", mean=9.0, std=9.0, reliability=1.7),
    )
    fitted = refit_axes(vectors, directions[:2], axes, labels=["x", "x", "y", "y"])
    assert fitted[0].mean == pytest.approx(float(proj[:, 0].mean()))
    assert fitted[0].std == pytest.approx(float(proj[:, 0].std()))
    assert fitted[0].reliability != 2.5
    # Temporal poles keep their segment-stability reliability.
    assert fitted[1].reliability == 1.7
    assert set(axis_stats(fitted)[0]) == {
        "pos", "neg", "mean", "std", "reliability"
    }


def test_load_vectors_reads_only_current_version_read_only(tmp_path):
    db = tmp_path / "audio_features.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE audio_features "
        "(fingerprint TEXT PRIMARY KEY, clap_embedding BLOB NOT NULL, version INTEGER)"
    )
    fresh = np.arange(512, dtype=np.float16).tobytes()
    stale = np.ones(512, dtype=np.float16).tobytes()
    conn.execute(
        "INSERT INTO audio_features VALUES (?, ?, ?)", ("fresh", fresh, 6)
    )
    conn.execute(
        "INSERT INTO audio_features VALUES (?, ?, ?)", ("stale", stale, 5)
    )
    conn.execute(
        "INSERT INTO audio_features VALUES (?, ?, ?)", ("short", b"", 6)
    )
    conn.commit()
    conn.close()
    loaded = load_vectors(db, version=6)
    assert set(loaded) == {"fresh"}
    assert loaded["fresh"].shape == (512,)
    assert loaded["fresh"].dtype == np.float32
    assert set(load_vectors(db, ["fresh", "stale"], version=6)) == {"fresh"}


def test_offline_axis_callers_share_caption_vectors(monkeypatch):
    from backend.embeddings import allmusiccaps
    from backend.embeddings.axis_validation import _load_directions
    from backend.embeddings.clap_describe import AXES, CaptionEmbeddingCache
    from backend.embeddings.mood import MOOD_AXES
    from backend.experiments.musical_lenses import local_directions

    calls: list[list[str]] = []

    def embed(texts):
        calls.append(list(texts))
        return np.array(
            [[float(sum(map(ord, t))) + 1.0, 1.0] for t in texts],
            dtype=np.float32,
        )

    monkeypatch.setattr(allmusiccaps, "load_model", lambda: None)
    monkeypatch.setattr(allmusiccaps, "is_model_ready", lambda: True)
    monkeypatch.setattr(allmusiccaps, "load_error", lambda: None)
    monkeypatch.setattr(allmusiccaps, "generate_text_embeddings", embed)
    cache = CaptionEmbeddingCache()

    full = _load_directions(None, AXES, caption_cache=cache)
    assert full is not None and full.shape == (len(AXES), 2)
    assert len(calls) == 1

    mood = local_directions(cache)
    assert mood is not None and mood.shape == (len(MOOD_AXES), 2)
    assert len(calls) == 1
    indices = [next(i for i, a in enumerate(AXES) if a.pos == m.pos) for m in MOOD_AXES]
    np.testing.assert_allclose(mood, full[indices])


def test_offline_caption_cache_is_process_shared():
    from backend.embeddings.clap_describe import offline_caption_cache

    assert offline_caption_cache() is offline_caption_cache()


def test_load_cohort_reads_labels_and_splits(tmp_path):
    path = tmp_path / "cohort.json"
    path.write_text(
        json.dumps(
            {
                "tracks": [
                    {"fp": "a", "label": "Techno", "split": "dev"},
                    {"fp": "b", "label": "Ambient", "split": "heldout"},
                ]
            }
        )
    )
    fps, labels, splits = load_cohort(path)
    assert fps == ["a", "b"]
    assert labels.tolist() == ["Techno", "Ambient"]
    assert splits.tolist() == ["dev", "heldout"]
