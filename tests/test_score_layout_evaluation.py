"""Unit tests for scoring existing layout-evaluation artifacts."""

from __future__ import annotations

import json

import numpy as np
import pytest

from backend import score_layout_evaluation as s


def _clustered(n: int = 40, d: int = 2, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, 0.01, size=(n // 2, d))
    b = rng.normal(5.0, 0.01, size=(n - n // 2, d))
    return np.vstack([a, b]).astype(np.float32)


def _artifact(rid: str, paths: list[str], coords: np.ndarray, **extra) -> dict:
    positions = []
    for i, p in enumerate(paths):
        pos = {"path": p, "x": float(coords[i, 0]), "y": float(coords[i, 1])}
        if coords.shape[1] == 3:
            pos["z"] = float(coords[i, 2])
        positions.append(pos)
    return {
        "id": rid,
        "positions": positions,
        "dims": coords.shape[1],
        **extra,
    }


def test_positions_to_coords_2d_and_3d():
    paths = ["a", "b", "c"]
    coords2 = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], dtype=np.float32)
    got_paths, got = s._positions_to_coords(_artifact("r", paths, coords2))
    assert got_paths == paths
    np.testing.assert_allclose(got, coords2)

    coords3 = np.array(
        [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]], dtype=np.float32
    )
    got_paths, got = s._positions_to_coords(_artifact("r", paths, coords3))
    assert got_paths == paths
    np.testing.assert_allclose(got, coords3)


def test_positions_to_coords_rejects_malformed_or_nonfinite():
    bad = {"positions": [{"path": "a", "x": 1.0, "y": float("nan")}]}
    with pytest.raises(ValueError, match="non-finite"):
        s._positions_to_coords(bad)
    with pytest.raises(ValueError, match="no positions"):
        s._positions_to_coords({"positions": []})
    missing_z = {
        "dims": 3,
        "positions": [{"path": "a", "x": 1.0, "y": 2.0}],
    }
    with pytest.raises(ValueError, match="z"):
        s._positions_to_coords(missing_z)


def test_score_map_perfect_and_perturbed():
    hi = _clustered(60, d=4)
    perfect = s.score_map(hi, hi, seed=1)
    assert perfect["fidelity"] == pytest.approx(1.0)
    assert perfect["fidelity100"] == pytest.approx(1.0)
    assert perfect["trustworthiness"] == pytest.approx(1.0)
    assert set(perfect["near_duplicate_collapse"]) == {
        "near_duplicate_pair_share",
        "near_duplicate_track_share",
        "collapse_fraction",
        "collapsed_track_share",
    }

    lo = hi[:, :2].copy()
    lo[0] = lo[-1]
    worse = s.score_map(hi, lo, seed=1)
    assert 0.0 <= worse["fidelity"] < perfect["fidelity"]
    assert worse["near_duplicate_collapse"]["collapsed_track_share"] > 0.0


def test_weight_and_path_keys_are_canonical():
    a = s._weight_key({"b": 0.1, "a": 0.2})
    b = s._weight_key({"a": 0.2, "b": 0.1})
    assert a == b
    assert s._paths_key(["a", "b"]) == s._paths_key(["a", "b"])
    assert s._paths_key(["a", "b"]) != s._paths_key(["a", "c"])


def test_load_set_artifacts_skips_incomplete_and_defaults_weights(tmp_path):
    coords = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    paths = ["a", "b"]
    default_weights = {"a": 1.0, "b": 2.0}
    manifest = {
        "dataset_fingerprint": "fp",
        "source_weights": default_weights,
        "recipes": {
            "good": {"status": "complete", "file": "good.json"},
            "bad": {"status": "error"},
            "missing": {"status": "complete", "file": "nope.json"},
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "good.json").write_text(json.dumps(_artifact("good", paths, coords)))
    # A 3-D dims artifact with no dims field defaults to 2-D coordinates.
    manifest2 = {
        "source_weights": default_weights,
        "recipes": {"good": {"status": "complete", "file": "good.json"}},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest2))

    got_manifest, entries = s.load_set_artifacts(str(tmp_path))
    assert got_manifest["source_weights"] == default_weights
    assert [e["id"] for e in entries] == ["good"]
    entry = entries[0]
    assert entry["paths"] == paths
    assert entry["source_weights"] == default_weights
    np.testing.assert_allclose(entry["coords"], coords)


def test_load_set_artifacts_missing_manifest_returns_none(tmp_path):
    manifest, entries = s.load_set_artifacts(str(tmp_path))
    assert manifest is None and entries == []
