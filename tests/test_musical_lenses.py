"""Musical names resolve to prefetch-compatible projections and fixed coordinates."""
from types import SimpleNamespace

import numpy as np
import pytest

from backend.embeddings.clap_describe import coordinates
from backend.embeddings.mood import MOOD_AXES, mood_coordinates, mood_positions
from backend.embeddings.projection_config import PROJECTION_LENSES
from backend.services.projection_request import parse_projection_params
from backend.services.request_validation import ApiValidationError


@pytest.mark.parametrize(
    "name,job",
    [
        ("timbre", "clap"),
        ("rhythm", "rhythm"),
        ("mood", "mood"),
        ("harmony", "harmony"),
        ("tagging", "tagging"),
        ("genre_l23", "genre_l23"),
    ],
)
def test_named_lens_uses_warmed_projection(name, job):
    spec = next(lens for lens in PROJECTION_LENSES if lens.id == job)
    params = parse_projection_params(SimpleNamespace(args={"lens": name, "dims": "3", "perplexity": "9"}))
    assert params.sources == params.required_sources == spec.sources
    assert params.source_weights == spec.weights
    assert (params.dims, params.perplexity) == (3, 9)


@pytest.mark.parametrize("extra", [{"lens": "unknown"}, {"recipe": "default"}, {"sources": "clap"}, {"w": "clap:1"}])
def test_named_lens_rejects_unknown_or_ambiguous_request(extra):
    with pytest.raises(ApiValidationError):
        parse_projection_params(SimpleNamespace(args={"lens": "rhythm", **extra}))


def test_versions_tuple_includes_the_mert_family_for_mert_lenses():
    from backend.services.lens_layout import versions_tuple

    versions = SimpleNamespace(
        clap=1, features=2, maest=3, rhythm=4, supervised=5,
        maest_layer7=6, mert_l19=7,
    )
    assert versions_tuple(versions, None, ("mert_l4",)) == (1, 2, 3, 4, 5, 7)
    assert versions_tuple(versions, "genre_full", ("mert_l4",)) == (
        1, 2, 3, 4, 5, 6, 7
    )
    assert versions_tuple(versions, None, ("clap",)) == (1, 2, 3, 4, 5)


def test_mood_matches_track_description_percentiles():
    dirs = np.eye(2, 3, dtype=np.float32)
    audio = np.array([[-0.2, 0.1, 1], [0.1, -0.2, 1]], dtype=np.float32)
    xy = mood_coordinates(audio, dirs)
    assert xy[0, 0] > xy[1, 0] and xy[0, 1] < xy[1, 1]
    for row, point in zip(audio, xy):
        values = {r["axis"]: r for r in coordinates(row, dirs, MOOD_AXES)}
        for axis, value in zip(MOOD_AXES, point):
            assert value == pytest.approx(1 - values[axis.label]["percentile"], abs=1e-6)


def test_mood_filters_invalid_vectors_and_keeps_paths_for_shared_fingerprint():
    vectors = {"ok": np.ones(2), "bad": np.array([np.nan, 1]), "zero": np.zeros(2), "short": np.ones(1)}
    infos = [{"path": str(i), "fingerprint": key} for i, key in enumerate([*vectors, "missing", "ok"])]
    result = mood_positions(infos, vectors, np.eye(2))
    assert [r["path"] for r in result] == ["0", "5"]
    assert result[0]["x"] == result[1]["x"]


def test_experiment_rejects_old_extraction(tmp_path):
    from backend.experiments.musical_lenses import load_corrected

    (tmp_path / "vectors").mkdir()
    (tmp_path / "cohort.json").write_text("{}")
    (tmp_path / "vectors/mert.json").write_text('{"checkpoint": {}}')
    with pytest.raises(ValueError, match="rotary"):
        load_corrected(tmp_path)


def test_mood_endpoint_reads_one_batch_and_encodes_poles_once():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from flask import Flask

    from backend.routes.api_embeddings import create_api_embeddings_blueprint

    encode = Mock(return_value=np.vstack([np.eye(2), -np.eye(2)]))
    model = SimpleNamespace(is_model_ready=lambda: False, generate_text_embeddings=encode)
    cache = SimpleNamespace(get_all=Mock(return_value={"a": np.array([1.0, -1.0])}))
    bp = create_api_embeddings_blueprint(
        embeddings_mod=model,
        embedding_version=7,
        features_version=1,
        feature_cache=cache,
        source_versions_cls=None,
        batch_fetch_maps=None,
        coverage_payload=None,
        layout_revision_for_projection=None,
        status_cache=None,
        library_mtime_signature=None,
        track_infos_cached=None,
        projection_query_fingerprint=None,
        parse_projection_params_fn=None,
        build_track_infos_fn=lambda folder, recursive, **_: [
            {"path": "a.mp3", "fingerprint": "a"}
        ],
        library_root_ids=None,
        resolve_virtual_path=None,
        virtual_from_abs_path=None,
        broadcast_embed_event=None,
        emit_decode_warning_once=None,
        broadcaster=None,
        sse_response=None,
        enqueue_analysis=None,
        job_queue=None,
        maest_mod=None,
        mert_mod=None,
        genre_full_enabled=False,
        mert_enabled=False,
        rhythm_version=1,
        structure_version=1,
    )
    app = Flask(__name__)
    app.register_blueprint(bp)
    client = app.test_client()

    response = client.get("/api/lenses/mood")
    assert response.status_code == 503 and response.get_json()["ok"] is False
    cache.get_all.assert_not_called()
    model.is_model_ready = lambda: True
    for _ in range(2):
        (point,) = client.get("/api/lenses/mood").get_json()["positions"]
        assert point["path"] == "a.mp3" and point["x"] < 0.5 < point["y"]
    encode.assert_called_once_with([
        "melancholic music", "loungy music", "euphoric music", "energetic music",
    ])
    cache.get_all.assert_called_with("clap", ["a"], version=7)


def test_descriptor_score_uses_only_dev_neighbours():
    from backend.experiments.musical_lenses import score

    points = np.array([[0, 1], [1, 0], [1, 0]], dtype=float)
    dev, held = np.array([0, 1]), np.array([2])
    result = score({"test": points}, {"axis": points}, dev, held, k=1)
    assert result["test"]["axis"] == 100
    mismatch = points[[1, 0, 2]]
    result = score({"test": mismatch}, {"axis": points}, dev, held, k=1)
    assert result["test"]["axis"] == -100
