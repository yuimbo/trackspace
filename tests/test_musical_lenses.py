"""Musical names resolve to prefetch-compatible projections and fixed coordinates."""
from types import SimpleNamespace

import numpy as np
import pytest

from backend.embeddings.clap_describe import AXES, coordinates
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


def test_mood_coordinates_accepts_arbitrary_exposed_axes():
    axes = (
        next(a for a in AXES if a.pos == "dark"),
        next(a for a in AXES if a.pos == "loungy"),
    )
    dirs = np.eye(2, 3, dtype=np.float32)
    audio = np.array([[-0.2, 0.1, 1], [0.1, -0.2, 1]], dtype=np.float32)
    xy = mood_coordinates(audio, dirs, axes)
    for row, point in zip(audio, xy):
        values = {r["axis"]: r for r in coordinates(row, dirs, axes)}
        for axis, value in zip(axes, point):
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


def _mood_client(cache, *, model_ready=False, caption_cache=None):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from flask import Flask

    from backend.routes.api_embeddings import create_api_embeddings_blueprint

    encode = Mock(return_value=np.vstack([np.eye(2), -np.eye(2)]))
    model = SimpleNamespace(
        is_model_ready=lambda: model_ready,
        generate_text_embeddings=encode,
    )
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
        caption_cache=caption_cache,
    )
    app = Flask(__name__)
    app.register_blueprint(bp)

    from backend.services.request_validation import ApiValidationError

    @app.errorhandler(ApiValidationError)
    def _validation_error(exc):
        return {"ok": False, "error": str(exc)}, 400

    return app.test_client(), model, encode


def test_mood_endpoint_reads_one_batch_and_encodes_poles_once():
    from types import SimpleNamespace
    from unittest.mock import Mock

    cache = SimpleNamespace(get_all=Mock(return_value={"a": np.array([1.0, -1.0])}))
    client, model, encode = _mood_client(cache)

    response = client.get("/api/lenses/mood")
    assert response.status_code == 503 and response.get_json()["ok"] is False
    cache.get_all.assert_not_called()
    model.is_model_ready = lambda: True
    for _ in range(2):
        (point,) = client.get("/api/lenses/mood").get_json()["positions"]
        assert point["path"] == "a.mp3" and point["x"] < 0.5 < point["y"]
    encode.assert_called_once_with([
        "The melody has a sad, wistful and melancholic feel.",
        "The music has a relaxed, laid-back lounge groove.",
        "The melody has a joyful, uplifting and euphoric feel.",
        "The music has a driving, high-energy groove.",
    ])
    cache.get_all.assert_called_with("clap", ["a"], version=7)


def test_mood_endpoint_exposes_and_selects_axes():
    from types import SimpleNamespace
    from unittest.mock import Mock

    cache = SimpleNamespace(get_all=Mock(return_value={"a": np.array([1.0, -1.0])}))
    client, _model, encode = _mood_client(cache, model_ready=True)

    response = client.get("/api/lenses/mood?x=dark&y=melancholic")
    assert response.status_code == 200
    body = response.get_json()
    assert body["x"] == "dark" and body["y"] == "melancholic"
    assert [a["pos"] for a in body["axes"]] == [a.pos for a in AXES]
    assert body["axes"][0] == {
        "pos": "sparse",
        "neg": "dense",
        "reliability": AXES[0].reliability,
        "category": "Density",
    }
    assert {a["category"] for a in body["axes"]} == {
        "Structure", "Timbre", "Density", "Energy", "Mood", "Voice",
    }
    assert encode.call_count == 1
    assert encode.call_args.args[0] == [
        "The mix sounds dark with subdued treble.", "The melody has a sad, wistful and melancholic feel.",
        "The mix sounds bright with prominent treble.", "The melody has a joyful, uplifting and euphoric feel.",
    ]
    # Repeating the same pair reuses the cached text directions.
    client.get("/api/lenses/mood?x=dark&y=melancholic")
    assert encode.call_count == 1

    assert client.get("/api/lenses/mood?x=nope").status_code == 400
    assert client.get("/api/lenses/mood?x=dark&y=dark").status_code == 400


def test_mood_pairs_share_caption_vectors_across_axis_pairs():
    from types import SimpleNamespace
    from unittest.mock import Mock

    cache = SimpleNamespace(get_all=Mock(return_value={"a": np.array([1.0, -1.0])}))
    client, _model, encode = _mood_client(cache, model_ready=True)
    calls: list[list[str]] = []

    def embed(texts):
        calls.append(list(texts))
        return np.array(
            [[float(sum(map(ord, t))) + 1.0, 1.0] for t in texts],
            dtype=np.float32,
        )

    encode.side_effect = embed
    assert client.get("/api/lenses/mood").status_code == 200
    assert calls == [[
        "The melody has a sad, wistful and melancholic feel.",
        "The music has a relaxed, laid-back lounge groove.",
        "The melody has a joyful, uplifting and euphoric feel.",
        "The music has a driving, high-energy groove.",
    ]]
    # A second pair sharing the melancholic axis only encodes the new dark poles.
    assert client.get("/api/lenses/mood?x=dark&y=melancholic").status_code == 200
    assert calls[-1] == [
        "The mix sounds dark with subdued treble.",
        "The mix sounds bright with prominent treble.",
    ]
    assert len(calls) == 2
    # A pair whose poles are all already cached needs no text forward at all.
    assert client.get("/api/lenses/mood?x=loungy&y=dark").status_code == 200
    assert len(calls) == 2


def test_mood_endpoint_returns_503_when_no_usable_vectors():
    from types import SimpleNamespace
    from unittest.mock import Mock

    cache = SimpleNamespace(get_all=Mock(return_value={}))
    client, _model, encode = _mood_client(cache, model_ready=True)

    for vectors in ({}, {"a": np.array([np.nan, 1.0]), "b": np.zeros(2)}):
        cache.get_all.return_value = vectors
        response = client.get("/api/lenses/mood")
        assert response.status_code == 503
        body = response.get_json()
        assert body["ok"] is False
        assert "AllMusicCaps" in body["error"]

    encode.assert_called_once_with([
        "The melody has a sad, wistful and melancholic feel.",
        "The music has a relaxed, laid-back lounge groove.",
        "The melody has a joyful, uplifting and euphoric feel.",
        "The music has a driving, high-energy groove.",
    ])
    assert cache.get_all.call_count == 2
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


def test_axis_picker_has_balanced_columns_and_unambiguous_poles():
    from collections import Counter

    assert set(Counter(axis.category for axis in AXES).values()) == {5}
    assert len({pole for axis in AXES for pole in (axis.pos, axis.neg)}) == 2 * len(AXES)


def test_returning_to_the_opening_sound_differs_from_continuous_stasis():
    from backend.embeddings.clap_describe import track_stability

    axes = tuple(next(a for a in AXES if a.pos == p) for p in ("repetitive", "static"))
    first, middle = np.eye(2)
    stacks = {
        "return": np.array([first, middle, first]).ravel(),
        "same": np.array([first, first, first]),
        "short": np.array([first, middle]),
        "bad": np.zeros((3, 2)),
    }
    values = track_stability(list(stacks), stacks, 2)
    audio = np.tile(first, (4, 1))
    xy = mood_coordinates(audio, np.eye(2), axes, values)
    assert xy[0, 0] < 0.1 and xy[0, 1] > 0.9
    assert np.all(xy[1] < 0.1)
    np.testing.assert_allclose(xy[2:], mood_coordinates(audio[2:], np.eye(2), axes))
    coords = coordinates(first, np.eye(2), axes, stability=values[0])
    assert {c["pole"] for c in coords} == {"repetitive", "constantly changing"}


def test_blend_matches_production_cosine_semantics():
    from backend.experiments.musical_lenses import blend

    rng = np.random.default_rng(42)
    a = rng.normal(size=(5, 8)).astype(np.float32)
    b = rng.normal(size=(5, 12)).astype(np.float32)
    mixed = blend(a, b, 0.7)

    def unit(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    expected_cos = 0.7 * (unit(a) @ unit(a).T) + 0.3 * (unit(b) @ unit(b).T)
    actual_cos = unit(mixed) @ unit(mixed).T
    np.testing.assert_allclose(actual_cos, expected_cos, atol=1e-5)
    np.testing.assert_allclose(
        np.linalg.norm(mixed, axis=1), 1.0, atol=1e-5
    )
    with pytest.raises(ValueError):
        blend(a, b, 0.0)
    with pytest.raises(ValueError):
        blend(a, b, 1.0)


def test_genre_holdout_uses_only_dev_candidates():
    from backend.experiments.musical_lenses import genre_metrics

    # Held-out row 0 matches dev row 0 exactly, row 1 matches dev row 1 exactly.
    x = np.array([[1, 0], [-1, 0], [1, 0], [-1, 0]], dtype=float)
    labels = ["a", "b", "a", "b"]
    dev = np.array([0, 1])
    held = np.array([2, 3])
    result = genre_metrics({"test": x}, labels, dev, held, k=1, ndcg_k=2)
    assert result["test"]["p5_micro"] == 100
    assert result["test"]["p5_macro"] == 100
    assert result["test"]["ndcg10"] == 100

    wrong = genre_metrics(
        {"test": np.array([[1, 0], [-1, 0], [-1, 0], [1, 0]], dtype=float)},
        labels,
        dev,
        held,
        k=1,
        ndcg_k=2,
    )
    assert wrong["test"]["p5_micro"] == 0
    assert wrong["test"]["ndcg10"] == pytest.approx(63.09, abs=0.01)


def test_describe_audit_counts_threshold_and_genre_hits():
    from backend.experiments.musical_lenses import describe_audit

    prompts = [
        ("Genre", "a techno track"),
        ("Genre", "a house track"),
        ("Texture", "a warm track"),
    ]
    sims = np.array(
        [
            [0.60, 0.20, 0.10],
            [0.10, 0.50, 0.40],
            [0.36, 0.10, 0.34],
        ]
    )
    rows = [{"label": "Techno"}, {"label": "Deep House"}, {"label": "Techno"}]
    report = describe_audit(sims, prompts, rows, np.array([2]))
    assert report["tracks_top1_ge_threshold_pct"] == 100.0
    assert report["tracks_any_ge_threshold_pct"] == 100.0
    assert report["top1_prompt_counts"]["a techno track"] == 2
    assert report["top1_prompt_counts"]["a house track"] == 1
    assert report["top_genre_prompt_exact_tag"] == {
        "all": [2, 3],
        "heldout": [1, 1],
    }
