"""Directional semantic steering: pure helpers and the `/api/tracks/steer` route.

The route is built with stub model/cache dependencies, so ranking and hint
generation are exercised without loading AllMusicCaps or touching a library.
"""

from __future__ import annotations

import numpy as np
from flask import Flask

from backend.embeddings.clap_describe import Axis, AxisDirections
from backend.embeddings.semantic_steering import (
    match_axis,
    steer_vector,
    suggest_steers,
    text_direction,
)
from backend.factory import _register_error_handlers
from backend.routes.api_search import create_api_search_blueprint
from backend.services.search_index import SearchIndex, track_set_token


def _app(*blueprints) -> Flask:
    app = Flask(__name__)
    _register_error_handlers(app)
    for bp in blueprints:
        app.register_blueprint(bp)
    app.testing = True
    return app


def _unit(v):
    a = np.asarray(v, dtype=np.float32)
    return a / np.linalg.norm(a)


# Eight orthogonal text concepts; easy to reason about axis directions.
_E = np.eye(8, dtype=np.float32)
_VECS = {
    "dark music": _E[0],
    "bright music": _E[1],
    "mechanical music": _E[2],
    "organic music": _E[3],
    "instrumental music": _E[4],
    "vocal music": _E[5],
    "sparse music": _E[6],
    "dense music": _E[7],
    "guitar music": _unit([0, 0, 0, 0, 0, 0, 1, 1]),
    "synth music": _unit([1, 0, 0, 0, 0, 0, 0, 0]),
}

_AXES = (
    Axis("dark", "bright", mean=0.0, std=1.0, reliability=5.0, category="Timbre"),
    Axis("mechanical", "organic", mean=0.0, std=1.0, reliability=4.0, category="Texture"),
    Axis("instrumental", "vocal", mean=0.0, std=1.0, reliability=3.0, category="Voice"),
    Axis("sparse", "dense", mean=0.0, std=1.0, reliability=2.0, category="Density"),
)


class _FakeClap:
    def __init__(self, *, ready: bool = True, error: str | None = None):
        self._ready = ready
        self._error = error

    def is_model_ready(self) -> bool:
        return self._ready

    def load_error(self) -> str | None:
        return self._error

    def generate_text_embeddings(self, texts):
        out = []
        for t in texts:
            if t not in _VECS:
                return None
            out.append(_VECS[t])
        return np.asarray(out, dtype=np.float32)


class _FakeCache:
    def __init__(self, rows, segments=None, positions=None):
        self.rows = rows
        self.segments = segments or {}
        self.positions = positions or {}
        self._epoch = 0

    def write_epoch(self) -> int:
        return self._epoch

    def get_all(self, source, fps, version=None):
        src = {
            "clap": self.rows,
            "clap_segments": self.segments,
            "clap_segment_pos": self.positions,
        }[source]
        return {fp: src[fp] for fp in fps if fp in src}


_INFOS = [
    {"path": "seed.mp3", "fingerprint": "fp-seed"},
    {"path": "bright.mp3", "fingerprint": "fp-bright"},
    {"path": "dark.mp3", "fingerprint": "fp-dark"},
    {"path": "other.mp3", "fingerprint": "fp-other"},
    {"path": "missing.mp3", "fingerprint": None},
]

_ROWS = {
    "fp-seed": _E[0],
    "fp-bright": _E[1],
    "fp-dark": _E[0],
    "fp-other": _E[7],
}


def _client(*, clap=None, rows=None, segments=None, axes=_AXES, search_index=None):
    bp = create_api_search_blueprint(
        clap_mod=clap or _FakeClap(),
        feature_cache=_FakeCache(_ROWS if rows is None else rows, segments),
        embedding_version=2,
        build_track_infos_fn=lambda folder, recursive: list(_INFOS),
        search_index=search_index if search_index is not None else SearchIndex(),
        axis_directions=AxisDirections(axes),
    )
    return _app(bp).test_client()


# ─── pure helpers ───────────────────────────────────────────


def test_steer_vector_is_unit_and_identity_at_zero_alpha():
    seed = np.array([1.0, 0.0], dtype=np.float32)
    direction = np.array([0.0, 1.0], dtype=np.float32)
    out0 = steer_vector(seed, direction, 0.0)
    assert out0 is not None
    np.testing.assert_allclose(out0, seed, atol=1e-6)
    out = steer_vector(seed, direction, 0.5)
    assert out is not None
    assert abs(float(np.linalg.norm(out)) - 1.0) < 1e-6
    assert out[1] > 0


def test_steer_vector_rejects_mismatched_shapes():
    assert (
        steer_vector(
            np.ones(2, dtype=np.float32),
            np.ones(3, dtype=np.float32),
            0.5,
        )
        is None
    )


def test_text_direction_is_contrast_or_single_vector():
    embed = lambda texts: _FakeClap().generate_text_embeddings(texts)
    single = text_direction(embed, "guitar music")
    assert single is not None
    assert abs(float(np.linalg.norm(single)) - 1.0) < 1e-6
    pair = text_direction(embed, "bright music", "dark music")
    assert pair is not None
    assert pair[1] > 0 and pair[0] < 0


def test_suggest_steers_picks_current_track_opposites_by_category():
    dirs = AxisDirections(_AXES).directions(_FakeClap().generate_text_embeddings)
    assert dirs is not None
    suggestions = suggest_steers(_E[0], dirs, _AXES)
    assert suggestions
    assert suggestions[0]["label"] == "More bright"
    assert suggestions[0]["toward"] == "bright music"
    assert suggestions[0]["away"] == "dark music"
    # One suggestion per category.
    assert len({s["category"] for s in suggestions}) == len(suggestions)


# ─── route ─────────────────────────────────────────────────


def test_steer_route_returns_track_suggestions_without_direction():
    c = _client()
    body = c.get("/api/tracks/steer?path=seed.mp3").get_json()
    assert body["ok"] is True
    assert body["results"] == []
    assert body["suggestions"][0]["label"] == "More bright"


def test_steer_route_moves_ranking_toward_bright_and_excludes_seed():
    c = _client()
    body = c.get(
        "/api/tracks/steer",
        query_string={
            "path": "seed.mp3",
            "toward": "bright music",
            "away": "dark music",
            "alpha": "0.8",
            "k": "3",
        },
    ).get_json()
    assert body["ok"] is True
    assert body["results"][0]["path"] == "bright.mp3"
    assert [r["path"] for r in body["results"]].count("seed.mp3") == 0
    assert len(body["results"]) == 3


def test_steer_route_alpha_zero_is_plain_similarity_ranking():
    c = _client()
    body = c.get(
        "/api/tracks/steer",
        query_string={
            "path": "seed.mp3",
            "toward": "bright music",
            "away": "dark music",
            "alpha": "0",
            "k": "1",
        },
    ).get_json()
    # At alpha 0 the seed vector is unchanged, so its duplicate embeds closest.
    assert body["results"][0]["path"] == "dark.mp3"


def test_steer_route_falls_back_to_segment_mean_for_seed():
    segments = {
        "fp-seed": np.stack([_E[0], _E[1]]),
    }
    rows = dict(_ROWS)
    rows.pop("fp-seed")
    c = _client(rows=rows, segments=segments)
    body = c.get("/api/tracks/steer?path=seed.mp3").get_json()
    assert body["ok"] is True
    assert body["suggestions"]


def test_steer_route_validation_errors():
    c = _client()
    assert c.get("/api/tracks/steer").status_code == 400
    assert c.get("/api/tracks/steer?path=seed.mp3&alpha=1.5").status_code == 400
    assert (
        c.get("/api/tracks/steer?path=seed.mp3&away=dark%20music").status_code
        == 400
    )
    assert (
        c.get(
            "/api/tracks/steer?path=seed.mp3&toward=" + "x" * 201
        ).status_code
        == 400
    )


def test_steer_route_model_gating_and_missing_embedding():
    not_ready = _client(clap=_FakeClap(ready=False, error="loading"))
    assert not_ready.get("/api/tracks/steer?path=seed.mp3").status_code == 503
    c = _client()
    assert c.get("/api/tracks/steer?path=ghost.mp3").status_code == 404
    assert c.get("/api/tracks/steer?path=missing.mp3").status_code == 404
    no_rows = _client(rows={})
    assert no_rows.get("/api/tracks/steer?path=seed.mp3").status_code == 404


def test_exact_poles_reuse_the_signed_mood_direction():
    axes = (Axis("melancholic", "euphoric", 0, 1, 1),)
    for target, away in [("Euphoric", None), ("euphoric music", "melancholic music")]:
        assert match_axis(axes, target, away) == (0, -1)
    assert match_axis(axes, "euphoric", "cold") is None
    assert match_axis(axes, "euphoric strings", None) is None


def test_tempo_expansion_preserves_longer_descriptions():
    calls = []

    def embed(texts):
        calls.append(texts)
        return _E[:len(texts)]

    text_direction(embed, "fast")
    text_direction(embed, "slow attack on the strings")
    assert calls == [["fast tempo"], ["slow attack on the strings"]]


def test_temporal_steer_breaks_equal_best_segment_ties_in_both_directions():
    axis = Axis("repetitive", "evolving", 0, 1, 1, captions=("dark music", "bright music"))
    client = _client(axes=(axis,), segments={
        "fp-bright": _E[[0, 0, 0]],
        "fp-dark": _E[[0, 0, 1]],
    })
    for toward, expected in [("repetitive", "bright.mp3"), ("evolving", "dark.mp3")]:
        body = client.get("/api/tracks/steer", query_string={
            "path": "seed.mp3", "toward": toward,
        }).get_json()
        assert body["results"][0]["path"] == expected


class _RecordingIndex(SearchIndex):
    def __init__(self):
        super().__init__()
        self.lookup_keys = []
        self.build_keys = []

    def lookup(self, key):
        self.lookup_keys.append(key)
        return super().lookup(key)

    def build(self, key, entries):
        self.build_keys.append(key)
        return super().build(key, entries)


def test_search_and_steer_share_search_index_key_inputs():
    index = _RecordingIndex()
    c = _client(search_index=index)
    expected = (2, 0, track_set_token(_INFOS))
    search = c.get("/api/search?q=dark%20music").get_json()
    assert search["ok"] is True
    assert index.lookup_keys == [expected]
    assert index.build_keys == [expected]
    steer = c.get(
        "/api/tracks/steer",
        query_string={"path": "seed.mp3", "toward": "bright music"},
    ).get_json()
    assert steer["ok"] is True
    # Steer reuses the same key, so it hits the index built by search.
    assert index.lookup_keys == [expected, expected]
    assert index.build_keys == [expected]
