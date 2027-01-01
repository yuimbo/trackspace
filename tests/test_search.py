"""Semantic text search: ranking, validation, and CLAP gating.

The route is built with stub dependencies, so these exercise the real validation
and ranking paths without loading a model or a feature cache.
"""

from __future__ import annotations

import numpy as np
from flask import Flask

from backend.embeddings.clap_describe import Axis, AxisDirections
from backend.factory import _register_error_handlers
from backend.routes.api_search import (
    RANKED_CACHE_MAX,
    _score_entries,
    create_api_search_blueprint,
    rank_by_similarity,
)
from backend.services.search_index import SearchIndex


def _app(*blueprints) -> Flask:
    app = Flask(__name__)
    _register_error_handlers(app)
    for bp in blueprints:
        app.register_blueprint(bp)
    app.testing = True
    return app


# ─── ranking ────────────────────────────────────────────────


def test_rank_orders_by_cosine_descending():
    tracks = [
        ("a", np.array([1.0, 0.0], dtype=np.float32), None),
        ("b", np.array([0.0, 1.0], dtype=np.float32), None),
        ("c", np.array([1.0, 1.0], dtype=np.float32), None),
    ]
    out = rank_by_similarity(np.array([1.0, 0.0]), tracks, limit=3)
    assert [r["path"] for r in out] == ["a", "c", "b"]
    assert out[0]["score"] == 1.0
    assert out[0]["section"] is None


def test_rank_normalises_unnormalised_inputs():
    """Cached CLAP rows are segment means, not unit vectors."""
    tracks = [
        ("a", np.array([10.0, 0.0], dtype=np.float32), None),
        ("b", np.array([0.0, 3.0], dtype=np.float32), None),
    ]
    out = rank_by_similarity(np.array([5.0, 0.0]), tracks, limit=2)
    assert out[0]["path"] == "a"
    assert abs(out[0]["score"] - 1.0) < 1e-6
    assert abs(out[1]["score"]) < 1e-6


def test_rank_uses_best_segment_and_reports_section():
    tracks = [
        (
            "a",
            np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
            np.array([0.2, 0.8], dtype=np.float32),
        ),
    ]
    out = rank_by_similarity(np.array([1.0, 0.0]), tracks, limit=1)
    assert out[0]["score"] == 1.0
    assert abs(out[0]["section"] - 0.8) < 1e-6


def test_rank_ignores_absent_segments():
    """A NaN segment position must never win, even when its score is highest."""
    tracks = [
        (
            "a",
            np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
            np.array([np.nan, 0.8], dtype=np.float32),
        ),
    ]
    out = rank_by_similarity(np.array([0.0, 1.0]), tracks, limit=1)
    assert abs(out[0]["section"] - 0.8) < 1e-6


def test_rank_limit_and_empty():
    tracks = [
        ("a", np.array([1.0, 0.0], dtype=np.float32), None),
        ("b", np.array([0.5, 0.5], dtype=np.float32), None),
        ("c", np.array([0.0, 1.0], dtype=np.float32), None),
    ]
    out = rank_by_similarity(np.array([1.0, 0.0]), tracks, limit=2)
    assert len(out) == 2
    assert rank_by_similarity(np.array([1.0, 0.0]), [], limit=5) == []


def test_rank_ties_keep_input_order():
    """Identical audio (same fingerprint, two paths) must not reorder nondeterministically."""
    tracks = [
        ("z.mp3", np.array([1.0, 0.0], dtype=np.float32), None),
        ("a.mp3", np.array([1.0, 0.0], dtype=np.float32), None),
    ]
    out = rank_by_similarity(np.array([1.0, 0.0]), tracks, limit=2)
    assert [r["path"] for r in out] == ["z.mp3", "a.mp3"]


# ─── route ─────────────────────────────────────────────────


_MISSING = object()


class _FakeClap:
    def __init__(self, *, ready: bool = True, error: str | None = None, vec=_MISSING):
        self._ready = ready
        self._error = error
        self._vec = (
            np.array([[1.0, 0.0]], dtype=np.float32) if vec is _MISSING else vec
        )
        self.queries: list[list[str]] = []

    def is_model_ready(self) -> bool:
        return self._ready

    def load_error(self) -> str | None:
        return self._error

    def generate_text_embeddings(self, texts):
        self.queries.append(texts)
        return self._vec


class _FakeCache:
    def __init__(
        self,
        rows: dict[str, np.ndarray],
        segments: dict[str, np.ndarray] | None = None,
        positions: dict[str, np.ndarray] | None = None,
    ):
        self.rows = rows
        self.segments = segments or {}
        self.positions = positions or {}
        self._epoch = 0
        self.calls: list[tuple[str, int | None]] = []

    def write_epoch(self) -> int:
        return self._epoch

    def bump_epoch(self) -> None:
        self._epoch += 1

    def get_all(self, source, fps, version=None):
        self.calls.append((source, version))
        src = {
            "clap": self.rows,
            "clap_segments": self.segments,
            "clap_segment_pos": self.positions,
        }[source]
        return {fp: src[fp] for fp in fps if fp in src}


_INFOS = [
    {"path": "a.mp3", "fingerprint": "fp-a"},
    {"path": "b.mp3", "fingerprint": "fp-b"},
    {"path": "c.mp3", "fingerprint": "fp-c"},
    {"path": "missing.mp3", "fingerprint": None},
]

_ROWS = {
    "fp-a": np.array([1.0, 0.0], dtype=np.float32),
    "fp-b": np.array([0.0, 1.0], dtype=np.float32),
    "fp-c": np.array([0.9, 0.1], dtype=np.float32),
}


def _client(
    *,
    clap=None,
    rows=None,
    segments=None,
    positions=None,
    infos=None,
):
    bp = create_api_search_blueprint(
        clap_mod=clap or _FakeClap(),
        feature_cache=_FakeCache(
            _ROWS if rows is None else rows, segments, positions
        ),
        embedding_version=2,
        build_track_infos_fn=lambda folder, recursive: list(
            _INFOS if infos is None else infos
        ),
    )
    return _app(bp).test_client()


def test_search_ranks_cached_tracks():
    c = _client()
    r = c.get("/api/search?q=techno")
    assert r.status_code == 200
    body = r.get_json()
    assert body["ok"] is True
    assert [x["path"] for x in body["results"]] == ["a.mp3", "c.mp3", "b.mp3"]
    assert body["searched"] == 3
    assert body["total_tracks"] == 4


def test_search_prefers_best_segment_and_reports_section():
    segments = {"fp-a": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)}
    positions = {"fp-a": np.array([0.2, 0.8], dtype=np.float32)}
    c = _client(segments=segments, positions=positions)
    body = c.get("/api/search?q=x").get_json()
    assert body["results"][0]["path"] == "a.mp3"
    assert body["results"][0]["score"] == 1.0
    assert abs(body["results"][0]["section"] - 0.8) < 1e-6


def test_search_falls_back_to_mean_without_segments():
    c = _client()
    body = c.get("/api/search?q=x").get_json()
    assert body["results"][0]["section"] is None


def test_search_passes_query_to_text_encoder():
    clap = _FakeClap()
    c = _client(clap=clap)
    c.get("/api/search?q=dark%20ambient")
    assert clap.queries == [["dark ambient"]]


def test_search_reuses_cached_vectors_and_rankings_across_query_switch():
    clap = _FakeClap()
    c = _client(clap=clap)
    c.get("/api/search?q=alpha")
    c.get("/api/search?q=beta")
    c.get("/api/search?q=alpha")
    assert clap.queries == [["alpha"], ["beta"]]


def test_search_ranked_cache_keys_by_text_checkpoint_identity(monkeypatch):
    from backend.embeddings import allmusiccaps

    identity = {"value": "checkpoint-a"}
    monkeypatch.setattr(
        allmusiccaps, "text_checkpoint_identity", lambda: identity["value"]
    )
    clap = _FakeClap()

    def embed(texts):
        clap.queries.append(list(texts))
        row = [1.0, 0.0] if identity["value"] == "checkpoint-a" else [0.0, 1.0]
        return np.array([row for _ in texts], dtype=np.float32)

    clap.generate_text_embeddings = embed
    c = _client(clap=clap)

    first = c.get("/api/search?q=alpha").get_json()
    assert [x["path"] for x in first["results"]] == ["a.mp3", "c.mp3", "b.mp3"]
    # Same checkpoint identity: the ranked entry and query vector are reused.
    again = c.get("/api/search?q=alpha").get_json()
    assert again["results"] == first["results"]
    assert len(clap.queries) == 1

    # A new text tower invalidates the ranked entry even for the same query.
    identity["value"] = "checkpoint-b"
    swapped = c.get("/api/search?q=alpha").get_json()
    assert [x["path"] for x in swapped["results"]] == ["b.mp3", "c.mp3", "a.mp3"]
    assert len(clap.queries) == 2

    c.get("/api/search?q=alpha")
    assert len(clap.queries) == 2


def test_search_reuses_caption_vectors_after_ranked_cache_eviction():
    clap = _FakeClap()
    c = _client(clap=clap)
    c.get("/api/search?q=alpha")
    for i in range(RANKED_CACHE_MAX):
        c.get(f"/api/search?q=q{i}")
    c.get("/api/search?q=alpha")
    # The ranked entries cycled past their bound, but the caption cache still holds
    # alpha's unit vector, so the text tower is not called for it again.
    assert clap.queries.count(["alpha"]) == 1
    assert len(clap.queries) == 1 + RANKED_CACHE_MAX


def test_search_shares_caption_cache_with_axis_directions():
    class _TextMapClap(_FakeClap):
        def generate_text_embeddings(self, texts):
            self.queries.append(list(texts))
            return np.array(
                [
                    [float(sum(map(ord, t))) + 1.0, 1.0]
                    for t in texts
                ],
                dtype=np.float32,
            )

    axes = (
        Axis("dark", "bright", 0.0, 1.0, 1.0, captions=("pole a", "pole b")),
        Axis("sparse", "dense", 0.0, 1.0, 1.0, captions=("pole c", "pole d")),
    )
    clap = _TextMapClap()
    bp = create_api_search_blueprint(
        clap_mod=clap,
        feature_cache=_FakeCache(_ROWS),
        embedding_version=2,
        build_track_infos_fn=lambda folder, recursive: list(_INFOS),
        axis_directions=AxisDirections(axes),
    )
    c = _app(bp).test_client()
    assert c.get("/api/tracks/steer?path=a.mp3").status_code == 200
    assert clap.queries == [["pole a", "pole c", "pole b", "pole d"]]
    body = c.get("/api/search?q=pole%20a").get_json()
    assert body["ok"] is True
    # The query hits the axis pole caption already cached by AxisDirections.
    assert clap.queries == [["pole a", "pole c", "pole b", "pole d"]]


def test_search_limit_is_applied():
    c = _client()
    body = c.get("/api/search?q=x&limit=1").get_json()
    assert len(body["results"]) == 1
    assert body["results"][0]["path"] == "a.mp3"


def test_search_offset_pages_through_the_ranking():
    c = _client()
    first = c.get("/api/search?q=x&limit=2&offset=0").get_json()
    second = c.get("/api/search?q=x&limit=2&offset=2").get_json()
    assert [x["path"] for x in first["results"]] == ["a.mp3", "c.mp3", "b.mp3"][:2]
    assert [x["path"] for x in second["results"]] == ["b.mp3"]
    assert first["total"] == 3
    assert first["offset"] == 0
    assert second["offset"] == 2
    assert c.get("/api/search?q=x&offset=99").get_json()["results"] == []
    assert c.get("/api/search?q=x&offset=abc").status_code == 400
    assert c.get("/api/search?q=x&offset=-1").status_code == 400


def test_search_missing_query_is_400():
    c = _client()
    r = c.get("/api/search")
    assert r.status_code == 400
    assert "q" in r.get_json()["error"]


def test_search_empty_query_is_400():
    c = _client()
    r = c.get("/api/search?q=%20%20")
    assert r.status_code == 400


def test_search_too_long_query_is_400():
    c = _client()
    r = c.get("/api/search?q=" + "x" * 201)
    assert r.status_code == 400


def test_search_bad_limit_is_400():
    c = _client()
    assert c.get("/api/search?q=x&limit=abc").status_code == 400
    assert c.get("/api/search?q=x&limit=0").status_code == 400
    assert c.get("/api/search?q=x&limit=201").status_code == 400


def test_search_model_not_ready_is_503():
    c = _client(clap=_FakeClap(ready=False))
    r = c.get("/api/search?q=x")
    assert r.status_code == 503
    assert r.get_json()["ok"] is False
    assert "loading" in r.get_json()["error"]


def test_search_model_load_error_is_surfaced():
    c = _client(clap=_FakeClap(ready=False, error="ImportError: no torch"))
    r = c.get("/api/search?q=x")
    assert r.status_code == 503
    assert r.get_json()["error"] == "ImportError: no torch"


def test_search_text_encoder_failure_is_503():
    c = _client(clap=_FakeClap(vec=None))
    r = c.get("/api/search?q=x")
    assert r.status_code == 503
    assert r.get_json()["ok"] is False


def test_search_no_cached_embeddings_returns_empty():
    c = _client(rows={})
    body = c.get("/api/search?q=x").get_json()
    assert body["ok"] is True
    assert body["results"] == []
    assert body["searched"] == 0


# ─── folder scoping ─────────────────────────────────────────


_FOLDER_INFOS = [
    {"path": "rock/a.mp3", "fingerprint": "fp-ra"},
    {"path": "rock/sub/b.mp3", "fingerprint": "fp-rb"},
    {"path": "rock2/c.mp3", "fingerprint": "fp-rc"},
    {"path": "jazz/d.mp3", "fingerprint": "fp-jd"},
    {"path": "root.mp3", "fingerprint": "fp-root"},
]

_FOLDER_ROWS = {
    "fp-ra": np.array([0.8, 0.2], dtype=np.float32),
    "fp-rb": np.array([0.7, 0.3], dtype=np.float32),
    "fp-rc": np.array([0.9, 0.1], dtype=np.float32),
    "fp-jd": np.array([1.0, 0.0], dtype=np.float32),
    "fp-root": np.array([0.5, 0.5], dtype=np.float32),
}


def _folder_client(clap=None):
    return _client(
        clap=clap,
        rows=_FOLDER_ROWS,
        infos=_FOLDER_INFOS,
    )


def test_search_folder_scopes_candidates_before_limit():
    c = _folder_client()
    body = c.get("/api/search?q=x&folder=rock&limit=1").get_json()
    assert body["ok"] is True
    assert body["folder"] == "rock"
    assert [r["path"] for r in body["results"]] == ["rock/a.mp3"]
    # The limit is applied inside the scoped ranking, not to the whole library.
    assert body["results"][0]["path"] != "jazz/d.mp3"
    assert body["total"] == 2
    assert body["searched"] == 2
    assert body["total_tracks"] == 5

    all_rock = c.get("/api/search?q=x&folder=rock").get_json()
    assert [r["path"] for r in all_rock["results"]] == [
        "rock/a.mp3",
        "rock/sub/b.mp3",
    ]


def test_search_folder_matches_exact_prefix_boundary_and_root():
    c = _folder_client()
    # "rock" must not match the sibling "rock2/".
    body = c.get("/api/search?q=x&folder=rock").get_json()
    assert all(p.startswith("rock/") for p in (r["path"] for r in body["results"]))
    assert "rock2/c.mp3" not in [r["path"] for r in body["results"]]

    # Leading/trailing slashes and "." normalise like the folder tree.
    assert c.get("/api/search?q=x&folder=/rock/").get_json()["folder"] == "rock"
    assert c.get("/api/search?q=x&folder=%2Frock%2F").get_json()["results"] == (
        body["results"]
    )
    root = c.get("/api/search?q=x&folder=.").get_json()
    assert root["folder"] == ""
    assert root["searched"] == 5
    assert root["results"][0]["path"] == "jazz/d.mp3"
    assert c.get("/api/search?q=x&folder=").get_json()["searched"] == 5


def test_search_folder_scope_reuses_scored_query_cache():
    clap = _FakeClap()
    c = _folder_client(clap=clap)
    rock = c.get("/api/search?q=x&folder=rock").get_json()
    jazz = c.get("/api/search?q=x&folder=jazz").get_json()
    assert [r["path"] for r in rock["results"]] == ["rock/a.mp3", "rock/sub/b.mp3"]
    assert [r["path"] for r in jazz["results"]] == ["jazz/d.mp3"]
    # Switching folders reuses the encoded query and whole-library scores.
    assert clap.queries == [["x"]]


def test_search_folder_empty_result_still_reports_counts():
    c = _folder_client()
    body = c.get("/api/search?q=x&folder=missing").get_json()
    assert body["ok"] is True
    assert body["results"] == []
    assert body["folder"] == "missing"
    assert body["total"] == 0
    assert body["searched"] == 0
    assert body["total_tracks"] == 5


def test_search_folder_validation():
    c = _folder_client()
    assert c.get("/api/search?q=x&folder=rock//sub").status_code == 400
    assert c.get("/api/search?q=x&folder=../jazz").status_code == 400
    assert c.get("/api/search?q=x&folder=rock%5Csub").status_code == 400
    assert c.get("/api/search?q=x&folder=rock/./sub").status_code == 400
    too_long = "a/" * 600
    assert c.get(f"/api/search?q=x&folder={too_long}").status_code == 400


# ─── cached vectorised index ────────────────────────────────


def test_search_index_parity_with_per_track_scoring():
    """Vectorised index matches _score_entries on order, score, section, counts."""
    rng = np.random.default_rng(7)
    dim = 8
    n_tracks = 60
    infos = []
    rows = {}
    segments = {}
    positions = {}
    tracks = []
    for i in range(n_tracks):
        fp = f"fp-{i}"
        path = f"g/{i:03d}.mp3"
        infos.append({"path": path, "fingerprint": fp})
        if i % 5 == 0:  # pooled-mean fallback
            vec = rng.normal(size=dim).astype(np.float32)
            rows[fp] = vec
            tracks.append((path, vec, None))
        elif i % 7 == 0:  # missing vector
            continue
        else:
            n_seg = 1 + (i % 3)
            seg = rng.normal(size=(n_seg, dim)).astype(np.float32)
            pos = rng.uniform(0.1, 0.9, size=n_seg).astype(np.float32)
            if i % 3 == 0:
                pos[0] = np.nan
            segments[fp] = seg
            positions[fp] = pos
            track = (path, seg, pos)
            tracks.append(track)
            # match route: mismatched position length becomes None
    infos.append({"path": "g/missing.mp3", "fingerprint": None})
    cache = _FakeCache(rows, segments, positions)
    clap = _FakeClap()

    def make_client():
        bp = create_api_search_blueprint(
            clap_mod=clap,
            feature_cache=cache,
            embedding_version=2,
            build_track_infos_fn=lambda folder, recursive: list(infos),
        )
        return _app(bp).test_client()

    c = make_client()
    for attempt in range(6):
        q = rng.normal(size=dim).astype(np.float32)
        clap._vec = q.reshape(1, -1)
        body = c.get(f"/api/search?q=parity-{attempt}&limit=200").get_json()
        old = _score_entries(q, tracks)
        old.sort(key=lambda t: (-t[0], t[1]))
        assert body["searched"] == len(tracks)
        assert body["total_tracks"] == len(infos)
        assert [r["path"] for r in body["results"]] == [
            path for _s, _i, path, _sec in old
        ]
        for got, (score, _i, _p, section) in zip(body["results"], old):
            if np.isneginf(score):
                assert np.isneginf(got["score"])
            else:
                assert abs(got["score"] - score) < 1e-5
            if section is None:
                assert got["section"] is None
            else:
                assert abs(got["section"] - section) < 1e-6


def test_search_index_skips_cache_reads_when_warm():
    cache = _FakeCache(_ROWS)
    bp = create_api_search_blueprint(
        clap_mod=_FakeClap(),
        feature_cache=cache,
        embedding_version=2,
        build_track_infos_fn=lambda folder, recursive: list(_INFOS),
    )
    c = _app(bp).test_client()
    first = c.get("/api/search?q=x").get_json()
    n_calls = len(cache.calls)
    assert n_calls == 3
    second = c.get("/api/search?q=x").get_json()
    assert len(cache.calls) == n_calls
    assert first["results"] == second["results"]


def test_search_index_invalidates_on_write_epoch():
    rows = {
        "fp-a": np.array([0.5, 0.5], dtype=np.float32),
        "fp-b": np.array([0.0, 1.0], dtype=np.float32),
    }
    infos = [
        {"path": "a.mp3", "fingerprint": "fp-a"},
        {"path": "b.mp3", "fingerprint": "fp-b"},
    ]
    cache = _FakeCache(rows)
    clap = _FakeClap(vec=np.array([[1.0, 0.0]], dtype=np.float32))
    bp = create_api_search_blueprint(
        clap_mod=clap,
        feature_cache=cache,
        embedding_version=2,
        build_track_infos_fn=lambda folder, recursive: list(infos),
    )
    c = _app(bp).test_client()
    body1 = c.get("/api/search?q=x").get_json()
    assert body1["results"][0]["path"] == "a.mp3"

    # Cached: a row rewrite without a write-epoch bump is not seen yet.
    cache.rows["fp-b"] = np.array([5.0, 0.0], dtype=np.float32)
    body2 = c.get("/api/search?q=x").get_json()
    assert body2["results"][0]["path"] == "a.mp3"

    cache.bump_epoch()
    body3 = c.get("/api/search?q=x").get_json()
    assert body3["results"][0]["path"] == "b.mp3"


def test_search_index_invalidates_on_track_set_change():
    infos = [
        {"path": "a.mp3", "fingerprint": "fp-a"},
        {"path": "b.mp3", "fingerprint": "fp-b"},
    ]
    rows = {
        "fp-a": np.array([1.0, 0.0], dtype=np.float32),
        "fp-b": np.array([0.0, 1.0], dtype=np.float32),
        "fp-c": np.array([0.9, 0.1], dtype=np.float32),
    }
    cache = _FakeCache(rows)
    bp = create_api_search_blueprint(
        clap_mod=_FakeClap(),
        feature_cache=cache,
        embedding_version=2,
        build_track_infos_fn=lambda folder, recursive: list(infos),
    )
    c = _app(bp).test_client()
    assert c.get("/api/search?q=x").get_json()["total_tracks"] == 2
    infos.append({"path": "c.mp3", "fingerprint": "fp-c"})
    body = c.get("/api/search?q=x").get_json()
    assert body["total_tracks"] == 3
    assert body["searched"] == 3
    assert body["results"][0]["path"] == "a.mp3"
    assert len(cache.calls) == 6


def test_search_index_invalidates_on_embedding_version():
    cache = _FakeCache(_ROWS)
    index = SearchIndex()

    def client_for_version(version):
        bp = create_api_search_blueprint(
            clap_mod=_FakeClap(),
            feature_cache=cache,
            embedding_version=version,
            build_track_infos_fn=lambda folder, recursive: list(_INFOS),
            search_index=index,
        )
        return _app(bp).test_client()

    client_for_version(2).get("/api/search?q=x")
    assert cache.calls[-1][1] == 2
    calls = len(cache.calls)
    client_for_version(3).get("/api/search?q=x")
    assert len(cache.calls) == calls + 3
    assert {v for _s, v in cache.calls[calls:]} == {3}


def test_search_uses_cached_infos_and_signature():
    calls = {"cached": [], "walk": 0}

    def cached(folder, recursive, sig):
        calls["cached"].append((folder, recursive, sig))
        return list(_INFOS)

    def walk(folder, recursive):
        calls["walk"] += 1
        return list(_INFOS)

    bp = create_api_search_blueprint(
        clap_mod=_FakeClap(),
        feature_cache=_FakeCache(_ROWS),
        embedding_version=2,
        build_track_infos_fn=walk,
        track_infos_cached=cached,
        library_mtime_signature=lambda folder, recursive: "sig-1",
    )
    c = _app(bp).test_client()
    body = c.get("/api/search?q=x").get_json()
    assert body["total_tracks"] == len(_INFOS)
    assert calls["walk"] == 0
    assert calls["cached"][-1] == ("", True, "sig-1")


def test_search_empty_library_and_single_track():
    bp = create_api_search_blueprint(
        clap_mod=_FakeClap(),
        feature_cache=_FakeCache(_ROWS),
        embedding_version=2,
        build_track_infos_fn=lambda folder, recursive: [],
    )
    c = _app(bp).test_client()
    body = c.get("/api/search?q=x").get_json()
    assert body["results"] == []
    assert body["searched"] == 0
    assert body["total_tracks"] == 0

    single = [{"path": "a.mp3", "fingerprint": "fp-a"}]
    bp2 = create_api_search_blueprint(
        clap_mod=_FakeClap(),
        feature_cache=_FakeCache(_ROWS),
        embedding_version=2,
        build_track_infos_fn=lambda folder, recursive: list(single),
    )
    body2 = _app(bp2).test_client().get("/api/search?q=x").get_json()
    assert [r["path"] for r in body2["results"]] == ["a.mp3"]
    assert body2["searched"] == 1
    assert body2["total_tracks"] == 1
