"""The /api/tracks/similar route and its revision-keyed similarity index.

Built with stub dependencies and a fake feature cache, so no audio is decoded and no
real cache is touched. The stub vectors are 2-D so the expected near/far order is
checkable by hand.
"""

from __future__ import annotations

import numpy as np
from flask import Flask

from backend.factory import _register_error_handlers
from backend.routes.api_similar import (
    MAX_K,
    MAX_SELECTION_PATHS,
    create_api_similar_blueprint,
)
from backend.services.analysis_pipeline import AnalysisDeps
from backend.services.similarity import SimilarityIndex

# t0 is closest to t1 (cos 0.99), orthogonal to t2 (cos 0.0) and opposite t3
# (cos -1.0) — plain per-row L2 normalisation when no frozen transform exists.
_VECTORS = {
    "fp0": np.array([1.0, 0.0], np.float32),
    "fp1": np.array([0.9, 0.1], np.float32),
    "fp2": np.array([0.0, 1.0], np.float32),
    "fp3": np.array([-1.0, 0.0], np.float32),
}

_INFOS = [
    {"path": "t0.mp3", "fingerprint": "fp0"},
    {"path": "t1.mp3", "fingerprint": "fp1"},
    {"path": "t2.mp3", "fingerprint": "fp2"},
    {"path": "t3.mp3", "fingerprint": "fp3"},
]


class _FakeCache:
    """``source -> {fingerprint: vector}`` rows, filtered like FeatureCache.get_all."""

    def __init__(self, rows):
        self.rows = rows
        self.calls = 0
        self.epoch = 0

    def write_epoch(self):
        return self.epoch

    def get_all(self, source, fps, version=None):
        self.calls += 1
        rows = self.rows.get(source, {})
        return {fp: rows[fp] for fp in fps if fp in rows}

    def get_meta(self, key):
        raise KeyError(key)


class _FakeClusters:
    """No clustering run: the index falls back to the requested weights."""

    def get(self):
        return None

    def weights(self):
        return {"maest": 1.0}


def _deps(cache: _FakeCache) -> AnalysisDeps:
    return AnalysisDeps(
        feature_cache=cache,
        track_cache=None,
        cached_read_all=lambda _p: {"fingerprint": "fp0"},
        resolve_virtual_path=lambda p: f"/abs/{p}",
        virtual_from_abs=lambda a: a,
        list_mp3s=lambda _f, _r: [],
        maest_mod=None,
        rhythm_mod=None,
        audio_features_mod=None,
        maest_version=1,
        rhythm_version=1,
        features_version=1,
        structure_version=1,
        clap_version=1,
    )


def _app(*, rows=None, build_calls=None, index=None, clusters=None):
    cache = _FakeCache(
        rows
        if rows is not None
        else {"maest": _VECTORS, "maest_logits": _VECTORS}
    )

    def build_track_infos(_folder, _recursive):
        if build_calls is not None:
            build_calls.append(1)
        return _INFOS

    bp = create_api_similar_blueprint(
        analysis_deps=_deps(cache),
        index=index or SimilarityIndex(),
        clusters=clusters or _FakeClusters(),
        build_track_infos_fn=build_track_infos,
        library_mtime_signature=lambda _f, _r: "sig",
    )
    app = Flask(__name__)
    _register_error_handlers(app)
    app.register_blueprint(bp)
    app.testing = True
    return app.test_client(), cache


def test_similar_returns_nearest_first():
    client, _ = _app()
    body = client.get("/api/tracks/similar?path=t0.mp3&k=2").get_json()
    assert body["ok"] is True
    assert body["mode"] == "near"
    assert body["n_tracks"] == 4
    assert [r["path"] for r in body["results"]] == ["t1.mp3", "t2.mp3"]
    scores = [r["score"] for r in body["results"]]
    assert scores == sorted(scores, reverse=True)


def test_similar_far_returns_the_anti_track():
    client, _ = _app()
    body = client.get("/api/tracks/similar?path=t0.mp3&mode=far&k=2").get_json()
    # t3 is the exact anti-track; t2 is next (orthogonal).
    assert [r["path"] for r in body["results"]] == ["t3.mp3", "t2.mp3"]
    scores = [r["score"] for r in body["results"]]
    assert scores == sorted(scores)


def test_similar_offset_pages_through_the_ranking():
    client, _ = _app()
    first = client.get("/api/tracks/similar?path=t0.mp3&k=2&offset=0").get_json()
    assert first["total"] == 3
    assert [r["path"] for r in first["results"]] == ["t1.mp3", "t2.mp3"]
    second = client.get("/api/tracks/similar?path=t0.mp3&k=2&offset=2").get_json()
    assert second["total"] == 3
    assert [r["path"] for r in second["results"]] == ["t3.mp3"]
    past = client.get("/api/tracks/similar?path=t0.mp3&k=2&offset=3").get_json()
    assert past["results"] == []
    # The far ranking pages with the same offset contract.
    far = client.get(
        "/api/tracks/similar?path=t0.mp3&mode=far&k=1&offset=1"
    ).get_json()
    assert [r["path"] for r in far["results"]] == ["t2.mp3"]
    # Centroid queries exclude every selected row from the total too.
    centroid = client.get(
        "/api/tracks/similar?paths=t0.mp3,t2.mp3&k=1&offset=1"
    ).get_json()
    assert centroid["total"] == 2
    assert [r["path"] for r in centroid["results"]] == ["t3.mp3"]


def test_similar_offset_rejects_negative_and_non_integers():
    client, _ = _app()
    for bad in ("-1", "abc", "1.5"):
        r = client.get(f"/api/tracks/similar?path=t0.mp3&offset={bad}")
        assert r.status_code == 400
        assert "offset" in r.get_json()["error"]


def test_similar_excludes_the_queried_track():
    client, _ = _app()
    body = client.get("/api/tracks/similar?path=t0.mp3&k=10").get_json()
    assert "t0.mp3" not in [r["path"] for r in body["results"]]
    assert len(body["results"]) == 3  # k is capped by the library size


def test_similar_all_returns_the_full_near_ranking():
    """``all=1`` powers the proximity slider: every other track, nearest first."""
    client, _ = _app()
    body = client.get("/api/tracks/similar?path=t0.mp3&all=1").get_json()
    assert body["ok"] is True
    assert body["mode"] == "near"
    assert body["ranking"] == ["t1.mp3", "t2.mp3", "t3.mp3"]
    # The slider only needs the order, so no per-row scores are sent.
    assert "results" not in body


def test_similar_reuses_the_cached_index():
    build_calls: list[int] = []
    client, _ = _app(build_calls=build_calls)
    client.get("/api/tracks/similar?path=t0.mp3")
    client.get("/api/tracks/similar?path=t1.mp3&mode=far")
    assert len(build_calls) == 1


def test_similar_rebuilds_when_background_analysis_writes_embeddings():
    build_calls: list[int] = []
    client, cache = _app(build_calls=build_calls)
    client.get("/api/tracks/similar?path=t0.mp3")
    client.get("/api/tracks/similar?path=t1.mp3")
    assert len(build_calls) == 1
    cache.epoch += 1
    client.get("/api/tracks/similar?path=t0.mp3")
    assert len(build_calls) == 2


def test_similar_paths_ranks_from_the_selection_centroid():
    client, _ = _app()
    # Mean of t0 (1,0) and t2 (0,1) leans toward t1; t3 is opposite.
    body = client.get(
        "/api/tracks/similar?paths=t0.mp3,t2.mp3&k=2"
    ).get_json()
    assert body["ok"] is True
    assert body["paths"] == ["t0.mp3", "t2.mp3"]
    assert [r["path"] for r in body["results"]] == ["t1.mp3", "t3.mp3"]
    assert body["results"][0]["score"] > body["results"][1]["score"]

    far = client.get(
        "/api/tracks/similar?paths=t0.mp3&paths=t2.mp3&mode=far&k=2"
    ).get_json()
    assert [r["path"] for r in far["results"]] == ["t3.mp3", "t1.mp3"]


def test_similar_paths_all_excludes_every_selected_track():
    client, _ = _app()
    body = client.get(
        "/api/tracks/similar?paths=t0.mp3,t2.mp3&all=1"
    ).get_json()
    assert body["ok"] is True
    assert body["ranking"] == ["t1.mp3", "t3.mp3"]
    assert "results" not in body


def test_similar_paths_dedupes_and_ignores_missing_tracks():
    client, _ = _app()
    body = client.get(
        "/api/tracks/similar?paths=t0.mp3,t2.mp3,t0.mp3,missing.mp3&k=2"
    ).get_json()
    assert body["paths"] == ["t0.mp3", "t2.mp3", "missing.mp3"]
    assert [r["path"] for r in body["results"]] == ["t1.mp3", "t3.mp3"]
    r = client.get("/api/tracks/similar?paths=missing.mp3")
    assert r.status_code == 404
    assert r.get_json()["ok"] is False


def test_similar_post_matches_get_centroid_ranking():
    client, _ = _app()
    post = client.post(
        "/api/tracks/similar",
        json={"paths": ["t0.mp3", "t2.mp3"], "k": 2},
    ).get_json()
    get = client.get("/api/tracks/similar?paths=t0.mp3,t2.mp3&k=2").get_json()
    assert post == get

    post_far = client.post(
        "/api/tracks/similar",
        json={"paths": ["t0.mp3", "t2.mp3"], "mode": "far", "k": 2},
    ).get_json()
    assert [r["path"] for r in post_far["results"]] == ["t3.mp3", "t1.mp3"]

    post_all = client.post(
        "/api/tracks/similar",
        json={"paths": ["t0.mp3", "t2.mp3"], "all": True},
    ).get_json()
    assert post_all["ranking"] == ["t1.mp3", "t3.mp3"]
    assert "results" not in post_all

    post_page = client.post(
        "/api/tracks/similar",
        json={"paths": ["t0.mp3", "t2.mp3"], "k": 1, "offset": 1},
    ).get_json()
    assert post_page["total"] == 2
    assert [r["path"] for r in post_page["results"]] == ["t3.mp3"]


def test_similar_post_single_path_ranks_like_get():
    client, _ = _app()
    post = client.post(
        "/api/tracks/similar", json={"path": "t0.mp3", "k": 2}
    ).get_json()
    get = client.get("/api/tracks/similar?path=t0.mp3&k=2").get_json()
    assert post == get


def test_similar_post_accepts_a_large_selection():
    client, _ = _app()
    paths = ["t0.mp3", "t2.mp3"] + [f"missing{i}.mp3" for i in range(1998)]
    assert len(paths) == MAX_SELECTION_PATHS
    body = client.post(
        "/api/tracks/similar", json={"paths": paths, "all": True}
    ).get_json()
    assert body["ok"] is True
    assert body["ranking"] == ["t1.mp3", "t3.mp3"]


def test_similar_post_validation_is_bounded_and_json():
    client, _ = _app()
    assert client.post("/api/tracks/similar").status_code == 400
    r = client.post("/api/tracks/similar", json=[])
    assert r.status_code == 400
    assert r.get_json()["ok"] is False
    r = client.post("/api/tracks/similar", json={})
    assert r.status_code == 400
    assert "path" in r.get_json()["error"]
    r = client.post("/api/tracks/similar", json={"paths": []})
    assert r.status_code == 400
    assert "paths" in r.get_json()["error"]
    r = client.post("/api/tracks/similar", json={"paths": "t0.mp3"})
    assert r.status_code == 400
    assert "paths" in r.get_json()["error"]
    r = client.post("/api/tracks/similar", json={"paths": [1]})
    assert r.status_code == 400
    assert "paths" in r.get_json()["error"]
    r = client.post("/api/tracks/similar", json={"paths": ["x" * 1025]})
    assert r.status_code == 400
    assert "paths" in r.get_json()["error"]
    too_many = [f"t{i}.mp3" for i in range(MAX_SELECTION_PATHS + 1)]
    r = client.post("/api/tracks/similar", json={"paths": too_many})
    assert r.status_code == 400
    assert "paths" in r.get_json()["error"]
    r = client.post(
        "/api/tracks/similar", json={"path": "t0.mp3", "mode": "sideways"}
    )
    assert r.status_code == 400
    assert "mode" in r.get_json()["error"]
    r = client.post("/api/tracks/similar", json={"path": "t0.mp3", "k": 0})
    assert r.status_code == 400
    assert "k" in r.get_json()["error"]
    r = client.post(
        "/api/tracks/similar", json={"path": "t0.mp3", "offset": -1}
    )
    assert r.status_code == 400
    assert "offset" in r.get_json()["error"]


def test_similar_paths_reuses_the_cached_index():
    build_calls: list[int] = []
    client, _ = _app(build_calls=build_calls)
    client.get("/api/tracks/similar?paths=t0.mp3,t2.mp3&all=1")
    client.get("/api/tracks/similar?paths=t1.mp3,t3.mp3&k=2")
    client.get("/api/tracks/similar?path=t0.mp3&k=2")
    assert len(build_calls) == 1


def test_similar_paths_validation_is_bounded():
    client, _ = _app()
    r = client.get("/api/tracks/similar?paths=")
    assert r.status_code == 400
    assert "paths" in r.get_json()["error"]
    r = client.get("/api/tracks/similar?paths=,,,")
    assert r.status_code == 400
    too_many = ",".join(f"t{i}.mp3" for i in range(MAX_SELECTION_PATHS + 1))
    r = client.get(f"/api/tracks/similar?paths={too_many}")
    assert r.status_code == 400
    assert "paths" in r.get_json()["error"]
    r = client.get("/api/tracks/similar?paths=" + "x" * 1025)
    assert r.status_code == 400
    assert "paths" in r.get_json()["error"]


def test_similar_unknown_track_is_404():
    client, _ = _app()
    r = client.get("/api/tracks/similar?path=nope.mp3")
    assert r.status_code == 404
    assert r.get_json()["ok"] is False


def test_similar_missing_path_is_400():
    client, _ = _app()
    r = client.get("/api/tracks/similar")
    assert r.status_code == 400
    assert "path" in r.get_json()["error"]


def test_similar_bad_mode_is_400():
    client, _ = _app()
    r = client.get("/api/tracks/similar?path=t0.mp3&mode=sideways")
    assert r.status_code == 400
    assert "mode" in r.get_json()["error"]


def test_similar_k_is_bounded():
    client, _ = _app()
    r = client.get(f"/api/tracks/similar?path=t0.mp3&k={MAX_K + 1}")
    assert r.status_code == 400
    assert "k" in r.get_json()["error"]


def test_similar_k_rejects_zero_and_non_integers():
    client, _ = _app()
    for bad in ("0", "-1", "abc", "1.5"):
        r = client.get(f"/api/tracks/similar?path=t0.mp3&k={bad}")
        assert r.status_code == 400
        assert "k" in r.get_json()["error"]


def test_similar_warm_builds_the_index_for_a_later_query():
    build_calls: list[int] = []
    client, _ = _app(build_calls=build_calls)
    body = client.get("/api/tracks/similar/warm").get_json()
    assert body == {"ok": True, "n_tracks": 4}
    assert len(build_calls) == 1
    client.get("/api/tracks/similar?path=t0.mp3&k=2")
    assert len(build_calls) == 1


def test_similar_warm_without_vectors_is_503():
    client, _ = _app(rows={"maest": {}, "maest_logits": {}})
    r = client.get("/api/tracks/similar/warm")
    assert r.status_code == 503
    assert r.get_json()["ok"] is False


def test_blueprint_exposes_the_warm_callable():
    build_calls: list[int] = []
    cache = _FakeCache({"maest": _VECTORS, "maest_logits": _VECTORS})

    def build_track_infos(_folder, _recursive):
        build_calls.append(1)
        return _INFOS

    bp = create_api_similar_blueprint(
        analysis_deps=_deps(cache),
        index=SimilarityIndex(),
        clusters=_FakeClusters(),
        build_track_infos_fn=build_track_infos,
        library_mtime_signature=lambda _f, _r: "sig",
    )
    assert bp.warm_similarity_index() == 4
    assert bp.warm_similarity_index() == 4
    assert len(build_calls) == 1


def test_blueprint_warm_callable_is_a_noop_without_vectors():
    bp = create_api_similar_blueprint(
        analysis_deps=_deps(_FakeCache({"maest": {}, "maest_logits": {}})),
        index=SimilarityIndex(),
        clusters=_FakeClusters(),
        build_track_infos_fn=lambda _f, _r: _INFOS,
        library_mtime_signature=lambda _f, _r: "sig",
    )
    assert bp.warm_similarity_index() is None


def test_similar_without_vectors_is_503():
    client, _ = _app(rows={"maest": {}, "maest_logits": {}})
    r = client.get("/api/tracks/similar?path=t0.mp3")
    assert r.status_code == 503
    assert r.get_json()["ok"] is False


def test_index_rebuilds_when_the_key_changes():
    index = SimilarityIndex()
    blocks = {"maest": np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)}
    paths = ["a.mp3", "b.mp3"]

    first = index.build(("r1",), paths, blocks, {"maest": 1.0})
    assert first is not None
    assert index.lookup(("r1",)) is not None
    assert index.lookup(("r2",)) is None  # a new revision must rebuild
    assert index.build(("r2",), paths, blocks, {"maest": 1.0}) is not None
    assert index.lookup(("r2",)) is not None


def test_selection_centroid_uses_only_selected_indexed_tracks():
    client, _ = _app()
    paths = ["missing", "t2.mp3", "t0.mp3", "t1.mp3", "t2.mp3"]
    response = client.post("/api/tracks/centroid", json={"paths": paths})
    body = response.get_json()
    assert body["path"] == "t1.mp3"
    assert body["order"][0] == "t1.mp3"
    assert set(body["order"]) == {"t0.mp3", "t1.mp3", "t2.mp3"}
    assert len(body["order"]) == 3
    assert client.post("/api/tracks/centroid", json={"paths": ["missing"]}).get_json() == {
        "ok": True, "path": None,
    }


def test_similar_rebuild_uses_cached_track_infos():
    calls = {"cached": [], "walk": 0}

    def cached(folder, recursive, sig):
        calls["cached"].append((folder, recursive, sig))
        return _INFOS

    def walk(_folder, _recursive):
        calls["walk"] += 1
        return _INFOS

    cache = _FakeCache({"maest": _VECTORS, "maest_logits": _VECTORS})
    bp = create_api_similar_blueprint(
        analysis_deps=_deps(cache),
        index=SimilarityIndex(),
        clusters=_FakeClusters(),
        build_track_infos_fn=walk,
        library_mtime_signature=lambda _f, _r: "sig-similar",
        track_infos_cached=cached,
    )
    app = Flask(__name__)
    _register_error_handlers(app)
    app.register_blueprint(bp)
    app.testing = True
    body = app.test_client().get("/api/tracks/similar?path=t0.mp3&k=2").get_json()
    assert body["ok"] is True
    assert calls["walk"] == 0
    assert calls["cached"][-1] == ("", True, "sig-similar")
