import json

import numpy as np
import pytest

from backend.experiments.search_eval.prepare import spectrum
from backend.experiments.search_eval.queries import GENRES, prompts
from backend.experiments.search_eval.score import (
    cases, compare, fuse, group_of, label_means, load_scores, measures,
    paired_delta, standardize, summarize, unit,
)


def test_spectral_proxies():
    t = np.arange(24000) / 24000
    low, high = [spectrum(np.sin(2 * np.pi * f * t)) for f in (75, 1200)]
    assert low[0] < high[0] and low[1] > .99 and high[1] < .01


def test_measures_partial_credit():
    grade = np.array([1] * 5 + [2] * 5 + [0] * 10)
    np.testing.assert_allclose(measures(grade, grade), [1, 1, 1])
    score = np.array([2] * 5 + [1] * 5 + [0] * 10)
    ndcg, precision, recall = measures(score, grade)
    assert 0 < ndcg < 1 and precision == 0 and recall == 1


def test_cohort_and_segment_order(tmp_path):
    records = [dict(fp=str(i), label=g, bpm=i, brightness=i, bass=i)
               for g in GENRES for i in range(10)]
    queries = prompts()
    assert len(queries) == len(set(queries))
    assert len(list(cases(records))) == 21 * 8
    q = queries.index("ambient, fast tempo")
    scores = np.zeros((len(queries), len(records), 3))
    scores[q, 7, 2] = .9
    result = compare(records, {"demo": scores})["demo"]
    row = next(item for item in result if item["query"] == queries[q])
    assert row["hits"][0] == [7, 2, 2]
    np.savez(tmp_path / "demo.npz", ids=["wrong"], queries=queries)
    with pytest.raises(ValueError, match="different cohorts"):
        load_scores(tmp_path, records, "demo")


def test_calibration_and_invalid_rows():
    values = np.array([[1., 2., 3.], [7., 7., 7.]])
    np.testing.assert_allclose(standardize(values), standardize(3 * values + 8))
    assert np.isfinite(standardize(values)).all()
    with pytest.raises(ValueError):
        unit(np.array([[np.nan]]))
    with pytest.raises(ValueError):
        unit(np.zeros((1, 3)))


def test_fusion_is_scale_invariant_and_shape_preserving():
    from backend.experiments.search_eval.queries import prompts
    n = len(prompts())
    full = {k: np.random.default_rng(i).normal(size=(n, 5, 3))
            for i, k in enumerate(("a", "b"), 1)}
    full["scaled_a"] = 7 * full["a"] + 3
    fused = fuse(full, ("a", "b"))
    assert fused.shape == full["a"].shape
    np.testing.assert_allclose(fuse(full, ("scaled_a", "b")), fused)


def test_grouping_summary_and_paired_delta():
    records = [dict(fp=str(i), label=g, bpm=i, brightness=i, bass=i)
               for g in GENRES for i in range(10)]
    q = [r for r in cases(records)]
    assert {group_of({"kind": k}) for _, k, _, _ in q} == {"short", "descriptive", "compound"}
    rows = [dict(label=label, kind=kind, query=query, metrics=[.5, .5, .5], hits=[])
            for label, kind, query, _ in q]
    summary = summarize(rows)
    np.testing.assert_allclose(summary["all"], [.5, .5, .5])
    means = label_means(rows, "short")
    assert means.shape == (len(GENRES), 3)
    delta = paired_delta(rows, rows, "all", samples=50, seed=1)
    np.testing.assert_allclose(delta["delta"], 0)
    np.testing.assert_allclose(delta["ci"], 0)


def test_steer_identity_sign_and_topk_exclusion():
    from backend.experiments.search_eval.steering import steer, top_k
    v = np.array([[1., 0., 0.]])
    d = np.array([0., 1., 0.])
    np.testing.assert_allclose(steer(v, d, 0), v)
    np.testing.assert_allclose(steer(v, d, 1), steer(v, -d, -1))
    np.testing.assert_allclose(np.linalg.norm(steer(v, d, 2), axis=-1), 1)
    audio = np.zeros((3, 2, 3), dtype=np.float32)
    audio[0, :, 0] = 1
    audio[1, :, 2] = 1
    audio[2, :, 1] = 1
    query = np.array([1., .8, .1])
    assert top_k(query, audio, k=2)[0].tolist() == [0, 2]
    assert top_k(query, audio, k=2, exclude=[0])[0].tolist() == [2, 1]


def test_steering_evaluation_end_to_end(tmp_path):
    from backend.experiments.search_eval.queries import prompts
    from backend.experiments.search_eval.steering import evaluate
    rng = np.random.default_rng(0)
    records = [dict(fp=f"{g}-{i}", label=g, bpm=i, brightness=i, bass=i)
               for g in GENRES for i in range(5)]
    (tmp_path / "manifest.json").write_text(json.dumps({"records": records}))
    np.savez(tmp_path / "main.npz", ids=[r["fp"] for r in records],
             queries=prompts(), audio=rng.normal(size=(len(records), 3, 512)).astype(np.float32),
             text=rng.normal(size=(len(prompts()), 512)).astype(np.float32))
    result = evaluate(tmp_path, "main", alphas=(0.5,), seed_stride=1)
    assert 0 <= result["baseline"]["query_genre_ndcg@10"] <= 1
    assert result["evaluators"] == []
    row = result["query"]["brightness"]["0.5"]
    assert set(row) == {"amplify", "suppress", "mean"}
    assert row["mean"]["cross_model_shift"] is None
    assert np.isfinite(row["mean"]["target_proxy_shift"])
    assert set(result["seed"]["voice"]["0.5"]["mean"]) >= {"genre_purity10", "top10_overlap"}


def test_demo_server_strips_paths_and_streams_audio(tmp_path):
    from backend.experiments.search_eval.demo import create_app
    audio = tmp_path / "track.mp3"
    audio.write_bytes(b"ID3" + b"\x00" * 32)
    data = dict(
        meta=dict(model_order=[]),
        tracks={"abc": dict(path=str(audio), title="Track", label="Ambient")},
    )
    data_path = tmp_path / "demo.json"
    data_path.write_text(json.dumps(data))
    app = create_app(data_path)
    client = app.test_client()
    page = client.get("/")
    assert page.status_code == 200 and b"Music search" in page.data
    payload = client.get("/api/demo").get_json()
    assert payload["tracks"]["abc"]["title"] == "Track"
    assert "path" not in payload["tracks"]["abc"]
    response = client.get("/audio/abc")
    assert response.status_code == 200
    assert response.mimetype == "audio/mpeg"
    assert response.data == audio.read_bytes()
    assert client.get("/audio/missing").status_code == 404
    assert client.get("/healthz").get_json() == {"ok": True}


def test_demo_top_hits_have_sections_and_grades():
    from backend.experiments.search_eval.build_demo import _top_hits
    records = [
        dict(fp="a", label="Ambient", positions=[0.2, 0.5, 0.8]),
        dict(fp="b", label="Techno", positions=[0.2, 0.5, 0.8]),
        dict(fp="c", label="Ambient", positions=[0.2, 0.5, 0.8]),
    ]
    audio = np.zeros((3, 3, 2), dtype=np.float32)
    audio[0, 0] = [1, 0]
    audio[1, 1] = [0, 1]
    audio[2, 2] = [1, 0]
    hits = _top_hits(np.array([1., 0.]), audio, records, "Ambient", k=2)
    assert [h["fp"] for h in hits] == ["a", "c"]
    assert [h["rank"] for h in hits] == [1, 2]
    assert hits[0]["grade"] == 1 and hits[0]["section"] == 0.2
    assert hits[1]["section"] == 0.8
