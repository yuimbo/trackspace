"""Requested source weights are sticky cluster state.

Re-clusters also fire automatically when an analysis stage drains, so weights must
live on the store rather than in a job payload — otherwise those automatic runs
would silently revert to the frozen defaults.
"""

from __future__ import annotations

from typing import cast

from backend.jobs import KIND_CLUSTER, Job, JobQueue
from backend.services import analysis_pipeline as ap
from backend.services.analysis_pipeline import (
    AnalysisDeps,
    ClusterStore,
    make_cluster_handler,
)

#: The handler only forwards *deps* to ``run_clustering``, which these tests stub.
_NO_DEPS = cast(AnalysisDeps, None)


def _job(job_id: int = 1) -> Job:
    return Job(
        id=job_id,
        kind="cluster",
        dedupe_key="library",
        payload={"reason": "manual"},
        attempts=0,
        priority=200,
    )


def test_cluster_store_weights_round_trip():
    store = ClusterStore()
    assert store.weights() is None
    store.set_weights({"maest_logits": 0.5})
    assert store.weights() == {"maest_logits": 0.5}
    store.set_weights(None)
    assert store.weights() is None


def test_cluster_store_summary_exposes_requested_weights():
    store = ClusterStore()
    assert store.summary()["requested_weights"] is None
    store.set_weights({"rhythm": 0.4})
    assert store.summary()["requested_weights"] == {"rhythm": 0.4}


def test_cluster_handler_uses_stored_weights(monkeypatch):
    captured: dict = {}

    def _fake_run_clustering(deps, *, build_track_infos, weights=None, on_progress=None, previous_result=None):
        captured["weights"] = weights
        return None

    monkeypatch.setattr(ap, "run_clustering", _fake_run_clustering)

    store = ClusterStore()
    store.set_weights({"rhythm": 0.4})
    handler = make_cluster_handler(_NO_DEPS, store, build_track_infos=lambda f, r: [])
    out = handler([_job()])
    assert captured["weights"] == {"rhythm": 0.4}
    assert out[1].ok is True


def test_cluster_handler_falls_back_to_wiring_weights(monkeypatch):
    captured: dict = {}

    def _fake_run_clustering(deps, *, build_track_infos, weights=None, on_progress=None, previous_result=None):
        captured["weights"] = weights
        return None

    monkeypatch.setattr(ap, "run_clustering", _fake_run_clustering)

    handler = make_cluster_handler(
        _NO_DEPS, ClusterStore(), build_track_infos=lambda f, r: [], weights={"clap": 0.9}
    )
    handler([_job()])
    assert captured["weights"] == {"clap": 0.9}


def test_cluster_handler_forwards_phase_progress(monkeypatch):
    """The handler's ``emit`` sink receives the pipeline's phase updates."""
    captured: dict = {}

    def _fake_run_clustering(deps, *, build_track_infos, weights=None, on_progress=None, previous_result=None):
        assert on_progress is not None
        on_progress("leiden", 2, 6)
        return None

    monkeypatch.setattr(ap, "run_clustering", _fake_run_clustering)

    phases: list[tuple] = []
    handler = make_cluster_handler(
        _NO_DEPS,
        ClusterStore(),
        build_track_infos=lambda f, r: [],
        emit=lambda phase, done, total: phases.append((phase, done, total)),
    )
    handler([_job()])
    assert phases == [("leiden", 2, 6)]


def test_cluster_handler_empty_batch_is_noop():
    store = ClusterStore()
    store.set_weights({"rhythm": 0.4})
    handler = make_cluster_handler(_NO_DEPS, store, build_track_infos=lambda f, r: [])
    assert handler([]) == {}


def test_cluster_handler_keeps_previous_result_when_recluster_returns_none(monkeypatch):
    """A transient empty/too-small scan must not wipe the last good clusters."""
    from types import SimpleNamespace

    previous = SimpleNamespace(
        n_tracks=12,
        levels=[object(), object()],
        revision="abcdef1234567890",
    )

    def _fake_run_clustering(
        deps, *, build_track_infos, weights=None, on_progress=None, previous_result=None
    ):
        return None

    monkeypatch.setattr(ap, "run_clustering", _fake_run_clustering)
    store = ClusterStore()
    store.set(previous)  # type: ignore[arg-type]
    handler = make_cluster_handler(_NO_DEPS, store, build_track_infos=lambda f, r: [])
    out = handler([_job()])
    assert out[1].ok is True
    assert store.get() is previous
    assert out[1].detail == {
        "n_tracks": 12,
        "levels": 2,
        "revision": "abcdef123456",
    }


def test_enqueue_clustering_revives_a_failed_singleton(tmp_path):
    """A terminally failed cluster job must not block later rebuild requests."""
    from backend.services.analysis_pipeline import enqueue_clustering

    queue = JobQueue(str(tmp_path / "jobs.db"))
    assert enqueue_clustering(queue, reason="manual") == 1
    job = queue.claim(KIND_CLUSTER, limit=1)[0]
    queue.fail(job, "boom", retry=False)
    assert queue.stats(KIND_CLUSTER).failed == 1

    assert enqueue_clustering(queue, reason="manual") == 1
    st = queue.stats(KIND_CLUSTER)
    assert st.pending == 1
    assert st.failed == 0


def test_map_and_cluster_weights_stay_in_sync():
    """The 2-D map and the clusters must describe the same space.

    ``projection_config.FROZEN_SOURCE_WEIGHTS`` mirrors ``clustering.DEFAULT_WEIGHTS``
    deliberately; a drift here would make the layout disagree with the clusters.
    """
    from backend.embeddings.clustering import DEFAULT_WEIGHTS
    from backend.embeddings.projection_config import (
        FROZEN_SOURCE_WEIGHTS,
        FROZEN_SOURCES,
        SUPERVISED_INPUT_WEIGHTS,
    )

    assert FROZEN_SOURCE_WEIGHTS == DEFAULT_WEIGHTS
    assert set(FROZEN_SOURCES) == set(FROZEN_SOURCE_WEIGHTS)
    # The head's input must not include its own output.
    assert "supervised" not in SUPERVISED_INPUT_WEIGHTS
    assert SUPERVISED_INPUT_WEIGHTS.get("maest_logits") > 0.0
    assert SUPERVISED_INPUT_WEIGHTS.get("maest_layer7") > 0.0
    assert SUPERVISED_INPUT_WEIGHTS.get("mert_l19") > 0.0
    assert SUPERVISED_INPUT_WEIGHTS.get("mert_l23") > 0.0


def test_frontend_weights_match_the_shared_json():
    """The frontend reads the same weights from ``cluster-weights.json``.

    The Python copies are guarded against each other above; without this the
    frontend could drift and lay the map out in a different space than the
    clusters describe.
    """
    import json
    from pathlib import Path

    from backend.embeddings.clustering import DEFAULT_WEIGHTS

    path = (
        Path(__file__).resolve().parents[1]
        / "frontend"
        / "src"
        / "lib"
        / "cluster-weights.json"
    )
    shared = json.loads(path.read_text(encoding="utf-8"))
    assert shared == DEFAULT_WEIGHTS


def test_cluster_store_feature_recipe_round_trip():
    import numpy as np

    store = ClusterStore()
    assert store.feature_recipe() is None
    assert store.requested_features() is None
    mask = np.array([1, 0, 1, 1, 0, 1], dtype=np.float32)
    store.set_feature_recipe(mask, 0.7)
    got_mask, got_blend = store.feature_recipe()
    assert np.array_equal(got_mask, mask)
    assert got_blend == 0.7
    summary = store.summary()
    assert summary["requested_features"]["blend"] == 0.7
    assert summary["requested_features"]["mask"] == [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    store.set_feature_recipe(None, None)
    assert store.feature_recipe() is None


def test_cluster_handler_forwards_stored_feature_recipe(monkeypatch):
    import numpy as np

    captured: dict = {}

    def _fake_run_clustering(
        deps,
        *,
        build_track_infos,
        weights=None,
        feature_mask=None,
        features_blend=0.42,
        on_progress=None,
        previous_result=None,
    ):
        captured["feature_mask"] = feature_mask
        captured["features_blend"] = features_blend
        return None

    monkeypatch.setattr(ap, "run_clustering", _fake_run_clustering)
    store = ClusterStore()
    mask = np.array([1, 0, 1, 1, 0, 1], dtype=np.float32)
    store.set_feature_recipe(mask, 0.7)
    handler = make_cluster_handler(_NO_DEPS, store, build_track_infos=lambda f, r: [])
    handler([_job()])
    assert np.array_equal(captured["feature_mask"], mask)
    assert captured["features_blend"] == 0.7
