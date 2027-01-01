"""Pipeline ordering, enqueue filtering, and partial-batch behaviour."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from backend.embeddings.feature_cache import FeatureCache
from backend.jobs import (
    KIND_CLAP,
    KIND_FEATURES,
    KIND_INGEST,
    KIND_MAEST,
    KIND_MERT,
    KIND_STRUCTURE,
    KIND_SUPERVISED,
    Job,
    JobQueue,
    QueueStats,
)
from backend.services.analysis_pipeline import (
    AnalysisDeps,
    enqueue_library_work,
    make_features_handler,
    should_enqueue_cluster,
    should_enqueue_cluster_after_ingest,
    should_enqueue_supervised,
)


def _stats(**by_kind) -> dict[str, QueueStats]:
    return {
        kind: QueueStats(pending=n, running=0, done=0, failed=0)
        for kind, n in by_kind.items()
    }


def test_cluster_waits_for_every_vector_producer() -> None:
    pending_maest = _stats(maest=2)
    assert should_enqueue_cluster(KIND_FEATURES, pending_maest) is False
    idle = _stats(maest=0, features=0, clap=0, mert=0)
    assert should_enqueue_cluster(KIND_FEATURES, idle) is True
    # Metadata-only stages never trigger clustering.
    assert should_enqueue_cluster(KIND_STRUCTURE, idle) is False
    # A supervise drain is a clustering input.
    assert should_enqueue_cluster(KIND_SUPERVISED, pending_maest) is True


def test_ingest_clusters_only_when_no_vector_work_is_pending() -> None:
    idle = _stats(maest=0, features=0, clap=0, mert=0)
    # Per-track work was queued by this ingest: the stage-drain hook owns the
    # one coalesced cluster pass, never one per committed file mid-ingest.
    assert should_enqueue_cluster_after_ingest({"maest": 3}, idle) is False
    # Work already queued/running from an earlier file also waits for its drain.
    assert should_enqueue_cluster_after_ingest({}, _stats(maest=2)) is False
    # A file that needed no analysis at all (caches already present) clusters now.
    assert should_enqueue_cluster_after_ingest({}, idle) is True


def test_enqueue_library_work_can_retry_ingest_jobs(tmp_path) -> None:
    deps = _deps(tmp_path)
    queue = JobQueue(str(tmp_path / "jobs.db"))
    infos = [{"path": "r/song.flac", "fingerprint": "fp-a"}]

    queued = enqueue_library_work(queue, infos, deps=deps, kinds=(KIND_INGEST,))
    assert queued[KIND_INGEST] == 1
    jobs = queue.claim(KIND_INGEST, limit=5)
    assert [j.path for j in jobs] == ["r/song.flac"]
    queue.fail(jobs[0], "Transcode failed", retry=False)
    assert queue.stats(KIND_INGEST).failed == 1

    revived = enqueue_library_work(
        queue, infos, deps=deps, kinds=(KIND_INGEST,), revive_failed=True
    )
    assert revived[KIND_INGEST] == 1
    assert [j.path for j in queue.claim(KIND_INGEST, limit=5)] == ["r/song.flac"]


def test_supervised_waits_for_all_of_its_inputs() -> None:
    assert should_enqueue_supervised(KIND_MAEST, _stats(maest=0, features=1, clap=0)) is False
    assert should_enqueue_supervised(KIND_CLAP, _stats(maest=0, features=0, clap=0)) is True
    assert should_enqueue_supervised(KIND_MERT, _stats(maest=0, features=0, clap=0, mert=1)) is False
    assert should_enqueue_supervised(KIND_MERT, _stats(maest=0, features=0, clap=0)) is True
    assert should_enqueue_supervised(KIND_STRUCTURE, _stats()) is False


class _PresenceOnlyCache:
    def __init__(self) -> None:
        self.presence_calls = 0
        self.get_all_calls = 0

    def presence(self, versions, fps):
        self.presence_calls += 1
        return {source: {fp: True for fp in fps} for source in versions}

    def get_all(self, *_a, **_k):
        self.get_all_calls += 1
        raise AssertionError("enqueue must not decode blobs via get_all")


def test_enqueue_uses_presence_not_get_all(tmp_path) -> None:
    cache = _PresenceOnlyCache()
    deps = SimpleNamespace(
        feature_cache=cache,
        maest_version=1,
        rhythm_version=1,
        features_version=1,
        clap_version=1,
        structure_version=1,
        mert_version=1,
        maest_layer7_version=1,
        layer7_enabled=True,
        mert_enabled=True,
        clap_enabled=True,
    )
    queue = JobQueue(str(tmp_path / "jobs.db"))
    infos = [{"path": "r/a.mp3", "fingerprint": "fp-a"}]
    queued = enqueue_library_work(
        queue,
        infos,
        deps=deps,
        kinds=(KIND_FEATURES, KIND_MAEST, KIND_CLAP, KIND_STRUCTURE, KIND_MERT),
    )
    assert sum(queued.values()) == 0
    assert cache.presence_calls == 1
    assert cache.get_all_calls == 0


def _deps(tmp_path) -> AnalysisDeps:
    fc = FeatureCache(str(tmp_path / "features.db"))
    return AnalysisDeps(
        feature_cache=fc,
        track_cache=None,
        cached_read_all=lambda p: {"fingerprint": f"fp-{p.rsplit('/', 1)[-1]}"},
        resolve_virtual_path=lambda v: str(tmp_path / v.rsplit("/", 1)[-1]),
        virtual_from_abs=lambda a: a,
        list_mp3s=lambda *_a, **_k: [],
        maest_mod=None,
        rhythm_mod=None,
        audio_features_mod=None,
        maest_version=1,
        rhythm_version=1,
        features_version=1,
    )


def _job(job_id: int, path: str) -> Job:
    return Job(
        id=job_id,
        kind=KIND_FEATURES,
        dedupe_key=path,
        payload={"path": path},
        attempts=1,
        priority=100,
    )


def test_features_batch_keeps_good_tracks_when_one_fails(tmp_path) -> None:
    (tmp_path / "good.mp3").write_bytes(b"ID3good")
    (tmp_path / "bad.mp3").write_bytes(b"ID3bad")
    deps = _deps(tmp_path)

    def compute(path, *, want_features, want_rhythm):
        if path.endswith("bad.mp3"):
            raise RuntimeError("decode exploded")
        return {
            "features": np.arange(6, dtype=np.float32),
            "rhythm": np.arange(14, dtype=np.float32),
            "warnings": {},
            "error": None,
        }

    handler = make_features_handler(
        deps,
        pool_size=2,
        pool_factory=lambda n: ThreadPoolExecutor(max_workers=n),
        compute_fn=compute,
    )
    jobs = [_job(1, "r/good.mp3"), _job(2, "r/bad.mp3")]
    out = handler(jobs)
    assert out[1].ok is True
    assert out[2].ok is False
    assert deps.feature_cache.has("features", "fp-good.mp3", version=deps.features_version)
    assert not deps.feature_cache.has("features", "fp-bad.mp3", version=deps.features_version)


def test_first_drain_queues_supervised_and_defers_cluster(tmp_path):
    """The first drain trains the head before clustering instead of racing it."""
    from backend.app import build_app
    from backend.jobs import KIND_CLUSTER, KIND_SUPERVISED
    from backend.trackspace_state import TrackspaceState

    state = TrackspaceState.create(data_dir=str(tmp_path / "data"))
    try:
        build_app(state)
        sink = state.workers.get(KIND_FEATURES)._on_event
        sink({"type": "drained", "kind": KIND_FEATURES})
        assert state.job_queue.stats(KIND_SUPERVISED).outstanding == 1
        assert state.job_queue.stats(KIND_CLUSTER).outstanding == 0

        # The supervise drain itself is what triggers the first cluster pass.
        sup_sink = state.workers.get(KIND_SUPERVISED)._on_event
        sup_sink({"type": "drained", "kind": KIND_SUPERVISED})
        assert state.job_queue.stats(KIND_CLUSTER).outstanding == 1
    finally:
        state.thread_pool.shutdown(wait=False)


def test_first_drain_auto_trains_each_library_without_a_head(tmp_path):
    """Each drained library auto-trains in its own data dir, deduped per library."""
    import json
    import os

    from backend.app import build_app
    from backend.embeddings import supervised as sup
    from backend.jobs import KIND_CLUSTER, KIND_FEATURES, KIND_SUPERVISED
    from backend.trackspace_state import TrackspaceState

    state = TrackspaceState.create(data_dir=str(tmp_path / "data"))
    try:
        app = build_app(state)
        users = app.extensions["trackspace_users"]
        registry = app.extensions["trackspace_libraries"]
        alice = users.create_user("alice", "hunter2!")
        bob = users.create_user("bob", "hunter2!")
        registry.register_user_libraries()
        alice_lib = alice["library_id"]
        bob_lib = bob["library_id"]

        # Legacy and alice already have heads; bob does not.
        homes = (state.data_dir, registry.home_for_library(alice_lib))
        for home in homes:
            assert home
            os.makedirs(home, exist_ok=True)
            with open(sup.meta_path(home), "w", encoding="utf-8") as fh:
                json.dump({"run_id": 1}, fh)

        sink = state.workers.get(KIND_FEATURES)._on_event
        event = {
            "type": "drained",
            "kind": KIND_FEATURES,
            "libraries": ["legacy", alice_lib, bob_lib],
        }
        # Repeating the drain before the job is claimed coalesces on the
        # per-library dedupe key rather than queueing a duplicate.
        sink(event)
        sink(event)
        assert state.job_queue.stats(KIND_SUPERVISED).outstanding == 1
        assert state.job_queue.stats(KIND_CLUSTER).outstanding == 0
        jobs = state.job_queue.claim(KIND_SUPERVISED, limit=5)
        assert len(jobs) == 1
        assert jobs[0].dedupe_key == f"library:{bob_lib}"
        assert jobs[0].payload["library"] == bob_lib
    finally:
        state.thread_pool.shutdown(wait=False)


def test_later_drain_clusters_without_retraining_supervised(tmp_path):
    """Once a head exists, a per-track drain goes straight to clustering."""
    import json

    from backend.app import build_app
    from backend.embeddings import supervised as sup
    from backend.jobs import KIND_CLUSTER, KIND_SUPERVISED
    from backend.trackspace_state import TrackspaceState

    data_dir = str(tmp_path / "data")
    state = TrackspaceState.create(data_dir=data_dir)
    try:
        build_app(state)
        with open(sup.meta_path(data_dir), "w", encoding="utf-8") as fh:
            json.dump({"run_id": 1}, fh)
        sink = state.workers.get(KIND_FEATURES)._on_event
        sink({"type": "drained", "kind": KIND_FEATURES})
        assert state.job_queue.stats(KIND_SUPERVISED).outstanding == 0
        assert state.job_queue.stats(KIND_CLUSTER).outstanding == 1
    finally:
        state.thread_pool.shutdown(wait=False)


def test_analysis_drain_warms_similarity_off_the_event_thread(tmp_path):
    import threading
    import time

    from backend.app import build_app
    from backend.jobs import KIND_FEATURES, KIND_SCAN
    from backend.trackspace_state import TrackspaceState

    state = TrackspaceState.create(data_dir=str(tmp_path / "data"))
    try:
        app = build_app(state)
        assert callable(app.extensions["trackspace_warm_similarity"])
        started = threading.Event()
        release = threading.Event()
        finished = threading.Event()
        threads: list[str] = []

        def fake_warm():
            threads.append(threading.current_thread().name)
            started.set()
            release.wait(timeout=5)
            finished.set()
            return 0

        app.extensions["trackspace_warm_similarity"] = fake_warm
        sink = state.workers.get(KIND_FEATURES)._on_event

        # The drain callback returns without waiting for the gather; the warm
        # runs on the shared thread pool.
        before = time.monotonic()
        sink({"type": "drained", "kind": KIND_FEATURES, "libraries": ["legacy"]})
        assert time.monotonic() - before < 0.5
        assert started.wait(timeout=2)
        assert threads and threads[0] != threading.current_thread().name
        release.set()
        assert finished.wait(timeout=2)

        # Metadata-only scan drains do not invalidate the similarity index.
        threads.clear()
        state.workers.get(KIND_SCAN)._on_event(
            {"type": "drained", "kind": KIND_SCAN, "libraries": ["legacy"]}
        )
        time.sleep(0.05)
        assert threads == []
    finally:
        state.thread_pool.shutdown(wait=False)


def test_layout_prefetch_gate_yields_to_per_track_analysis(tmp_path):
    from backend.app import _layout_prefetch_gate_open
    from backend.jobs import (
        KIND_CLAP,
        KIND_LAYOUT,
        KIND_SCAN,
        KIND_SUPERVISED,
        JobQueue,
    )

    queue = JobQueue(str(tmp_path / "jobs.db"))
    assert _layout_prefetch_gate_open(queue) is True
    # Singleton stages never block prefetch.
    queue.enqueue_many(KIND_SUPERVISED, [("library", {})])
    assert _layout_prefetch_gate_open(queue) is True
    # Any outstanding per-track analysis kind does.
    for kind in (KIND_FEATURES, KIND_MAEST, KIND_MERT, KIND_CLAP, KIND_STRUCTURE, KIND_SCAN):
        queue.enqueue_many(kind, [("x", {"path": "x"})])
        assert _layout_prefetch_gate_open(queue) is False
        job = queue.claim(kind, limit=1)[0]
        queue.complete(job)
        assert _layout_prefetch_gate_open(queue) is True
    # A claimed/running job still counts as outstanding.
    queue.enqueue_many(KIND_MAEST, [("y", {"path": "y"})])
    running = queue.claim(KIND_MAEST, limit=1)[0]
    assert _layout_prefetch_gate_open(queue) is False
    # Layout jobs themselves never block the gate.
    queue.enqueue_many(KIND_LAYOUT, [("combined", {"lens": "combined"})])
    assert _layout_prefetch_gate_open(queue) is False  # maest still running
    queue.complete(running)
    assert _layout_prefetch_gate_open(queue) is True


def test_cluster_handler_uses_cached_library_only_track_infos(tmp_path, monkeypatch):
    from backend.app import build_app
    from backend.jobs import KIND_CLUSTER, Job
    from backend.services import analysis_pipeline as ap
    from backend.trackspace_state import TrackspaceState

    captured: dict = {}

    def fake_run_clustering(
        deps,
        *,
        build_track_infos,
        build_external_track_infos=None,
        weights=None,
        on_progress=None,
        previous_result=None,
    ):
        captured["build"] = build_track_infos
        captured["build_external"] = build_external_track_infos
        return None

    monkeypatch.setattr(ap, "run_clustering", fake_run_clustering)
    state = TrackspaceState.create(data_dir=str(tmp_path / "data"))
    lib = tmp_path / "lib"
    ext = tmp_path / "ext"
    lib.mkdir()
    ext.mkdir()
    (lib / "a.mp3").write_bytes(b"ID3")
    (ext / "b.mp3").write_bytes(b"ID3")
    state.roots["lib"] = str(lib)
    state.roots["ext"] = str(ext)
    state.root_roles["ext"] = "external"
    try:
        build_app(state)
        handler = state.workers.get(KIND_CLUSTER)._handler
        job = Job(
            id=1, kind=KIND_CLUSTER, dedupe_key="library",
            payload={}, attempts=1, priority=200,
        )
        out = handler([job])
        assert out[1].ok is True
        builder = captured["build"]
        first = builder("", True)
        second = builder("", True)
        assert first is second
        # Clustering follows the default library-only projection scope.
        assert [t["path"] for t in first] == ["lib/a.mp3"]
        ext_builder = captured["build_external"]
        assert ext_builder is not None
        assert [t["path"] for t in ext_builder("", True)] == ["ext/b.mp3"]
    finally:
        state.thread_pool.shutdown(wait=False)
