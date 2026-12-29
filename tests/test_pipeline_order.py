"""Pipeline ordering, enqueue filtering, and partial-batch behaviour."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from backend.embeddings.feature_cache import FeatureCache
from backend.jobs import (
    KIND_CLAP,
    KIND_FEATURES,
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


def test_supervised_waits_for_all_of_its_inputs() -> None:
    assert should_enqueue_supervised(KIND_MAEST, _stats(maest=0, features=1, clap=0)) is False
    assert should_enqueue_supervised(KIND_CLAP, _stats(maest=0, features=0, clap=0)) is True
    assert should_enqueue_supervised(KIND_MERT, _stats(maest=0, features=0, clap=0)) is False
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
