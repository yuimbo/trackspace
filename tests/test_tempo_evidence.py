"""Versioned grid tempo-evidence cache, job handler, and enqueue/refill contract."""

from __future__ import annotations

import numpy as np
import pytest

from backend import tempo_evidence
from backend.embeddings.feature_cache import FeatureCache
from backend.jobs import JOB_KINDS, KIND_TEMPO, Job, JobQueue, kind_label
from backend.services.analysis_pipeline import (
    AnalysisDeps,
    enqueue_library_work,
    make_tempo_evidence_handler,
)


def _result(bpm=128.0):
    return {
        "bpm": bpm,
        "confidence": 0.8,
        "stability": 0.9,
        "segments": 3,
        "descriptors": [0.1 * i for i in range(12)],
        "candidates": [
            {"bpm": bpm, "score": 0.8, "stability": 0.9, "sections": [{"bpm": bpm}]},
            {"bpm": bpm / 2, "score": 0.4, "stability": 0.7, "sections": []},
        ],
    }


def _deps(tmp_path, fc: FeatureCache, *, version=1, enabled=True) -> AnalysisDeps:
    track = tmp_path / "track.mp3"
    track.write_bytes(b"ID3\x00fake")
    return AnalysisDeps(
        feature_cache=fc,
        track_cache=None,
        cached_read_all=lambda _p: {"fingerprint": "fp"},
        resolve_virtual_path=lambda _v: str(track),
        virtual_from_abs=lambda _a: "track.mp3",
        list_mp3s=lambda _f, _r: [str(track)],
        maest_mod=None,
        rhythm_mod=None,
        audio_features_mod=None,
        maest_version=1,
        rhythm_version=1,
        features_version=1,
        structure_version=1,
        tempo_evidence_version=version,
        tempo_evidence_enabled=enabled,
    )


def _job(job_id: int = 1) -> Job:
    return Job(
        id=job_id,
        kind=KIND_TEMPO,
        dedupe_key="track.mp3",
        payload={"path": "track.mp3"},
        attempts=0,
        priority=106,
    )


def test_tempo_kind_is_registered_and_labelled():
    assert KIND_TEMPO in JOB_KINDS
    assert kind_label(KIND_TEMPO) == "Tempo evidence"


def test_encode_decode_round_trip_and_abstain():
    blob = tempo_evidence.encode(_result(127.5))
    decoded = tempo_evidence.decode(blob)
    assert decoded is not None
    assert decoded["bpm"] == pytest.approx(127.5)
    assert decoded["segments"] == 3
    assert decoded["descriptors"] == pytest.approx([0.1 * i for i in range(12)])
    assert [row["bpm"] for row in decoded["candidates"]] == pytest.approx([127.5, 63.75])

    # Abstain is a non-empty cache marker but decodes as absent evidence.
    abstain = tempo_evidence.encode(None)
    assert abstain.size > 0
    assert tempo_evidence.decode(abstain) is None
    assert tempo_evidence.decode(None) is None
    assert tempo_evidence.decode(np.zeros(3, dtype=np.float32)) is None
    assert tempo_evidence.decode(np.ones(8, dtype=np.float32)) is None


def test_handler_writes_evidence_then_serves_cache(tmp_path):
    fc = FeatureCache(str(tmp_path / "features.db"))
    calls: list[str] = []

    def compute(path: str):
        calls.append(path)
        return _result(124.0)

    handler = make_tempo_evidence_handler(_deps(tmp_path, fc), compute_fn=compute)
    out = handler([_job()])
    assert out[1].ok is True
    assert out[1].detail == {"candidates": 2}
    assert fc.has(tempo_evidence.SOURCE, "fp", version=1)
    stored = tempo_evidence.read_evidence(fc, ["fp"])
    assert stored["fp"]["bpm"] == pytest.approx(124.0)

    again = handler([_job(2)])
    assert again[2].ok is True
    assert again[2].detail.get("cached") is True
    assert len(calls) == 1


def test_handler_stores_abstain_marker_without_exposing_evidence(tmp_path):
    fc = FeatureCache(str(tmp_path / "features.db"))
    calls: list[str] = []

    def compute(path: str):
        calls.append(path)
        return None  # short/silent audio

    handler = make_tempo_evidence_handler(_deps(tmp_path, fc), compute_fn=compute)
    out = handler([_job()])
    assert out[1].ok is True
    assert out[1].detail == {"abstain": True}
    assert fc.has(tempo_evidence.SOURCE, "fp", version=1)
    assert tempo_evidence.read_evidence(fc, ["fp"]) == {}

    again = handler([_job(2)])
    assert again[2].detail.get("cached") is True
    assert len(calls) == 1


def test_handler_failure_is_per_track_and_permanent_errors_do_not_retry(tmp_path):
    fc = FeatureCache(str(tmp_path / "features.db"))

    def compute(_path: str):
        raise RuntimeError("decode exploded")

    handler = make_tempo_evidence_handler(_deps(tmp_path, fc), compute_fn=compute)
    out = handler([_job()])
    assert out[1].ok is False
    assert "decode exploded" in (out[1].error or "")
    assert out[1].retry is True
    assert not fc.has(tempo_evidence.SOURCE, "fp", version=1)

    missing = _deps(tmp_path, fc)
    missing.resolve_virtual_path = lambda _v: str(tmp_path / "missing.mp3")
    handler = make_tempo_evidence_handler(missing)
    out = handler([_job(2)])
    assert out[2].ok is False and out[2].retry is False


def test_handler_batches_duplicate_fingerprint_once(tmp_path):
    fc = FeatureCache(str(tmp_path / "features.db"))
    seen: list[str] = []

    def compute(path: str):
        seen.append(path)
        return _result()

    handler = make_tempo_evidence_handler(
        _deps(tmp_path, fc), pool_size=2, compute_fn=compute
    )
    out = handler([_job(1), _job(2)])
    assert all(result.ok for result in out.values())
    assert len(seen) == 1


def test_version_bump_refills_evidence_and_purge_blanks_stale_rows(tmp_path):
    fc = FeatureCache(str(tmp_path / "features.db"))
    calls: list[str] = []

    def compute(_path: str):
        calls.append("run")
        return _result(125.0 if len(calls) == 1 else 130.0)

    v1 = _deps(tmp_path, fc, version=1)
    handler = make_tempo_evidence_handler(v1, compute_fn=compute)
    assert handler([_job(1)])[1].ok is True

    v2 = _deps(tmp_path, fc, version=2)
    handler = make_tempo_evidence_handler(v2, compute_fn=compute)
    out = handler([_job(2)])
    assert out[2].ok is True
    assert out[2].detail.get("cached") is not True
    assert len(calls) == 2
    # FeatureCache's in-memory LRU is version-blind; SQL reads apply the version.
    fc.clear_memory()
    assert tempo_evidence.read_evidence(fc, ["fp"], version=1) == {}
    assert tempo_evidence.read_evidence(fc, ["fp"], version=2)["fp"]["bpm"] == pytest.approx(130.0)

    assert fc.purge_old_versions(tempo_evidence.SOURCE, 3) == 1
    assert not fc.has(tempo_evidence.SOURCE, "fp", version=2)
    assert fc.count_stale_versions(tempo_evidence.SOURCE, 3) == 1


def test_enqueue_is_opt_in_and_noops_when_current(tmp_path):
    fc = FeatureCache(str(tmp_path / "features.db"))
    queue = JobQueue(str(tmp_path / "jobs.db"))
    infos = [
        {"path": "a.mp3", "fingerprint": "fp-a"},
        {"path": "b.mp3", "fingerprint": "fp-b"},
    ]

    disabled = _deps(tmp_path, fc, version=1, enabled=False)
    queued = enqueue_library_work(
        queue, infos, deps=disabled, kinds=(KIND_TEMPO,)
    )
    assert KIND_TEMPO not in queued or queued[KIND_TEMPO] == 0
    assert queue.stats(KIND_TEMPO).total == 0

    enabled = _deps(tmp_path, fc, version=1, enabled=True)
    queued = enqueue_library_work(
        queue, infos, deps=enabled, kinds=(KIND_TEMPO,)
    )
    assert queued[KIND_TEMPO] == 2
    assert queue.stats(KIND_TEMPO).pending == 2

    # Cache one track, complete both rows: one remains outstanding for the missing fp.
    fc.put(tempo_evidence.SOURCE, "fp-a", tempo_evidence.encode(_result()), version=1)
    for _ in range(2):
        jobs = queue.claim(KIND_TEMPO)
        if jobs:
            queue.complete(jobs[0])
    again = enqueue_library_work(
        queue, infos, deps=enabled, kinds=(KIND_TEMPO,)
    )
    assert again[KIND_TEMPO] == 1
    remaining = queue.claim(KIND_TEMPO)
    assert len(remaining) == 1
    queue.complete(remaining[0])

    # Both fingerprints now current: enqueue is a no-op.
    fc.put(tempo_evidence.SOURCE, "fp-b", tempo_evidence.encode(_result()), version=1)
    noop = enqueue_library_work(
        queue, infos, deps=enabled, kinds=(KIND_TEMPO,)
    )
    assert noop[KIND_TEMPO] == 0


def test_app_registers_tempo_worker_only_when_opted_in(tmp_path):
    from backend.app import build_app
    from backend.trackspace_state import TrackspaceState

    for enabled in (False, True):
        state = TrackspaceState.create(data_dir=str(tmp_path / f"data-{enabled}"))
        try:
            build_app(state, tempo_evidence_enabled=enabled)
            assert (state.workers.get(KIND_TEMPO) is not None) is enabled
        finally:
            state.thread_pool.shutdown(wait=False)


def test_enqueue_refills_after_version_bump_even_with_done_job(tmp_path):
    fc = FeatureCache(str(tmp_path / "features.db"))
    queue = JobQueue(str(tmp_path / "jobs.db"))
    infos = [{"path": "a.mp3", "fingerprint": "fp"}]

    deps_v1 = _deps(tmp_path, fc, version=1, enabled=True)
    assert enqueue_library_work(
        queue, infos, deps=deps_v1, kinds=(KIND_TEMPO,)
    )[KIND_TEMPO] == 1
    job = queue.claim(KIND_TEMPO)[0]
    fc.put(tempo_evidence.SOURCE, "fp", tempo_evidence.encode(_result()), version=1)
    queue.complete(job)
    assert enqueue_library_work(
        queue, infos, deps=deps_v1, kinds=(KIND_TEMPO,)
    )[KIND_TEMPO] == 0

    deps_v2 = _deps(tmp_path, fc, version=2, enabled=True)
    refill = enqueue_library_work(
        queue, infos, deps=deps_v2, kinds=(KIND_TEMPO,)
    )
    assert refill[KIND_TEMPO] == 1
    assert queue.stats(KIND_TEMPO).pending == 1
