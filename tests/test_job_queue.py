"""Durability semantics of the analysis job queue.

These tests exist because the queue's whole purpose is surviving things that
are awkward to reproduce by hand: a killed process, a wedged worker, a burst of
duplicate enqueues. Each test pins one of those behaviours.
"""

from __future__ import annotations

import os
import tempfile

import pytest

from backend.jobs import DONE, FAILED, PENDING, JobQueue
from backend.jobs.worker import JobResult, JobWorker
from tests.conftest import install_counting_conn


@pytest.fixture()
def q() -> JobQueue:
    with tempfile.TemporaryDirectory() as d:
        yield JobQueue(os.path.join(d, "jobs.db"))


def _enqueue(q: JobQueue, kind: str, n: int, **kw) -> int:
    return q.enqueue_many(
        kind, [(f"k{i}", {"path": f"/m/{i}.mp3"}) for i in range(n)], **kw
    )


def test_enqueue_is_idempotent(q: JobQueue) -> None:
    assert _enqueue(q, "maest", 5) == 5
    # Re-enqueueing the same keys must not duplicate scheduled work.
    assert _enqueue(q, "maest", 5) == 0
    assert q.stats("maest").total == 5


def test_claim_leases_jobs_exclusively(q: JobQueue) -> None:
    _enqueue(q, "maest", 4)
    first = q.claim("maest", limit=2)
    second = q.claim("maest", limit=2)
    assert len(first) == 2 and len(second) == 2
    # No job may be handed to two workers.
    assert {j.id for j in first}.isdisjoint({j.id for j in second})
    assert q.claim("maest", limit=2) == []


def test_completion_is_durable_across_instances(q: JobQueue) -> None:
    _enqueue(q, "maest", 3)
    job = q.claim("maest")[0]
    q.complete(job)

    # A fresh JobQueue over the same file is the "after restart" case.
    reopened = JobQueue(q._db_path)
    assert reopened.stats("maest").done == 1
    assert reopened.stats("maest").pending == 2


def test_stage_progress_is_scoped_per_kind_and_cleared_on_completion(q: JobQueue) -> None:
    q.note_stage_progress("cluster", phase="leiden", done=2, total=6)
    stage = q.stage_progress("cluster")
    assert stage is not None
    assert (stage["phase"], stage["done"], stage["total"]) == ("leiden", 2, 6)
    # An unrelated kind has no in-flight phase.
    assert q.stage_progress("maest") is None

    _enqueue(q, "cluster", 1)
    job = q.claim("cluster")[0]
    q.complete(job)
    # The phase describes a running job, so completion clears it.
    assert q.stage_progress("cluster") is None


def test_stage_progress_is_cleared_on_failure(q: JobQueue) -> None:
    q.note_stage_progress("supervise", phase="training", done=1, total=10)
    _enqueue(q, "supervise", 1)
    job = q.claim("supervise")[0]
    q.fail(job, "boom")
    assert q.stage_progress("supervise") is None


def test_expired_lease_is_reclaimed(q: JobQueue) -> None:
    fast = JobQueue(q._db_path, lease_seconds=-1.0)  # already expired on claim
    _enqueue(fast, "maest", 2)
    claimed = fast.claim("maest", limit=2)
    assert len(claimed) == 2
    assert fast.stats("maest").running == 2

    assert fast.reclaim_expired() == 2
    # Work returns to the queue rather than being stranded in 'running'.
    assert fast.stats("maest").running == 0
    assert fast.stats("maest").pending == 2


def test_retry_budget_then_permanent_failure(q: JobQueue) -> None:
    budget = JobQueue(q._db_path, max_attempts=3)
    budget.enqueue_many("maest", [("a", {"path": "/m/a.mp3"})])

    for expected_attempt in (1, 2):
        job = budget.claim("maest")[0]
        assert job.attempts == expected_attempt
        assert budget.fail(job, "transient") is True

    job = budget.claim("maest")[0]
    assert budget.fail(job, "still broken") is False
    assert budget.stats("maest").failed == 1


def test_permanent_error_skips_remaining_attempts(q: JobQueue) -> None:
    q.enqueue_many("maest", [("gone", {"path": "/m/gone.mp3"})])
    job = q.claim("maest")[0]
    # A missing file will never succeed; do not burn the whole budget on it.
    assert q.fail(job, "file not found", retry=False) is False
    assert q.stats("maest").failed == 1


def test_retry_failed_restores_pending(q: JobQueue) -> None:
    q.enqueue_many("maest", [("a", {})])
    q.fail(q.claim("maest")[0], "boom", retry=False)
    assert q.retry_failed("maest") == 1
    assert q.stats("maest").pending == 1


def test_priority_orders_claims(q: JobQueue) -> None:
    _enqueue(q, "maest", 5)
    q.prioritize("maest", ["k4"], priority=0)
    # The prioritised key must come out first even though it was enqueued last.
    assert q.claim("maest")[0].dedupe_key == "k4"


def test_force_requeue_revives_terminal_jobs(q: JobQueue) -> None:
    q.enqueue_many("maest", [("a", {})])
    q.complete(q.claim("maest")[0])
    assert q.stats("maest").done == 1

    q.enqueue_many("maest", [("a", {})], requeue_terminal=True)
    assert q.stats("maest").pending == 1
    assert q.stats("maest").done == 0


def test_automatic_requeue_does_not_revive_failed_jobs(q: JobQueue) -> None:
    """A broken file must not be retried by the automatic keep-warm enqueue.

    Only ``done`` rows are revived by default; a terminal failure is a real gap
    the user must retrigger, or every page load would re-run it forever.
    """
    one_shot = JobQueue(q._db_path, max_attempts=1)
    one_shot.enqueue_many("maest", [("broken", {})])
    job = one_shot.claim("maest")[0]
    assert one_shot.fail(job, "decode failed") is False
    assert one_shot.stats("maest").failed == 1

    one_shot.enqueue_many("maest", [("broken", {})], requeue_terminal=True)
    assert one_shot.stats("maest").pending == 0
    assert one_shot.stats("maest").failed == 1


def test_explicit_requeue_revives_failed_jobs(q: JobQueue) -> None:
    """An explicit retrigger (stage / track / force) does get a fresh budget."""
    one_shot = JobQueue(q._db_path, max_attempts=1)
    one_shot.enqueue_many("maest", [("broken", {})])
    one_shot.fail(one_shot.claim("maest")[0], "decode failed")

    one_shot.enqueue_many(
        "maest", [("broken", {})], requeue_terminal=True, requeue_failed=True
    )
    assert one_shot.stats("maest").pending == 1
    assert one_shot.stats("maest").failed == 0


def test_failed_keys_by_kind_groups_permanently_failed(q: JobQueue) -> None:
    one_shot = JobQueue(q._db_path, max_attempts=1)
    _enqueue(one_shot, "maest", 2)
    _enqueue(one_shot, "features", 1)
    one_shot.fail(one_shot.claim("maest")[0], "boom")
    one_shot.fail(one_shot.claim("features")[0], "boom")
    by_kind = one_shot.failed_keys_by_kind()
    assert by_kind["maest"] == {"k0"}
    assert by_kind["features"] == {"k0"}
    assert by_kind.get("structure") is None


def test_stats_by_kind_separates_pipelines(q: JobQueue) -> None:
    _enqueue(q, "maest", 3)
    _enqueue(q, "features", 2)
    by_kind = q.stats_by_kind()
    assert by_kind["maest"].total == 3
    assert by_kind["features"].total == 2


def test_epoch_advances_on_state_change(q: JobQueue) -> None:
    before = q.epoch()
    _enqueue(q, "maest", 1)
    assert q.epoch() > before


# ── stats memo ────────────────────────────────────────────────


def test_stats_memo_avoids_repeated_sql(q: JobQueue) -> None:
    _enqueue(q, "maest", 3)
    counter = [0]
    install_counting_conn(q, counter)

    st = q.stats("maest")
    assert st.total == 3
    n0 = counter[0]
    assert n0 == 1  # one GROUP BY query

    assert q.stats("maest") == st
    assert counter[0] == n0  # memo hit

    by_kind = q.stats_by_kind()
    assert by_kind["maest"].total == 3
    n1 = counter[0]
    assert n1 == n0 + 1

    assert q.stats_by_kind() == by_kind
    assert counter[0] == n1  # memo hit

    failed = q.failed_keys_by_kind()
    assert failed == {}
    n2 = counter[0]
    assert n2 == n1 + 1

    assert q.failed_keys_by_kind() == failed
    assert counter[0] == n2  # memo hit


def test_stats_memo_invalidates_on_state_changes() -> None:
    with tempfile.TemporaryDirectory() as d:
        queue = JobQueue(os.path.join(d, "jobs.db"), lease_seconds=-1.0)
        counter = [0]
        install_counting_conn(queue, counter)

        _enqueue(queue, "maest", 3)
        base = counter[0]
        assert queue.stats("maest").pending == 3
        assert counter[0] == base + 1

        jobs = queue.claim("maest", limit=2)
        base = counter[0]
        assert queue.stats("maest").running == 2
        assert counter[0] == base + 1

        queue.complete(jobs[0])
        base = counter[0]
        st = queue.stats("maest")
        assert st.done == 1 and st.running == 1
        assert counter[0] == base + 1

        queue.fail(jobs[1], "boom", retry=False)
        base = counter[0]
        st = queue.stats("maest")
        assert st.failed == 1 and st.running == 0
        assert counter[0] == base + 1

        last = queue.claim("maest", limit=1)[0]
        base = counter[0]
        assert queue.stats("maest").running == 1
        assert counter[0] == base + 1

        assert queue.reclaim_expired() == 1  # the expired lease on *last*
        base = counter[0]
        st = queue.stats("maest")
        assert st.pending == 1 and st.running == 0
        assert counter[0] == base + 1

        # A reclaimed job's old lease is gone; it must be claimed again before
        # completion is accepted.
        last = queue.claim("maest", limit=1)[0]
        queue.complete(last)  # done: jobs[0] and last
        assert queue.purge_done() == 2
        base = counter[0]
        st = queue.stats("maest")
        assert st.done == 0 and st.failed == 1 and st.pending == 0
        assert counter[0] == base + 1

        # Warm again: consecutive polls stay on the memo.
        assert queue.stats("maest").total == 1
        n = counter[0]
        assert queue.stats("maest").total == 1
        assert counter[0] == n


def test_stats_memo_ttl_serves_stale_then_recomputes(monkeypatch) -> None:
    clock = {"t": 0.0}
    monkeypatch.setattr(
        "backend.jobs.queue.time.monotonic", lambda: clock["t"]
    )

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "jobs.db")
        ours = JobQueue(path)
        _enqueue(ours, "maest", 1)  # k0
        counter = [0]
        install_counting_conn(ours, counter)

        assert ours.stats("maest").pending == 1
        base = counter[0]

        # A second process (fresh instance, its own epoch) writes to the same DB.
        other = JobQueue(path)
        other.enqueue_many("maest", [("other-k0", {"path": "/m/o.mp3"})])

        # Within the TTL the stale memo is served...
        clock["t"] += 0.5
        assert ours.stats("maest").pending == 1
        assert counter[0] == base

        # ...and past it the query runs again and sees the new row.
        clock["t"] += 1.0
        assert ours.stats("maest").pending == 2
        assert counter[0] == base + 1

        # An in-process change invalidates immediately, TTL or not.
        _enqueue(ours, "maest", 2)  # k1 inserts; k0 conflicts
        n = counter[0]
        assert ours.stats("maest").pending == 3
        assert counter[0] == n + 1


def test_stats_memo_survives_lease_renewal(q: JobQueue) -> None:
    """renew() only extends lease_expires — invisible to the memoised stats."""
    _enqueue(q, "maest", 1)
    job = q.claim("maest")[0]
    counter = [0]
    install_counting_conn(q, counter)

    assert q.stats("maest").running == 1
    base = counter[0]

    q.renew([job.id])  # its own UPDATE is counted...
    assert q.stats("maest").running == 1
    # ...but no stats query: the memo is still warm (base + 1, not + 2).
    assert counter[0] == base + 1


def test_stats_memo_results_are_isolated_from_memo(q: JobQueue) -> None:
    one_shot = JobQueue(q._db_path, max_attempts=1)
    _enqueue(one_shot, "maest", 2)
    one_shot.fail(one_shot.claim("maest")[0], "boom")
    counter = [0]
    install_counting_conn(one_shot, counter)

    failed = one_shot.failed_keys_by_kind()
    assert failed["maest"] == {"k0"}
    failed["maest"].add("k1")  # mutate the inner set
    failed["features"] = {"k0"}  # mutate the outer dict

    by_kind = one_shot.stats_by_kind()
    by_kind.pop("maest", None)  # mutate the outer dict

    assert one_shot.failed_keys_by_kind() == {"maest": {"k0"}}
    assert "maest" in one_shot.stats_by_kind()
    assert one_shot.stats_by_kind()["maest"].total == 2


def test_worker_drains_queue_and_records_results() -> None:
    with tempfile.TemporaryDirectory() as d:
        queue = JobQueue(os.path.join(d, "jobs.db"))
        queue.enqueue_many(
            "maest", [(f"k{i}", {"path": f"/m/{i}.mp3"}) for i in range(4)]
        )

        seen: list[str] = []

        def handler(jobs):
            out = {}
            for j in jobs:
                seen.append(j.dedupe_key)
                # Make one job fail permanently to cover both paths.
                if j.dedupe_key == "k2":
                    out[j.id] = JobResult.failure("bad audio", retry=False)
                else:
                    out[j.id] = JobResult.success(excerpts=3)
            return out

        events: list[dict] = []
        worker = JobWorker(
            queue, "maest", handler, batch_size=2, on_event=events.append
        )
        # Drive the loop directly instead of starting a thread — deterministic.
        for _ in range(4):
            worker._tick()

        stats = queue.stats("maest")
        assert stats.done == 3
        assert stats.failed == 1
        assert stats.outstanding == 0
        assert sorted(seen) == ["k0", "k1", "k2", "k3"]
        assert any(e.get("type") == "drained" for e in events)


def test_worker_gate_defers_claiming() -> None:
    with tempfile.TemporaryDirectory() as d:
        queue = JobQueue(os.path.join(d, "jobs.db"))
        queue.enqueue_many("maest", [("a", {"path": "/m/a.mp3"})])

        ready = False
        calls: list[int] = []

        def handler(jobs):
            calls.append(len(jobs))
            return {j.id: JobResult.success() for j in jobs}

        worker = JobWorker(
            queue, "maest", handler, idle_sleep=0.01, gate=lambda: ready
        )
        worker._tick()
        # Model not ready: nothing claimed, job still queued for later.
        assert calls == []
        assert queue.stats("maest").pending == 1

        ready = True
        worker._tick()
        assert calls == [1]
        assert queue.stats("maest").done == 1


def test_terminal_model_failure_fails_gated_jobs() -> None:
    with tempfile.TemporaryDirectory() as d:
        queue = JobQueue(os.path.join(d, "jobs.db"))
        queue.enqueue_many("maest", [("a", {"path": "/m/a.mp3"})])
        calls: list[int] = []

        def handler(jobs):
            calls.append(len(jobs))
            return {j.id: JobResult.success() for j in jobs}

        worker = JobWorker(
            queue,
            "maest",
            handler,
            idle_sleep=0.01,
            gate=lambda: False,
            gate_failure=lambda: "weights missing",
        )
        worker._tick()

        assert calls == []
        stats = queue.stats("maest")
        assert stats.failed == 1
        assert stats.outstanding == 0
        assert "model unavailable: weights missing" in queue.failures("maest")[0]["error"]


def test_handler_exception_fails_whole_batch_without_losing_jobs() -> None:
    with tempfile.TemporaryDirectory() as d:
        queue = JobQueue(os.path.join(d, "jobs.db"), max_attempts=1)
        queue.enqueue_many("maest", [("a", {}), ("b", {})])

        def handler(jobs):
            raise RuntimeError("model exploded")

        worker = JobWorker(queue, "maest", handler, batch_size=2)
        worker._tick()

        stats = queue.stats("maest")
        # Jobs are accounted for, not silently dropped.
        assert stats.failed == 2
        assert stats.total == 2
        assert queue.failures("maest")[0]["error"].startswith("RuntimeError")


def test_worker_pool_skips_reclaim_when_idle(tmp_path) -> None:
    import time as _time

    from backend.jobs import WorkerPool

    calls: list[int] = []

    class FakeQueue:
        def reclaim_expired(self) -> int:
            calls.append(1)
            return 0

    pool = WorkerPool(FakeQueue(), reclaim_interval=0.01)
    queue = JobQueue(os.path.join(str(tmp_path), "jobs.db"))

    def handler(jobs):
        return {j.id: JobResult.success() for j in jobs}

    worker = JobWorker(queue, "scan", handler, idle_sleep=0.01)
    pool.add(worker)
    pool.start_all()
    try:
        _time.sleep(0.1)
        assert not worker.is_busy()
    finally:
        pool.stop_all()
    assert calls == []


def test_worker_pool_reclaims_centrally_while_busy_and_stops_workers(tmp_path) -> None:
    import threading

    from backend.jobs import WorkerPool

    called = threading.Event()
    release = threading.Event()

    class FakeQueue:
        def reclaim_expired(self) -> int:
            called.set()
            return 0

    pool = WorkerPool(FakeQueue(), reclaim_interval=0.01)
    queue = JobQueue(os.path.join(str(tmp_path), "jobs.db"))
    _enqueue(queue, "scan", 1)

    def handler(jobs):
        release.wait(2.0)
        return {j.id: JobResult.success() for j in jobs}

    worker = JobWorker(queue, "scan", handler, idle_sleep=0.01)
    pool.add(worker)
    pool.start_all()
    try:
        assert called.wait(1.0)
        assert worker.is_busy()
        assert worker._thread is not None and worker._thread.is_alive()
    finally:
        release.set()
        pool.stop_all()
    assert worker._thread is not None and not worker._thread.is_alive()
    assert pool._reclaim_thread is None
    # Stop is idempotent.
    pool.stop_all()


def test_worker_stays_busy_for_reclaimer_after_unsettled_batch(q: JobQueue) -> None:
    _enqueue(q, "scan", 1)
    worker = JobWorker(q, "scan", lambda jobs: {}, idle_sleep=0.01)

    def boom(jobs):
        raise RuntimeError("settlement failed")

    worker._run_batch = boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        worker._tick()
    # No handler is active, but a claimed row may still be running in the
    # queue, so is_busy() keeps the pool reclaimer sweeping.
    assert worker._active == 0
    assert worker.is_busy()


def test_worker_does_not_reclaim_leases_on_every_tick(q: JobQueue) -> None:
    calls: list[int] = []
    q.reclaim_expired = lambda: calls.append(1) or 0  # type: ignore[method-assign]
    worker = JobWorker(q, "scan", lambda jobs: {}, idle_sleep=0.01)
    worker._tick()
    assert calls == []


def test_revival_refreshes_payload(q: JobQueue) -> None:
    q.enqueue_many("supervise", [("library", {"folders": ["a"]})])
    q.complete(q.claim("supervise")[0])
    assert q.enqueue_many(
        "supervise", [("library", {"folders": ["b"]})], requeue_terminal=True
    ) == 1
    revived = q.claim("supervise")[0]
    assert revived.payload == {"folders": ["b"]}


def test_prioritize_memo_skips_repeated_transactions(q: JobQueue) -> None:
    _enqueue(q, "maest", 3)
    assert q.prioritize("maest", ["k0", "k1", "k2"], priority=0) == 3
    # Same keys while the queue epoch is unchanged: no write transaction needed.
    assert q.prioritize("maest", ["k2", "k1", "k0"], priority=0) == 0


def test_lost_lease_cannot_clobber_the_new_owner(tmp_path) -> None:
    path = os.path.join(str(tmp_path), "jobs.db")
    a = JobQueue(path, lease_seconds=-1.0)
    b = JobQueue(path)
    a.enqueue_many("maest", [("k", {"path": "/m/k.mp3"})])
    job = a.claim("maest")[0]
    assert a.reclaim_expired() == 1
    job_b = b.claim("maest")[0]

    # A's lease is gone: its completion/renewal/failure must not touch B's row.
    a.complete(job)
    a.renew([job.id])
    assert a.fail(job, "stale") is False
    assert b.stats("maest").running == 1

    b.complete(job_b)
    assert b.stats("maest").done == 1


def test_reclaim_all_running_recovers_fresh_leases(tmp_path) -> None:
    queue = JobQueue(os.path.join(str(tmp_path), "jobs.db"))
    queue.enqueue_many("cluster", [("library", {})])
    queue.claim("cluster")[0]
    assert queue.stats("cluster").running == 1
    assert queue.reclaim_all_running() == 1
    assert queue.stats("cluster").pending == 1


def test_worker_heartbeat_renews_lease_during_long_batch(tmp_path) -> None:
    import threading
    import time

    queue = JobQueue(os.path.join(str(tmp_path), "jobs.db"), lease_seconds=0.2)
    queue.enqueue_many("features", [("k", {"path": "/m/k.mp3"})])
    started = threading.Event()
    release = threading.Event()

    def handler(jobs):
        started.set()
        release.wait(timeout=5.0)
        return {j.id: JobResult.success() for j in jobs}

    worker = JobWorker(queue, "features", handler, idle_sleep=0.005)
    worker.start()
    try:
        assert started.wait(timeout=2.0)
        # Wait past the original lease: the heartbeat must have extended it.
        time.sleep(0.45)
        assert queue.reclaim_expired() == 0
        assert queue.stats("features").running == 1
        release.set()
        deadline = time.time() + 3.0
        while time.time() < deadline and queue.stats("features").done == 0:
            time.sleep(0.02)
        assert queue.stats("features").done == 1
    finally:
        release.set()
        worker.stop()


def test_complete_many_uses_one_connection_and_preserves_semantics() -> None:
    with tempfile.TemporaryDirectory() as d:
        queue = JobQueue(os.path.join(d, "jobs.db"))
        _enqueue(queue, "maest", 3)
        jobs = queue.claim("maest", limit=3)
        queue.note_stage_progress("maest", phase="infer", done=1, total=3)
        opens: list[int] = []
        real_conn = queue._conn

        def counting_conn():
            opens.append(1)
            return real_conn()

        queue._conn = counting_conn
        n = queue.complete_many(
            [(job, {"n": i}, job.path) for i, job in enumerate(jobs)]
        )
        assert n == 3
        assert len(opens) == 1
        assert queue.stats("maest").done == 3
        assert queue.stage_progress("maest") is None
        progress = queue.progress("maest")
        assert progress is not None
        assert progress["path"] == jobs[-1].path
        assert progress["detail"] == {"n": 2}


def test_complete_many_respects_lost_leases(tmp_path) -> None:
    path = os.path.join(str(tmp_path), "jobs.db")
    a = JobQueue(path, lease_seconds=-1.0)
    b = JobQueue(path)
    a.enqueue_many("maest", [("k", {"path": "/m/k.mp3"})])
    job = a.claim("maest")[0]
    assert a.reclaim_expired() == 1
    b.claim("maest")[0]
    assert a.complete_many([(job, None, None)]) == 0
    assert b.stats("maest").running == 1


def test_worker_completes_successful_batch_with_one_bulk_call(tmp_path) -> None:
    queue = JobQueue(str(tmp_path / "jobs.db"))
    queue.enqueue_many(
        "maest", [(f"k{i}", {"path": f"/m/{i}.mp3"}) for i in range(3)]
    )
    calls: list[int] = []
    real_complete_many = queue.complete_many

    def spy(entries):
        calls.append(len(entries))
        return real_complete_many(entries)

    queue.complete_many = spy
    worker = JobWorker(
        queue,
        "maest",
        lambda jobs: {j.id: JobResult.success(n=1) for j in jobs},
        batch_size=3,
        idle_sleep=0.01,
    )
    worker._tick()
    assert calls == [3]
    assert queue.stats("maest").done == 3


def _record_statements(queue: JobQueue) -> list[str]:
    """Record every SQL statement a queue issues through its connections."""
    statements: list[str] = []
    real_conn = queue._conn

    class _Recording:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

        def execute(self, sql, params=()):
            statements.append(sql.strip().upper())
            return self._inner._conn.execute(sql, params)

        def __getattr__(self, name):
            return getattr(self._inner._conn, name)

    queue._conn = lambda: _Recording(real_conn())
    return statements


def test_empty_claim_skips_the_write_transaction(q: JobQueue) -> None:
    """An idle worker poll must not take SQLite's write lock."""
    statements = _record_statements(q)

    assert q.claim("maest", limit=2) == []
    assert any(s.startswith("SELECT 1 FROM JOBS") for s in statements)
    assert not any(s.startswith("BEGIN IMMEDIATE") for s in statements)

    # With pending work the claim still opens the IMMEDIATE transaction.
    _enqueue(q, "maest", 1)
    statements.clear()
    claimed = q.claim("maest", limit=1)
    assert len(claimed) == 1
    assert any(s.startswith("BEGIN IMMEDIATE") for s in statements)


def test_idle_reclaim_skips_the_write_transaction(q: JobQueue) -> None:
    """A reclaimer tick with no expired lease must not take SQLite's write lock."""
    statements = _record_statements(q)

    # Nothing running at all.
    assert q.reclaim_expired() == 0
    assert any(s.startswith("SELECT 1 FROM JOBS") for s in statements)
    assert not any(s.startswith("BEGIN IMMEDIATE") for s in statements)

    # Running with a live lease is also idle for the reclaimer.
    _enqueue(q, "maest", 1)
    q.claim("maest", limit=1)
    statements.clear()
    assert q.reclaim_expired() == 0
    assert any(s.startswith("SELECT 1 FROM JOBS") for s in statements)
    assert not any(s.startswith("BEGIN IMMEDIATE") for s in statements)

    # With an actual expired lease the reclaim still opens the IMMEDIATE tx.
    expired = JobQueue(q._db_path, lease_seconds=-1.0)
    expired.enqueue_many("maest", [("expired-k", {"path": "/m/e.mp3"})])
    expired.claim("maest", limit=1)
    expired_statements = _record_statements(expired)
    assert expired.reclaim_expired() == 1
    assert any(s.startswith("BEGIN IMMEDIATE") for s in expired_statements)


def test_noop_maintenance_calls_skip_the_write_transaction(q: JobQueue) -> None:
    """Retry/purge/drop with nothing to do must not take SQLite's write lock."""
    statements = _record_statements(q)

    for call in (
        lambda: q.retry_failed(),
        lambda: q.retry_failed("maest"),
        lambda: q.purge_done(),
        lambda: q.purge_done("maest", older_than=60.0),
        lambda: q.drop_kind("maest"),
    ):
        statements.clear()
        assert call() == 0
        assert any(s.startswith("SELECT 1 FROM JOBS") for s in statements)
        assert not any(s.startswith("BEGIN IMMEDIATE") for s in statements)

    # With matching rows each call still opens the IMMEDIATE transaction and mutates.
    one_shot = JobQueue(q._db_path, max_attempts=1)
    one_shot.enqueue_many("maest", [("a", {}), ("b", {})])
    one_shot.fail(one_shot.claim("maest")[0], "boom")
    one_shot.complete(one_shot.claim("maest")[0])

    statements = _record_statements(one_shot)
    assert one_shot.retry_failed("maest") == 1
    assert any(s.startswith("BEGIN IMMEDIATE") for s in statements)
    assert one_shot.stats("maest").pending == 1

    statements.clear()
    assert one_shot.purge_done("maest") == 1
    assert any(s.startswith("BEGIN IMMEDIATE") for s in statements)
    assert one_shot.stats("maest").done == 0

    statements.clear()
    assert one_shot.drop_kind("maest") == 1
    assert any(s.startswith("BEGIN IMMEDIATE") for s in statements)
    assert one_shot.stats("maest").total == 0


def test_worker_default_idle_sleep_is_raised(q: JobQueue) -> None:
    from backend.jobs.worker import DEFAULT_IDLE_SLEEP

    assert DEFAULT_IDLE_SLEEP >= 2.0
    worker = JobWorker(q, "scan", lambda jobs: {})
    assert worker._idle_sleep == DEFAULT_IDLE_SLEEP
