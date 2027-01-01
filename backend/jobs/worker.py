"""Background worker that drains one :class:`~backend.jobs.queue.JobQueue` kind.

One worker thread per job *kind*, so a slow GPU stage (MAEST) never blocks a
cheap CPU stage (tag scan). The worker owns the whole lifecycle:

    claim(batch) → handler(jobs) → complete()/fail() → publish event

Handlers receive a *list* of jobs so GPU stages can batch (MAEST/CLAP want
batched inference), and report per-job outcomes back. A handler that raises is
treated as "every job in the batch failed" — the queue's retry budget then
decides whether they come back.

The loop is idle-cheap: when the queue is empty it sleeps on a
:class:`threading.Event` that ``wake()`` sets, so newly enqueued work starts
immediately without polling latency.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from backend.services.library_context import LEGACY_LIBRARY_ID

from .queue import Job, JobQueue

log = logging.getLogger(__name__)

#: ``handler(jobs) -> {job_id: JobResult}``
JobHandler = Callable[[Sequence[Job]], "dict[int, JobResult]"]

#: Fallback idle wake interval. Enqueues call ``wake()`` immediately; this is
#: only the safety timeout for cross-process changes and gate flips, so it can
#: be long enough not to poll SQLite every second.
DEFAULT_IDLE_SLEEP = 5.0


@dataclass
class JobResult:
    """Outcome of one job as reported by a handler."""

    ok: bool
    detail: dict[str, Any] | None = None
    error: str | None = None
    #: ``False`` for permanent errors (missing file, unsupported codec) so the
    #: queue stops retrying immediately instead of burning the attempt budget.
    retry: bool = True

    @classmethod
    def success(cls, **detail: Any) -> JobResult:
        return cls(ok=True, detail=detail or None)

    @classmethod
    def failure(cls, error: str, *, retry: bool = True, **detail: Any) -> JobResult:
        return cls(ok=False, error=error, detail=detail or None, retry=retry)


class JobWorker:
    """Drains jobs of one *kind* on a daemon thread."""

    def __init__(
        self,
        queue: JobQueue,
        kind: str,
        handler: JobHandler,
        *,
        batch_size: int = 1,
        idle_sleep: float = DEFAULT_IDLE_SLEEP,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        gate: Callable[[], bool] | None = None,
        gate_failure: Callable[[], str | None] | None = None,
    ) -> None:
        self._q = queue
        self._kind = kind
        self._handler = handler
        self._batch_size = max(1, int(batch_size))
        self._idle_sleep = float(idle_sleep)
        self._on_event = on_event
        #: Optional readiness predicate — worker idles until it returns True
        #: (used to wait for ML models to finish loading).
        self._gate = gate
        #: Optional terminal-failure probe paired with *gate*: returns an error
        #: string when loading failed permanently, so gated jobs fail instead of
        #: waiting forever.
        self._gate_failure = gate_failure

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._active = 0
        #: Sticky flag set when a batch raised while settling, so claimed rows
        #: may still be ``running`` in the queue even though the handler is no
        #: longer active. Keeps the pool reclaimer enabled for this process.
        self._may_have_orphans = False
        self._lock = threading.Lock()
        #: Library ids seen on jobs since the last drained event. The drain
        #: handler uses them to enqueue per-library follow-up work (clustering,
        #: layouts) instead of assuming the single legacy library.
        self._touched_libraries: set[str] = set()

    @property
    def kind(self) -> str:
        return self._kind

    def is_busy(self) -> bool:
        with self._lock:
            return self._active > 0 or self._may_have_orphans

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name=f"trackspace-worker-{self._kind}"
        )
        self._thread.start()
        log.info("JobWorker[%s]: started", self._kind)

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def join(self, timeout: float = 5.0) -> None:
        """Wait for the worker thread to exit after :meth:`stop`."""
        thread = self._thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=timeout)

    def wake(self) -> None:
        """Signal that new work was enqueued."""
        self._wake.set()

    def _emit(self, event: dict[str, Any]) -> None:
        if self._on_event is None:
            return
        try:
            self._on_event({"kind": self._kind, **event})
        except Exception:
            log.exception("JobWorker[%s]: event publish failed", self._kind)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception:
                log.exception("JobWorker[%s]: unexpected loop error", self._kind)
                time.sleep(self._idle_sleep)

    def _emit_drained(self, stats: Any) -> None:
        libraries = sorted(self._touched_libraries)
        self._touched_libraries.clear()
        self._emit(
            {
                "type": "drained",
                "libraries": libraries,
                **stats.as_dict(),
            }
        )

    def _fail_gated(self, error: str) -> None:
        jobs = self._q.claim(self._kind, limit=self._batch_size)
        if not jobs:
            return
        msg = f"model unavailable: {error}"
        for job in jobs:
            self._q.fail(job, msg, retry=False)
            self._emit(
                {
                    "type": "progress",
                    "path": job.path,
                    "key": job.dedupe_key,
                    "ok": False,
                    "error": msg,
                    "will_retry": False,
                    "attempts": job.attempts,
                }
            )
        stats = self._q.stats(self._kind)
        self._emit({"type": "stats", **stats.as_dict()})
        if stats.outstanding == 0:
            self._emit_drained(stats)

    def _tick(self) -> None:
        if self._gate is not None and not self._gate():
            err = self._gate_failure() if self._gate_failure is not None else None
            if err:
                self._fail_gated(err)
                return
            self._wake.wait(timeout=self._idle_sleep)
            self._wake.clear()
            return

        jobs = self._q.claim(self._kind, limit=self._batch_size)
        if not jobs:
            # Sleep until woken by an enqueue or the idle timeout elapses.
            self._wake.wait(timeout=self._idle_sleep)
            self._wake.clear()
            return

        with self._lock:
            self._active = len(jobs)
        try:
            self._run_batch(jobs)
        except BaseException:
            with self._lock:
                self._may_have_orphans = True
            raise
        finally:
            with self._lock:
                self._active = 0

    def _run_batch(self, jobs: list[Job]) -> None:
        # Heartbeat the lease *while* the handler runs. A long singleton (a
        # library-wide cluster/train) or a slow batch must not have its lease
        # expire and be reclaimed underneath the worker. Renewing after the
        # handler returned, as the previous code did, could not prevent that.
        stop_heartbeat = threading.Event()
        job_ids = [j.id for j in jobs]
        lease = float(getattr(self._q, "lease_seconds", 300.0))
        interval = max(0.05, min(DEFAULT_HEARTBEAT_SECONDS, lease / 3.0))

        def _heartbeat() -> None:
            while not stop_heartbeat.wait(interval):
                try:
                    self._q.renew(job_ids)
                except Exception:
                    log.debug("JobWorker[%s]: lease heartbeat failed", self._kind, exc_info=True)

        heartbeat = threading.Thread(
            target=_heartbeat, daemon=True, name=f"trackspace-heartbeat-{self._kind}"
        )
        heartbeat.start()
        try:
            results = self._handler(jobs) or {}
        except Exception as e:
            log.exception("JobWorker[%s]: handler raised", self._kind)
            results = {
                j.id: JobResult.failure(f"{type(e).__name__}: {e}") for j in jobs
            }
        finally:
            stop_heartbeat.set()
            heartbeat.join(timeout=1.0)

        for job in jobs:
            lib = job.payload.get("library") if isinstance(job.payload, dict) else None
            if not (isinstance(lib, str) and lib):
                lib = LEGACY_LIBRARY_ID
            self._touched_libraries.add(lib)

        succeeded: list[tuple[Job, dict[str, Any] | None, str | None]] = []
        progress_events: list[dict[str, Any]] = []
        for job in jobs:
            res = results.get(job.id)
            if res is None:
                res = JobResult.failure("handler returned no result for job")

            if res.ok:
                succeeded.append((job, res.detail, job.path))
                progress_events.append(
                    {
                        "type": "progress",
                        "path": job.path,
                        "key": job.dedupe_key,
                        "ok": True,
                        **(res.detail or {}),
                    }
                )
            else:
                will_retry = self._q.fail(
                    job, res.error or "unknown error", detail=res.detail, retry=res.retry
                )
                progress_events.append(
                    {
                        "type": "progress",
                        "path": job.path,
                        "key": job.dedupe_key,
                        "ok": False,
                        "error": res.error,
                        "will_retry": will_retry,
                        "attempts": job.attempts,
                        **(res.detail or {}),
                    }
                )
        if succeeded:
            self._q.complete_many(succeeded)
        for event in progress_events:
            self._emit(event)

        stats = self._q.stats(self._kind)
        self._emit({"type": "stats", **stats.as_dict()})
        if stats.outstanding == 0:
            self._emit_drained(stats)


#: Upper bound on the lease-heartbeat interval. The actual interval is
#: ``min(this, lease_seconds / 3)`` so a short lease in tests/prod still renews
#: with margin, and a slow batch is never reclaimed underneath us.
DEFAULT_HEARTBEAT_SECONDS = 30.0


class WorkerPool:
    """Owns the worker threads for every job kind in the process."""

    def __init__(
        self,
        queue: JobQueue | None = None,
        *,
        reclaim_interval: float = 60.0,
    ) -> None:
        self._workers: dict[str, JobWorker] = {}
        self._queue = queue
        self._reclaim_interval = float(reclaim_interval)
        self._reclaim_stop = threading.Event()
        self._reclaim_thread: threading.Thread | None = None

    def add(self, worker: JobWorker) -> JobWorker:
        self._workers[worker.kind] = worker
        return worker

    def get(self, kind: str) -> JobWorker | None:
        return self._workers.get(kind)

    def _reclaim_loop(self) -> None:
        # One shared reclaimer instead of every worker racing its own timer.
        # Only tick while a local worker is busy (or failed to settle a batch):
        # one server owns jobs.db (use_reloader=False, child process pools never
        # touch the queue), startup already ran reclaim_all_running(), so an
        # idle pool owns no running rows and even the read-only pre-check in
        # reclaim_expired() is unnecessary.
        while not self._reclaim_stop.is_set():
            if self._queue is not None and self.any_busy():
                try:
                    self._queue.reclaim_expired()
                except Exception:
                    log.exception("WorkerPool: expired-lease reclaim failed")
            if self._reclaim_stop.wait(self._reclaim_interval):
                break

    def start_all(self) -> None:
        for w in self._workers.values():
            w.start()
        if (
            self._queue is not None
            and (self._reclaim_thread is None or not self._reclaim_thread.is_alive())
        ):
            self._reclaim_stop.clear()
            self._reclaim_thread = threading.Thread(
                target=self._reclaim_loop,
                daemon=True,
                name="trackspace-reclaimer",
            )
            self._reclaim_thread.start()

    def stop_all(self) -> None:
        for w in self._workers.values():
            w.stop()
        self._reclaim_stop.set()
        reclaimer = self._reclaim_thread
        if reclaimer is not None and reclaimer.is_alive():
            reclaimer.join(timeout=5.0)
        self._reclaim_thread = None
        for w in self._workers.values():
            w.join()

    def wake(self, kind: str | None = None) -> None:
        if kind is None:
            for w in self._workers.values():
                w.wake()
        elif kind in self._workers:
            self._workers[kind].wake()

    def any_busy(self) -> bool:
        return any(w.is_busy() for w in self._workers.values())

    def kinds(self) -> list[str]:
        return sorted(self._workers)
