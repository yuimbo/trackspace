"""Durable SQLite-backed job queue: leases, retries, resumability.

Design constraints that shaped this module:

* **Crash-safe.** State lives in SQLite, not in a Python dict. A server killed
  mid-batch resumes exactly where it stopped — ``running`` jobs whose lease has
  expired are reclaimed as ``pending`` by :meth:`JobQueue.reclaim_expired`.
* **Idempotent enqueue.** ``(kind, dedupe_key)`` is UNIQUE, so re-enqueuing the
  same unit of work while it is pending/running is a no-op instead of a
  duplicate. This is what makes "rescan on every filesystem event" safe.
* **Leases, not locks.** A worker claims a job for ``lease_seconds``; if it dies
  the lease lapses and another worker picks the job up. No global "running"
  flag can get stuck ``True`` after a crash.
* **Counts are SQL, not counters.** ``stats()`` aggregates the table, so the
  numbers the UI shows cannot drift away from reality.

Terminal states are ``done`` and ``failed``; ``failed`` is reached only after
``max_attempts`` attempts so transient decode/model errors self-heal.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from backend.sqlite_conn import ClosingConnection

log = logging.getLogger(__name__)

PENDING = "pending"
RUNNING = "running"
DONE = "done"
FAILED = "failed"

#: States a job can be reset from when the caller wants a forced re-run.
RESETTABLE = (DONE, FAILED)

DEFAULT_LEASE_SECONDS = 300.0
DEFAULT_MAX_ATTEMPTS = 3

#: Stats are memoised keyed on the in-process epoch; a second process mutating
#: the same DB would not bump it, so results also expire after this many seconds
#: (PRAGMA data_version is per-connection, so there is no cheap SQLite signal).
_STATS_MEMO_TTL = 1.0


@dataclass(frozen=True)
class Job:
    """One unit of work claimed from the queue."""

    id: int
    kind: str
    dedupe_key: str
    payload: dict[str, Any]
    attempts: int
    priority: int

    @property
    def path(self) -> str | None:
        """Convenience accessor — most Trackspace jobs are per-track."""
        p = self.payload.get("path")
        return p if isinstance(p, str) else None


@dataclass(frozen=True)
class QueueStats:
    """Aggregate snapshot of one job kind (or the whole queue)."""

    pending: int = 0
    running: int = 0
    done: int = 0
    failed: int = 0

    @property
    def total(self) -> int:
        return self.pending + self.running + self.done + self.failed

    @property
    def finished(self) -> int:
        """Jobs that will not be retried — the numerator for progress bars."""
        return self.done + self.failed

    @property
    def outstanding(self) -> int:
        return self.pending + self.running

    def as_dict(self) -> dict[str, int]:
        return {
            "pending": self.pending,
            "running": self.running,
            "done": self.done,
            "failed": self.failed,
            "total": self.total,
            "finished": self.finished,
            "outstanding": self.outstanding,
        }


@dataclass
class _Progress:
    """Last-completed breadcrumb per kind, for human-facing status text."""

    path: str | None = None
    ok: bool | None = None
    detail: dict[str, Any] = field(default_factory=dict)
    at: float = 0.0


@dataclass
class _StageProgress:
    """In-flight phase of a singleton stage (supervise/cluster).

    Per-track kinds get their granularity from job rows; a library-wide singleton is
    one row, so its handlers report named phases (``leiden 3/6``, ``epoch 4/10``)
    through :meth:`JobQueue.note_stage_progress` instead.
    """

    phase: str
    done: int = 0
    total: int = 0
    at: float = 0.0


class JobQueue:
    """Durable work queue backed by one SQLite table.

    Thread-safe. All mutating statements run inside ``IMMEDIATE`` transactions
    so two workers can never claim the same job.
    """

    def __init__(
        self,
        db_path: str,
        *,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ) -> None:
        self._db_path = db_path
        self._lease_seconds = float(lease_seconds)
        self._max_attempts = int(max_attempts)
        self._lock = threading.RLock()
        self._worker_id = f"{os.getpid()}:{uuid.uuid4().hex[:8]}"
        #: Bumps on every state transition so status caches can invalidate.
        self._epoch = 0
        #: ``stats()`` / ``stats_by_kind()`` / ``failed_keys_by_kind()`` memo:
        #: key → (epoch, monotonic time, result). See ``_STATS_MEMO_TTL``.
        self._stats_memo: dict[tuple, tuple[int, float, object]] = {}
        self._progress: dict[str, _Progress] = {}
        self._stage: dict[str, _StageProgress] = {}
        self._prioritize_memo: dict[tuple[str, int], tuple[int, frozenset[str]]] = {}
        self._init_db()

    # ── plumbing ──────────────────────────────────────────────

    def _conn(self) -> ClosingConnection:
        conn = sqlite3.connect(self._db_path, check_same_thread=False, timeout=30.0)
        # WAL persists in the DB header (set once in _init_db); re-running the
        # pragma per connection is an unnecessary header write.
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=30000")
        return ClosingConnection(conn)

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind         TEXT    NOT NULL,
                    dedupe_key   TEXT    NOT NULL,
                    payload      TEXT    NOT NULL DEFAULT '{}',
                    state        TEXT    NOT NULL DEFAULT 'pending',
                    priority     INTEGER NOT NULL DEFAULT 100,
                    attempts     INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    lease_owner  TEXT,
                    lease_expires REAL,
                    last_error   TEXT,
                    created_at   REAL    NOT NULL,
                    updated_at   REAL    NOT NULL,
                    UNIQUE (kind, dedupe_key)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_claim "
                "ON jobs (kind, state, priority, id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_lease ON jobs (state, lease_expires)"
            )

    def _bump_epoch(self) -> None:
        with self._lock:
            self._epoch += 1

    def epoch(self) -> int:
        """Monotonic counter; changes whenever any job changes state."""
        with self._lock:
            return self._epoch

    @property
    def lease_seconds(self) -> float:
        """Lease length used by :meth:`claim` (workers heartbeat at a fraction)."""
        return self._lease_seconds

    def _stats_memoized(self, key: tuple, compute: Any) -> Any:
        """Return *compute()*'s result, memoised per queue epoch.

        The epoch only advances for this process's own state changes; another
        process claiming/completing jobs on the same DB would not bump it, so
        ``_STATS_MEMO_TTL`` caps that staleness. The epoch is read before
        *compute()* runs, so a concurrent change only makes the stored entry
        stale-keyed, never wrong.
        """
        with self._lock:
            epoch = self._epoch
            now = time.monotonic()
            hit = self._stats_memo.get(key)
            if hit is not None and hit[0] == epoch and now - hit[1] < _STATS_MEMO_TTL:
                return hit[2]
        result = compute()
        with self._lock:
            self._stats_memo[key] = (epoch, time.monotonic(), result)
        return result

    # ── enqueue ───────────────────────────────────────────────

    def enqueue_many(
        self,
        kind: str,
        items: Iterable[tuple[str, dict[str, Any]]],
        *,
        priority: int = 100,
        max_attempts: int | None = None,
        requeue_terminal: bool = False,
        requeue_failed: bool = False,
    ) -> int:
        """Insert ``(dedupe_key, payload)`` pairs; return the number newly queued.

        Existing *pending* or *running* rows are left untouched — the work is
        already scheduled. Rows in a terminal state are revived when
        *requeue_terminal* is set (used by "force re-analyse"), which also
        resets ``attempts`` so a previously exhausted job gets a clean budget.

        *requeue_failed* additionally revives ``failed`` rows. Leave it off for
        automatic keep-warm enqueues and the version-purge backfill: a genuinely
        broken file would otherwise be retried on every enqueue, forever, and its
        permanent failure would keep reading as outstanding work. Explicit user
        retriggers (a stage, a track, or force) set it.
        """
        now = time.time()
        attempts_cap = self._max_attempts if max_attempts is None else int(max_attempts)
        items = list(items)
        rows = [
            (kind, key, json.dumps(payload or {}), priority, attempts_cap, now, now)
            for key, payload in items
        ]
        if not rows:
            return 0
        payload_by_key = {key: payload for _kind, key, payload, *_rest in rows}
        keys = [key for _kind, key, *_rest in rows]

        inserted = 0
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.executemany(
                """
                INSERT INTO jobs
                    (kind, dedupe_key, payload, priority, max_attempts, created_at, updated_at)
                VALUES (?,?,?,?,?,?,?)
                ON CONFLICT (kind, dedupe_key) DO NOTHING
                """,
                rows,
            )
            inserted = cur.rowcount or 0

            if requeue_terminal:
                states = ("done", "failed") if requeue_failed else ("done",)
                revived = self._reset_keys(
                    conn, kind, keys, payload_by_key, now, priority, attempts_cap, states
                )
                inserted += revived

        if inserted:
            self._bump_epoch()
        return inserted

    def _reset_keys(
        self,
        conn: sqlite3.Connection,
        kind: str,
        keys: Sequence[str],
        payload_by_key: dict[str, str],
        now: float,
        priority: int,
        attempts_cap: int,
        states: Sequence[str],
    ) -> int:
        """Move terminal rows back to pending with the new payload.

        Caller holds the transaction. Reviving refreshes ``payload`` too: a
        singleton row (e.g. ``supervise`` with a folder selection) that completed
        previously must run with the newly requested arguments, not the stale ones.
        """
        if not states:
            return 0
        state_placeholders = ",".join("?" for _ in states)
        total = 0
        for chunk_start in range(0, len(keys), 500):
            chunk = list(keys[chunk_start : chunk_start + 500])
            placeholders = ",".join("?" for _ in chunk)
            terminal = [
                r[0]
                for r in conn.execute(
                    f"SELECT dedupe_key FROM jobs WHERE kind=? AND dedupe_key IN ({placeholders}) "
                    f"AND state IN ({state_placeholders})",
                    [kind, *chunk, *states],
                ).fetchall()
            ]
            if not terminal:
                continue
            cur = conn.executemany(
                f"""
                UPDATE jobs
                   SET state='pending', attempts=0, last_error=NULL,
                       lease_owner=NULL, lease_expires=NULL,
                       priority=?, max_attempts=?, payload=?, updated_at=?
                 WHERE kind=? AND dedupe_key=? AND state IN ({state_placeholders})
                """,
                [
                    (
                        priority,
                        attempts_cap,
                        payload_by_key.get(key, "{}"),
                        now,
                        kind,
                        key,
                        *states,
                    )
                    for key in terminal
                ],
            )
            total += cur.rowcount or 0
        return total

    def prioritize(self, kind: str, dedupe_keys: Sequence[str], *, priority: int = 0) -> int:
        """Raise priority of still-pending jobs (lower number runs first).

        Used so tracks currently visible on screen are analysed first without
        disturbing queue membership.
        """
        if not dedupe_keys:
            return 0
        wanted = frozenset(str(k) for k in dedupe_keys)
        memo_key = (kind, int(priority))
        with self._lock:
            hit = self._prioritize_memo.get(memo_key)
            if hit is not None and hit[0] == self._epoch and hit[1] == wanted:
                return 0
        now = time.time()
        changed = 0
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for chunk_start in range(0, len(dedupe_keys), 500):
                chunk = list(dedupe_keys[chunk_start : chunk_start + 500])
                placeholders = ",".join("?" for _ in chunk)
                cur = conn.execute(
                    f"""
                    UPDATE jobs SET priority=?, updated_at=?
                     WHERE kind=? AND state='pending' AND priority > ?
                       AND dedupe_key IN ({placeholders})
                    """,
                    [priority, now, kind, priority, *chunk],
                )
                changed += cur.rowcount or 0
        if changed:
            self._bump_epoch()
        with self._lock:
            # Remember the set while the epoch is unchanged so a repeated
            # priority request (e.g. every poll) skips the write transaction;
            # any enqueue/claim advances the epoch and clears this naturally.
            if len(self._prioritize_memo) > 32:
                self._prioritize_memo.clear()
            self._prioritize_memo[memo_key] = (self._epoch, wanted)
        return changed

    @staticmethod
    def _has_rows(conn: sqlite3.Connection, where: str, params: Sequence[Any]) -> bool:
        """Read-only existence check used to skip no-op write transactions."""
        return (
            conn.execute(
                f"SELECT 1 FROM jobs WHERE {where} LIMIT 1",
                params,
            ).fetchone()
            is not None
        )

    # ── claim / complete ──────────────────────────────────────

    def claim(self, kind: str, limit: int = 1) -> list[Job]:
        """Atomically lease up to *limit* pending jobs of *kind*."""
        if limit <= 0:
            return []
        now = time.time()
        expires = now + self._lease_seconds
        claimed: list[Job] = []

        with self._conn() as conn:
            # Cheap read pre-check before taking the write lock. Idle workers
            # poll claim() on their idle timeout; without this every idle tick
            # issued BEGIN IMMEDIATE and contended with active writers.
            if not self._has_rows(conn, "kind=? AND state='pending'", (kind,)):
                return []
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                """
                SELECT id, kind, dedupe_key, payload, attempts, priority
                  FROM jobs
                 WHERE kind=? AND state='pending'
                 ORDER BY priority ASC, id ASC
                 LIMIT ?
                """,
                (kind, limit),
            ).fetchall()
            if rows:
                ids = [r[0] for r in rows]
                placeholders = ",".join("?" for _ in ids)
                conn.execute(
                    f"""
                    UPDATE jobs
                       SET state='running', attempts=attempts+1,
                           lease_owner=?, lease_expires=?, updated_at=?
                     WHERE id IN ({placeholders})
                    """,
                    [self._worker_id, expires, now, *ids],
                )
                for r in rows:
                    try:
                        payload = json.loads(r[3])
                    except (TypeError, ValueError):
                        payload = {}
                    claimed.append(
                        Job(
                            id=r[0],
                            kind=r[1],
                            dedupe_key=r[2],
                            payload=payload if isinstance(payload, dict) else {},
                            attempts=r[4] + 1,
                            priority=r[5],
                        )
                    )
        if claimed:
            self._bump_epoch()
        return claimed

    def renew(self, job_ids: Sequence[int]) -> None:
        """Extend leases we still own; a lost lease is left untouched."""
        if not job_ids:
            return
        now = time.time()
        placeholders = ",".join("?" for _ in job_ids)
        with self._conn() as conn:
            conn.execute(
                f"UPDATE jobs SET lease_expires=?, updated_at=? "
                f"WHERE id IN ({placeholders}) AND state='running' AND lease_owner=?",
                [now + self._lease_seconds, now, *job_ids, self._worker_id],
            )

    def complete(
        self,
        job: Job | int,
        *,
        detail: dict[str, Any] | None = None,
        path: str | None = None,
    ) -> None:
        """Mark a job done, only if this queue still owns the running lease.

        If the lease was reclaimed and claimed by another worker, our result is
        stale and must not clobber the new owner's row.
        """
        self.complete_many([(job, detail, path)])

    def complete_many(
        self,
        entries: Sequence[
            tuple[Job | int, dict[str, Any] | None, str | None]
        ],
    ) -> int:
        """Complete several jobs in one SQLite connection/transaction.

        Each entry is ``(job, detail, path)``. Rows whose lease this queue no
        longer owns are left untouched (and logged) exactly like :meth:`complete`.
        Returns the number actually marked done. Progress notes, stage-progress
        clearing and the epoch bump happen once after the transaction commits.
        """
        if not entries:
            return 0
        now = time.time()
        completed: list[tuple[Job | int, dict[str, Any] | None, str | None]] = []
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for job, detail, path in entries:
                job_id = job.id if isinstance(job, Job) else int(job)
                cur = conn.execute(
                    "UPDATE jobs SET state='done', lease_owner=NULL, lease_expires=NULL, "
                    "last_error=NULL, updated_at=? "
                    "WHERE id=? AND state='running' AND lease_owner=?",
                    (now, job_id, self._worker_id),
                )
                if cur.rowcount:
                    completed.append((job, detail, path))
                else:
                    log.warning(
                        "JobQueue: discarding completion for job %s (lease lost)", job_id
                    )
        for job, detail, path in completed:
            if isinstance(job, Job):
                self._note_progress(
                    job.kind,
                    path=path or job.path,
                    ok=True,
                    detail=detail or {},
                )
                self.clear_stage_progress(job.kind)
        if completed:
            self._bump_epoch()
        return len(completed)

    def fail(
        self,
        job: Job,
        error: str,
        *,
        detail: dict[str, Any] | None = None,
        retry: bool = True,
    ) -> bool:
        """Record a failure. Returns ``True`` if the job will be retried.

        A job goes to ``failed`` once its attempts reach ``max_attempts`` (or
        immediately when *retry* is ``False``, for errors that cannot heal —
        e.g. a file that no longer exists). Like :meth:`complete`, a row whose
        lease this queue no longer owns is left untouched.
        """
        now = time.time()
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT attempts, max_attempts FROM jobs "
                "WHERE id=? AND state='running' AND lease_owner=?",
                (job.id, self._worker_id),
            ).fetchone()
            if row is None:
                log.warning("JobQueue: discarding failure for job %s (lease lost)", job.id)
                return False
            attempts, cap = row[0], row[1]
            will_retry = bool(retry) and attempts < cap
            conn.execute(
                "UPDATE jobs SET state=?, lease_owner=NULL, lease_expires=NULL, "
                "last_error=?, updated_at=? WHERE id=? AND lease_owner=?",
                (PENDING if will_retry else FAILED, error[:2000], now, job.id, self._worker_id),
            )
        self._note_progress(
            job.kind, path=job.path, ok=False, detail={**(detail or {}), "error": error}
        )
        self.clear_stage_progress(job.kind)
        self._bump_epoch()
        return will_retry

    def reclaim_expired(self) -> int:
        """Return timed-out ``running`` jobs to ``pending``.

        Called at startup (recovering from a crash) and periodically by the
        worker loop (recovering from a wedged task).
        """
        now = time.time()
        with self._conn() as conn:
            # Cheap read pre-check before taking the write lock. The shared
            # reclaimer calls this every timer tick; without this an idle
            # server issued BEGIN IMMEDIATE on every tick and contended with
            # active writers. The UPDATE's WHERE below still re-checks under
            # the lock, so expiry remains atomic.
            if not self._has_rows(
                conn,
                "state='running' AND lease_expires IS NOT NULL AND lease_expires < ?",
                (now,),
            ):
                return 0
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                """
                UPDATE jobs
                   SET state=CASE WHEN attempts >= max_attempts THEN 'failed' ELSE 'pending' END,
                       lease_owner=NULL, lease_expires=NULL,
                       last_error=COALESCE(last_error, 'lease expired'),
                       updated_at=?
                 WHERE state='running' AND lease_expires IS NOT NULL AND lease_expires < ?
                """,
                (now, now),
            )
            n = cur.rowcount or 0
        if n:
            log.info("JobQueue: reclaimed %d expired job(s)", n)
            self._bump_epoch()
        return n

    def reclaim_all_running(self) -> int:
        """Return every ``running`` job to ``pending`` (startup crash recovery).

        The server runs one process against ``jobs.db`` (``use_reloader=False``),
        so any ``running`` row at startup belongs to a dead process — even when
        its lease has not expired yet. Waiting up to ``lease_seconds`` for
        recovery delays resuming work for no reason.
        """
        now = time.time()
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                """
                UPDATE jobs
                   SET state=CASE WHEN attempts >= max_attempts THEN 'failed' ELSE 'pending' END,
                       lease_owner=NULL, lease_expires=NULL,
                       last_error=COALESCE(last_error, 'interrupted by restart'),
                       updated_at=?
                 WHERE state='running'
                """,
                (now,),
            )
            n = cur.rowcount or 0
        if n:
            log.info("JobQueue: reclaimed %d interrupted job(s) at startup", n)
            self._bump_epoch()
        return n

    # ── introspection ─────────────────────────────────────────

    def stats(self, kind: str | None = None) -> QueueStats:
        def compute() -> QueueStats:
            try:
                with self._conn() as conn:
                    if kind is None:
                        rows = conn.execute(
                            "SELECT state, COUNT(*) FROM jobs GROUP BY state"
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT state, COUNT(*) FROM jobs WHERE kind=? GROUP BY state",
                            (kind,),
                        ).fetchall()
            except Exception:
                return QueueStats()
            counts = {state: int(n) for state, n in rows}
            return QueueStats(
                pending=counts.get(PENDING, 0),
                running=counts.get(RUNNING, 0),
                done=counts.get(DONE, 0),
                failed=counts.get(FAILED, 0),
            )

        return self._stats_memoized(("stats", kind), compute)

    def stats_by_kind(self) -> dict[str, QueueStats]:
        def compute() -> dict[str, QueueStats]:
            try:
                with self._conn() as conn:
                    rows = conn.execute(
                        "SELECT kind, state, COUNT(*) FROM jobs GROUP BY kind, state"
                    ).fetchall()
            except Exception:
                return {}
            acc: dict[str, dict[str, int]] = {}
            for kind, state, n in rows:
                acc.setdefault(kind, {})[state] = int(n)
            return {
                kind: QueueStats(
                    pending=c.get(PENDING, 0),
                    running=c.get(RUNNING, 0),
                    done=c.get(DONE, 0),
                    failed=c.get(FAILED, 0),
                )
                for kind, c in acc.items()
            }

        # Copy the outer dict; the QueueStats values are frozen.
        return dict(self._stats_memoized(("by_kind",), compute))

    def failures(self, kind: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """Recent permanently-failed jobs, for surfacing in the UI."""
        try:
            with self._conn() as conn:
                if kind is None:
                    rows = conn.execute(
                        "SELECT kind, dedupe_key, attempts, last_error, updated_at "
                        "FROM jobs WHERE state='failed' ORDER BY updated_at DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT kind, dedupe_key, attempts, last_error, updated_at "
                        "FROM jobs WHERE state='failed' AND kind=? "
                        "ORDER BY updated_at DESC LIMIT ?",
                        (kind, limit),
                    ).fetchall()
        except Exception:
            return []
        return [
            {
                "kind": r[0],
                "key": r[1],
                "attempts": r[2],
                "error": r[3],
                "at": r[4],
            }
            for r in rows
        ]

    def failed_keys_by_kind(self) -> dict[str, set[str]]:
        """Dedupe keys of permanently-failed jobs, grouped by kind.

        Coverage uses this to keep terminal failures out of the *pending* counts: a
        job that exhausted its retries will not run again without an explicit
        retrigger, so it is not outstanding work.
        """
        def compute() -> dict[str, set[str]]:
            try:
                with self._conn() as conn:
                    rows = conn.execute(
                        "SELECT kind, dedupe_key FROM jobs WHERE state='failed'"
                    ).fetchall()
            except Exception:
                return {}
            out: dict[str, set[str]] = {}
            for kind, key in rows:
                out.setdefault(kind, set()).add(key)
            return out

        # Copy the outer dict and each inner set: callers may mutate either.
        return {
            kind: set(keys)
            for kind, keys in self._stats_memoized(("failed_keys",), compute).items()
        }

    def _note_progress(
        self, kind: str, *, path: str | None, ok: bool, detail: dict[str, Any]
    ) -> None:
        with self._lock:
            self._progress[kind] = _Progress(
                path=path, ok=ok, detail=detail, at=time.time()
            )

    def progress(self, kind: str) -> dict[str, Any] | None:
        with self._lock:
            p = self._progress.get(kind)
        if p is None:
            return None
        return {"path": p.path, "ok": p.ok, "detail": p.detail, "at": p.at}

    # ── in-flight phase of singleton stages ────────────────────

    def note_stage_progress(
        self, kind: str, *, phase: str, done: int = 0, total: int = 0
    ) -> None:
        """Record the phase a singleton stage (supervise/cluster) is currently in."""
        with self._lock:
            self._stage[kind] = _StageProgress(
                phase=phase, done=int(done), total=int(total), at=time.time()
            )

    def stage_progress(self, kind: str) -> dict[str, Any] | None:
        with self._lock:
            s = self._stage.get(kind)
        if s is None:
            return None
        return {"phase": s.phase, "done": s.done, "total": s.total, "at": s.at}

    def clear_stage_progress(self, kind: str) -> None:
        with self._lock:
            self._stage.pop(kind, None)

    # ── maintenance ───────────────────────────────────────────

    def retry_failed(self, kind: str | None = None) -> int:
        """Reset ``failed`` jobs to ``pending`` with a fresh attempt budget."""
        now = time.time()
        where = "state='failed'" if kind is None else "state='failed' AND kind=?"
        params: tuple[Any, ...] = () if kind is None else (kind,)
        with self._conn() as conn:
            # Repeated UI retry clicks with nothing failed must stay read-only.
            if not self._has_rows(conn, where, params):
                return 0
            conn.execute("BEGIN IMMEDIATE")
            if kind is None:
                cur = conn.execute(
                    "UPDATE jobs SET state='pending', attempts=0, last_error=NULL, "
                    "updated_at=? WHERE state='failed'",
                    (now,),
                )
            else:
                cur = conn.execute(
                    "UPDATE jobs SET state='pending', attempts=0, last_error=NULL, "
                    "updated_at=? WHERE state='failed' AND kind=?",
                    (now, kind),
                )
            n = cur.rowcount or 0
        if n:
            self._bump_epoch()
        return n

    def purge_done(self, kind: str | None = None, older_than: float = 0.0) -> int:
        """Delete completed rows. Keeps the table small over long sessions."""
        cutoff = time.time() - max(0.0, older_than)
        where = "state='done' AND updated_at < ?"
        params: list[Any] = [cutoff]
        if kind is not None:
            where += " AND kind=?"
            params.append(kind)
        with self._conn() as conn:
            if not self._has_rows(conn, where, params):
                return 0
            conn.execute("BEGIN IMMEDIATE")
            if kind is None:
                cur = conn.execute(
                    "DELETE FROM jobs WHERE state='done' AND updated_at < ?", (cutoff,)
                )
            else:
                cur = conn.execute(
                    "DELETE FROM jobs WHERE state='done' AND kind=? AND updated_at < ?",
                    (kind, cutoff),
                )
            n = cur.rowcount or 0
        if n:
            self._bump_epoch()
        return n

    def drop_kind(self, kind: str) -> int:
        """Remove every job of one kind (e.g. after a version bump)."""
        with self._conn() as conn:
            if not self._has_rows(conn, "kind=?", (kind,)):
                return 0
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute("DELETE FROM jobs WHERE kind=?", (kind,))
            n = cur.rowcount or 0
        if n:
            self._bump_epoch()
        return n
