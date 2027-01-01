"""Binds job kinds to compute stages and owns the cached clustering result.

This is the seam between :mod:`backend.jobs` (generic durable queue) and
:mod:`backend.embeddings` (the models). Each ``_handle_*`` function is a
:data:`~backend.jobs.worker.JobHandler`: it receives a batch of claimed jobs and
returns one :class:`~backend.jobs.worker.JobResult` per job id.

Handler contract worth remembering when adding a stage:

* **Never raise for a single bad track.** Return ``JobResult.failure(...)`` so
  the rest of the batch still commits and the queue owns the retry decision.
* **Use ``retry=False`` for permanent errors** (missing file, no fingerprint) so
  a dead track does not consume three attempts and three model runs.
* **Batch at the GPU boundary only.** MAEST batches inference across tracks;
  the CPU stages stay per-track so one slow decode cannot stall a whole batch.
"""

from __future__ import annotations

import atexit
import logging
import os
import shutil
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import as_completed
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from backend.embeddings import clustering as clustering_mod
from backend.embeddings import structure as structure_mod
from backend.embeddings import supervised as supervised_mod
from backend.embeddings.clustering import ClusterResult, ProgressFn
from backend.embeddings.layout import (
    features_recipe_token,
    normalize_feature_recipe,
)
from backend.embeddings.mert_layers import MERT_LAYER_BLOCKS, MERT_LAYER_SOURCES
from backend.embeddings.source_normalization import resolve_source_transforms
from backend.embeddings.projection_config import (
    DEFAULT_PROJECTION_METHOD,
    FROZEN_SOURCE_WEIGHTS,
    GENRE_FULL_LENS,
    SUPERVISED_INPUT_SOURCES,
    SUPERVISED_INPUT_WEIGHTS,
    recipe_for,
)
from backend.jobs import (
    Job,
    JobQueue,
    JobResult,
    KIND_CLAP,
    KIND_CLUSTER,
    KIND_FEATURES,
    KIND_INGEST,
    KIND_LAYOUT,
    KIND_MAEST,
    KIND_MERT,
    KIND_SCAN,
    KIND_STRUCTURE,
    KIND_SUPERVISED,
)
from backend.services import features_worker
from backend.services.library_context import (
    LEGACY_LIBRARY_ID,
    current_library_id,
    library_context,
)
from backend.services.search_index import track_set_token
from backend.tuning import FROZEN_FEATURES_BLEND

log = logging.getLogger(__name__)


class _SupervisedPredictionsCache:
    """Single-entry payload cache for :func:`supervised_predictions`.

    The payload is a pure function of the head's run id, the library-root filter,
    the whole-library track set (path + fingerprint token) and the feature-cache
    write epoch, so those form the key and any change replaces the entry rather
    than scanning the library and decoding every ``supervised`` row again.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: tuple[Any, ...] | None = None
        self._payload: dict[str, Any] | None = None

    def get(self, key: tuple[Any, ...]) -> dict[str, Any] | None:
        with self._lock:
            if self._key != key or self._payload is None:
                return None
            payload = self._payload
        return {
            "available": payload["available"],
            "assignments": dict(payload["assignments"]),
            "matched": list(payload["matched"]),
        }

    def put(self, key: tuple[Any, ...], payload: dict[str, Any]) -> None:
        with self._lock:
            self._key = key
            self._payload = {
                "available": payload["available"],
                "assignments": dict(payload["assignments"]),
                "matched": list(payload["matched"]),
            }


@dataclass
class AnalysisDeps:
    """Everything the handlers need, injected so they stay testable."""

    feature_cache: Any
    track_cache: Any
    cached_read_all: Callable[[str], dict[str, Any]]
    resolve_virtual_path: Callable[[str], str]
    virtual_from_abs: Callable[[str], str]
    list_mp3s: Callable[[str, bool], list[str]]
    maest_mod: Any
    rhythm_mod: Any
    audio_features_mod: Any
    maest_version: int
    rhythm_version: int
    features_version: int
    clap_mod: Any = None
    clap_version: int = 0
    #: Coarse track-structure (intro/drop/break) cache version.
    structure_version: int = 0
    #: False when the server was started with ``--no-clap`` — the AllMusicCaps stage is
    #: then never enqueued, so a disabled server cannot accumulate pending jobs
    #: behind a model that will never load.
    clap_enabled: bool = True
    #: Root of the runtime ``data/`` dir — where the supervised head lives.
    data_dir: str = ""
    #: Optional per-library data-dir resolver (library id → dir). When wired,
    #: the supervised head of each library lives in its own directory instead
    #: of the single legacy ``data_dir``.
    data_dir_for: Callable[[str], str] | None = None
    emit_decode_warning: Callable[[str, str], None] | None = None
    #: Version of the ``maest_layer7`` cache column. It is produced by the same
    #: MAEST forward and purged with the MAEST family on a checkpoint change, but
    #: carries its own version integer.
    maest_layer7_version: int = 0
    #: Independent MERT encoder + its cache version. Always wired in production
    #: (the module is import-safe); ``mert_enabled`` — not this reference — gates
    #: whether the stage is enqueued and a worker registered.
    mert_mod: Any = None
    mert_version: int = 0
    #: Whether the ``genre_full`` layer-7 block is active. When False the MAEST
    #: handler behaves as before (embedding/logits/excerpts only); when True it
    #: also requires and caches the layer-7 vector.
    layer7_enabled: bool = False
    #: Whether the MERT stage is wired (genre_full AND not ``--no-mert``). When
    #: False the MERT kind is never enqueued, so a disabled server cannot pile up
    #: jobs behind a model that will never load.
    mert_enabled: bool = False
    #: Last predicted-folder payload and the key that produced it.
    predictions_cache: Any = field(default_factory=_SupervisedPredictionsCache)


def _deps_data_dir(deps: AnalysisDeps) -> str:
    """Data dir for the current library (legacy dir for the admin library)."""
    resolver = getattr(deps, "data_dir_for", None)
    if callable(resolver):
        try:
            return resolver(current_library_id()) or getattr(deps, "data_dir", "")
        except Exception:
            return getattr(deps, "data_dir", "")
    return getattr(deps, "data_dir", "")


def supervised_run_id(deps: AnalysisDeps) -> int:
    """Installed head's run id for the current library (0 when none exists)."""
    return supervised_mod.current_run_id(_deps_data_dir(deps))


class ClusterStore:
    """Holds the most recent :class:`ClusterResult` plus a path→cluster index.

    Kept in memory rather than SQLite: a full re-cluster of the real library
    takes a few seconds, so persistence would buy little and add an
    invalidation problem. The revision guards staleness.

    The store also owns the *requested* source weights (``None`` = frozen
    defaults). Weights are a setting, not a per-job argument, because re-clusters are
    also triggered automatically when an analysis stage drains; a per-job payload
    would let those automatic runs silently revert to the defaults.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._result: ClusterResult | None = None
        self._computed_at: float = 0.0
        self._weights: dict[str, float] | None = None
        self._feature_mask: np.ndarray | None = None
        self._features_blend: float | None = None

    def set(self, result: ClusterResult | None) -> None:
        with self._lock:
            self._result = result
            self._computed_at = time.time()

    def get(self) -> ClusterResult | None:
        with self._lock:
            return self._result

    def revision(self) -> str | None:
        with self._lock:
            return self._result.revision if self._result else None

    def computed_at(self) -> float:
        with self._lock:
            return self._computed_at

    def set_weights(self, weights: dict[str, float] | None) -> None:
        """Set the requested source weights (``None`` restores the defaults)."""
        with self._lock:
            self._weights = dict(weights) if weights else None

    def weights(self) -> dict[str, float] | None:
        with self._lock:
            return dict(self._weights) if self._weights else None

    def set_feature_recipe(
        self,
        feature_mask: np.ndarray | None = None,
        features_blend: float | None = None,
    ) -> None:
        """Set the requested audio-feature recipe (both ``None`` restores defaults).

        Stored like *weights* so automatic re-clusters keep the same effective
        ``features`` block as the map request that tuned it.
        """
        with self._lock:
            if feature_mask is None and features_blend is None:
                self._feature_mask = None
                self._features_blend = None
                return
            mask, blend = normalize_feature_recipe(
                feature_mask,
                FROZEN_FEATURES_BLEND
                if features_blend is None
                else float(features_blend),
            )
            self._feature_mask = mask
            self._features_blend = blend

    def feature_recipe(self) -> tuple[np.ndarray, float] | None:
        """Requested ``(mask, blend)``, or ``None`` for the frozen defaults."""
        with self._lock:
            if self._feature_mask is None or self._features_blend is None:
                return None
            return self._feature_mask.copy(), float(self._features_blend)

    def requested_features(self) -> dict[str, Any] | None:
        recipe = self.feature_recipe()
        if recipe is None:
            return None
        mask, blend = recipe
        return {
            "blend": float(blend),
            "mask": [float(v) for v in mask],
            "token": features_recipe_token(mask, blend),
        }

    def assignments_for(self, resolution: float) -> dict[str, int]:
        """path → cluster id at the nearest available resolution."""
        with self._lock:
            res = self._result
        if res is None:
            return {}
        level = res.level(resolution)
        if level is None:
            return {}
        return {p: int(level.labels[i]) for i, p in enumerate(res.paths)}

    def summary(self) -> dict[str, Any]:
        requested = self.weights()
        requested_features = self.requested_features()
        with self._lock:
            res = self._result
            at = self._computed_at
        if res is None:
            return {
                "available": False,
                "requested_weights": requested,
                "requested_features": requested_features,
            }
        return {
            "available": True,
            "computed_at": at,
            "requested_weights": requested,
            "requested_features": requested_features,
            **res.as_dict(),
        }


class LibraryClusterStores:
    """Map of library id → :class:`ClusterStore`.

    The HTTP routes and helpers were written against a single store and call
    ``get/set/revision/weights/summary`` without a library argument; this facade
    keeps those signatures and resolves the store from the current
    :mod:`library_context` (legacy library outside any request/job). Background
    handlers pin the library via :func:`library_context` too, so every access
    for one request/job hits the same store.
    """

    def __init__(self) -> None:
        self._stores: dict[str, ClusterStore] = {}
        self._lock = threading.RLock()

    def for_library(self, library_id: str | None) -> ClusterStore:
        lib = library_id or LEGACY_LIBRARY_ID
        with self._lock:
            store = self._stores.get(lib)
            if store is None:
                store = ClusterStore()
                self._stores[lib] = store
            return store

    def _current(self) -> ClusterStore:
        return self.for_library(current_library_id())

    def set(self, result: Any) -> None:
        self._current().set(result)

    def get(self) -> Any:
        return self._current().get()

    def revision(self) -> str | None:
        return self._current().revision()

    def computed_at(self) -> float:
        return self._current().computed_at()

    def set_weights(self, weights: dict[str, float] | None) -> None:
        self._current().set_weights(weights)

    def weights(self) -> dict[str, float] | None:
        return self._current().weights()

    def set_feature_recipe(
        self,
        feature_mask: np.ndarray | None = None,
        features_blend: float | None = None,
    ) -> None:
        self._current().set_feature_recipe(feature_mask, features_blend)

    def feature_recipe(self) -> tuple[np.ndarray, float] | None:
        return self._current().feature_recipe()

    def requested_features(self) -> dict[str, Any] | None:
        return self._current().requested_features()

    def assignments_for(self, resolution: float) -> dict[str, int]:
        return self._current().assignments_for(resolution)

    def summary(self) -> dict[str, Any]:
        return self._current().summary()


# ──────────────────────────────────────────────────────────────
# Handlers
# ──────────────────────────────────────────────────────────────


def _cache_put_many(fc: Any, entries: Sequence[tuple[str, str, Any, int]]) -> None:
    """Batch cache write with a per-row fallback for test stubs."""
    if not entries:
        return
    fn = getattr(fc, "put_many", None)
    if callable(fn):
        fn(entries)
        return
    for source, fp, vec, version in entries:
        fc.put(source, fp, vec, version=version)


def _resolve_candidates(
    deps: AnalysisDeps,
    jobs: Sequence[Job],
    out: dict[int, JobResult],
) -> list[tuple[Job, str, str]]:
    """Resolve each job's path to ``(job, abs_path, fingerprint)``.

    Permanent per-job failures are written into *out* so every handler reports
    them consistently.
    """
    candidates: list[tuple[Job, str, str]] = []
    for job in jobs:
        vpath = job.path
        if not vpath:
            out[job.id] = JobResult.failure("job payload has no path", retry=False)
            continue
        fp, abs_path = _fingerprint_for(deps, vpath)
        if abs_path is None:
            out[job.id] = JobResult.failure("file not found", retry=False)
            continue
        if not fp:
            out[job.id] = JobResult.failure("no fingerprint (is fpcalc installed?)")
            continue
        candidates.append((job, abs_path, fp))
    return candidates


def _group_by_fingerprint(
    targets: Sequence[tuple[Job, str, str]]
) -> dict[str, tuple[str, list[Job]]]:
    """Merge same-fingerprint jobs so identical audio is analysed once per batch."""
    grouped: dict[str, tuple[str, list[Job]]] = {}
    for job, abs_path, fp in targets:
        entry = grouped.get(fp)
        if entry is None:
            grouped[fp] = (abs_path, [job])
        else:
            entry[1].append(job)
    return grouped


def _fingerprint_for(deps: AnalysisDeps, virtual_path: str) -> tuple[str | None, str | None]:
    """(fingerprint, abs_path) for a virtual path, or (None, None) if unusable."""
    try:
        abs_path = deps.resolve_virtual_path(virtual_path)
    except Exception as e:
        log.debug("resolve failed for %s: %s", virtual_path, e)
        return None, None
    if not abs_path or not os.path.isfile(abs_path):
        return None, None
    try:
        info = deps.cached_read_all(abs_path)
    except Exception as e:
        log.debug("read failed for %s: %s", abs_path, e)
        return None, abs_path
    fp = info.get("fingerprint")
    return (fp if isinstance(fp, str) and fp else None), abs_path


def make_scan_handler(deps: AnalysisDeps) -> Callable[[Sequence[Job]], dict[int, JobResult]]:
    """Read ID3 metadata + compute the Chromaprint fingerprint for each track.

    ``fpcalc`` subprocesses release the GIL and are already capped by
    ``fingerprint.fpcalc_slots()``; the thread pool is sized to those slots so a
    claimed batch exercises them instead of fingerprinting serially.
    """

    def _scan_one(job: Job) -> JobResult:
        vpath = job.path
        if not vpath:
            return JobResult.failure("job payload has no path", retry=False)
        try:
            abs_path = deps.resolve_virtual_path(vpath)
        except Exception as e:
            return JobResult.failure(f"unresolvable path: {e}", retry=False)
        if not abs_path or not os.path.isfile(abs_path):
            return JobResult.failure("file not found", retry=False)
        try:
            info = deps.cached_read_all(abs_path)
        except Exception as e:
            return JobResult.failure(f"{type(e).__name__}: {e}")
        return JobResult.success(
            fingerprint=bool(info.get("fingerprint")),
            title=(info.get("title") or "").strip() or None,
        )

    def handle(jobs: Sequence[Job]) -> dict[int, JobResult]:
        out: dict[int, JobResult] = {}
        if len(jobs) <= 1:
            for job in jobs:
                out[job.id] = _scan_one(job)
            return out
        from concurrent.futures import ThreadPoolExecutor

        from backend import fingerprint

        workers = min(len(jobs), fingerprint.fpcalc_slots())
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="scan") as pool:
            futures = {pool.submit(_scan_one, job): job for job in jobs}
            for fut in as_completed(futures):
                job = futures[fut]
                try:
                    out[job.id] = fut.result()
                except Exception as e:  # noqa: BLE001 — reported per job
                    out[job.id] = JobResult.failure(f"{type(e).__name__}: {e}")
        return out

    return handle


def make_features_handler(
    deps: AnalysisDeps,
    *,
    pool_size: int = 1,
    pool_factory: Callable[[int], Any] | None = None,
    compute_fn: Callable[..., dict[str, Any]] | None = None,
) -> Callable[[Sequence[Job]], dict[int, JobResult]]:
    """Classical 6-D descriptors + the 14-D rhythm vector, both cached by fingerprint.

    madmom's BLSTM forward pass is GIL-bound, so a *thread* pool cannot run this
    stage in parallel — more features threads are slower, not faster (measured 0.8 s
    at 1 thread vs 10.5 s at 4 for one track). With ``pool_size > 1`` the
    per-track decode+compute runs in a **process** pool instead, which scales
    near-linearly; the parent keeps the cache writes and the warning relay.

    ``pool_factory`` / ``compute_fn`` exist so tests can inject fakes without
    spawning real processes.
    """

    def _compute_in_process(
        abs_path: str, *, want_features: bool, want_rhythm: bool
    ) -> dict[str, Any]:
        """Serial fallback using the injected modules (also what tests fake)."""
        out: dict[str, Any] = {
            "features": None, "rhythm": None, "warnings": {}, "error": None,
        }
        if (
            want_features
            and want_rhythm
            and hasattr(deps.rhythm_mod, "load_rhythm_audio_excerpt_with_meta")
            and hasattr(deps.audio_features_mod, "extract_audio_features_from_audio")
        ):
            return features_worker.compute_track_features_with_modules(
                abs_path,
                audio_mod=deps.audio_features_mod,
                rhythm_mod=deps.rhythm_mod,
            )
        try:
            if want_features:
                warns: dict[str, str] = {}
                out["features"] = deps.audio_features_mod.generate_audio_features_batch(
                    [abs_path], decode_warnings=warns
                ).get(abs_path)
                out["warnings"].update(warns)
            if want_rhythm:
                warns = {}
                out["rhythm"] = deps.rhythm_mod.generate_rhythm_features_batch(
                    [abs_path], decode_warnings=warns
                ).get(abs_path)
                out["warnings"].update(warns)
        except Exception as e:  # noqa: BLE001 — reported per job, never raised
            out["error"] = f"{type(e).__name__}: {e}"
        return out

    compute = compute_fn or (
        features_worker.compute_track_features
        if pool_size > 1
        else _compute_in_process
    )

    executor: Any = None
    executor_lock = threading.Lock()

    def _get_executor() -> Any:
        nonlocal executor
        if pool_size <= 1:
            return None
        with executor_lock:
            if executor is None:
                executor = (pool_factory or _default_pool_factory)(pool_size)
            return executor

    def _reset_executor() -> None:
        """Drop a broken pool so the next batch rebuilds it."""
        nonlocal executor
        with executor_lock:
            if executor is not None:
                try:
                    executor.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    log.debug("features pool shutdown failed", exc_info=True)
                executor = None

    def _store(
        job: Job,
        abs_path: str,
        fp: str,
        want_features: bool,
        want_rhythm: bool,
        res: dict[str, Any],
    ) -> JobResult:
        if res.get("error"):
            return JobResult.failure(str(res["error"]))
        produced: list[str] = []
        failed: list[str] = []
        entries: list[tuple[str, str, Any, int]] = []
        if want_features:
            vec = res.get("features")
            if vec is not None:
                entries.append(("features", fp, vec, deps.features_version))
                produced.append("features")
            else:
                failed.append("features")
        if want_rhythm:
            vec = res.get("rhythm")
            if vec is not None:
                entries.append(("rhythm", fp, vec, deps.rhythm_version))
                produced.append("rhythm")
            else:
                failed.append("rhythm")
        _cache_put_many(deps.feature_cache, entries)
        _relay_warnings(deps, res.get("warnings") or {})
        if failed and not produced:
            return JobResult.failure(
                f"extraction failed: {', '.join(failed)}", sources=failed
            )
        return JobResult.success(sources=produced, partial=failed or None)

    def handle(jobs: Sequence[Job]) -> dict[int, JobResult]:
        out: dict[int, JobResult] = {}
        candidates = _resolve_candidates(deps, jobs, out)
        if not candidates:
            return out
        fps = list(dict.fromkeys(fp for _, _, fp in candidates))
        presence = _presence_sets(
            deps.feature_cache,
            {
                "features": deps.features_version,
                "rhythm": deps.rhythm_version,
            },
            fps,
        )
        have_features = presence.get("features", set())
        have_rhythm = presence.get("rhythm", set())
        # fp -> (abs_path, want_features, want_rhythm, jobs[])
        grouped: dict[str, tuple[str, bool, bool, list[Job]]] = {}
        for job, abs_path, fp in candidates:
            want_features = fp not in have_features
            want_rhythm = fp not in have_rhythm
            if not want_features and not want_rhythm:
                out[job.id] = JobResult.success(cached=True)
                continue
            entry = grouped.get(fp)
            if entry is None:
                grouped[fp] = (abs_path, want_features, want_rhythm, [job])
            else:
                entry[3].append(job)

        if not grouped:
            return out
        targets = [
            (abs_path, wf, wr, fp, group_jobs)
            for fp, (abs_path, wf, wr, group_jobs) in grouped.items()
        ]

        def _assign(group_jobs: Sequence[Job], res: JobResult) -> None:
            for j in group_jobs:
                out[j.id] = res

        executor = _get_executor()
        if executor is None:
            for abs_path, wf, wr, fp, group_jobs in targets:
                try:
                    res = compute(
                        abs_path, want_features=wf, want_rhythm=wr
                    )
                except Exception as e:  # noqa: BLE001 — reported per track
                    res = {"error": f"{type(e).__name__}: {e}"}
                _assign(
                    group_jobs,
                    _store(group_jobs[0], abs_path, fp, wf, wr, res or {}),
                )
            return out

        # Submit every unique track, then store each as soon as its future
        # completes. One slow track no longer holds back the cache writes of the
        # rest of the batch, and a single worker crash fails only its own group
        # (the pool is rebuilt for the next batch).
        futures: dict[Any, tuple[str, bool, bool, str, list[Job]]] = {}
        submit_failed = False
        for target in targets:
            abs_path, wf, wr, _fp, group_jobs = target
            try:
                fut = executor.submit(compute, abs_path, want_features=wf, want_rhythm=wr)
            except Exception as e:  # noqa: BLE001 — pool is broken; fail this group
                submit_failed = True
                _assign(
                    group_jobs,
                    JobResult.failure(f"features worker pool failed: {e}"),
                )
                continue
            futures[fut] = target

        pool_failed = submit_failed
        for fut in as_completed(futures):
            abs_path, wf, wr, fp, group_jobs = futures[fut]
            try:
                res = fut.result()
            except Exception as e:  # noqa: BLE001 — fail only this track
                pool_failed = True
                log.warning("features worker failed for %s: %s", abs_path, e)
                _assign(
                    group_jobs,
                    JobResult.failure(f"{type(e).__name__}: {e}"),
                )
                continue
            _assign(
                group_jobs,
                _store(group_jobs[0], abs_path, fp, wf, wr, res or {}),
            )

        if pool_failed:
            _reset_executor()
        return out

    return handle


def _default_pool_factory(pool_size: int) -> Any:
    """A spawn-based process pool, warmed once per child.

    ``spawn`` (not ``fork``) is required: the parent is multi-threaded (Flask,
    workers, watchdog) and forking it would hand children locks held by other
    threads. ``warm`` builds each child's madmom processors on start, so the first
    track in a child does not pay the model-load cost.
    """
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    executor = ProcessPoolExecutor(
        max_workers=pool_size,
        mp_context=mp.get_context("spawn"),
        initializer=features_worker.warm,
    )
    atexit.register(executor.shutdown, wait=False, cancel_futures=True)
    return executor


def _default_thread_pool_factory(pool_size: int) -> Any:
    """A plain thread pool.

    Structure detection decodes with ``soundfile``, whose reads release the GIL, so
    threads scale (measured ~2.1x at 4 workers) without a spawned child re-importing
    the whole backend for a few hundred milliseconds of work per track.
    """
    from concurrent.futures import ThreadPoolExecutor

    executor = ThreadPoolExecutor(max_workers=pool_size, thread_name_prefix="structure")
    atexit.register(executor.shutdown, wait=False, cancel_futures=True)
    return executor


def make_structure_handler(
    deps: AnalysisDeps,
    *,
    pool_size: int = 1,
    executor_factory: Callable[[int], Any] | None = None,
    compute_fn: Callable[[str], dict[str, Any]] | None = None,
) -> Callable[[Sequence[Job]], dict[int, JobResult]]:
    """Intro / drop / break timestamps from a whole-track loudness envelope.

    One source, one per-track job. Decode dominates the cost and its reads release
    the GIL, so the per-track work runs in a **thread** pool (no spawned child pays
    the backend re-import the ``features`` process pool does). ``compute_fn`` /
    ``executor_factory`` exist so tests can inject fakes.
    """

    compute = compute_fn or structure_mod.compute_structure

    executor: Any = None
    executor_lock = threading.Lock()

    def _get_executor() -> Any:
        nonlocal executor
        if pool_size <= 1:
            return None
        with executor_lock:
            if executor is None:
                executor = (executor_factory or _default_thread_pool_factory)(pool_size)
            return executor

    def _reset_executor() -> None:
        """Drop a broken pool so the next batch rebuilds it."""
        nonlocal executor
        with executor_lock:
            if executor is not None:
                try:
                    executor.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    log.debug("structure pool shutdown failed", exc_info=True)
                executor = None

    def handle(jobs: Sequence[Job]) -> dict[int, JobResult]:
        out: dict[int, JobResult] = {}
        candidates = _resolve_candidates(deps, jobs, out)
        if not candidates:
            return out
        fps = list(dict.fromkeys(fp for _, _, fp in candidates))
        presence = _presence_sets(
            deps.feature_cache,
            {"structure": deps.structure_version},
            fps,
        )
        have = presence.get("structure", set())
        grouped: dict[str, tuple[str, list[Job]]] = {}
        for job, abs_path, fp in candidates:
            if fp in have:
                out[job.id] = JobResult.success(cached=True)
                continue
            entry = grouped.get(fp)
            if entry is None:
                grouped[fp] = (abs_path, [job])
            else:
                entry[1].append(job)

        if not grouped:
            return out

        def _store_group(
            fp: str, group_jobs: list[Job], res: dict[str, Any]
        ) -> None:
            if res.get("error"):
                result = JobResult.failure(str(res["error"]))
            else:
                blob = res.get("structure")
                if blob is None:
                    result = JobResult.failure("structure produced no result")
                else:
                    try:
                        deps.feature_cache.put(
                            "structure", fp, blob, version=deps.structure_version
                        )
                        result = JobResult.success()
                    except Exception as e:
                        result = JobResult.failure(f"cache write failed: {e}")
            for job in group_jobs:
                out[job.id] = result

        executor = _get_executor()
        if executor is None:
            for fp, (abs_path, group_jobs) in grouped.items():
                try:
                    res = compute(abs_path)
                except Exception as e:  # noqa: BLE001 — reported per group
                    res = {"error": f"{type(e).__name__}: {e}"}
                _store_group(fp, group_jobs, res or {})
            return out

        futures: dict[Any, tuple[str, str, list[Job]]] = {}
        pool_failed = False
        for fp, (abs_path, group_jobs) in grouped.items():
            try:
                fut = executor.submit(compute, abs_path)
            except Exception as e:  # noqa: BLE001
                pool_failed = True
                result = JobResult.failure(f"structure worker pool failed: {e}")
                for job in group_jobs:
                    out[job.id] = result
                continue
            futures[fut] = (fp, abs_path, group_jobs)
        for fut in as_completed(futures):
            fp, abs_path, group_jobs = futures[fut]
            try:
                res = fut.result()
            except Exception as e:  # noqa: BLE001 — fail only this group
                pool_failed = True
                log.warning("structure worker failed for %s: %s", abs_path, e)
                result = JobResult.failure(f"{type(e).__name__}: {e}")
                for job in group_jobs:
                    out[job.id] = result
                continue
            _store_group(fp, group_jobs, res or {})
        if pool_failed:
            _reset_executor()
        return out

    return handle


def make_maest_handler(
    deps: AnalysisDeps, *, batch_size: int = 4
) -> Callable[[Sequence[Job]], dict[int, JobResult]]:
    """MAEST embedding + 519 style logits (+ opt-in layer-7), batched."""

    def handle(jobs: Sequence[Job]) -> dict[int, JobResult]:
        out: dict[int, JobResult] = {}
        candidates = _resolve_candidates(deps, jobs, out)
        if not candidates:
            return out
        fps = list(dict.fromkeys(fp for _, _, fp in candidates))
        versions = {
            "maest": deps.maest_version,
            "maest_excerpts": deps.maest_version,
            "maest_excerpts_logits": deps.maest_version,
        }
        if deps.layer7_enabled:
            versions["maest_layer7"] = deps.maest_layer7_version
            versions["maest_excerpts_layer7"] = deps.maest_layer7_version
        presence = _presence_sets(deps.feature_cache, versions, fps)
        have_maest = presence.get("maest", set())
        have_excerpts = presence.get("maest_excerpts", set())
        have_excerpt_logits = presence.get("maest_excerpts_logits", set())
        have_layer7 = presence.get("maest_layer7", set())
        have_layer7_excerpts = presence.get("maest_excerpts_layer7", set())

        def _cached(fp: str) -> bool:
            return (
                fp in have_maest
                and fp in have_excerpts
                and fp in have_excerpt_logits
                and (
                    not deps.layer7_enabled
                    or (fp in have_layer7 and fp in have_layer7_excerpts)
                )
            )

        grouped: dict[str, tuple[str, list[Job]]] = {}
        for job, abs_path, fp in candidates:
            if _cached(fp):
                out[job.id] = JobResult.success(cached=True)
                continue
            entry = grouped.get(fp)
            if entry is None:
                grouped[fp] = (abs_path, [job])
            else:
                entry[1].append(job)

        if not grouped:
            return out

        if not deps.maest_mod.is_model_ready():
            deps.maest_mod.load_model()
        if not deps.maest_mod.is_model_ready():
            err = deps.maest_mod.load_error() or "MAEST model unavailable"
            for _, group_jobs in grouped.values():
                for job in group_jobs:
                    out[job.id] = JobResult.failure(err)
            return out

        warns: dict[str, str] = {}

        def _warn(path: str, message: str) -> None:
            warns[path] = message

        results = deps.maest_mod.analyze_batch(
            [abs_path for abs_path, _ in grouped.values()],
            on_decode_warning=_warn,
            max_batch=max(1, batch_size * 3),
            capture_layer7=deps.layer7_enabled,
        )
        _relay_warnings(deps, warns)

        def _assign(group_jobs: Sequence[Job], result: JobResult) -> None:
            for job in group_jobs:
                out[job.id] = result

        for fp, (abs_path, group_jobs) in grouped.items():
            analysis = results.get(abs_path)
            if analysis is None:
                _assign(group_jobs, JobResult.failure("MAEST produced no embedding"))
                continue
            # A successful result always carries layer-7 (the hook raises rather
            # than degrades); if it is somehow absent, requeue the same job.
            if deps.layer7_enabled and (
                analysis.layer7 is None or analysis.excerpt_layer7 is None
            ):
                _assign(
                    group_jobs, JobResult.failure("MAEST produced no layer-7 vector")
                )
                continue
            try:
                deps.feature_cache.put_maest(
                    fp,
                    analysis.embedding,
                    analysis.logits,
                    excerpts=analysis.excerpt_embeddings,
                    version=deps.maest_version,
                    layer7=(
                        analysis.layer7 if deps.layer7_enabled else None
                    ),
                    layer7_version=deps.maest_layer7_version,
                    excerpt_logits=analysis.excerpt_logits,
                    excerpt_layer7=(
                        analysis.excerpt_layer7 if deps.layer7_enabled else None
                    ),
                )
            except Exception as e:
                _assign(group_jobs, JobResult.failure(f"cache write failed: {e}"))
                continue
            _assign(
                group_jobs,
                JobResult.success(excerpts=analysis.num_excerpts),
            )
        return out

    return handle


def make_mert_handler(
    deps: AnalysisDeps, *, batch_size: int = 4
) -> Callable[[Sequence[Job]], dict[int, JobResult]]:
    """MERT probe-layer embeddings, batched across the claimed jobs.

    MERT is an independent encoder with its own worker and its own cache sources
    (all 24 ``mert_l*`` columns and the per-excerpt stack ``mert_excerpts``
    written together from one forward); it is never a MAEST-stage flag. A track
    is cached only when every layer and the excerpt stack are present.
    Permanent errors (missing file, no fingerprint) return ``retry=False``.
    """

    def handle(jobs: Sequence[Job]) -> dict[int, JobResult]:
        out: dict[int, JobResult] = {}
        candidates = _resolve_candidates(deps, jobs, out)
        if not candidates:
            return out
        fps = list(dict.fromkeys(fp for _, _, fp in candidates))
        mert_sources = (*MERT_LAYER_SOURCES, "mert_excerpts")
        presence = _presence_sets(
            deps.feature_cache,
            {source: deps.mert_version for source in mert_sources},
            fps,
        )
        have = set(fps)
        for source in mert_sources:
            have &= set(presence.get(source, set()))
        grouped: dict[str, tuple[str, list[Job]]] = {}
        for job, abs_path, fp in candidates:
            if fp in have:
                out[job.id] = JobResult.success(cached=True)
                continue
            entry = grouped.get(fp)
            if entry is None:
                grouped[fp] = (abs_path, [job])
            else:
                entry[1].append(job)

        if not grouped:
            return out

        if not deps.mert_mod.is_model_ready():
            deps.mert_mod.load_model()
        if not deps.mert_mod.is_model_ready():
            err = deps.mert_mod.load_error() or "MERT model unavailable"
            for _, group_jobs in grouped.values():
                for job in group_jobs:
                    out[job.id] = JobResult.failure(err)
            return out

        warns: dict[str, str] = {}

        def _warn(path: str, message: str) -> None:
            warns[path] = message

        results = deps.mert_mod.analyze_batch_layers_excerpts(
            [abs_path for abs_path, _ in grouped.values()],
            on_decode_warning=_warn,
            max_batch=max(1, batch_size * 3),
        )
        _relay_warnings(deps, warns)

        for fp, (abs_path, group_jobs) in grouped.items():
            layers = results.get(abs_path)
            if layers is None:
                result = JobResult.failure("MERT produced no embedding")
            elif any(block not in layers for block in MERT_LAYER_BLOCKS):
                result = JobResult.failure("MERT missing probe layers")
            else:
                try:
                    pooled: dict[int, np.ndarray] = {}
                    for block in MERT_LAYER_BLOCKS:
                        vec = layers[block].mean(axis=0).astype(np.float32)
                        if not np.isfinite(vec).all() or np.all(vec == 0.0):
                            raise ValueError(f"MERT L{block} excerpt mean invalid")
                        pooled[block] = vec
                    stacked = np.stack(
                        [layers[block] for block in MERT_LAYER_BLOCKS], axis=1
                    ).astype(np.float32)
                    entries = [
                        (f"mert_l{block}", fp, pooled[block], deps.mert_version)
                        for block in MERT_LAYER_BLOCKS
                    ]
                    entries.append(
                        ("mert_excerpts", fp, stacked, deps.mert_version)
                    )
                    _cache_put_many(deps.feature_cache, entries)
                    result = JobResult.success()
                except Exception as e:
                    result = JobResult.failure(f"cache write failed: {e}")
            for job in group_jobs:
                out[job.id] = result
        return out

    return handle


def make_clap_handler(
    deps: AnalysisDeps, *, batch_size: int = 4
) -> Callable[[Sequence[Job]], dict[int, JobResult]]:
    """AllMusicCaps audio embedding, batched across the claimed jobs.

    AllMusicCaps is optional but not ornamental: its audio block is the column span the
    semantic weighting in ``layout`` projects tag text directions onto, so without it
    tag-based weighting is inert (see ``audio_pipeline.md``).
    """

    def handle(jobs: Sequence[Job]) -> dict[int, JobResult]:
        out: dict[int, JobResult] = {}
        candidates = _resolve_candidates(deps, jobs, out)
        if not candidates:
            return out
        fps = list(dict.fromkeys(fp for _, _, fp in candidates))
        presence = _presence_sets(
            deps.feature_cache,
            {
                "clap": deps.clap_version,
                "clap_segments": deps.clap_version,
            },
            fps,
        )
        have_clap = presence.get("clap", set())
        have_segments = presence.get("clap_segments", set())
        grouped: dict[str, tuple[str, list[Job]]] = {}
        for job, abs_path, fp in candidates:
            if fp in have_clap and fp in have_segments:
                out[job.id] = JobResult.success(cached=True)
                continue
            entry = grouped.get(fp)
            if entry is None:
                grouped[fp] = (abs_path, [job])
            else:
                entry[1].append(job)

        if not grouped:
            return out

        if not deps.clap_mod.is_model_ready():
            deps.clap_mod.load_model()
        if not deps.clap_mod.is_model_ready():
            err = deps.clap_mod.load_error() or "AllMusicCaps model unavailable"
            for _, group_jobs in grouped.values():
                for job in group_jobs:
                    out[job.id] = JobResult.failure(err)
            return out

        warns: dict[str, str] = {}

        def _warn(path: str, message: str) -> None:
            warns[path] = message

        results = deps.clap_mod.analyze_batch_segments(
            [abs_path for abs_path, _ in grouped.values()],
            on_decode_warning=_warn,
            max_batch=max(1, batch_size * deps.clap_mod.NUM_SEGMENTS),
        )
        _relay_warnings(deps, warns)

        for fp, (abs_path, group_jobs) in grouped.items():
            entry = results.get(abs_path)
            if entry is None:
                result = JobResult.failure("AllMusicCaps produced no embedding")
            else:
                seg_vecs, seg_positions = entry
                mean = np.mean(seg_vecs, axis=0).astype(np.float32)
                try:
                    _cache_put_many(
                        deps.feature_cache,
                        [
                            ("clap", fp, mean, deps.clap_version),
                            ("clap_segments", fp, seg_vecs, deps.clap_version),
                            ("clap_segment_pos", fp, seg_positions, deps.clap_version),
                        ],
                    )
                    result = JobResult.success()
                except Exception as e:
                    result = JobResult.failure(f"cache write failed: {e}")
            for job in group_jobs:
                out[job.id] = result
        return out

    return handle


def _relay_warnings(deps: AnalysisDeps, warns: dict[str, str]) -> None:
    if not warns or deps.emit_decode_warning is None:
        return
    for abs_path, message in warns.items():
        try:
            deps.emit_decode_warning(deps.virtual_from_abs(abs_path), message)
        except Exception:
            log.debug("decode warning relay failed for %s", abs_path)


def make_cluster_handler(
    deps: AnalysisDeps,
    store: Any,
    *,
    build_track_infos: Callable[[str, bool], list[dict[str, Any]]],
    build_external_track_infos: Callable[
        [str, bool], list[dict[str, Any]]
    ] | None = None,
    weights: dict[str, float] | None = None,
    emit: ProgressFn | None = None,
) -> Callable[[Sequence[Job]], dict[int, JobResult]]:
    """Re-cluster the library scope (configured library roots; externals excluded).

    Cluster jobs are library-wide singletons: the queue's ``(kind, dedupe_key)``
    uniqueness means many "library changed" signals collapse into at most one
    pending re-cluster, which is exactly the desired coalescing behaviour.

    Source weights come from *store* (the current requested setting), falling back to
    the *weights* argument fixed at wiring time. Reading them at run time — rather
    than from the job payload — keeps user-chosen weights applied to the automatic
    re-clusters that follow an analysis drain.

    *emit* receives ``(phase, done, total)`` phase updates for the status UI.
    """

    def handle(jobs: Sequence[Job]) -> dict[int, JobResult]:
        out: dict[int, JobResult] = {}
        if not jobs:
            return out

        for job in jobs:
            lib = str(job.payload.get("library") or LEGACY_LIBRARY_ID)
            lib_store = (
                store.for_library(lib) if hasattr(store, "for_library") else store
            )
            with library_context(lib):
                effective_weights = lib_store.weights() or weights
                feature_recipe = (
                    lib_store.feature_recipe()
                    if hasattr(lib_store, "feature_recipe")
                    else None
                )
                cluster_kwargs: dict[str, Any] = {}
                if feature_recipe is not None:
                    cluster_kwargs["feature_mask"], cluster_kwargs[
                        "features_blend"
                    ] = feature_recipe
                try:
                    run_kwargs: dict[str, Any] = {
                        "build_track_infos": build_track_infos,
                        "weights": effective_weights,
                        "on_progress": emit,
                        "previous_result": lib_store.get(),
                        **cluster_kwargs,
                    }
                    if build_external_track_infos is not None:
                        run_kwargs["build_external_track_infos"] = (
                            build_external_track_infos
                        )
                    result = run_clustering(deps, **run_kwargs)
                except Exception as e:
                    log.exception("Clustering failed for library %s", lib)
                    out[job.id] = JobResult.failure(f"{type(e).__name__}: {e}")
                    continue

                if result is not None:
                    lib_store.set(result)
                else:
                    # Too few tracks / no MAEST vectors yet is a transient state
                    # (a scan, move or backfill in progress). Keep the last good
                    # clusters instead of wiping them and stranding the UI on
                    # "No clusters yet"; the next drained stage re-clusters.
                    log.info(
                        "Clustering produced no result for library %s; keeping %s",
                        lib,
                        "previous result" if lib_store.get() is not None else "empty store",
                    )
                shown = result if result is not None else lib_store.get()
                detail: dict[str, Any] = (
                    {
                        "n_tracks": shown.n_tracks,
                        "levels": len(shown.levels),
                        "revision": shown.revision[:12],
                    }
                    if shown is not None
                    else {"n_tracks": 0, "levels": 0}
                )
                out[job.id] = JobResult.success(**detail)
        return out

    return handle


def make_layout_handler(
    prefetch: Callable[[str, dict[str, Any] | None], int],
    *,
    emit: ProgressFn | None = None,
) -> Callable[[Sequence[Job]], dict[int, JobResult]]:
    """Warm one projection view layout per job.

    Library-wide but idempotent: a lens/view whose revision is already cached is
    a hit inside ``compute_projection``, so re-running the prefetch after every
    cluster pass costs a revision check, not a refit. *prefetch(lens_id, view)*
    returns the number of tracks placed and is wired to the projection stack in
    ``app.py``. ``view`` carries the output dimensionality/fit scope/iteration
    budget of the view being warmed (``None`` = the default 2-D library view).
    """

    def handle(jobs: Sequence[Job]) -> dict[int, JobResult]:
        out: dict[int, JobResult] = {}
        total = len(jobs)
        for job in jobs:
            lens_id = str(job.payload.get("lens") or job.dedupe_key)
            view = job.payload.get("view")
            if not isinstance(view, dict):
                view = None
            # A layout fit is one opaque step (the worker claims one lens at a
            # time), so publish the phase before the fit and leave the step count
            # indeterminate. Emitting afterwards only reported a completed batch
            # as 100 % while the next lens was still running.
            if emit is not None:
                emit(f"layout {lens_id}", 0, 0)
            lib = str(job.payload.get("library") or LEGACY_LIBRARY_ID)
            try:
                with library_context(lib):
                    n = int(prefetch(lens_id, view))
            except Exception as e:
                log.exception("Layout prefetch failed for lens %s", lens_id)
                out[job.id] = JobResult.failure(f"{type(e).__name__}: {e}")
                continue
            out[job.id] = JobResult.success(lens=lens_id, n_tracks=n)
        return out

    return handle


#: Upper bound on concurrent per-source cache reads in :func:`gather_source_blocks`.
_GATHER_MAX_WORKERS = 4


def _source_specs(
    deps: AnalysisDeps,
    *,
    clap_version: int,
    include_genre_full: bool = False,
    weights: dict[str, float] | None = None,
    only: Sequence[str] | None = None,
) -> list[tuple[str, str, int]]:
    sources: list[tuple[str, str, int]] = [
        ("maest", "maest", deps.maest_version),
        ("maest_logits", "maest_logits", deps.maest_version),
        ("rhythm", "rhythm", deps.rhythm_version),
        ("features", "features", deps.features_version),
        ("clap", "clap", clap_version),
        ("supervised", "supervised", supervised_mod.cache_version(deps.feature_cache)),
    ]
    if include_genre_full:
        if deps.layer7_enabled:
            sources.append(("maest_layer7", "maest_layer7", deps.maest_layer7_version))
        if deps.mert_enabled:
            sources.append(("mert_l19", "mert_l19", deps.mert_version))
            sources.append(("mert_l23", "mert_l23", deps.mert_version))
    if only is not None:
        allowed = set(only)
        return [spec for spec in sources if spec[0] in allowed]
    if weights is not None:
        # MAEST + logits are required to select rows and name clusters even if
        # their weight is zero; every other source is skipped when weight == 0
        # so its blobs are never decoded.
        required = {"maest", "maest_logits"}
        return [
            spec
            for spec in sources
            if spec[0] in required or float(weights.get(spec[0], 0.0)) > 0.0
        ]
    return sources


def _gather_source_maps(
    fc: Any,
    specs: Sequence[tuple[str, str, int]],
    fps: list[str],
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Read each source's aligned map, independently and concurrently.

    Each ``get_all`` opens its own SQLite connection, so the reads are safe to
    run in a small thread pool. Results are returned in *specs* order so block
    column ordering is deterministic; *on_progress* still sees done counts 1..N.
    """
    results: dict[str, dict[str, np.ndarray]] = {}
    total = len(specs)
    if total == 0:
        return results
    if total == 1:
        name, source, version = specs[0]
        results[name] = fc.get_all(source, fps, version=version)
        if on_progress is not None:
            on_progress(1, 1)
        return results
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(
        max_workers=min(_GATHER_MAX_WORKERS, total), thread_name_prefix="gather"
    ) as pool:
        futures = {
            pool.submit(fc.get_all, source, fps, version=version): name
            for name, source, version in specs
        }
        done = 0
        for fut in as_completed(futures):
            results[futures[fut]] = fut.result()
            done += 1
            if on_progress is not None:
                on_progress(done, total)
    return {name: results[name] for name, _source, _version in specs}


@dataclass
class SourcePrep:
    """Per-source frozen transforms and presence masks for a gathered block set."""

    transforms: dict[str, Any]
    present: dict[str, np.ndarray]


def _stack_source_block(
    source_map: dict[str, np.ndarray], picked: list[str], name: str
) -> np.ndarray | None:
    present = [source_map.get(fp) for fp in picked]
    dims = {int(v.size) for v in present if v is not None}
    if not dims:
        return None
    if len(dims) > 1:
        log.warning("%s: inconsistent vector sizes %s; skipping source", name, dims)
        return None
    dim = dims.pop()
    rows = [
        (v.astype(np.float32).reshape(-1) if v is not None else np.zeros(dim, np.float32))
        for v in present
    ]
    return np.stack(rows, axis=0).astype(np.float32)


def gather_source_blocks(
    deps: AnalysisDeps,
    infos: list[dict[str, Any]],
    *,
    clap_version: int,
    on_progress: Callable[[int, int], None] | None = None,
    include_genre_full: bool = False,
    weights: dict[str, float] | None = None,
    with_source_prep: bool = False,
) -> tuple[list[str], dict[str, np.ndarray], np.ndarray | None] | tuple[
    list[str], dict[str, np.ndarray], np.ndarray | None, SourcePrep
]:
    """Assemble aligned per-source matrices for the tracks that have MAEST data.

    MAEST is required — it is the primary genre model, and a track without it
    has no meaningful position in the genre space. Optional sources are filled
    with zero rows where missing so every block keeps the same row order as
    *paths*; consumers that weight the blocks must keep those rows zero (a
    transform would otherwise turn a missing row into a nonzero vector).

    With *include_genre_full* the genre blocks (``maest_layer7``, ``mert_l19``,
    ``mert_l23``) are additionally gathered, each gated by its own enabled flag
    (``layer7_enabled`` / ``mert_enabled``). The default recipe never requests
    them, so a plain gather stays byte-identical to before. They are extra blocks
    in the returned dict; downstream code ignores any it has no weight for (the
    supervised trainer restricts its input to the frozen sources explicitly).

    When *weights* is given, non-MAEST sources whose weight is zero are not read
    at all; the default ``weights=None`` gathers every standard source.

    With *with_source_prep* the result is a 4-tuple including a :class:`SourcePrep`
    with the resolved frozen source transforms, aligned presence masks and their
    tokens — the clustering/similarity/folder-anchor paths pass these into
    ``build_weighted_matrix`` so they consume the same reference-calibrated
    blocks as the projection map.

    *on_progress* receives ``(sources_done, sources_total)`` after each source.
    """
    fps = [t["fingerprint"] for t in infos if t.get("fingerprint")]
    if not fps:
        if with_source_prep:
            return [], {}, None, SourcePrep({}, {})
        return [], {}, None

    fc = deps.feature_cache
    specs = _source_specs(
        deps,
        clap_version=clap_version,
        include_genre_full=include_genre_full,
        weights=weights,
    )
    maps = _gather_source_maps(fc, specs, fps, on_progress)
    maest_map = maps["maest"]
    logits_map = maps["maest_logits"]

    paths: list[str] = []
    picked: list[str] = []
    for t in infos:
        fp = t.get("fingerprint")
        if fp and fp in maest_map and fp in logits_map:
            paths.append(t["path"])
            picked.append(fp)

    if not paths:
        if with_source_prep:
            return paths, {}, None, SourcePrep({}, {})
        return paths, {}, None

    blocks: dict[str, np.ndarray] = {}
    for name, source_map in maps.items():
        block = _stack_source_block(source_map, picked, name)
        if block is not None:
            blocks[name] = block

    logits = blocks.get("maest_logits")
    if not with_source_prep:
        return paths, blocks, logits

    versions = {name: int(version) for name, _source, version in specs}
    used_maps = {name: maps[name] for name in blocks if name in maps}
    transforms = resolve_source_transforms(
        {name: versions.get(name, 0) for name in used_maps},
        used_maps,
        picked,
        fc,
    )
    present = {
        name: np.asarray([fp in maps[name] for fp in picked], dtype=bool)
        for name in blocks
        if name in maps
    }
    prep = SourcePrep(transforms=transforms, present=present)
    return paths, blocks, logits, prep


#: Sources that only the opt-in ``genre_full`` recipe consumes. Their presence in a
#: weight map is the signal that a clustering run needs the genre_full gather.
_GENRE_FULL_BLOCKS: tuple[str, ...] = ("maest_layer7", "mert_l19", "mert_l23")


def _needs_genre_full(weights: dict[str, float] | None) -> bool:
    """True when *weights* ask for any genre_full-only block.

    The default recipe's weights never mention these sources, so this is a precise
    "is the genre lens active" test without threading a recipe id through the store.
    """
    return bool(weights) and any(weights.get(s, 0.0) > 0.0 for s in _GENRE_FULL_BLOCKS)


def run_clustering(
    deps: AnalysisDeps,
    *,
    build_track_infos: Callable[[str, bool], list[dict[str, Any]]],
    weights: dict[str, float] | None = None,
    feature_mask: np.ndarray | None = None,
    features_blend: float = FROZEN_FEATURES_BLEND,
    on_progress: ProgressFn | None = None,
    previous_result: ClusterResult | None = None,
    build_external_track_infos: Callable[[str, bool], list[dict[str, Any]]] | None = None,
) -> ClusterResult | None:
    """Gather cached vectors for the scoped track set (library roots in production)
    and run the clustering pipeline.

    *build_external_track_infos* (when wired) supplies excluded-root tracks, which
    are assigned to the nearest library cluster after the fit."""

    def _progress(phase: str, done: int = 0, total: int = 0) -> None:
        if on_progress is not None:
            on_progress(phase, done, total)

    _progress("vectors")
    infos = build_track_infos("", True)
    effective_weights = weights if weights is not None else clustering_mod.DEFAULT_WEIGHTS
    # Check whether any track needs a supervised row *before* collecting blocks;
    # if so, gather its input sources together with the cluster sources so the
    # gather is not repeated.
    proj_ctx = None
    try:
        proj_ctx = _supervised_projection_context(deps, infos)
    except Exception:
        log.exception("Supervised projection failed; clustering without new rows")
    gather_weights: dict[str, float] | None = effective_weights
    if proj_ctx is not None:
        gather_weights = dict(effective_weights)
        for source, weight in _head_input_weights(proj_ctx[2]).items():
            if float(gather_weights.get(source, 0.0)) <= 0.0:
                gather_weights[source] = max(float(weight), 1.0)
    paths, blocks, logits, prep = gather_source_blocks(
        deps,
        infos,
        clap_version=deps.clap_version,
        include_genre_full=_needs_genre_full(weights) or proj_ctx is not None,
        weights=gather_weights,
        with_source_prep=True,
    )
    if not paths:
        log.info("Clustering: no tracks with MAEST data yet")
        return None
    if proj_ctx is not None:
        try:
            written = _project_supervised_from_blocks(deps, infos, proj_ctx, paths, blocks)
            if written and float(effective_weights.get("supervised", 0.0)) > 0.0:
                fp_by_path = {t["path"]: t.get("fingerprint") for t in infos}
                picked = [fp_by_path.get(p) for p in paths]
                sup_version = supervised_mod.cache_version(deps.feature_cache)
                sup_map = deps.feature_cache.get_all(
                    "supervised",
                    [fp for fp in picked if fp],
                    version=sup_version,
                )
                sup_block = _stack_source_block(
                    sup_map, [fp or "" for fp in picked], "supervised"
                )
                if sup_block is not None:
                    blocks["supervised"] = sup_block
                    sup_present = np.asarray(
                        [bool(fp and fp in sup_map) for fp in picked], dtype=bool
                    )
                    prep.present["supervised"] = sup_present
                    sup_transform = resolve_source_transforms(
                        {"supervised": sup_version},
                        {"supervised": sup_map},
                        [fp for fp in picked if fp],
                        deps.feature_cache,
                    ).get("supervised")
                    prep.transforms["supervised"] = sup_transform
        except Exception:
            log.exception("Supervised projection failed; clustering without new rows")

    external_paths: list[str] = []
    external_blocks: dict[str, np.ndarray] = {}
    external_present: dict[str, np.ndarray] = {}
    if build_external_track_infos is not None:
        try:
            ext_infos = build_external_track_infos("", True)
        except Exception:
            log.exception("Clustering: external track walk failed")
            ext_infos = []
        if ext_infos:
            try:
                (
                    external_paths,
                    external_blocks,
                    _ext_logits,
                    ext_prep,
                ) = gather_source_blocks(
                    deps,
                    ext_infos,
                    clap_version=deps.clap_version,
                    include_genre_full=_needs_genre_full(weights)
                    or proj_ctx is not None,
                    weights=gather_weights,
                    with_source_prep=True,
                )
                external_present = ext_prep.present
            except Exception:
                log.exception("Clustering: external vector gather failed")
                external_paths, external_blocks, external_present = [], {}, {}

    cluster_kwargs: dict[str, Any] = {}
    recipe_mask, recipe_blend = normalize_feature_recipe(
        feature_mask, features_blend
    )
    if features_recipe_token(recipe_mask, recipe_blend) != features_recipe_token(
        None, FROZEN_FEATURES_BLEND
    ):
        cluster_kwargs = {
            "feature_mask": recipe_mask,
            "features_blend": recipe_blend,
        }
    if external_paths:
        cluster_kwargs["external_paths"] = external_paths
        cluster_kwargs["external_blocks"] = external_blocks
        cluster_kwargs["external_source_present"] = external_present
    return clustering_mod.cluster_tracks(
        paths,
        blocks,
        weights=weights,
        style_logits=logits,
        style_label_names=deps.maest_mod.discogs_style_labels(),
        cache_versions=(
            deps.maest_version,
            deps.rhythm_version,
            deps.features_version,
            supervised_mod.cache_version(deps.feature_cache),
            deps.clap_version,
            deps.maest_layer7_version,
            deps.mert_version,
        ),
        source_transforms=prep.transforms,
        source_present=prep.present,
        on_progress=on_progress,
        previous_result=previous_result,
        **cluster_kwargs,
    )


# ──────────────────────────────────────────────────────────────
# Weak supervision (folder-supervised projection head)
# ──────────────────────────────────────────────────────────────


def _mining_vectors(
    blocks: dict[str, np.ndarray], excerpts: list[np.ndarray | None]
) -> np.ndarray | None:
    """Per-track 768-D MAEST vectors for hard-negative mining.

    Excerpt means live in the same space as the pooled MAEST block, so a track
    with excerpts is represented by its excerpt centroid and one without falls back
    to its pooled embedding — one consistent space either way.
    """
    base = blocks.get("maest")
    if base is None:
        return None
    vecs = np.asarray(base, dtype=np.float32).copy()
    for i, exc in enumerate(excerpts):
        if i >= vecs.shape[0]:
            break
        if exc is not None and exc.shape[0] > 0:
            vecs[i] = exc.mean(axis=0)
    return vecs


def _excerpts_aligned(
    deps: AnalysisDeps, infos: list[dict[str, Any]], paths: list[str]
) -> list[np.ndarray | None]:
    fp_by_path = {t["path"]: t.get("fingerprint") for t in infos}
    fps = [fp_by_path.get(p) for p in paths]
    exc_map = deps.feature_cache.get_all(
        "maest_excerpts", [fp for fp in fps if fp], version=deps.maest_version
    )
    return [
        supervised_mod.decode_excerpts(exc_map[fp]) if fp in exc_map else None
        for fp in fps
    ]


def _source_version(deps: AnalysisDeps, source: str) -> int:
    if source == "clap":
        return deps.clap_version
    if source == "rhythm":
        return deps.rhythm_version
    if source == "features":
        return deps.features_version
    if source == "maest_layer7":
        return deps.maest_layer7_version
    if source.startswith("mert_"):
        return deps.mert_version
    return deps.maest_version


def _source_enabled(deps: AnalysisDeps, source: str) -> bool:
    if source == "maest_layer7":
        return bool(getattr(deps, "layer7_enabled", False))
    if source.startswith("mert_"):
        return bool(getattr(deps, "mert_enabled", False))
    return True


def _current_source_versions(deps: AnalysisDeps) -> dict[str, int]:
    """Encoder versions a freshly trained head records in its meta.

    One owner for the source→version map so training and import compare against
    exactly the same set (a mismatch on any of these makes a head stale).
    """
    return {
        "clap": deps.clap_version,
        "features": deps.features_version,
        "maest": deps.maest_version,
        "rhythm": deps.rhythm_version,
        "maest_layer7": deps.maest_layer7_version,
        "mert_l19": deps.mert_version,
        "mert_l23": deps.mert_version,
    }


def _head_input_weights(meta: dict[str, Any] | None) -> dict[str, float]:
    """Input weights a head was trained with (current recipe for legacy heads)."""
    if not meta:
        return dict(SUPERVISED_INPUT_WEIGHTS)
    recorded_sources = [str(s) for s in (meta.get("input_sources") or [])]
    if not recorded_sources:
        return dict(SUPERVISED_INPUT_WEIGHTS)
    recorded_weights = meta.get("input_weights") or SUPERVISED_INPUT_WEIGHTS
    return {
        name: float(recorded_weights.get(name, 0.0))
        for name in recorded_sources
    }


def _supervised_input_sources(deps: AnalysisDeps) -> tuple[str, ...]:
    """Sources the active head needs for a target folder.

    Prefer the installed head's recorded input (so an older head isn't held to a
    newly added block) and skip blocks disabled on this server; with no head yet
    use the current recipe.
    """
    meta = None
    if getattr(deps, "data_dir", ""):
        meta = supervised_mod.read_meta(_deps_data_dir(deps))
    recorded = tuple(
        str(s) for s in ((meta or {}).get("input_sources") or ())
    )
    sources = recorded or SUPERVISED_INPUT_SOURCES
    return tuple(s for s in sources if _source_enabled(deps, s))


def supervised_imprint_status(
    deps: AnalysisDeps,
    infos: list[dict[str, Any]],
    *,
    failed_paths: set[str] | None = None,
) -> dict[str, Any]:
    """How many of *infos* are fully analysed for a folder projection.

    Readiness means every input source the head consumes is cached, because
    :func:`build_input_matrix` zero-fills a missing source: a half-analysed track
    would still be placed, just wrongly. The count drives the imprint progress UI.

    Counts are in *track* space (a duplicate audio fingerprint is still its own
    row) using the memoised presence query, not decoded vectors. A track with no
    fingerprint or whose analysis job terminally failed is reported as *failed*,
    not *pending*, so the UI settles instead of polling forever.
    """
    total = len(infos)
    required_sources = _supervised_input_sources(deps)
    versions = {
        source: _source_version(deps, source)
        for source in required_sources
    }
    fps = [str(t["fingerprint"]) for t in infos if t.get("fingerprint")]
    presence = _presence_sets(deps.feature_cache, versions, fps)
    ready_sets = [
        presence.get(source, set()) for source in required_sources
    ]
    failed_keys = failed_paths or set()
    analyzed = 0
    failed = 0
    for info in infos:
        fp = info.get("fingerprint")
        if fp and all(fp in have for have in ready_sets):
            analyzed += 1
        elif not fp or str(info.get("path", "")) in failed_keys:
            failed += 1
    return {
        "tracks": total,
        "analyzed": analyzed,
        "pending": max(0, total - analyzed - failed),
        "failed": failed,
        "ready": total > 0 and analyzed == total,
    }


def _gather_selected_infos(
    build_track_infos: Callable[[str, bool], list[dict[str, Any]]],
    folders: Sequence[str] | None,
) -> list[dict[str, Any]]:
    """Track infos for the union of *folders* (recursive), or the whole library.

    Folders are virtual paths (a root id or a subtree). Overlapping selections
    are deduped by path so a track under two selected folders is counted once.
    """
    if not folders:
        return build_track_infos("", True)
    by_path: dict[str, dict[str, Any]] = {}
    for folder in folders:
        for info in build_track_infos(str(folder), True):
            by_path.setdefault(str(info.get("path", "")), info)
    return sorted(by_path.values(), key=lambda t: t["path"])


def train_supervised(
    deps: AnalysisDeps,
    *,
    build_track_infos: Callable[[str, bool], list[dict[str, Any]]],
    folders: Sequence[str] | None = None,
    on_progress: ProgressFn | None = None,
) -> dict[str, Any]:
    """Train the folder-supervised head and (re)write every supervised row.

    *folders* restricts the training labels to those virtual folders (a root id or
    a subtree); ``None`` or empty trains on the whole library. Tracks outside the
    selection still get a ``supervised`` row from the trained head — the selection
    chooses what the head *learns* from, not what it is applied to.

    Returns handler detail: training stats on success, or ``{"skipped": True,
    "reason": ...}`` when there are too few labelled folders. Exceptions
    propagate: the handler maps them to a failed ``JobResult`` so the queue owns
    the retry decision.
    """

    def _progress(phase: str, done: int = 0, total: int = 0) -> None:
        if on_progress is not None:
            on_progress(phase, done, total)

    selected_infos = _gather_selected_infos(build_track_infos, folders)
    # Labels come from the selected folders, but the trained head is applied to
    # the whole library so every analysed track gets a row in this run.
    if folders:
        infos = build_track_infos("", True)
        if not infos:
            infos = selected_infos
    else:
        infos = selected_infos
    selected_paths = (
        {str(t["path"]) for t in selected_infos} if folders else None
    )
    _progress("gather", 0, len(infos))
    paths, blocks, _logits = gather_source_blocks(
        deps,
        infos,
        clap_version=deps.clap_version,
        include_genre_full=True,
        weights=SUPERVISED_INPUT_WEIGHTS,
    )
    if not paths:
        log.info("Supervised training skipped: no tracks with MAEST data")
        return {"skipped": True, "reason": "no tracks with MAEST data yet"}
    _progress("gather", len(paths), len(infos))

    label_paths = (
        [p for p in paths if p in selected_paths]
        if selected_paths is not None
        else paths
    )
    trained_labels, class_names = supervised_mod.derive_folder_labels(label_paths)
    if len(class_names) < 2:
        log.info(
            "Supervised training skipped: %d folder(s) with >= %d tracks",
            len(class_names),
            supervised_mod.MIN_FOLDER_LABEL_SIZE,
        )
        return {
            "skipped": True,
            "reason": (
                f"need at least 2 folders with "
                f"{supervised_mod.MIN_FOLDER_LABEL_SIZE}+ tracks "
                f"(found {len(class_names)})"
            ),
        }
    label_by_path = dict(zip(label_paths, trained_labels.tolist()))
    labels = np.array(
        [label_by_path.get(p, -1) for p in paths], dtype=np.int64
    )

    mat, used = supervised_mod.build_input_matrix(blocks, SUPERVISED_INPUT_WEIGHTS)
    if mat.size == 0 or mat.shape[0] != len(paths):
        log.warning("Supervised training skipped: input matrix is not aligned")
        return {"skipped": True, "reason": "input matrix is not aligned"}

    excerpts = _excerpts_aligned(deps, infos, paths)
    confidence = supervised_mod.excerpt_confidence(excerpts)
    _progress("mining")
    mining = _mining_vectors(blocks, excerpts)
    hard_pairs = None
    if mining is not None:
        labelled = np.where(labels >= 0)[0]
        if labelled.size >= 2:
            local_pairs = supervised_mod.mine_hard_negatives(
                mining[labelled], labels[labelled]
            )
            if local_pairs.shape[0]:
                hard_pairs = labelled[local_pairs]
            else:
                hard_pairs = local_pairs

    result = supervised_mod.train_head(
        mat,
        labels,
        sample_weights=confidence,
        hard_pairs=hard_pairs,
        on_epoch=lambda e, n: _progress("training", e, n),
    )

    projected = supervised_mod.project_from_state(
        result["state_dict"],
        in_dim=result["in_dim"],
        hidden_dim=result["hidden_dim"],
        out_dim=result["out_dim"],
        mat=mat,
    )
    # Per-folder centroids in the projected space, stored with the head so a
    # nearest-centroid folder assignment (and the export bundle) needs no retrain.
    centroids, _centroid_counts = supervised_mod.compute_centroids(
        projected, labels, len(class_names)
    )
    # Per-class cosine floor for the fan-out gate: a track is only placed when it
    # is at least as close to a learned folder as that folder's own tracks are.
    thresholds = supervised_mod.compute_match_thresholds(
        projected, labels, centroids, len(class_names)
    )
    quantiles = supervised_mod.compute_match_quantiles(
        projected, labels, centroids, len(class_names)
    )

    run_id = supervised_mod.new_run_id(_deps_data_dir(deps))
    meta = supervised_mod.build_meta(
        run_id=run_id,
        in_dim=result["in_dim"],
        hidden_dim=result["hidden_dim"],
        out_dim=result["out_dim"],
        input_sources=used,
        input_weights=SUPERVISED_INPUT_WEIGHTS,
        class_names=class_names,
        train_folders=[str(f) for f in folders] if folders else [],
        source_versions=_current_source_versions(deps),
        class_match_thresholds=thresholds.tolist(),
        class_match_quantiles=quantiles,
        stats=result["stats"],
    )
    supervised_mod.save_head(
        _deps_data_dir(deps), result["state_dict"], meta, centroids=centroids
    )
    deps.feature_cache.set_meta(supervised_mod.RUN_ID_META_KEY, run_id)

    _progress("projecting", 0, len(paths))
    fp_by_path = {t["path"]: t.get("fingerprint") for t in infos}
    written = 0
    batch: list[tuple[str, str, Any, int]] = []
    for i, path in enumerate(paths):
        fp = fp_by_path.get(path)
        if not fp:
            continue
        batch.append(("supervised", fp, projected[i], run_id))
        written += 1
        if len(batch) >= 500:
            _cache_put_many(deps.feature_cache, batch)
            batch.clear()
            _progress("projecting", written, len(paths))
    _cache_put_many(deps.feature_cache, batch)
    _progress("projecting", written, len(paths))

    stats = dict(result["stats"])
    stats.update(
        {
            "run_id": run_id,
            "rows_written": written,
            "input_dim": result["in_dim"],
            "folders": len(class_names),
        }
    )
    log.info(
        "Supervised head run %d: %d folders, %d labelled tracks, %d rows written",
        run_id,
        len(class_names),
        int((labels >= 0).sum()),
        written,
    )
    return stats


def _supervised_projection_context(
    deps: AnalysisDeps, infos: list[dict[str, Any]]
) -> (
    tuple[dict[str, Any], int, dict[str, Any], dict[str, bool], set[str]] | None
):
    """Return ``(head, version, meta, have, ready)`` when a row needs projecting.

    Presence is checked before decoding any blobs, so the common no-new-tracks
    path costs one indexed query rather than a full source gather. *ready* is the
    set of fingerprints that have every input source the head consumes; a
    partially-analysed track is left out rather than projecting zero-filled
    blocks into a wrong position.
    """
    head = supervised_mod.load_head(_deps_data_dir(deps))
    if head is None:
        return None
    meta = head["meta"]
    version = int(meta.get("run_id", 0))
    if version <= 0:
        return None
    mismatches = supervised_mod.bundle_version_mismatches(
        head, _current_source_versions(deps)
    )
    if mismatches:
        detail = ", ".join(
            f"{source} trained {v['trained']} now {v['current']}"
            for source, v in sorted(mismatches.items())
        )
        log.warning(
            "Supervised projection skipped: head encoder versions changed (%s) — retrain the folder head",
            detail,
        )
        return None
    fps = [t["fingerprint"] for t in infos if t.get("fingerprint")]
    if not fps:
        return None
    input_weights = _head_input_weights(meta)
    versions = {
        source: _source_version(deps, source) for source in input_weights
    }
    versions["supervised"] = version
    presence = deps.feature_cache.presence(versions, fps)
    sup_have = presence.get("supervised", {})
    ready = set(fps)
    for source in input_weights:
        ready &= set(presence.get(source, {}).keys())
    has_work = any(fp in ready and fp not in sup_have for fp in fps)
    if not has_work:
        return None
    return head, version, meta, sup_have, ready


def _project_supervised_from_blocks(
    deps: AnalysisDeps,
    infos: list[dict[str, Any]],
    context: tuple[dict[str, Any], int, dict[str, Any], dict[str, bool], set[str]],
    paths: list[str],
    blocks: dict[str, np.ndarray],
) -> int:
    head, version, meta, have, ready = context
    if not paths:
        return 0
    fp_by_path = {t["path"]: t.get("fingerprint") for t in infos}
    fps = [fp_by_path.get(p) for p in paths]
    todo = [
        i for i, fp in enumerate(fps) if fp and fp in ready and fp not in have
    ]
    if not todo:
        return 0

    # Reproduce the head's recorded input exactly. A head trained before a new
    # source became available has fewer ``input_sources`` than the current
    # recipe; feeding it today's ``SUPERVISED_INPUT_WEIGHTS`` adds that block
    # and trips the input-space guard below, silently stranding every new track.
    proj_weights = _head_input_weights(meta)
    mat, used = supervised_mod.build_input_matrix(blocks, proj_weights)
    if used != list(meta.get("input_sources", [])) or mat.shape[1] != int(
        meta.get("in_dim", 0)
    ):
        log.warning(
            "Supervised projection skipped: input space changed (used=%s meta=%s dim=%d/%s)",
            used,
            meta.get("input_sources"),
            mat.shape[1],
            meta.get("in_dim"),
        )
        return 0

    z = supervised_mod.project(head, mat[todo])
    written = 0
    batch: list[tuple[str, str, Any, int]] = []
    for k, i in enumerate(todo):
        fp = fps[i]
        if not fp:
            continue
        batch.append(("supervised", fp, z[k], version))
        written += 1
        if len(batch) >= 1000:
            _cache_put_many(deps.feature_cache, batch)
            batch.clear()
    _cache_put_many(deps.feature_cache, batch)
    if written:
        log.info(
            "Supervised: projected %d new track(s) with run %d", written, version
        )
    return written


def project_supervised_missing(
    deps: AnalysisDeps, infos: list[dict[str, Any]]
) -> int:
    """Project tracks missing a supervised row through the current head.

    A cheap CPU matmul, so it runs at the top of every cluster pass: tracks
    analysed since the last training run get their row without a retrain.
    """
    context = _supervised_projection_context(deps, infos)
    if context is None:
        return 0
    paths, blocks, _logits = gather_source_blocks(
        deps,
        infos,
        clap_version=deps.clap_version,
        include_genre_full=True,
        weights=_head_input_weights(context[2]),
    )
    return _project_supervised_from_blocks(deps, infos, context, paths, blocks)


def make_supervised_handler(
    deps: AnalysisDeps,
    *,
    build_track_infos: Callable[[str, bool], list[dict[str, Any]]],
    emit: ProgressFn | None = None,
    default_folders: Callable[[], Sequence[str]] | None = None,
) -> Callable[[Sequence[Job]], dict[int, JobResult]]:
    """Train the supervised head once for the whole library (singleton job).

    *default_folders* supplies the label sources when the job carries no explicit
    selection — the app wires the library roots here, so external roots are not
    trained on unless the user checks them explicitly.
    """

    def handle(jobs: Sequence[Job]) -> dict[int, JobResult]:
        out: dict[int, JobResult] = {}
        if not jobs:
            return out
        for job in jobs:
            lib = str(job.payload.get("library") or LEGACY_LIBRARY_ID)
            # The folder selection rides on the singleton job's payload. A coalesced
            # re-request keeps the pending row (and its selection), so the UI disables
            # the Train button while a run is outstanding rather than relying on a
            # second click to change it.
            folders: list[str] | None = None
            raw = job.payload.get("folders")
            if isinstance(raw, list) and raw:
                folders = [str(x) for x in raw]
            with library_context(lib):
                if folders is None and default_folders is not None:
                    folders = [str(f) for f in default_folders()] or None
                try:
                    stats = train_supervised(
                        deps,
                        build_track_infos=build_track_infos,
                        folders=folders,
                        on_progress=emit,
                    )
                except Exception as e:
                    log.exception("Supervised training failed")
                    out[job.id] = JobResult.failure(f"{type(e).__name__}: {e}")
                    continue
            # A skip is a *successful* no-op, not a failure: the auto-trigger fires
            # on every MAEST drain while no head exists, so it must stay re-runnable
            # until the library has enough labelled folders.
            out[job.id] = JobResult.success(**stats)
        return out

    return handle


# ──────────────────────────────────────────────────────────────
# Head bundles: export / import / compare, and folder fan-out
# ──────────────────────────────────────────────────────────────


def supervised_head_info(deps: AnalysisDeps) -> dict[str, Any]:
    """Metadata for the installed head, for the UI's head controls."""
    head = supervised_mod.load_head(_deps_data_dir(deps))
    if head is None:
        return {"available": False}
    meta = head["meta"]
    payload = head["payload"]
    mismatches = supervised_mod.bundle_version_mismatches(
        head, _current_source_versions(deps)
    )
    return {
        "available": True,
        "stale": bool(mismatches),
        "version_mismatches": mismatches,
        "run_id": meta.get("run_id"),
        "trained_at": meta.get("trained_at"),
        "imported_at": meta.get("imported_at"),
        "n_classes": len(meta.get("class_names", [])),
        "in_dim": meta.get("in_dim"),
        "input_sources": list(meta.get("input_sources", [])),
        "train_folders": list(meta.get("train_folders", [])),
        "source_versions": dict(meta.get("source_versions", {})),
        "match_percentile": meta.get("match_percentile"),
        "has_match_thresholds": bool(meta.get("class_match_thresholds")),
        "has_centroids": payload.get("centroids") is not None,
    }


def export_supervised_head(deps: AnalysisDeps) -> dict | None:
    """Portable bundle of the installed head, or ``None`` when there is none."""
    return supervised_mod.head_bundle(_deps_data_dir(deps))


def import_supervised_head(
    deps: AnalysisDeps, bundle: dict, *, allow_mismatch: bool = False
) -> dict:
    """Install a bundle under a fresh local run id and re-project the library.

    The new run id makes every cached ``supervised`` row stale, so the next
    cluster pass re-projects the whole library through the imported head.

    A head trained on a different encoder version would produce rows in the wrong
    space, so the import is refused with
    :class:`~backend.embeddings.supervised.HeadVersionMismatch` unless
    *allow_mismatch* is set (the user has explicitly accepted it).
    """
    mismatches = supervised_mod.bundle_version_mismatches(
        bundle, _current_source_versions(deps)
    )
    if mismatches and not allow_mismatch:
        raise supervised_mod.HeadVersionMismatch(mismatches)
    meta = supervised_mod.install_head_bundle(_deps_data_dir(deps), bundle)
    deps.feature_cache.set_meta(
        supervised_mod.RUN_ID_META_KEY, int(meta["run_id"])
    )
    return meta


@dataclass(frozen=True)
class _HeadParts:
    """The installed head and the pieces its consumers match tracks against."""

    head: dict[str, Any] | None
    meta: dict[str, Any]
    class_names: list[str]
    centroids: np.ndarray | None
    thresholds: np.ndarray | None
    quantiles: list[list[float]] | None


def _load_head_parts(
    deps: AnalysisDeps, *, library_root_ids: Sequence[str] | None = None
) -> _HeadParts:
    """Load the installed head, its class names, centroids, and match thresholds.

    A missing head or centroids comes back as ``None`` rather than an error: each
    caller has its own message and availability semantics. *library_root_ids* drops
    any class under an external root — a head trained before a root was marked
    external, or imported from another library, can still carry one, and external
    roots are projection targets, never prediction or fan-out destinations.
    """
    head = supervised_mod.load_head(_deps_data_dir(deps))
    if head is None:
        return _HeadParts(None, {}, [], None, None, None)
    mismatches = supervised_mod.bundle_version_mismatches(
        head, _current_source_versions(deps)
    )
    if mismatches:
        detail = ", ".join(
            f"{source} trained {v['trained']} now {v['current']}"
            for source, v in sorted(mismatches.items())
        )
        log.warning(
            "Supervised head skipped: encoder versions changed (%s) — retrain the folder head",
            detail,
        )
        return _HeadParts(None, {}, [], None, None, None)
    meta = head["meta"]
    class_names = list(meta.get("class_names", []))
    raw_thresholds = meta.get("class_match_thresholds")
    thresholds = (
        np.asarray(raw_thresholds, dtype=np.float32)
        if isinstance(raw_thresholds, (list, tuple)) and raw_thresholds
        else None
    )
    raw_quantiles = meta.get("class_match_quantiles")
    quantiles = (
        [list(row) for row in raw_quantiles]
        if isinstance(raw_quantiles, (list, tuple)) and raw_quantiles
        else None
    )
    centroids = supervised_mod.head_centroids(_deps_data_dir(deps), head)
    if library_root_ids is not None and class_names:
        keep = supervised_mod.library_class_mask(class_names, library_root_ids)
        if len(keep) != len(class_names):
            class_names = [class_names[i] for i in keep]
            if centroids is not None:
                centroids = centroids[keep]
            if thresholds is not None:
                thresholds = thresholds[keep]
            if quantiles is not None and len(quantiles) == len(
                meta.get("class_names", [])
            ):
                quantiles = [quantiles[i] for i in keep]
    return _HeadParts(head, meta, class_names, centroids, thresholds, quantiles)


def _write_epoch(feature_cache: Any) -> int:
    fn = getattr(feature_cache, "write_epoch", None)
    if callable(fn):
        try:
            return int(fn())
        except Exception:
            return 0
    return 0


def supervised_predictions(
    deps: AnalysisDeps,
    *,
    build_track_infos: Callable[[str, bool], list[dict[str, Any]]],
    library_root_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Nearest learned folder per track, from the installed head's centroids.

    Reads the cached ``supervised`` rows (no projection, no encoder work) and
    matches each against the head's per-folder centroids. ``assignments`` maps every
    track that has a row to its nearest folder; ``matched`` is the subset that also
    clears its class's training-distance floor — the same rule a fan-out uses to
    decide whether a track is close enough to a learned folder to be placed in it.
    *library_root_ids* drops external-root classes so a stale or imported head can
    never project a track into a folder outside My library.

    The payload is cached on *deps* keyed on the head run id, the library-root
    filter, the whole-library track set and the feature-cache write epoch, so
    re-selecting *Predicted folder* or polling it does not re-decode every row.
    """
    infos = build_track_infos("", True)
    roots = None if library_root_ids is None else tuple(sorted(library_root_ids))
    token = track_set_token(infos)
    write_epoch = _write_epoch(deps.feature_cache)
    cache = getattr(deps, "predictions_cache", None)
    key = (supervised_mod.current_run_id(_deps_data_dir(deps)), roots, write_epoch, token)
    if cache is not None:
        hit = cache.get(key)
        if hit is not None:
            return hit

    parts = _load_head_parts(deps, library_root_ids=library_root_ids)
    if (
        parts.head is None
        or parts.centroids is None
        or not parts.class_names
        or parts.centroids.shape[0] != len(parts.class_names)
    ):
        payload = {"available": False, "assignments": {}, "matched": []}
        if cache is not None:
            cache.put(key, payload)
        return payload
    run_id = int(parts.meta.get("run_id", 0))
    if run_id != key[0]:
        # A retrain raced the cheap meta read; re-check under the loaded run id.
        key = (run_id, roots, write_epoch, token)
        if cache is not None:
            hit = cache.get(key)
            if hit is not None:
                return hit

    rows = deps.feature_cache.get_all(
        "supervised",
        [str(t["fingerprint"]) for t in infos if t.get("fingerprint")],
        version=run_id,
    )
    paths: list[str] = []
    vecs: list[np.ndarray] = []
    for t in infos:
        fp = t.get("fingerprint")
        vec = rows.get(str(fp)) if fp else None
        if vec is None:
            continue
        paths.append(str(t["path"]))
        vecs.append(vec)
    if not paths:
        payload = {"available": True, "assignments": {}, "matched": []}
        if cache is not None:
            cache.put(key, payload)
        return payload

    idx, sim = supervised_mod.predict_folders(parts.centroids, np.stack(vecs))
    matched = supervised_mod.matches_thresholds(idx, sim, parts.thresholds)
    assignments: dict[str, str] = {}
    matched_paths: list[str] = []
    for i, path in enumerate(paths):
        c = int(idx[i])
        if c < 0 or c >= len(parts.class_names):
            continue
        assignments[path] = parts.class_names[c]
        if bool(matched[i]):
            matched_paths.append(path)
    payload = {
        "available": True,
        "assignments": assignments,
        "matched": matched_paths,
    }
    if cache is not None:
        cache.put(key, payload)
    return payload


def _unique_target(path: str) -> str:
    """A path that does not clobber an existing file, ``" (n)"``-suffixed."""
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    n = 1
    while os.path.exists(f"{base} ({n}){ext}"):
        n += 1
    return f"{base} ({n}){ext}"


def _sweep_empty_dirs(root_abs: str) -> int:
    """Remove empty directories below *root_abs*, deepest first.

    A recursive fan-out lifts every nested file into a learned folder, leaving the
    old subdirectories empty. ``os.rmdir`` only succeeds on an empty directory, so
    walking deepest-first also removes chains that held nothing but other empty
    folders. Never removes *root_abs* itself; returns how many directories went away.
    """
    root_abs = os.path.abspath(root_abs)
    dirs: list[str] = []
    for dirpath, dirnames, _files in os.walk(root_abs):
        for name in dirnames:
            dirs.append(os.path.join(dirpath, name))
    removed = 0
    for path in sorted(dirs, key=lambda p: p.count(os.sep), reverse=True):
        try:
            os.rmdir(path)
            removed += 1
        except OSError:
            continue
    return removed


def fanout_supervised(
    deps: AnalysisDeps,
    *,
    build_track_infos: Callable[[str, bool], list[dict[str, Any]]],
    folder_vpath: str,
    recursive: bool = False,
    apply: bool = False,
    generic_unmatched: bool = False,
    library_root_ids: Sequence[str] | None = None,
    match_percentile: float | None = None,
) -> dict[str, Any]:
    """Sort the tracks in *folder_vpath* into the head's folder subpaths.

    The plan is always computed; *apply* is the only step that touches disk, so
    the caller can review the moves first. A track already in its predicted folder
    is skipped, a class that is the training root itself maps to no subfolder and
    is skipped, and a name collision gets a `` (n)`` suffix rather than
    overwriting a file.

    A track only moves when it is *close enough* to a learned folder: its winning
    similarity must clear that class's training-distance floor (see
    :func:`supervised_mod.compute_match_thresholds`). *match_percentile* re-calibrates
    that floor to another percentile from the head's stored quantiles (omitted keeps
    the trained floor; heads trained before quantiles were stored require a retrain
    to tune it). With *generic_unmatched*,
    a track that resembles no learned folder is filed under its top Discogs label
    as ``Generic/<Genre>/<Style>`` instead; without it (or when the label table is
    unavailable) the track is reported as ``unmatched`` and left where it is.

    With *recursive*, nested files are lifted into the learned folders directly
    below the target root, their pre-move relative folder is remembered per
    fingerprint, and the emptied old directories are swept afterwards. On *apply*,
    every move is journalled before it happens so
    :func:`undo_fanout_supervised` can restore the previous layout.

    *library_root_ids* drops external-root classes, so a stale or imported head
    can never move a track into a folder named after an external structure.
    """
    parts = _load_head_parts(deps, library_root_ids=library_root_ids)
    if parts.head is None:
        return {"ok": False, "error": "no trained head to fan out with"}
    if parts.centroids is None:
        return {"ok": False, "error": "head has no folder centroids; retrain it"}
    if parts.centroids.shape[0] != len(parts.class_names):
        return {"ok": False, "error": "head centroids do not match its folders"}
    head, meta, class_names = parts.head, parts.meta, parts.class_names
    centroids, thresholds = parts.centroids, parts.thresholds
    trained_percentile = meta.get("match_percentile")
    effective_percentile = (
        float(match_percentile)
        if match_percentile is not None
        else (
            float(trained_percentile)
            if trained_percentile is not None
            else supervised_mod.DEFAULT_MATCH_PERCENTILE
        )
    )
    if match_percentile is not None:
        same_as_trained = (
            trained_percentile is not None
            and abs(float(match_percentile) - float(trained_percentile)) < 1e-9
        )
        if parts.quantiles is not None:
            thresholds = supervised_mod.thresholds_for_quantiles(
                parts.quantiles, len(class_names), effective_percentile
            )
        elif not same_as_trained:
            return {
                "ok": False,
                "error": "head has no match-percentile data; retrain it to tune the match floor",
            }
        # else: the requested percentile equals the trained floor already stored.

    infos = build_track_infos(folder_vpath, recursive)
    if not infos:
        return {
            "ok": True,
            "folder": folder_vpath,
            "tracks": 0,
            "moved": 0,
            "generic": 0,
            "unmatched": 0,
            "match_percentile": effective_percentile,
            "applied": bool(apply),
            "plan": [],
            "swept_dirs": 0,
        }

    head_weights = _head_input_weights(meta)
    paths, blocks, logits = gather_source_blocks(
        deps,
        infos,
        clap_version=deps.clap_version,
        include_genre_full=True,
        weights=head_weights,
    )
    mat, used = supervised_mod.build_input_matrix(blocks, head_weights)
    if (
        not paths
        or used != list(meta.get("input_sources", []))
        or mat.shape[1] != int(meta.get("in_dim", 0))
    ):
        return {
            "ok": False,
            "error": "input space does not match the head; retrain it here first",
        }

    projected = supervised_mod.project(head, mat)
    idx, sim = supervised_mod.predict_folders(centroids, projected)
    matched = supervised_mod.matches_thresholds(idx, sim, thresholds)
    root_abs = deps.resolve_virtual_path(folder_vpath)
    fp_by_path = {
        str(t["path"]): str(t["fingerprint"])
        for t in infos
        if t.get("fingerprint")
    }

    plan: list[dict[str, Any]] = []
    moved = 0
    generic = 0
    unmatched = 0
    errors: list[str] = []
    batch_id = 0

    def _generic_bucket(i: int) -> tuple[str, str] | None:
        """``(subpath, label)`` from a track's top Discogs style, or ``None``."""
        if logits is None or i >= logits.shape[0]:
            return None
        styles = deps.maest_mod.top_styles(logits[i], k=1)
        if not styles:
            return None
        label = str(styles[0][0])
        sub = supervised_mod.generic_subpath(label)
        return (sub, label) if sub else None

    def _place(vpath: str, src: str, sub: str, entry: dict[str, Any]) -> None:
        """Plan or apply one move into ``root_abs/sub``; updates the counters."""
        nonlocal moved, batch_id
        target = os.path.normpath(os.path.join(root_abs, sub, os.path.basename(src)))
        entry["target"] = deps.virtual_from_abs(target)
        if target == src:
            entry["status"] = "in-place"
            return
        if not apply:
            entry["status"] = "planned"
            return
        row_id = 0
        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            target = _unique_target(target)
            if batch_id == 0:
                batch_id = deps.feature_cache.journal_begin()
            row_id = deps.feature_cache.journal_add(batch_id, src, target)
            shutil.move(src, target)
            fp = fp_by_path.get(vpath)
            if recursive and fp:
                rel = os.path.relpath(src, root_abs)
                origin = os.path.dirname(rel)
                if origin and origin != ".":
                    deps.feature_cache.record_origin(fp, origin)
            moved += 1
            entry["target"] = deps.virtual_from_abs(target)
            entry["status"] = "moved"
        except OSError as e:
            deps.feature_cache.journal_remove(row_id)
            entry["status"] = "error"
            errors.append(f"{vpath}: {e}")

    for i, vpath in enumerate(paths):
        c = int(idx[i])
        src = deps.resolve_virtual_path(vpath)
        folder_name = class_names[c] if 0 <= c < len(class_names) else ""
        sub = supervised_mod.folder_subpath(folder_name) if c >= 0 else ""
        if bool(matched[i]) and sub:
            entry = {
                "path": vpath,
                "folder": folder_name,
                "similarity": float(sim[i]),
            }
            _place(vpath, src, sub, entry)
            plan.append(entry)
            continue
        bucket = _generic_bucket(i) if generic_unmatched else None
        if bucket is not None:
            generic += 1
            generic_sub, label = bucket
            entry = {
                "path": vpath,
                "folder": generic_sub,
                "label": label,
                "similarity": float(sim[i]),
                "generic": True,
            }
            _place(vpath, src, generic_sub, entry)
            plan.append(entry)
            continue
        # Too far from every learned folder to belong to one: leave it in place
        # and report why, rather than force it into the nearest.
        unmatched += 1
        plan.append(
            {
                "path": vpath,
                "folder": folder_name,
                "target": vpath,
                "similarity": float(sim[i]),
                "threshold": (
                    float(thresholds[c])
                    if thresholds is not None and 0 <= c < thresholds.size
                    else None
                ),
                "status": "unmatched",
            }
        )

    swept = _sweep_empty_dirs(root_abs) if apply and recursive else 0
    return {
        "ok": True,
        "folder": folder_vpath,
        "tracks": len(paths),
        "moved": moved,
        "generic": generic,
        "unmatched": unmatched,
        "match_percentile": effective_percentile,
        "applied": bool(apply),
        "errors": errors,
        "plan": plan,
        "swept_dirs": swept,
    }


def undo_fanout_supervised(deps: AnalysisDeps) -> dict[str, Any]:
    """Reverse the most recent applied fan-out batch from the move journal.

    Each moved file is restored to its original path, which also recovers the name
    a collision suffix had changed. A target that is gone (already moved again) is
    skipped, and an original path that is occupied is reported as an error rather
    than clobbered. The batch is marked undone either way so a partial failure
    does not strand the journal.
    """
    batch = deps.feature_cache.latest_move_batch()
    if batch is None or not batch["moves"]:
        return {"ok": False, "error": "no fan-out moves to undo"}

    restored = 0
    skipped = 0
    errors: list[str] = []
    for move in reversed(batch["moves"]):
        source, target = move["source"], move["target"]
        if not os.path.exists(target):
            skipped += 1
            continue
        if os.path.exists(source):
            errors.append(f"{target}: {source} already exists")
            continue
        try:
            os.makedirs(os.path.dirname(source), exist_ok=True)
            shutil.move(target, source)
            restored += 1
        except OSError as e:
            errors.append(f"{target}: {e}")
    swept = _sweep_undo_target_dirs(batch["moves"])
    deps.feature_cache.mark_batch_undone(batch["batch_id"])
    return {
        "ok": True,
        "batch_id": batch["batch_id"],
        "total": len(batch["moves"]),
        "restored": restored,
        "skipped": skipped,
        "swept_dirs": swept,
        "errors": errors,
    }


def _sweep_undo_target_dirs(moves: list[dict[str, Any]]) -> int:
    """Remove empty folders created by a fan-out, bounded to its root.

    The fan-out root is the deepest directory containing every move's source and
    target; cleanup never climbs to or above it, so an unrelated tree sharing an
    ancestor can never be touched.
    """
    if not moves:
        return 0
    dirs: set[str] = set()
    for move in moves:
        dirs.add(os.path.dirname(move["source"]))
        dirs.add(os.path.dirname(move["target"]))
    try:
        root = os.path.commonpath(list(dirs))
    except ValueError:
        return 0
    # Candidate target parents (and their ancestors below the root), deepest first.
    candidates: set[str] = set()
    for move in moves:
        cur = os.path.dirname(move["target"])
        while cur and os.path.abspath(cur) != os.path.abspath(root):
            candidates.add(cur)
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    swept = 0
    for d in sorted(candidates, key=lambda p: p.count(os.sep), reverse=True):
        try:
            os.rmdir(d)
            swept += 1
        except OSError:
            pass
    return swept


# ──────────────────────────────────────────────────────────────
# Enqueue helpers
# ──────────────────────────────────────────────────────────────


def _presence_sets(
    feature_cache: Any,
    source_versions: dict[str, int],
    fingerprints: Sequence[str],
) -> dict[str, set[str]]:
    """Which fingerprints have rows per source, using presence-only reads.

    Real :class:`FeatureCache` answers one batched query; test fakes that only
    implement ``get_all`` fall back to it so their contracts stay unchanged.
    """
    if not source_versions:
        return {}
    fps = list(fingerprints)
    if not fps:
        return {source: set() for source in source_versions}
    presence = getattr(feature_cache, "presence", None)
    if callable(presence):
        try:
            raw = presence(dict(source_versions), fps)
            return {
                source: set((raw.get(source) or {}).keys())
                for source in source_versions
            }
        except Exception:
            log.debug("FeatureCache.presence failed; falling back to get_all", exc_info=True)
    out: dict[str, set[str]] = {}
    getter = getattr(feature_cache, "get_all", None)
    if callable(getter):
        for source, version in source_versions.items():
            try:
                out[source] = set(getter(source, fps, version=version).keys())
            except Exception:
                out[source] = set()
        return out
    has_fn = getattr(feature_cache, "has", None)
    if callable(has_fn):
        for source, version in source_versions.items():
            out[source] = {
                fp for fp in fps if has_fn(source, fp, version=version)
            }
    else:
        out = {source: set() for source in source_versions}
    return out


#: Per-track kinds whose cached vectors feed clustering.
CLUSTER_INPUT_KINDS: tuple[str, ...] = (
    KIND_FEATURES,
    KIND_MAEST,
    KIND_MERT,
    KIND_CLAP,
)

#: Kinds whose cached vectors feed the supervised head's input recipe.
SUPERVISED_INPUT_KINDS: tuple[str, ...] = (
    KIND_FEATURES,
    KIND_MAEST,
    KIND_MERT,
    KIND_CLAP,
)


def _all_idle(stats_by_kind: dict[str, Any], kinds: Sequence[str]) -> bool:
    return all(
        (stats_by_kind.get(kind) is None or stats_by_kind[kind].outstanding == 0)
        for kind in kinds
    )


def should_enqueue_cluster(kind: str, stats_by_kind: dict[str, Any]) -> bool:
    """Whether a drained *kind* is the point to start (or re-run) clustering.

    Clustering consumes every per-track vector block, so waiting until the last
    producer drains avoids re-clustering (and re-warming five layouts) on each
    intermediate drain with a half-populated cache. Metadata-only stages
    (``structure``/``scan``) are not clustering inputs and never trigger it.
    """
    if kind == KIND_SUPERVISED:
        return True
    if kind not in CLUSTER_INPUT_KINDS:
        return False
    return _all_idle(stats_by_kind, CLUSTER_INPUT_KINDS)


def should_enqueue_cluster_after_ingest(
    queued: dict[str, int] | None, stats_by_kind: dict[str, Any]
) -> bool:
    """Whether an ingest commit should queue its own cluster pass.

    Per-track work queued by the same ingest will drain through the normal
    stage-drain hook, which queues one coalesced cluster pass once every vector
    producer is idle. Queuing here while anything is queued or already running
    would run a library-wide cluster pass mid-ingest for every committed file
    (a ``looot`` of uploads = a cluster pass per wave). Only a file that needed
    no per-track work at all (e.g. an already-analyzed fingerprint) clusters
    immediately, so it still reaches the map without waiting for a drain.
    """
    if any(int(n or 0) > 0 for n in (queued or {}).values()):
        return False
    return _all_idle(stats_by_kind, CLUSTER_INPUT_KINDS)





def should_enqueue_supervised(
    kind: str, stats_by_kind: dict[str, Any]
) -> bool:
    """Whether a drained *kind* is the point for the first auto-trained head.

    The head's input spans MAEST (+ layer-7), MERT, rhythm and CLAP; training
    while any of those is still running would bake a missing block into the input
    recipe and force a later manual retrain.
    """
    if kind not in SUPERVISED_INPUT_KINDS:
        return False
    if stats_by_kind.get(kind) is not None and stats_by_kind[kind].outstanding > 0:
        return False
    return _all_idle(stats_by_kind, SUPERVISED_INPUT_KINDS)


def _track_job_payload(path: str, library: str | None = None) -> dict[str, Any]:
    """Per-track job payload; non-legacy libraries tag their jobs with the id.

    The tag lets the worker's drained event name the libraries that completed
    work so follow-up clustering/layout jobs target the right library. Legacy
    jobs omit the key to keep pre-existing payloads/rows unchanged.
    """
    lib = library or current_library_id()
    if lib and lib != LEGACY_LIBRARY_ID:
        return {"path": path, "library": lib}
    return {"path": path}


def _library_dedupe_key(base: str, library: str | None = None) -> tuple[str, str]:
    """(library id, dedupe key): legacy keeps its historic bare key."""
    lib = library or current_library_id()
    if lib and lib != LEGACY_LIBRARY_ID:
        return lib, f"{base}:{lib}"
    return LEGACY_LIBRARY_ID, base


def enqueue_library_work(
    queue: JobQueue,
    infos: list[dict[str, Any]],
    *,
    deps: AnalysisDeps,
    kinds: Sequence[str] = (KIND_FEATURES, KIND_MAEST),
    priority_paths: Sequence[str] = (),
    force: bool = False,
    revive_failed: bool = False,
) -> dict[str, int]:
    """Queue per-track analysis for tracks that still need it.

    Work is filtered against the cache *before* enqueueing so the queue reflects
    outstanding work rather than the whole library — which is what makes the
    progress numbers meaningful.

    A track that is in that filtered list always gets a runnable job: a *done*
    queue row for it is revived, because the cache — not the queue — is the source
    of truth. Without this a source-version bump (which blanks the stale rows on
    load) would never re-queue its backfill: the cache says the work is missing
    while the queue still calls it done. *force* only widens the cache filter to
    include already-cached tracks.

    *revive_failed* additionally revives terminally-failed rows. Automatic
    keep-warm enqueues and the version-purge backfill leave it off so a genuinely
    broken file is not retried on every call; explicit retriggers set it.
    """
    fc = deps.feature_cache
    queued: dict[str, int] = {}

    fps = [t["fingerprint"] for t in infos if t.get("fingerprint")]
    # Presence-only: we only test membership. The old per-source ``get_all``
    # decoded every blob (including the 2304-D layer-7 and CLAP vectors) into the
    # LRU just to check keys, on every keep-warm/backfill enqueue.
    wanted_versions: dict[str, int] = {}
    if KIND_FEATURES in kinds:
        wanted_versions["rhythm"] = deps.rhythm_version
        wanted_versions["features"] = deps.features_version
    if KIND_MAEST in kinds:
        wanted_versions["maest"] = deps.maest_version
        # Excerpt vectors shipped after the pooled MAEST pair, so a track can be
        # "analysed" yet still lack them; the queue re-runs it once to backfill.
        wanted_versions["maest_excerpts"] = deps.maest_version
        wanted_versions["maest_excerpts_logits"] = deps.maest_version
        # Layer-7 shipped after the pooled pair too; when genre_full is active a
        # row missing it is re-queued on the same MAEST job (single-pass capture).
        if deps.layer7_enabled:
            wanted_versions["maest_layer7"] = deps.maest_layer7_version
            wanted_versions["maest_excerpts_layer7"] = deps.maest_layer7_version
    if KIND_MERT in kinds and deps.mert_enabled:
        for source in MERT_LAYER_SOURCES:
            wanted_versions[source] = deps.mert_version
        wanted_versions["mert_excerpts"] = deps.mert_version
    if KIND_CLAP in kinds:
        wanted_versions["clap"] = deps.clap_version
        # Segment vectors shipped after the pooled CLAP mean, so a track can be
        # "analysed" yet still lack them; the queue re-runs it once to backfill.
        wanted_versions["clap_segments"] = deps.clap_version
    if KIND_STRUCTURE in kinds:
        wanted_versions["structure"] = deps.structure_version
    presence = _presence_sets(fc, wanted_versions, fps)
    have_maest = presence.get("maest", set())
    have_excerpts = presence.get("maest_excerpts", set())
    have_excerpt_logits = presence.get("maest_excerpts_logits", set())
    have_maest_layer7 = presence.get("maest_layer7", set())
    have_layer7_excerpts = presence.get("maest_excerpts_layer7", set())
    have_mert = set(fps)
    if KIND_MERT in kinds and deps.mert_enabled:
        for source in MERT_LAYER_SOURCES:
            have_mert &= set(presence.get(source, set()))
        have_mert &= set(presence.get("mert_excerpts", set()))
    else:
        have_mert.clear()
    have_rhythm = presence.get("rhythm", set())
    have_feats = presence.get("features", set())
    have_clap = presence.get("clap", set())
    have_clap_segments = presence.get("clap_segments", set())
    have_structure = presence.get("structure", set())

    if KIND_INGEST in kinds:
        items = [(t["path"], _track_job_payload(t["path"])) for t in infos]
        queued[KIND_INGEST] = queue.enqueue_many(
            KIND_INGEST,
            items,
            priority=40,
            requeue_terminal=True,
            requeue_failed=revive_failed,
        )

    if KIND_SCAN in kinds:
        items = [(t["path"], _track_job_payload(t["path"])) for t in infos]
        queued[KIND_SCAN] = queue.enqueue_many(
            KIND_SCAN, items, priority=50, requeue_terminal=force
        )

    if KIND_FEATURES in kinds:
        items = [
            (t["path"], _track_job_payload(t["path"]))
            for t in infos
            if t.get("fingerprint")
            and (
                force
                or t["fingerprint"] not in have_rhythm
                or t["fingerprint"] not in have_feats
            )
        ]
        queued[KIND_FEATURES] = queue.enqueue_many(
            KIND_FEATURES,
            items,
            priority=100,
            requeue_terminal=True,
            requeue_failed=revive_failed,
        )

    if KIND_MAEST in kinds:
        items = [
            (t["path"], _track_job_payload(t["path"]))
            for t in infos
            if t.get("fingerprint")
            and (
                force
                or t["fingerprint"] not in have_maest
                or t["fingerprint"] not in have_excerpts
                or t["fingerprint"] not in have_excerpt_logits
                or (
                    deps.layer7_enabled
                    and (
                        t["fingerprint"] not in have_maest_layer7
                        or t["fingerprint"] not in have_layer7_excerpts
                    )
                )
            )
        ]
        queued[KIND_MAEST] = queue.enqueue_many(
            KIND_MAEST,
            items,
            priority=100,
            requeue_terminal=True,
            requeue_failed=revive_failed,
        )

    # MERT is its own kind/worker and is skipped entirely when the server is not
    # opted into genre_full (or was started with --no-mert): the worker gates on
    # model readiness, so enqueueing would leave jobs pending forever.
    if KIND_MERT in kinds and deps.mert_enabled:
        items = [
            (t["path"], _track_job_payload(t["path"]))
            for t in infos
            if t.get("fingerprint")
            and (force or t["fingerprint"] not in have_mert)
        ]
        queued[KIND_MERT] = queue.enqueue_many(
            KIND_MERT,
            items,
            priority=108,
            requeue_terminal=True,
            requeue_failed=revive_failed,
        )

    if KIND_STRUCTURE in kinds:
        items = [
            (t["path"], _track_job_payload(t["path"]))
            for t in infos
            if t.get("fingerprint")
            and (force or t["fingerprint"] not in have_structure)
        ]
        queued[KIND_STRUCTURE] = queue.enqueue_many(
            KIND_STRUCTURE,
            items,
            priority=105,
            requeue_terminal=True,
            requeue_failed=revive_failed,
        )

    # CLAP is skipped entirely when the server runs with --no-clap: the worker
    # gates on model readiness, so enqueueing would leave jobs pending forever.
    if KIND_CLAP in kinds and deps.clap_enabled:
        items = [
            (t["path"], _track_job_payload(t["path"]))
            for t in infos
            if t.get("fingerprint")
            and (
                force
                or t["fingerprint"] not in have_clap
                or t["fingerprint"] not in have_clap_segments
            )
        ]
        queued[KIND_CLAP] = queue.enqueue_many(
            KIND_CLAP,
            items,
            priority=110,
            requeue_terminal=True,
            requeue_failed=revive_failed,
        )

    if priority_paths:
        wanted = list(priority_paths)
        for kind in (
            KIND_FEATURES,
            KIND_STRUCTURE,
            KIND_MAEST,
            KIND_MERT,
            KIND_CLAP,
        ):
            if kind in kinds and (kind != KIND_CLAP or deps.clap_enabled):
                if kind != KIND_MERT or deps.mert_enabled:
                    queue.prioritize(kind, wanted, priority=0)

    return queued


def enqueue_clustering(
    queue: JobQueue,
    *,
    reason: str = "library-change",
    library: str | None = None,
) -> int:
    """Request one library-wide re-cluster.

    All pending requests for one library collapse onto one dedupe key (``"library"``
    for the legacy admin library, ``"library:<id>"`` for user libraries), so a
    burst of filesystem events cannot queue a burst of expensive re-clusters.
    """
    lib, key = _library_dedupe_key("library", library)
    payload: dict[str, Any] = {"reason": reason}
    if lib != LEGACY_LIBRARY_ID:
        payload["library"] = lib
    return queue.enqueue_many(
        KIND_CLUSTER,
        [(key, payload)],
        priority=200,
        requeue_terminal=True,
        # Clustering is a singleton recompute: a terminally failed row must not
        # permanently block future manual/startup/drain retriggers.
        requeue_failed=True,
    )


def _view_source_weights(
    lens_id: str, view: dict[str, Any] | None
) -> dict[str, float] | None:
    """Source weights the view carries for *lens_id*, or ``None`` for its default.

    The route stamps the request's raw ``proj.source_weights`` (``None`` for the
    unweighted combined lens) plus ``weights_lens`` naming the single lens the
    weights describe. Only that lens may consume them: a custom genre weight
    vector must not leak into the combined lens's prefetch (and vice versa).
    Weights equal to the lens's canonical defaults collapse to ``None`` so the
    default view keeps its bare dedupe key.
    """
    if not view or view.get("weights_lens") != lens_id:
        return None
    raw = view.get("source_weights")
    if not isinstance(raw, dict) or not raw:
        return None
    if lens_id == GENRE_FULL_LENS.id:
        defaults = recipe_for("genre_full").weights
    elif lens_id == "combined":
        defaults = FROZEN_SOURCE_WEIGHTS
    else:
        return None
    weights = {str(k): float(v) for k, v in raw.items()}
    keys = set(defaults) | set(weights)
    if all(
        f"{weights.get(k, float(defaults.get(k, 0.0))):.6g}"
        == f"{float(defaults.get(k, 0.0)):.6g}"
        for k in keys
    ):
        return None
    return weights


def _layout_view_key(lens_id: str, view: dict[str, Any] | None) -> str:
    """Stable dedupe key for one (lens, view-variant) pair.

    Default 2-D library views keep the bare lens id (existing queue rows and
    status labels stay unchanged). Non-default options encode only what changes
    the layout revision: dimensionality, fit scope, external fit scope, an
    iteration budget that deviates from that lens's recipe default, tuning
    deviations, and custom source weights for the lens they describe.
    """
    if not view:
        return lens_id
    dims = int(view.get("dims") or 2)
    fit_scope = str(view.get("fit_scope") or "library").strip().lower()
    include_external = bool(view.get("include_external"))
    recipe = recipe_for("genre_full" if lens_id == "genre_full" else None)
    n_iter = view.get("tsne_n_iter")
    early = view.get("tsne_early_exaggeration_iter")
    perplexity = view.get("perplexity")
    method = str(view.get("method") or DEFAULT_PROJECTION_METHOD)
    parts: list[str] = []
    if dims != 2:
        parts.append(f"d{dims}")
    if fit_scope != "library":
        parts.append(fit_scope)
    # External tracks are only fitted when 3-D always fits all or fit_scope=all;
    # a library-scope 2-D fit is identical whether externals are displayed.
    if include_external and (dims == 3 or fit_scope != "library"):
        parts.append("ext")
    if n_iter is not None and int(n_iter) != recipe.tsne_n_iter:
        parts.append(f"n{int(n_iter)}")
    if early is not None and int(early) != recipe.tsne_early_exaggeration_iter:
        parts.append(f"e{int(early)}")
    if perplexity is not None:
        parts.append(f"p{float(perplexity):g}")
    if method != DEFAULT_PROJECTION_METHOD:
        parts.append(f"m{method}")
    tuning = view.get("tuning")
    if isinstance(tuning, dict):
        for key in sorted(tuning):
            parts.append(f"t:{key}={tuning[key]}")
    weights = _view_source_weights(lens_id, view)
    if weights is not None:
        spec = ",".join(f"{k}:{weights[k]:.6g}" for k in sorted(weights))
        parts.append(f"w={spec}")
    return lens_id if not parts else lens_id + "|" + "|".join(parts)


def enqueue_layouts(
    queue: JobQueue,
    lens_ids: Sequence[str],
    *,
    reason: str = "cluster-drained",
    view: dict[str, Any] | None = None,
    requeue_terminal: bool = True,
    library: str | None = None,
    priority: int = 300,
) -> int:
    """Request one layout-prefetch job per lens (optionally per view variant).

    ``(kind, dedupe_key)`` uniqueness collapses repeats, so a burst of drains
    cannot queue a burst of fits; ``requeue_terminal`` revives the completed rows
    so the next drain re-checks the revision. *view* carries optional dims /
    fit scope / external / iteration-budget / source-weight options so a 3-D,
    refit or re-weighted view has its own job instead of aliasing another's.
    A lower *priority* number jumps ahead; it also raises an existing pending
    job with the same dedupe key (so a user-view request overtakes a queued
    startup pre-bake for the same lens/view).
    """
    view_payload = dict(view) if view is not None else None
    lib = library or current_library_id()
    items = []
    keys: list[str] = []
    for lens_id in lens_ids:
        payload: dict[str, Any] = {"lens": lens_id, "reason": reason}
        if view_payload is not None:
            payload["view"] = view_payload
        key = _layout_view_key(lens_id, view_payload)
        if lib and lib != LEGACY_LIBRARY_ID:
            payload["library"] = lib
            key = f"{lib}:{key}"
        items.append((key, payload))
        keys.append(key)
    inserted = queue.enqueue_many(
        KIND_LAYOUT,
        items,
        priority=priority,
        requeue_terminal=requeue_terminal,
    )
    # ``enqueue_many`` leaves an existing pending row (and its old priority)
    # untouched. A lower-priority-number request must still overtake it.
    queue.prioritize(KIND_LAYOUT, keys, priority=priority)
    return inserted


def enqueue_supervised(
    queue: JobQueue,
    *,
    reason: str = "manual",
    folders: Sequence[str] | None = None,
    library: str | None = None,
) -> int:
    """Request one supervised-head training run.

    Like clustering it is a singleton on the ``"library"`` dedupe key, because a
    retrain is whole-head by nature and repeated requests must coalesce. *folders*
    restricts the training labels to those virtual folders; the payload carries the
    selection so the handler knows what to train on.
    """
    lib, key = _library_dedupe_key("library", library)
    payload: dict[str, Any] = {"reason": reason}
    if folders:
        payload["folders"] = [str(f) for f in folders]
    if lib != LEGACY_LIBRARY_ID:
        payload["library"] = lib
    return queue.enqueue_many(
        KIND_SUPERVISED,
        [(key, payload)],
        priority=150,
        requeue_terminal=True,
    )
