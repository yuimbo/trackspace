"""Process-wide Trackspace runtime: caches, roots, analysis queue, SSE, thread pool."""

from __future__ import annotations

import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from watchdog.observers import Observer

from backend.cache import TrackCache
from backend.embeddings.feature_cache import (
    LIBRARY_MEMORY_BYTES,
    LIBRARY_MEMORY_ENTRIES,
    FeatureCache,
)
from backend.jobs import JobQueue, WorkerPool
from backend.services.analysis_pipeline import LibraryClusterStores
from backend.services.library_registry import project_users_dir
from backend.services.embedding_broadcaster import EmbeddingBroadcaster
from backend.services.embedding_status_cache import EmbeddingStatusCache
from backend.services.similarity import SimilarityIndex

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(PKG_DIR)


@dataclass
class TrackspaceState:
    """Single bag of mutable services and library roots for one server process."""

    data_dir: str
    dist_dir: str
    thread_pool: ThreadPoolExecutor
    #: Dedicated pool for user projection fits: a long layout fit must neither
    #: wait behind library scans nor starve their workers. Fits are serialised
    #: by the projection slot, so a small bounded pool is enough to let cached
    #: requests through while a fit runs.
    projection_executor: ThreadPoolExecutor
    track_cache: TrackCache
    feature_cache: FeatureCache
    embed_broadcaster: EmbeddingBroadcaster
    status_cache: EmbeddingStatusCache
    roots: OrderedDict[str, str]
    roots_state_path: str
    #: Durable analysis queue — survives restarts, so work resumes where it stopped.
    job_queue: JobQueue
    #: Background workers, one per job kind.
    workers: WorkerPool
    #: Per-library latest multi-resolution clustering (legacy facade when accessed
    #: without an explicit library; see ``LibraryClusterStores``).
    clusters: LibraryClusterStores
    #: Lazily-built cosine index over the composite vectors (inspect card).
    similarity: SimilarityIndex
    observer: Observer | None = None
    root_watches: dict[str, object] = field(default_factory=dict)
    music_root: str = ""
    #: Root of per-user library storage (``<project>/users`` by default).
    users_dir: str = ""
    #: Root ids registered only to imprint an external folder (scan/analyse/fan-out)
    #: and removed when the imprint finishes — they are not part of the library.
    temp_roots: set[str] = field(default_factory=set)
    #: Per-root role: ``"library"`` (default) or ``"external"``. External roots are
    #: analysed and laid out like any other, but are kept out of the default view and
    #: the supervised head's training labels. Missing ids mean ``"library"``.
    root_roles: dict[str, str] = field(default_factory=dict)

    @classmethod
    def create(cls, data_dir: str | None = None) -> TrackspaceState:
        # ``TRACKSPACE_DATA_DIR`` lets tests and throwaway runs point caches,
        # roots, and the job queue at a scratch directory instead of the real one.
        data_dir = (
            data_dir
            or os.environ.get("TRACKSPACE_DATA_DIR")
            or os.path.join(PROJECT_DIR, "data")
        )
        os.makedirs(data_dir, exist_ok=True)
        dist_dir = os.path.join(PROJECT_DIR, "frontend", "dist")
        # Sibling of data_dir: in production <project>/users, while scratch
        # states (tests) get <tmp>/users instead of the real directory.
        users_dir = project_users_dir(data_dir)
        job_queue = JobQueue(os.path.join(data_dir, "jobs.db"))
        return cls(
            data_dir=data_dir,
            dist_dir=dist_dir,
            users_dir=users_dir,
            thread_pool=ThreadPoolExecutor(
                max_workers=min(32, (os.cpu_count() or 4) * 4),
            ),
            projection_executor=ThreadPoolExecutor(
                max_workers=2,
                thread_name_prefix="trackspace-projection",
            ),
            # Sized to hold the whole library in memory: a smaller LRU thrashes on
            # a library-wide scan and every page load re-hits SQLite per track.
            track_cache=TrackCache(
                os.path.join(data_dir, "track_cache.db"), max_memory=20000
            ),
            feature_cache=FeatureCache(
                os.path.join(data_dir, "audio_features.db"),
                max_memory=LIBRARY_MEMORY_ENTRIES,
                max_memory_bytes=LIBRARY_MEMORY_BYTES,
            ),
            embed_broadcaster=EmbeddingBroadcaster(),
            status_cache=EmbeddingStatusCache(
                track_infos_max=8,
                status_coverage_max=48,
            ),
            roots=OrderedDict(),
            roots_state_path=os.path.join(data_dir, "roots.json"),
            job_queue=job_queue,
            workers=WorkerPool(job_queue),
            clusters=LibraryClusterStores(),
            similarity=SimilarityIndex(),
        )

    def close(self) -> None:
        """Stop workers and bounded executors owned by this state."""
        self.workers.stop_all()
        self.projection_executor.shutdown(wait=False, cancel_futures=True)
        self.thread_pool.shutdown(wait=False, cancel_futures=True)
