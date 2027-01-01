"""Filesystem watchdog handler — cache remaps on move + background ingest for new audio files."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from watchdog.events import DirMovedEvent, FileCreatedEvent, FileMovedEvent, FileSystemEventHandler

log = logging.getLogger(__name__)


@dataclass
class FilesystemWatchDeps:
    track_cache: Any
    cached_read_all: Callable[[str], dict[str, Any]]
    virtual_from_abs: Callable[[str], str]
    #: Kept by name for app.py wiring; true for any accepted audio file.
    is_mp3_path: Callable[[str], bool]
    #: Queue analysis for one newly-seen virtual path (durable; see backend.jobs).
    #: Model handles, cache versions, and the old embed_status flag are gone —
    #: the watcher only reports *that* a file appeared; the queue decides what
    #: to do about it and when.
    enqueue_track: Callable[[str], None] | None = None
    #: The track set or folder paths changed (move/rename/new file). Library-wide
    #: clustering holds path keyed results, so it must be re-run even when the
    #: content is already cached and no per-track job drains.
    on_library_changed: Callable[[], None] | None = None


class TrackspaceFilesystemHandler(FileSystemEventHandler):
    """Remap track cache on moves; ingest new audio files (tags + optional CLAP embedding)."""

    _SETTLE_SECS = 3.0
    _SETTLE_POLLS = 3
    #: Bounded ingest concurrency: each new file waits out the settle window and
    #: reads tags + fingerprint (fpcalc), so an unbounded thread per event would
    #: spawn dozens of concurrent readers on a bulk drop.
    _MAX_INGEST_WORKERS = 4

    def __init__(self, deps: FilesystemWatchDeps) -> None:
        self._deps = deps
        self._ingest_lock = threading.Lock()
        self._ingest_pool: ThreadPoolExecutor | None = None

    def _submit_ingest(self, abs_path: str) -> None:
        with self._ingest_lock:
            if self._ingest_pool is None:
                self._ingest_pool = ThreadPoolExecutor(
                    max_workers=self._MAX_INGEST_WORKERS,
                    thread_name_prefix="watch-ingest",
                )
            pool = self._ingest_pool
        try:
            pool.submit(self._ingest_new, abs_path)
        except RuntimeError:
            log.exception("Watchdog: could not schedule ingest for %s", abs_path)

    def _notify_library_changed(self) -> None:
        cb = self._deps.on_library_changed
        if cb is None:
            return
        try:
            cb()
        except Exception:
            log.exception("Watchdog: library-changed hook failed")

    def on_moved(self, event) -> None:
        d = self._deps
        if isinstance(event, DirMovedEvent):
            old_prefix = event.src_path.rstrip(os.sep) + os.sep
            new_prefix = event.dest_path.rstrip(os.sep) + os.sep
            d.track_cache.remap_prefix(old_prefix, new_prefix)
            self._notify_library_changed()
        elif isinstance(event, FileMovedEvent):
            d.track_cache.remap(event.src_path, event.dest_path)
            self._notify_library_changed()
            if d.is_mp3_path(event.dest_path):
                self._submit_ingest(event.dest_path)

    def on_created(self, event) -> None:
        d = self._deps
        if isinstance(event, FileCreatedEvent) and d.is_mp3_path(event.src_path):
            self._submit_ingest(event.src_path)

    def _ingest_new(self, abs_path: str) -> None:
        d = self._deps
        prev_size = -1
        for _ in range(self._SETTLE_POLLS):
            time.sleep(self._SETTLE_SECS / self._SETTLE_POLLS)
            try:
                cur_size = os.path.getsize(abs_path)
            except OSError:
                return
            if cur_size == prev_size:
                break
            prev_size = cur_size

        if not os.path.isfile(abs_path):
            return

        try:
            data = d.cached_read_all(abs_path)
        except Exception:
            log.exception("Watchdog: failed to read new file %s", abs_path)
            return

        rel_path = d.virtual_from_abs(abs_path)
        log.info("Watchdog: ingested %s", rel_path)

        if not data.get("fingerprint"):
            return

        # Hand the work to the durable queue rather than spawning an analysis
        # thread here. A burst of file events therefore produces queued jobs
        # (deduped, resumable, retried) instead of racing threads guarded by a
        # single global "running" flag that dropped work when it was set.
        if d.enqueue_track is not None:
            try:
                d.enqueue_track(rel_path)
            except Exception:
                log.exception("Watchdog: failed to queue analysis for %s", rel_path)
        # A new file whose fingerprint is already fully cached enqueues no
        # per-track work, so no drain would refresh the path-keyed clusters.
        self._notify_library_changed()
