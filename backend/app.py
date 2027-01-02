#!/usr/bin/env python3
"""Trackspace – organise music in an embedding space.  Flask backend."""

import contextvars
import hashlib
import os
import logging
import argparse
import threading
import time
from dataclasses import replace
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from flask import Flask, has_request_context

from backend.process_limits import raise_nofile_limit

raise_nofile_limit()

from backend.runtime_logging import configure_runtime_logging

from watchdog.observers import Observer

from backend.metadata import METADATA_VERSION, read_all
from backend.fingerprint import compute_fingerprint, fpcalc_slots
from backend import audio_features
from backend import embeddings
from backend import tempo_evidence
from backend.embeddings import allmusiccaps as clap_mod
from backend.embeddings import maest as maest_mod
from backend.embeddings import mert as mert_mod
from backend.embeddings import rhythm_features as rhythm_mod
from backend.embeddings import supervised as supervised_mod
from backend.embeddings.allmusiccaps import EMBEDDING_VERSION
from backend.embeddings.librosa_audio_features import FEATURES_VERSION
from backend.embeddings.maest import MAEST_LAYER7_VERSION, MAEST_VERSION
from backend.embeddings.mert import MERT_VERSION
from backend.embeddings.mert_layers import MERT_LAYER_SOURCES
from backend.embeddings.rhythm_features import RHYTHM_VERSION
from backend.embeddings.structure import STRUCTURE_VERSION
from backend.embeddings.coverage import (
    SourceVersions,
    batch_fetch_maps,
    coverage_payload,
)
from backend.jobs import (
    JobQueue,
    JobWorker,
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
    KIND_TEMPO,
)
from backend.embeddings.projection_config import (
    DEFAULT_PROJECTION_METHOD,
    GENRE_FULL_LENS,
    PROJECTION_LENS_IDS,
    PROJECTION_LENSES,
    PROJECTION_MAP_METHODS,
)
from backend.services.analysis_pipeline import (
    AnalysisDeps,
    CLUSTER_INPUT_KINDS,
    _view_source_weights,
    enqueue_clustering,
    enqueue_layouts,
    enqueue_library_work,
    enqueue_supervised,
    should_enqueue_cluster,
    should_enqueue_cluster_after_ingest,
    should_enqueue_supervised,
    supervised_run_id,
    make_clap_handler,
    make_cluster_handler,
    make_features_handler,
    make_layout_handler,
    make_maest_handler,
    make_mert_handler,
    make_scan_handler,
    make_structure_handler,
    make_supervised_handler,
    make_tempo_evidence_handler,
)
from backend.services.ingest import make_ingest_handler
from backend.services.uploads import UploadManager
from backend.services.tempo_corrections import TempoCorrectionStore
from backend.services.dir_colors import dir_color
from backend.services.folder_anchors import FolderAnchors
from backend.services.layout_revision_for_status import layout_revision_for_projection
from backend.services.lens_layout import compute_lens_projection
from backend.services.library_scan import (
    emit_scan_progress_events,
    prefetch_track_cache,
)
from backend.services.roots_registry import (
    add_root as roots_add,
    load_roots_state as roots_load,
    remove_root as roots_remove,
    save_roots_state as roots_save,
    set_root_role as roots_set_role,
)
from backend.services.parallel_reads import iter_parallel_reads, read_paths_parallel
from backend.services.projection_request import (
    ProjectionParams,
    embedding_projection_query_fingerprint,
    parse_projection_params,
    projection_params_for_lens,
    projection_params_for_recipe,
)
from backend.services.track_payload import (
    build_track_list as build_track_list_service,
    track_dict_from_read as track_dict_from_read_service,
)
from backend.services.audio_formats import is_audio as is_audio_service
from backend.services.users import UserStore
from backend.services.library_registry import LibraryRegistry
from backend.services.library_context import (
    LEGACY_LIBRARY_ID,
    current_library_id,
    library_context,
)
from backend.services.access import (
    can_view_external_roots,
    can_view_root,
    principal,
)
from backend.services.virtual_paths import (
    list_mp3s as list_mp3s_service,
    resolve_virtual_path as resolve_virtual_path_service,
    root_and_rel_from_virtual as root_and_rel_from_virtual_service,
    virtual_from_abs as virtual_from_abs_service,
)
from backend.factory import TrackspaceBlueprintDeps, create_app
from backend.fs_watch import FilesystemWatchDeps, TrackspaceFilesystemHandler
from backend.services.read_only import (
    ReadOnlyMiddleware,
    request_read_only_state,
)
from backend.sse import sse_response
from backend.trackspace_state import PKG_DIR, TrackspaceState

log = logging.getLogger(__name__)


class _ContextPropagatingExecutor:
    """Executor proxy that runs submitted work inside a copy of the caller context.

    Route helpers read the current request's read-only flag from a ContextVar;
    worker threads spawned by the shared thread pool must inherit it so
    ``/api/tracks`` on the user port stays cached-only while admin keeps the
    full metadata/fingerprint path.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
        ctx = contextvars.copy_context()
        return self._inner.submit(ctx.run, fn, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


#: Versioned cache sources and the constant that owns each version. One map so the
#: startup purge and its report can never disagree about which sources exist.
SOURCE_VERSIONS: dict[str, int] = {
    "clap": EMBEDDING_VERSION,
    "clap_segments": EMBEDDING_VERSION,
    "clap_segment_pos": EMBEDDING_VERSION,
    "features": FEATURES_VERSION,
    "maest": MAEST_VERSION,
    "maest_layer7": MAEST_LAYER7_VERSION,
    **{source: MERT_VERSION for source in MERT_LAYER_SOURCES},
    "mert_excerpts": MERT_VERSION,
    "rhythm": RHYTHM_VERSION,
    "structure": STRUCTURE_VERSION,
    "tempo_grid": tempo_evidence.VERSION,
}

#: Which job kind re-runs each versioned cache source, so a startup purge can
#: enqueue exactly the backfill it created. Several sources share one stage (CLAP
#: writes its pooled vector, segment vectors and positions in one pass; the
#: MAEST stage also writes the layer-7 vector captured in the same forward).
PURGED_SOURCE_KINDS: dict[str, str] = {
    "clap": KIND_CLAP,
    "clap_segments": KIND_CLAP,
    "clap_segment_pos": KIND_CLAP,
    "features": KIND_FEATURES,
    "maest": KIND_MAEST,
    "maest_layer7": KIND_MAEST,
    **{source: KIND_MERT for source in MERT_LAYER_SOURCES},
    "mert_excerpts": KIND_MERT,
    "rhythm": KIND_FEATURES,
    "structure": KIND_STRUCTURE,
    "tempo_grid": KIND_TEMPO,
}

#: CPU pool defaults derive from ``os.cpu_count()`` (scaled by
#: ``TRACKSPACE_CPU_BUDGET`` when the host should not be saturated). Stage-specific
#: env vars still override them.
#:
#: Processes used to drain the CPU-bound ``features`` stage. madmom's BLSTM
#: forward pass is GIL-bound, so this stage scales across *processes*, not threads
#: (see ``backend/services/features_worker.py``). Measured on a 64-track real
#: sample: 51 → 134 tracks/min at 1 → 4 processes, with 8 adding little more.
#: Override with ``TRACKSPACE_FEATURES_WORKERS``.
def _default_features_workers(cpu_budget: int) -> int:
    return min(6, max(2, cpu_budget // 4))


#: Structure detection decodes with ``soundfile``, whose reads release the GIL, so
#: threads scale (near-linearly to 8 workers) without the spawn cost the features
#: process pool pays. Override with ``TRACKSPACE_STRUCTURE_WORKERS``.
def _default_structure_workers(cpu_budget: int) -> int:
    return min(8, max(4, cpu_budget // 2))


def _cpu_budget() -> int:
    """Cores available to derived CPU pools (``TRACKSPACE_CPU_BUDGET`` or cpu_count)."""
    return _int_env("TRACKSPACE_CPU_BUDGET", os.cpu_count() or 4)


def _scan_batch_size() -> int:
    """Scan batch size: ``TRACKSPACE_SCAN_BATCH`` or ~3 fpcalc waves (min 8)."""
    return _int_env(
        "TRACKSPACE_SCAN_BATCH", max(8, fpcalc_slots() * 3)
    )

#: AllMusicCaps embedding batch (tracks per batch; 3 excerpts each). Override
#: with ``TRACKSPACE_CLAP_BATCH`` (legacy env name retained).
DEFAULT_CLAP_BATCH = 8

#: MAEST is saturated at 4 (measured 310 -> 306 ms/track from 4 to 8).
#: Override with ``TRACKSPACE_MAEST_BATCH``.
DEFAULT_MAEST_BATCH = 4

#: MERT batch (tracks per batch; 3 excerpts each). Override with
#: ``TRACKSPACE_MERT_BATCH``.
DEFAULT_MERT_BATCH = 4


def _features_worker_count() -> int:
    """``TRACKSPACE_FEATURES_WORKERS`` if valid, else the CPU-derived default."""
    return _int_env(
        "TRACKSPACE_FEATURES_WORKERS",
        _default_features_workers(_cpu_budget()),
    )


def _int_env(name: str, default: int) -> int:
    """A positive int from *name*, or *default* (with a warning) when invalid."""
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        n = int(raw)
    except ValueError:
        log.warning("%s=%r is not an integer; using %d", name, raw, default)
        return default
    if n < 1:
        log.warning("%s=%d < 1; using %d", name, n, default)
        return default
    return n


def _clap_batch_size() -> int:
    return _int_env("TRACKSPACE_CLAP_BATCH", DEFAULT_CLAP_BATCH)


def _maest_batch_size() -> int:
    return _int_env("TRACKSPACE_MAEST_BATCH", DEFAULT_MAEST_BATCH)


def _mert_batch_size() -> int:
    return _int_env("TRACKSPACE_MERT_BATCH", DEFAULT_MERT_BATCH)


def _structure_worker_count() -> int:
    """``TRACKSPACE_STRUCTURE_WORKERS`` if valid, else the CPU-derived default."""
    return _int_env(
        "TRACKSPACE_STRUCTURE_WORKERS",
        _default_structure_workers(_cpu_budget()),
    )


def _tempo_worker_count() -> int:
    """``TRACKSPACE_TEMPO_WORKERS`` if valid, else a small CPU-derived pool."""
    return _int_env(
        "TRACKSPACE_TEMPO_WORKERS",
        min(4, max(2, _cpu_budget() // 4)),
    )


def _purge_stale_embedding_cache_rows(ts: TrackspaceState) -> dict[str, int]:
    """NULL out cached blobs older than current version constants.

    Called once per process before any HTTP handler serves requests. Importing this
    module must not touch the filesystem, so this is not run at import time.
    """
    fc = ts.feature_cache
    out: dict[str, int] = {}
    for src, ver in SOURCE_VERSIONS.items():
        n = fc.purge_old_versions(src, ver)
        if n == 0:
            # A prior interrupted purge may have blanked old-version rows without
            # refilling them; the bump still needs their backfill queued.
            n = fc.count_stale_versions(src, ver)
        out[src] = n
    return out


def _kinds_for_purged_sources(purged: dict[str, int]) -> tuple[str, ...]:
    """Job kinds that rewrite the cache sources a purge just blanked, deduped.

    Several sources share one stage, so the map is folded in stage order; a source
    with nothing purged (or one not in the map) contributes no work.
    """
    return tuple(
        dict.fromkeys(
            PURGED_SOURCE_KINDS[src]
            for src, n in purged.items()
            if n and src in PURGED_SOURCE_KINDS
        )
    )


#: Per-track analysis kinds that pause background layout prefetch while they
#: have outstanding jobs. Singleton stages (supervise/cluster) are not included:
#: a layout pass enqueued by a cluster drain must remain runnable.
_LAYOUT_PREFETCH_BLOCKING_KINDS = (
    KIND_INGEST,
    KIND_FEATURES,
    KIND_MAEST,
    KIND_MERT,
    KIND_CLAP,
    KIND_STRUCTURE,
    KIND_TEMPO,
    KIND_SCAN,
)


def _layout_prefetch_gate_open(queue: JobQueue) -> bool:
    """True when no per-track analysis work is pending or running."""
    stats = queue.stats_by_kind()
    return all(
        (stats.get(kind) is None or stats[kind].outstanding == 0)
        for kind in _LAYOUT_PREFETCH_BLOCKING_KINDS
    )


def build_app(
    state: TrackspaceState,
    *,
    clap_enabled: bool = True,
    genre_full_enabled: bool = True,
    mert_enabled: bool = False,
    maest_autoload: bool = True,
    tempo_evidence_enabled: bool = False,
) -> Flask:
    """Wire helpers, workers, and blueprints around *state*; return the app.

    ``main()`` builds the state after CLI parsing and calls this, so importing
    ``backend.app`` has no side effects (no caches, thread pool, or purge) and
    tests can inject a scratch state.

    *clap_enabled* mirrors ``--no-clap``: when False the AllMusicCaps stage is never
    enqueued, so a disabled server cannot accumulate jobs that will never run.

    *genre_full_enabled* mirrors ``--no-genre-full`` (Genre is the default; the
    flag disables it). When True the MAEST handler also requires/caches the
    layer-7 vector, the genre_full recipe is served, and *mert_enabled*
    (genre_full AND not ``--no-mert`` AND trusted) wires the independent MERT
    worker. When False neither the layer-7 block nor MERT is queued, and the
    MAEST stage behaves exactly as the legacy default recipe.

    *mert_enabled* stays an explicit call (default False) even though Genre is now
    the default: MERT additionally needs ``--trust-remote-code`` (and the licence
    is accepted by the app for this personal project), so it must never run from a
    bare ``build_app`` without that consent.
    """
    # Accounts + library ownership. ``users.db`` holds accounts/library records;
    # the registry maps every root to its library and owns users/<name>/layout.
    users = UserStore(state.data_dir)
    registry = LibraryRegistry(
        state.roots,
        state.root_roles,
        users,
        state.users_dir
        or os.path.join(os.path.dirname(os.path.abspath(state.data_dir)), "users"),
    )
    uploads = UploadManager(state.data_dir, registry, users)
    tempo_corrections = TempoCorrectionStore(state.data_dir)

    _lib_sig_lock = threading.Lock()
    _lib_sig_state: dict = {"epoch": 0, "cache": {}}
    _LIB_SIG_TTL = 2.0
    #: Startup pre-bake must not fit against cold models: semantic weighting is
    #: skipped until the AllMusicCaps text tower loads, which would bake a
    #: different layout under the same revision. Persisted openTSNE fits are
    #: loaded first so the pre-bake transforms instead of refitting.
    _tsne_fits_ready = threading.Event()

    def _layout_prefetch_model_gate_open() -> bool:
        if not _tsne_fits_ready.is_set():
            return False
        if not clap_enabled:
            return True
        return clap_mod.is_model_ready() or clap_mod.load_error() is not None

    def _library_ids_with_roots() -> list[str]:
        """Every library that currently has at least one root, legacy first."""
        ids: list[str] = []
        if registry.root_ids_for(LEGACY_LIBRARY_ID):
            ids.append(LEGACY_LIBRARY_ID)
        for info in registry.libraries():
            if not info.is_legacy and info.root_ids:
                ids.append(info.id)
        return ids

    def _library_scan(
        folder_vpath: str,
        recursive: bool,
        *,
        on_progress=None,
    ) -> tuple[str, list[str]]:
        """Fingerprint and absolute mp3 path list under one virtual folder.

        Both come from the same walk: the per-file stat needed for the signature
        is collected while listing, so a caller that needs the paths too (folder
        anchors, layout prefetch) pays one walk instead of two. The result is
        memoised for a short TTL and invalidated immediately when the watcher or
        a folder route reports a library change.
        """
        now = time.monotonic()
        cache_key = (
            folder_vpath,
            recursive,
            _lib_sig_state["epoch"],
            current_library_id(),
            _external_roots_visible(),
        )
        with _lib_sig_lock:
            hit = _lib_sig_state["cache"].get(cache_key)
            if hit is not None and now - hit[0] < _LIB_SIG_TTL:
                return hit[1], hit[2]
        paths = _list_mp3s(folder_vpath, recursive, on_progress=on_progress)
        h = hashlib.sha256()
        for p in paths:
            rel = _virtual_from_abs(p)
            h.update(rel.encode("utf-8", errors="replace"))
            h.update(b"\0")
            try:
                h.update(str(os.path.getmtime(p)).encode("ascii", errors="ignore"))
            except OSError:
                h.update(b"0")
            h.update(b"\0")
        sig = h.hexdigest()
        with _lib_sig_lock:
            cache = _lib_sig_state["cache"]
            cache[cache_key] = (now, sig, paths)
            if len(cache) > 32:
                cache.clear()
                cache[cache_key] = (now, sig, paths)
        return sig, paths


    def _library_mtime_signature(folder_vpath: str, recursive: bool) -> str:
        """Cheap fingerprint of mp3 set under one virtual folder (or all roots)."""
        return _library_scan(folder_vpath, recursive)[0]


    def _embedding_projection_query_fingerprint(req) -> str:
        return embedding_projection_query_fingerprint(req)


    def _track_infos_cached(folder_abs: str, recursive: bool, lib_sig: str) -> list[dict]:
        key = (folder_abs, recursive, lib_sig)
        return state.status_cache.get_or_build_track_infos(
            key, lambda: _build_track_infos(folder_abs, recursive)
        )


    def _broadcast_embed_event(event: dict) -> None:
        state.embed_broadcaster.publish(event)


    def _emit_decode_warning_once(rel_path: str, message: str, seen_paths: set[str]) -> None:
        """Notify SSE subscribers once per relative path per generation run."""
        if not message or rel_path in seen_paths:
            return
        seen_paths.add(rel_path)
        _broadcast_embed_event({
            "type": "decode_warning",
            "path": rel_path,
            "message": message,
        })

    def _add_root(abs_path: str) -> tuple[bool, str]:
        return roots_add(abs_path, state.roots)


    def _remove_root(root_id: str) -> bool:
        # User library roots are owned by users.db; the roots API only manages
        # the legacy admin library's roots.
        if registry.root_library.get(root_id) is not None:
            return False
        state.root_roles.pop(root_id, None)
        return roots_remove(root_id, state.roots)


    def _set_root_role(root_id: str, role: str) -> None:
        roots_set_role(root_id, role, state.root_roles)


    def _library_root_ids() -> list[str]:
        """Virtual ids of the selected library's roots (external excluded).

        The supervised head learns from these by default, so download/reference
        roots do not pollute the folder labels; they still get predictions.
        """
        return registry.root_ids_for(
            current_library_id(), include_external=False
        )


    def _external_roots_visible() -> bool:
        """Whether the current principal may see the library's external roots."""
        return can_view_external_roots(
            registry, users, current_library_id()
        )


    def _visible_root_ids() -> list[str]:
        """Root ids of the selected library visible to the current principal.

        Internal work (background jobs, no request) and the admin port see every
        root; other viewers of a shared library see only its library roots.
        """
        return registry.root_ids_for(
            current_library_id(),
            include_external=_external_roots_visible(),
        )


    def _scoped_root_ids() -> set[str]:
        return set(_visible_root_ids())


    def _library_data_dir(library_id: str | None = None) -> str:
        """Per-library data dir for the supervised head (legacy: state.data_dir)."""
        lib = library_id or current_library_id()
        if registry.is_legacy(lib):
            return state.data_dir
        home = registry.home_for_library(lib)
        if not home:
            return state.data_dir
        try:
            os.makedirs(home, exist_ok=True)
        except OSError:
            return state.data_dir
        return home


    def _schedule_root_watch(root_id: str) -> None:
        """Start watchdog monitoring for one root when observer is active."""
        if state.observer is None:
            return
        root_abs = state.roots.get(root_id)
        if not root_abs or root_id in state.root_watches:
            return
        try:
            # Bind watcher events to the root's owning library so a change in a
            # user library re-clusters (and invalidates signatures for) that
            # library only.
            lib_id = registry.library_for_root(root_id)
            watch_deps = replace(
                FILESYSTEM_WATCH_DEPS,
                on_library_changed=lambda lib_id=lib_id: _notify_library_changed(lib_id),
            )
            state.root_watches[root_id] = state.observer.schedule(
                TrackspaceFilesystemHandler(watch_deps),
                root_abs,
                recursive=True,
            )
        except Exception:
            log.exception("Watchdog: failed to schedule root watch for %s (%s)", root_id, root_abs)


    def _unschedule_root_watch(root_id: str) -> None:
        """Stop watchdog monitoring for one root when observer is active."""
        watch = state.root_watches.pop(root_id, None)
        if state.observer is None or watch is None:
            return
        try:
            state.observer.unschedule(watch)
        except Exception:
            log.exception("Watchdog: failed to unschedule root watch for %s", root_id)


    def _sync_user_library_roots(*, rebuild: bool = False) -> list[str]:
        """Register user-library roots and watch any newly added ones.

        Shared by boot, user registration and roots reload so a root registered
        after startup is watched like a boot-time root. Idempotent: roots
        already watched are skipped by ``_schedule_root_watch``.
        """
        added = (
            registry.rebuild_after_roots_load()
            if rebuild
            else registry.register_user_libraries()
        )
        for rid in added:
            _schedule_root_watch(rid)
        # Drop watches for roots of a deleted user/library.
        for rid in list(state.root_watches):
            if rid not in state.roots:
                _unschedule_root_watch(rid)
        return added


    # Initial registration happens here (after ``_sync_user_library_roots`` is
    # defined); the observer does not exist yet, so watches are started by main().
    _sync_user_library_roots()


    def _save_roots_state() -> None:
        # roots.json is the legacy admin library's persistent root list; user
        # library roots live in users.db + users/<name>/library and must not
        # leak into roots.json (they are re-registered on load).
        legacy_ids = registry.legacy_root_ids()
        legacy_roots = {
            rid: state.roots[rid] for rid in legacy_ids if rid in state.roots
        }
        legacy_roles = {
            rid: state.root_roles[rid] for rid in legacy_ids if rid in state.root_roles
        }
        roots_save(
            legacy_roots,
            state.roots_state_path,
            temp_roots=[rid for rid in state.temp_roots if rid in legacy_roots],
            root_roles=legacy_roles,
        )


    def _load_roots_state(default_root: str | None) -> None:
        # roots_load replaces state.roots with the persisted legacy roots;
        # _sync_user_library_roots(rebuild=True) then re-adds and watches every
        # user library root.
        roots_load(
            state.roots,
            state.roots_state_path,
            default_root=default_root,
            temp_roots=state.temp_roots,
            root_roles=state.root_roles,
        )
        _sync_user_library_roots(rebuild=True)


    def _root_and_rel_from_virtual(vpath: str) -> tuple[str, str]:
        return root_and_rel_from_virtual_service(vpath, state.roots)


    def _virtual_from_abs(abs_path: str) -> str:
        return virtual_from_abs_service(abs_path, state.roots)


    # ---------------------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------------------

    def _resolve(rel: str) -> str:
        abs_path = resolve_virtual_path_service(rel, state.roots)
        if has_request_context():
            root_id = (rel or "").strip().lstrip("/").split("/", 1)[0]
            who = principal(users)
            if not can_view_root(registry, users, root_id, who=who):
                from werkzeug.exceptions import NotFound

                raise NotFound()
        return abs_path


    def _is_mp3(name: str) -> bool:
        # Name kept for the watcher's callback parameter; the scanner now
        # accepts every supported audio format (mp3, flac, wav, m4a, ogg, ...).
        return is_audio_service(name)


    def _list_mp3s_under_abs(folder: str, recursive: bool = False) -> list[str]:
        """Return absolute paths of mp3 files in one absolute folder."""
        results = []
        if recursive:
            for dirpath, _, filenames in os.walk(folder):
                for f in filenames:
                    if _is_mp3(f):
                        results.append(os.path.join(dirpath, f))
        else:
            for f in os.listdir(folder):
                full = os.path.join(folder, f)
                if os.path.isfile(full) and _is_mp3(f):
                    results.append(full)
        return sorted(results)


    def _list_mp3s(
        folder_vpath: str, recursive: bool = False, *, root_ids=None, on_progress=None
    ) -> list[str]:
        if folder_vpath in ("", "."):
            if root_ids is None:
                # All-roots walks stay inside the roots visible to the viewer.
                root_ids = _visible_root_ids()
        elif has_request_context():
            # Explicit folder paths bypass ``_resolve`` inside list_mp3s_service,
            # so enforce library visibility here too.
            root_id = (folder_vpath or "").strip().lstrip("/").split("/", 1)[0]
            who = principal(users)
            if not can_view_root(registry, users, root_id, who=who):
                from werkzeug.exceptions import NotFound

                raise NotFound()
        return list_mp3s_service(
            folder_vpath,
            state.roots,
            recursive,
            root_ids=root_ids,
            on_progress=on_progress,
        )


    def _folder_tree(root: str, root_id: str, rel_prefix: str = "") -> dict:
        """Return a nested dict representing the subfolder tree under one root."""
        name = os.path.basename(root.rstrip(os.sep)) or root
        children = []
        try:
            for entry in sorted(os.listdir(root)):
                full = os.path.join(root, entry)
                if os.path.isdir(full) and not entry.startswith("."):
                    child_rel = entry if not rel_prefix else f"{rel_prefix}/{entry}"
                    children.append(_folder_tree(full, root_id, child_rel))
        except PermissionError:
            pass
        vpath = root_id if not rel_prefix else f"{root_id}/{rel_prefix}"
        return {"name": name, "path": vpath, "children": children, "root_id": root_id}


    _cached_inflight_lock = threading.Lock()
    _cached_inflight: dict[tuple[str, float], Any] = {}

    def _cached_read_only(path: str) -> dict:
        """Cached-only metadata lookup used for read-only user-port requests.

        Never runs ID3 reads, fpcalc or TrackCache writes; an uncached or stale
        row simply yields ``{}`` so the route sees no metadata/fingerprint.
        """
        try:
            mtime = os.stat(path).st_mtime
        except OSError:
            return {}
        cached = state.track_cache.get(path, mtime)
        if not cached or cached.get("metadata_version") != METADATA_VERSION:
            return {}
        if not any(
            cached.get(field)
            for field in (
                "fingerprint",
                "artist",
                "title",
                "isrc",
                "embedded_key",
                "embedded_bpm",
            )
        ):
            return {}
        return cached

    def _route_cached_read_all(path: str) -> dict:
        """API-route wrapper: cached-only on the user port, full read on admin."""
        if request_read_only_state():
            return _cached_read_only(path)
        return _cached_read_all(path)

    def _cached_read_all(path: str) -> dict:
        """Read ID3 metadata + fingerprint for *path*, consulting cache first.

        Cache key is (path, mtime).  Any write to the file changes mtime, so stale
        entries are never returned — no explicit invalidation is needed.
        The chromaprint fingerprint is computed once and stored alongside metadata.
        Concurrent scans of the same track (library stream + status/generate at
        cold start) share one in-flight read instead of each spawning fpcalc.
        """
        try:
            stat = os.stat(path)
            mtime = stat.st_mtime
        except OSError:
            return read_all(path)

        cached = state.track_cache.get(path, mtime)
        current = cached is not None and cached.get("metadata_version") == METADATA_VERSION
        # ``fingerprint_empty`` negative-caches a failed fpcalc attempt for this
        # (path, mtime). Without it, files fpcalc cannot decode (e.g. some wav/
        # aiff) respawned a subprocess on every single library scan, making
        # loads slow and contend with analysis workers.
        if cached and (
            cached.get("fingerprint")
            or (current and cached.get("fingerprint_empty"))
        ):
            # A migration alone should not hydrate an online-only file. Keep
            # the previous metadata until the file becomes local again.
            if current or (stat.st_size and getattr(stat, "st_blocks", None) == 0):
                return cached

        from concurrent.futures import Future

        key = (path, mtime)
        with _cached_inflight_lock:
            inflight = _cached_inflight.get(key)
            if inflight is None:
                inflight = Future()
                _cached_inflight[key] = inflight
                leader = True
            else:
                leader = False
        if not leader:
            return inflight.result()
        try:
            # Refresh legacy ID3 rows inside the same single-flight guard as
            # fpcalc. The path + mtime still identifies the same recording.
            data = dict(cached or {})
            if not current:
                updated = read_all(path)
                if cached is not None:
                    # Preserve existing display tags on unreadable legacy files.
                    for field in ("artist", "title"):
                        if not updated.get(field) and cached.get(field):
                            updated[field] = cached[field]
                data.update(updated)
            if not data.get("fingerprint") and not data.get("fingerprint_empty"):
                fp = compute_fingerprint(path)
                if fp:
                    data["fingerprint"] = fp
                    data.pop("fingerprint_empty", None)
                else:
                    data["fingerprint_empty"] = True
            if data.get("fingerprint") or data.get("fingerprint_empty") or not current:
                state.track_cache.put(path, mtime, data)
            inflight.set_result(data)
            return data
        except BaseException as exc:
            inflight.set_exception(exc)
            raise
        finally:
            with _cached_inflight_lock:
                _cached_inflight.pop(key, None)


    _watch_lock = threading.Lock()
    _watch_pending: dict[str, dict] = {}
    _watch_timer: list[threading.Timer | None] = [None]

    def _flush_watch_queue() -> None:
        with _watch_lock:
            infos = list(_watch_pending.values())
            _watch_pending.clear()
            _watch_timer[0] = None
        if not infos:
            return
        try:
            # Newly dropped files jump to the front of a long backfill and the
            # whole burst is enqueued in one pass instead of one per file.
            _enqueue_analysis(
                infos=infos, priority_paths=[t["path"] for t in infos]
            )
        except Exception:
            log.exception("watch enqueue: batch enqueue failed")

    def _queue_track_analysis(rel_path: str) -> None:
        """Queue analysis for one track discovered by the filesystem watcher."""
        info = {"path": rel_path, "fingerprint": None}
        try:
            info["fingerprint"] = _cached_read_all(_resolve(rel_path)).get("fingerprint")
        except Exception:
            log.debug("watch enqueue: could not read %s", rel_path)
            return
        if not info["fingerprint"]:
            return
        with _watch_lock:
            _watch_pending[rel_path] = info
            if _watch_timer[0] is None:
                timer = threading.Timer(0.5, _flush_watch_queue)
                timer.daemon = True
                timer.start()
                _watch_timer[0] = timer


    def _notify_library_changed(library_id: str | None = None) -> None:
        """Queue a path-keyed re-cluster after a move/rename/root change.

        Clusters are keyed by virtual path and folder labels; a move whose audio
        is already cached triggers no per-track drain, so nothing else would
        refresh them. The per-library dedupe key collapses bursts.
        """
        with _lib_sig_lock:
            _lib_sig_state["epoch"] += 1
        lib = library_id or current_library_id()
        enqueue_clustering(state.job_queue, reason="library-changed", library=lib)
        state.workers.wake(KIND_CLUSTER)

    FILESYSTEM_WATCH_DEPS = FilesystemWatchDeps(
        track_cache=state.track_cache,
        cached_read_all=_cached_read_all,
        virtual_from_abs=_virtual_from_abs,
        is_mp3_path=_is_mp3,
        enqueue_track=_queue_track_analysis,
        on_library_changed=_notify_library_changed,
    )


    # ---------------------------------------------------------------------------
    # API – Embeddings (helpers + blueprint)
    # ---------------------------------------------------------------------------


    def _parse_projection_params(
        req,
        *,
        default_when_no_method: bool = False,
        for_status: bool = False,
    ) -> ProjectionParams | None:
        return parse_projection_params(
            req,
            default_when_no_method=default_when_no_method,
            genre_full_enabled=genre_full_enabled or for_status,
        )


    def _track_infos_from_paths(paths: list[str]) -> list[dict]:
        """Build lightweight track info dicts with path + fingerprint for *paths*."""
        infos = []
        # Warm the metadata LRU one chunk at a time immediately before reading
        # it: prefetching all 15k paths up front overflows the 4000-entry LRU
        # and makes every read fall back to a per-track SQLite connection.
        chunk_size = 500
        for start in range(0, len(paths), chunk_size):
            batch = paths[start : start + chunk_size]
            prefetch_track_cache(state.track_cache, batch)
            for p, info in iter_parallel_reads(
                batch, read_fn=_cached_read_all, executor=state.thread_pool,
            ):
                rel_path = _virtual_from_abs(p)
                track = {"path": rel_path, "fingerprint": info.get("fingerprint")}
                if info.get("embedded_key"):
                    track["embedded_key"] = info["embedded_key"]
                infos.append(track)
        infos.sort(key=lambda t: t["path"])
        return infos


    def _build_track_infos(
        folder_vpath: str,
        recursive: bool,
        *,
        include_external: bool = True,
        on_progress=None,
    ) -> list[dict]:
        """Build lightweight track info dicts with path + fingerprint for embedding ops.

        *include_external* False scopes an all-roots walk to the library roots
        only, so external tracks do not enter the default projection (they are
        still analysed; the External toggle requests them explicitly).
        *on_progress* receives the running mp3 count as the walk proceeds.
        """
        root_ids = None if include_external else _library_root_ids()
        paths = _list_mp3s(
            folder_vpath, recursive, root_ids=root_ids, on_progress=on_progress
        )
        return _track_infos_from_paths(paths)


    # ---------------------------------------------------------------------------
    # Layout prefetch — warm every lens's projection in the durable queue
    # ---------------------------------------------------------------------------

    #: Cache so the lens jobs of a prefetch batch share one walk per
    #: (library signature, include-external) pair.
    _prefetch_infos_cache: dict[tuple[str, bool], list[dict]] = {}


    def _prefetch_infos(include_external: bool = False) -> list[dict]:
        sig, paths = _library_scan("", True)
        key = (sig, bool(include_external), current_library_id())
        cached = _prefetch_infos_cache.get(key)
        if cached is not None:
            return cached
        if not include_external:
            root_ids = set(_library_root_ids())
            paths = [
                p for p in paths
                if _virtual_from_abs(p).split("/", 1)[0] in root_ids
            ]
        infos = _track_infos_from_paths(paths)
        _prefetch_infos_cache.clear()
        _prefetch_infos_cache[key] = infos
        return infos


    def _clustering_track_infos(folder_vpath: str, recursive: bool) -> list[dict]:
        """Track infos for clustering: library roots only, sharing the prefetch cache.

        Clusters follow the default 2-D layout's fit scope (see ``audio_pipeline.md``
        → *Microgenre clustering*). External roots are still analysed and placed onto
        the library chart by Nyström extension for display; they stay out of the
        cluster fit but are assigned to their nearest library cluster.
        """
        if folder_vpath == "" and recursive:
            return _prefetch_infos(include_external=False)
        return _build_track_infos(folder_vpath, recursive, include_external=False)


    def _clustering_external_track_infos(
        folder_vpath: str, recursive: bool
    ) -> list[dict]:
        """Track infos for the selected library's external roots."""
        library_ids = set(_library_root_ids())
        external_ids = {
            rid
            for rid in registry.root_ids_for(
                current_library_id(), include_external=True
            )
            if rid not in library_ids
        }
        if not external_ids:
            return []
        infos = _prefetch_infos(include_external=True)
        return [
            t
            for t in infos
            if str(t.get("path", "")).split("/", 1)[0] in external_ids
        ]


    def _prefetch_source_versions() -> SourceVersions:
        return SourceVersions(
            clap=EMBEDDING_VERSION,
            features=FEATURES_VERSION,
            maest=MAEST_VERSION,
            rhythm=RHYTHM_VERSION,
            supervised=supervised_mod.cache_version(state.feature_cache),
            structure=STRUCTURE_VERSION,
            maest_layer7=MAEST_LAYER7_VERSION,
            mert_l19=MERT_VERSION,
        )


    def _prefetch_lens(lens_id: str, view: dict[str, Any] | None = None) -> int:
        """Warm one lens/view projection so a later switch is a cache hit.

        Runs through the durable ``layout`` queue after the cluster pass or when
        the user views a projection (the other lenses' views are then warmed in
        the background). The revision is computed exactly as the HTTP route does,
        including the 3-D head-on reference and external fit-scope split, so the
        warmed entry is the one the client will request; an already-current lens
        is a cache hit inside ``compute_projection`` and costs no fit.
        """
        opts = view or {}
        dims = int(opts.get("dims") or 2)
        if dims not in (2, 3):
            dims = 2
        raw_fit_scope = str(opts.get("fit_scope") or "library").strip().lower()
        if raw_fit_scope not in ("library", "all"):
            raw_fit_scope = "library"
        include_external = bool(opts.get("include_external"))
        n_iter = opts.get("tsne_n_iter")
        early = opts.get("tsne_early_exaggeration_iter")
        perplexity = opts.get("perplexity")
        tuning = opts.get("tuning")
        if not isinstance(tuning, dict):
            tuning = None
        method = opts.get("method")
        if method not in PROJECTION_MAP_METHODS:
            method = DEFAULT_PROJECTION_METHOD
        # The client's custom weight vector travels with the view and applies
        # only to the lens that owns it; every other lens uses its default.
        view_weights = _view_source_weights(lens_id, opts)

        if lens_id == GENRE_FULL_LENS.id:
            if not genre_full_enabled:
                raise ValueError(f"lens {lens_id!r} not enabled on this server")
            proj = projection_params_for_recipe(
                "genre_full",
                genre_full_enabled=True,
                tsne_n_iter=n_iter,
                tsne_early_exaggeration_iter=early,
                perplexity=perplexity,
                source_weights=view_weights,
                tuning=tuning,
            )
        else:
            lens = next((l for l in PROJECTION_LENSES if l.id == lens_id), None)
            if lens is None:
                raise ValueError(f"unknown lens {lens_id!r}")
            proj = projection_params_for_lens(
                lens.sources,
                view_weights if lens_id == "combined" else lens.weights,
                tsne_n_iter=n_iter,
                tsne_early_exaggeration_iter=early,
                perplexity=perplexity,
                tuning=tuning,
            )
        updates: dict[str, Any] = {}
        if dims != 2:
            updates["dims"] = dims
        if proj.method != method:
            updates["method"] = method
        proj = replace(proj, **updates)

        infos = _prefetch_infos(include_external)
        library_ids = set(_library_root_ids())

        def _fit_infos_for(fit_scope: str) -> list[dict]:
            if fit_scope == "all" or not include_external:
                return infos
            return [
                t for t in infos if t["path"].split("/", 1)[0] in library_ids
            ]

        def _compute(
            params: Any,
            fit_infos: list[dict],
            *,
            align_ref: list[dict[str, Any]] | None = None,
        ) -> list[dict[str, Any]]:
            positions, _revision = compute_lens_projection(
                fit_infos,
                state.feature_cache,
                params,
                embeddings_mod=embeddings,
                batch_fetch_maps=batch_fetch_maps,
                layout_revision_for_projection=layout_revision_for_projection,
                source_versions=_prefetch_source_versions(),
                embedding_version=EMBEDDING_VERSION,
                user=False,
                align_ref=align_ref,
                # Same workspace family as the HTTP route: configured library roots.
                library_root_ids=_library_root_ids(),
            )
            return positions

        if dims == 3:
            # 3-D always fits every visible track; its head-on reference is the
            # same lens's 2-D layout at the requested fit scope (library by
            # default), mirroring the HTTP route's align_ref path.
            fit_infos = _fit_infos_for("all")
            align_ref: list[dict[str, Any]] | None = None
            ref_proj = replace(proj, dims=2)
            try:
                ref_positions = _compute(
                    ref_proj, _fit_infos_for(raw_fit_scope)
                )
                if ref_positions:
                    align_ref = [
                        {"path": p["path"], "x": p["x"], "y": p["y"]}
                        for p in ref_positions
                    ]
            except Exception:
                log.warning(
                    "layout prefetch: 3-D reference failed for %s; leaving 3-D ungauged",
                    lens_id,
                    exc_info=True,
                )
            positions = _compute(proj, fit_infos, align_ref=align_ref)
        else:
            positions = _compute(proj, _fit_infos_for(raw_fit_scope))
        return len(positions)


    # ---------------------------------------------------------------------------
    # Analysis pipeline — durable queue + background workers
    # ---------------------------------------------------------------------------

    ANALYSIS_DEPS = AnalysisDeps(
        feature_cache=state.feature_cache,
        track_cache=state.track_cache,
        cached_read_all=_cached_read_all,
        resolve_virtual_path=_resolve,
        virtual_from_abs=_virtual_from_abs,
        list_mp3s=_list_mp3s,
        maest_mod=maest_mod,
        clap_mod=clap_mod,
        rhythm_mod=rhythm_mod,
        audio_features_mod=audio_features,
        maest_version=MAEST_VERSION,
        rhythm_version=RHYTHM_VERSION,
        features_version=FEATURES_VERSION,
        clap_version=EMBEDDING_VERSION,
        structure_version=STRUCTURE_VERSION,
        tempo_evidence_version=tempo_evidence.VERSION,
        tempo_evidence_enabled=tempo_evidence_enabled,
        clap_enabled=clap_enabled,
        data_dir=state.data_dir,
        data_dir_for=_library_data_dir,
        emit_decode_warning=lambda rel, msg: _broadcast_embed_event(
            {"type": "decode_warning", "path": rel, "message": msg}
        ),
        maest_layer7_version=MAEST_LAYER7_VERSION,
        mert_mod=mert_mod,
        mert_version=MERT_VERSION,
        layer7_enabled=genre_full_enabled,
        mert_enabled=mert_enabled,
    )

    # Folder colour anchors: the semantic (sub-genre) anchor per folder, so a
    # sub-genre tints its genre while an unrelated folder starts its own hue.
    FOLDER_ANCHORS = FolderAnchors(
        ANALYSIS_DEPS,
        roots=state.roots,
        root_roles=state.root_roles,
        scan_library=_library_scan,
        track_infos_from_paths=_track_infos_from_paths,
        on_progress=lambda event: _broadcast_embed_event(
            {"type": "colors_progress", **event}
        ),
    )

    def _dir_color(folder_vpath: str) -> str:
        return dir_color(folder_vpath, FOLDER_ANCHORS.get())


    def _visible_dir_anchors() -> dict[str, str]:
        """Folder anchors scoped to the roots visible to the current viewer."""
        allowed = _scoped_root_ids()
        return {
            folder: anchor
            for folder, anchor in FOLDER_ANCHORS.get().items()
            if folder.split("/", 1)[0] in allowed
        }


    def _on_job_event(event: dict) -> None:
        """Relay worker events to SSE subscribers."""
        state.embed_broadcaster.publish(event)


    #: Libraries whose input stages drained since the last cluster pass. The
    #: cluster-trigger condition is global (every input kind must be idle), so
    #: the library that drained last may differ from the ones already waiting.
    cluster_dirty_libraries: set[str] = set()

    def _schedule_similarity_warm(libraries: list[str]) -> None:
        """Re-warm the similarity matrix off the worker thread after a drain.

        Background analysis writes advance ``FeatureCache.write_epoch`` (and a
        cluster pass changes the clustering revision), invalidating the lazily
        built matrix. Rebuilding here keeps the first ``/api/tracks/similar``
        request after the run a cache hit without blocking the drain handler.
        """
        warm = app.extensions.get("trackspace_warm_similarity")
        if not callable(warm):
            return

        def _run(lib: str) -> None:
            try:
                with library_context(lib):
                    warm()
            except Exception:
                log.exception("similarity warm failed for library %s", lib)

        for lib in dict.fromkeys(libraries):
            state.thread_pool.submit(_run, lib)

    #: Per-track/derived stages whose cached writes invalidate the similarity key.
    _SIMILARITY_WARM_KINDS = (
        *CLUSTER_INPUT_KINDS,
        KIND_STRUCTURE,
        KIND_SUPERVISED,
        KIND_CLUSTER,
    )

    def _after_cluster_inputs_changed(event: dict) -> None:
        """Queue library-wide follow-up work once a per-track stage drains.

        Clustering is library-wide, so it is pointless to run it per track — it is
        triggered when a stage drains, and the queue's dedupe key collapses repeats.

        The first full MAEST pass also auto-queues one supervised training run, but
        only while no head exists: after that a retrain is an explicit user action
        (folder reorganisation is not visible to the watcher).

        Once the cluster pass lands, the per-lens layouts are warmed so switching a
        lens is instant. This returns instead of re-enqueuing clustering: a cluster
        drain must not feed another cluster pass.
        """
        if event.get("type") != "drained":
            return
        kind = event.get("kind")
        # Worker drain events list the libraries whose jobs completed; jobs from
        # before multi-library (or synthetic test events) carry none → legacy.
        raw_libraries = event.get("libraries")
        libraries = [
            str(x) for x in raw_libraries if isinstance(x, str) and x
        ] if isinstance(raw_libraries, list) else []
        if not libraries:
            libraries = [LEGACY_LIBRARY_ID]
        if kind in _SIMILARITY_WARM_KINDS:
            _schedule_similarity_warm(libraries)
        if kind == KIND_CLUSTER:
            # Warm the default lens first so a Genre user does not wait behind
            # four other full t-SNE fits.
            lens_ids = (
                (GENRE_FULL_LENS.id,) + PROJECTION_LENS_IDS
                if genre_full_enabled
                else PROJECTION_LENS_IDS
            )
            for lib in libraries:
                with library_context(lib):
                    prog = state.job_queue.progress(KIND_CLUSTER) or {}
                    detail = prog.get("detail") or {}
                    n_tracks = detail.get("n_tracks")
                    if isinstance(n_tracks, int) and n_tracks < 2:
                        continue
                    enqueue_layouts(
                        state.job_queue,
                        lens_ids,
                        reason="cluster-drained",
                        library=lib,
                    )
            state.workers.wake(KIND_LAYOUT)
            return
        stats = state.job_queue.stats_by_kind()
        if kind in CLUSTER_INPUT_KINDS or kind == KIND_SUPERVISED:
            cluster_dirty_libraries.update(libraries)
        # Auto-train each touched library's folder head once, while no head
        # exists there. Training reads that library's own data dir (legacy:
        # state.data_dir; user libraries: users/<name>/supervised_head.pt) and
        # the per-library dedupe key keeps jobs from different libraries apart.
        supervised_targets: list[str] = []
        if should_enqueue_supervised(kind, stats):
            for lib in dict.fromkeys(libraries):
                with library_context(lib):
                    if supervised_run_id(ANALYSIS_DEPS) == 0:
                        supervised_targets.append(lib)
        for lib in supervised_targets:
            enqueue_supervised(
                state.job_queue, reason="first-maest-drain", library=lib
            )
        if supervised_targets:
            state.workers.wake(KIND_SUPERVISED)
        supervised_due = bool(supervised_targets)
        # First-drain ordering: let the supervised head train before the first
        # cluster pass. Clustering now would miss the supervised rows and force
        # a second cluster + full lens refit as soon as the supervise drain
        # lands; that drain enqueues clustering itself.
        if not supervised_due and should_enqueue_cluster(kind, stats):
            targets = sorted(cluster_dirty_libraries) or libraries
            cluster_dirty_libraries.clear()
            for lib in targets:
                enqueue_clustering(
                    state.job_queue, reason=f"{kind}-drained", library=lib
                )
            state.workers.wake(KIND_CLUSTER)


    def _job_event_sink(event: dict) -> None:
        _on_job_event(event)
        _after_cluster_inputs_changed(event)


    def _stage_emit(kind: str):
        """Phase-progress sink for a library-wide singleton stage.

        Records the phase on the queue (so a status snapshot mid-run is correct)
        and publishes it on the same SSE channel as the worker events.
        """

        def _emit(phase: str, done: int = 0, total: int = 0) -> None:
            state.job_queue.note_stage_progress(
                kind, phase=phase, done=done, total=total
            )
            _job_event_sink(
                {
                    "type": "stage_progress",
                    "kind": kind,
                    "phase": phase,
                    "done": int(done),
                    "total": int(total),
                }
            )

        return _emit


    def _enqueue_analysis(
        *,
        infos: list[dict],
        priority_paths: list[str] | None = None,
        force: bool = False,
        kinds: tuple[str, ...] | None = None,
        revive_failed: bool = False,
    ) -> dict[str, int]:
        """Queue per-track analysis and wake the workers.

        *kinds* restricts the request to specific stages (the coverage panel's
        per-stage retrigger); ``None`` means every per-track stage.
        *revive_failed* also revives terminally-failed jobs — explicit user
        retriggers set it; the automatic version-purge backfill and the frontend's
        keep-warm generate do not, so a genuinely broken file is only retried when
        the user asks for it.
        """
        default_kinds = [KIND_FEATURES, KIND_STRUCTURE, KIND_MAEST, KIND_CLAP]
        if tempo_evidence_enabled:
            default_kinds.insert(default_kinds.index(KIND_MAEST), KIND_TEMPO)
        if mert_enabled:
            default_kinds.insert(default_kinds.index(KIND_MAEST) + 1, KIND_MERT)
        queued = enqueue_library_work(
            state.job_queue,
            infos,
            deps=ANALYSIS_DEPS,
            kinds=kinds or tuple(default_kinds),
            priority_paths=priority_paths or [],
            force=force,
            revive_failed=revive_failed,
        )
        state.workers.wake()
        return queued


    def _on_ingested(library_id: str, dest_vpath: str) -> None:
        """Queue analysis for a freshly imported (or already native) audio file."""
        try:
            with library_context(library_id):
                abs_path = _resolve(dest_vpath)
                infos = _track_infos_from_paths([abs_path])
                queued = _enqueue_analysis(infos=infos) if infos else {}
                if should_enqueue_cluster_after_ingest(
                    queued, state.job_queue.stats_by_kind()
                ):
                    enqueue_clustering(
                        state.job_queue, reason="ingest", library=library_id
                    )
                    state.workers.wake(KIND_CLUSTER)
        except Exception:
            log.exception("ingest: could not enqueue analysis for %s", dest_vpath)

    def _on_upload_committed(library_id: str, relpath: str, abs_path: str) -> None:
        """Enqueue the durable ingest job for one uploaded file.

        Every committed audio file goes through ``ingest``: lossless files are
        transcoded to 320k CBR MP3 (then analysis is enqueued via
        ``_on_ingested``), while MP3/lossy files pass through and trigger
        analysis from the same callback.
        """
        try:
            with library_context(library_id):
                vpath = _virtual_from_abs(abs_path)
                payload: dict[str, Any] = {"path": vpath}
                if library_id and library_id != LEGACY_LIBRARY_ID:
                    payload["library"] = library_id
                state.job_queue.enqueue_many(
                    KIND_INGEST,
                    [(vpath, payload)],
                    priority=40,
                    requeue_terminal=True,
                    requeue_failed=True,
                )
                state.workers.wake(KIND_INGEST)
        except Exception:
            log.exception("uploads: could not enqueue ingest for %s", relpath)

    uploads.on_committed = _on_upload_committed
    registry.save_roots_callback = _save_roots_state

    def _enqueue_for_all_libraries(
        kinds: tuple[str, ...], *, revive_failed: bool = False
    ) -> dict[str, int]:
        """Scope *kinds* to every library with roots and sum the queued counts."""
        total: dict[str, int] = {}
        for lib in _library_ids_with_roots():
            with library_context(lib):
                queued = _enqueue_analysis(
                    infos=_build_track_infos("", True),
                    kinds=kinds,
                    revive_failed=revive_failed,
                )
            for kind, n in queued.items():
                total[kind] = total.get(kind, 0) + int(n or 0)
        return total

    def _backfill_purged_analysis(purged: dict[str, int]) -> dict[str, int]:
        """Re-queue the per-track work a startup version purge just blanked.

        The purge blanks stale cache rows, but the durable queue still holds their
        jobs in a terminal state, so an ordinary enqueue would skip them. Scoping the
        backfill to the sources that were *actually* purged keeps a standing schema
        backlog (e.g. CLAP segment vectors added later) out of an unrelated restart
        — that one is retriggered explicitly from the coverage panel. Once the
        purged work drains this enqueues nothing.

        A purge revives *done* jobs only: the rows are gone, so their completed
        work no longer exists and must be redone. Terminally-*failed* jobs are left
        alone — a genuinely broken track must not be retried by an automatic purge;
        the user retriggers it explicitly (the coverage panel and force re-analyse
        pass ``revive_failed=True``).
        """
        kinds = _kinds_for_purged_sources(purged)
        if not kinds:
            return {}
        return _enqueue_for_all_libraries(kinds, revive_failed=False)


    def _backfill_mert_analysis() -> dict[str, int]:
        """Queue every track still missing MERT once its model is ready.

        MERT is an optional zero-fill block so the lens wait gate never queues it;
        without this hook the first analysis pass leaves it permanently at zero
        even on a server that wired the MERT worker.
        """
        return _enqueue_for_all_libraries((KIND_MERT,), revive_failed=False)

    def _backfill_clap_analysis() -> dict[str, int]:
        """Queue every track still missing AllMusicCaps once its model is ready.

        The startup version purge only queues what it blanked in *this* process.
        If a prior process already blanked stale rows (or ran with ``--no-clap``)
        and its backfill did not drain, the next startup's purge reports zero and
        the done queue rows would otherwise stay terminal forever. Checking the
        cache against the library once the model loads lets the stage self-heal.
        """
        return _enqueue_for_all_libraries((KIND_CLAP,), revive_failed=False)

    def _prefetch_views(view: dict[str, Any]) -> None:
        """Warm every built-in projection lens for the view the user just loaded.

        Triggered by a full projection response so the other views are analysed
        ahead of time in the background instead of waiting cold on first switch.
        The current lens is already cached, so its revision check is a no-op;
        terminal jobs are revived so a new analysis revision (or view option)
        rechecks/refits every other view without waiting for another cluster drain.
        """
        lens_ids = (
            (GENRE_FULL_LENS.id,) + PROJECTION_LENS_IDS
            if genre_full_enabled
            else PROJECTION_LENS_IDS
        )
        try:
            enqueue_layouts(
                state.job_queue,
                lens_ids,
                reason="view-request",
                view=view,
            )
            state.workers.wake(KIND_LAYOUT)
        except Exception:
            log.exception("layout prefetch: could not enqueue view prefetch")

    def _prebake_layouts() -> int:
        """Queue the default 2-D view for every built-in lens, per library.

        Startup pre-bake is background work: it runs through the layout worker
        (below per-track analysis and user-request priorities) so switching a
        lens after a restart is a cache hit instead of a cold fit.
        """
        lens_ids = (
            (GENRE_FULL_LENS.id,) + PROJECTION_LENS_IDS
            if genre_full_enabled
            else PROJECTION_LENS_IDS
        )
        queued = 0
        for lib in _library_ids_with_roots():
            queued += enqueue_layouts(
                state.job_queue,
                lens_ids,
                reason="startup",
                library=lib,
                priority=400,
            )
        if queued:
            state.workers.wake(KIND_LAYOUT)
        return queued

    def _preload_tsne_fits() -> int:
        """Warm persisted openTSNE fits (lazy import keeps app import cheap)."""
        from backend.embeddings import projection_backends

        try:
            return projection_backends.preload_tsne_fits(state.feature_cache)
        finally:
            _tsne_fits_ready.set()
            state.workers.wake(KIND_LAYOUT)


    def _register_workers() -> None:
        """Create one worker per pipeline stage (threads start in ``main()``)."""
        state.workers.add(
            JobWorker(
                state.job_queue,
                KIND_INGEST,
                make_ingest_handler(ANALYSIS_DEPS, on_ingested=_on_ingested),
                batch_size=2,
                on_event=_job_event_sink,
            )
        )
        state.workers.add(
            JobWorker(
                state.job_queue,
                KIND_SCAN,
                make_scan_handler(ANALYSIS_DEPS),
                batch_size=_scan_batch_size(),
                on_event=_job_event_sink,
            )
        )
        features_workers = _features_worker_count()
        state.workers.add(
            JobWorker(
                state.job_queue,
                KIND_FEATURES,
                make_features_handler(ANALYSIS_DEPS, pool_size=features_workers),
                # Claim ~6 waves per batch so the pool stays fed across the
                # completion tail instead of idling at every batch boundary.
                batch_size=max(2, features_workers * 6),
                on_event=_job_event_sink,
            )
        )
        structure_workers = _structure_worker_count()
        state.workers.add(
            JobWorker(
                state.job_queue,
                KIND_STRUCTURE,
                make_structure_handler(ANALYSIS_DEPS, pool_size=structure_workers),
                # Claim enough to keep every pool thread busy in one batch.
                batch_size=max(2, structure_workers * 3),
                on_event=_job_event_sink,
            )
        )
        if tempo_evidence_enabled:
            tempo_workers = _tempo_worker_count()
            state.workers.add(
                JobWorker(
                    state.job_queue,
                    KIND_TEMPO,
                    make_tempo_evidence_handler(
                        ANALYSIS_DEPS, pool_size=tempo_workers
                    ),
                    batch_size=max(2, tempo_workers * 3),
                    on_event=_job_event_sink,
                )
            )
        maest_batch = _maest_batch_size()
        state.workers.add(
            JobWorker(
                state.job_queue,
                KIND_MAEST,
                make_maest_handler(ANALYSIS_DEPS, batch_size=maest_batch),
                batch_size=maest_batch,
                on_event=_job_event_sink,
                # Idle while the eager loader is running so startup doesn't claim
                # and fail jobs. With --no-maest there is no loader, so the
                # handler's lazy load_model() is allowed to run.
                gate=lambda: (not maest_autoload) or maest_mod.is_model_ready(),
                gate_failure=(lambda: maest_mod.load_error()) if maest_autoload else None,
            )
        )
        # MERT is an independent encoder with its own worker. It is only
        # registered when the server opted into genre_full (and not --no-mert);
        # its worker idles on the model-ready gate so a disabled server never
        # fails jobs it cannot run.
        if mert_enabled:
            mert_batch = _mert_batch_size()
            state.workers.add(
                JobWorker(
                    state.job_queue,
                    KIND_MERT,
                    make_mert_handler(ANALYSIS_DEPS, batch_size=mert_batch),
                    batch_size=mert_batch,
                    on_event=_job_event_sink,
                    gate=mert_mod.is_model_ready,
                    gate_failure=mert_mod.load_error,
                )
            )
        clap_batch = _clap_batch_size()
        state.workers.add(
            JobWorker(
                state.job_queue,
                KIND_CLAP,
                make_clap_handler(ANALYSIS_DEPS, batch_size=clap_batch),
                batch_size=clap_batch,
                on_event=_job_event_sink,
                # Idle until the model has finished loading rather than failing
                # every claimed job during the first minute after startup.
                gate=clap_mod.is_model_ready,
                gate_failure=clap_mod.load_error,
            )
        )
        state.workers.add(
            JobWorker(
                state.job_queue,
                KIND_SUPERVISED,
                make_supervised_handler(
                    ANALYSIS_DEPS,
                    build_track_infos=_build_track_infos,
                    emit=_stage_emit(KIND_SUPERVISED),
                    # Labels come from "my library" roots only by default; external
                    # roots still receive predictions from the trained head.
                    default_folders=_library_root_ids,
                ),
                batch_size=1,
                # Drain hook: a completed training run rewrites the supervised
                # rows, so the cluster pass must follow to use them.
                on_event=_job_event_sink,
            )
        )
        state.workers.add(
            JobWorker(
                state.job_queue,
                KIND_CLUSTER,
                make_cluster_handler(
                    ANALYSIS_DEPS,
                    state.clusters,
                    build_track_infos=_clustering_track_infos,
                    build_external_track_infos=_clustering_external_track_infos,
                    emit=_stage_emit(KIND_CLUSTER),
                ),
                batch_size=1,
                # Drain hook: a completed cluster pass is the last consumer of
                # the cached vectors, so it warms the per-lens layouts.
                on_event=_job_event_sink,
            )
        )
        state.workers.add(
            JobWorker(
                state.job_queue,
                KIND_LAYOUT,
                make_layout_handler(
                    _prefetch_lens,
                    emit=_stage_emit(KIND_LAYOUT),
                ),
                batch_size=1,
                # No drain hook: a layout drain must not re-enqueue clustering.
                on_event=_on_job_event,
                # Prefetch is background work: yield to any outstanding per-track
                # analysis instead of competing for decoder/accelerator time, and
                # wait for the models/fits that change the layout. User-requested
                # layouts are served by the HTTP route directly and never wait on
                # this worker.
                gate=lambda: (
                    _layout_prefetch_model_gate_open()
                    and _layout_prefetch_gate_open(state.job_queue)
                ),
            )
        )


    _register_workers()


    app = create_app(
        template_folder=os.path.join(PKG_DIR, "templates"),
        deps=TrackspaceBlueprintDeps(
            embeddings_mod=embeddings,
            audio_features_mod=audio_features,
            embedding_version=EMBEDDING_VERSION,
            features_version=FEATURES_VERSION,
            feature_cache=state.feature_cache,
            source_versions_cls=SourceVersions,
            batch_fetch_maps=batch_fetch_maps,
            coverage_payload=coverage_payload,
            layout_revision_for_projection=layout_revision_for_projection,
            status_cache=state.status_cache,
            library_mtime_signature=_library_mtime_signature,
            track_infos_cached=_track_infos_cached,
            projection_query_fingerprint=_embedding_projection_query_fingerprint,
            parse_projection_params_fn=_parse_projection_params,
            build_track_infos_fn=_build_track_infos,
            library_root_ids=_library_root_ids,
            visible_root_ids=_visible_root_ids,
            broadcast_embed_event=_broadcast_embed_event,
            emit_decode_warning_once=_emit_decode_warning_once,
            broadcaster=state.embed_broadcaster,
            sse_response=sse_response,
            list_mp3s=_list_mp3s,
            cached_read_all=_route_cached_read_all,
            executor=_ContextPropagatingExecutor(state.thread_pool),
            projection_executor=_ContextPropagatingExecutor(
                state.projection_executor
            ),
            read_paths_parallel=read_paths_parallel,
            track_dict_from_read_service=track_dict_from_read_service,
            build_track_list_service=build_track_list_service,
            emit_scan_progress_events=emit_scan_progress_events,
            roots=state.roots,
            temp_roots=state.temp_roots,
            root_roles=state.root_roles,
            folder_tree=_folder_tree,
            add_root=_add_root,
            remove_root=_remove_root,
            set_root_role=_set_root_role,
            schedule_root_watch=_schedule_root_watch,
            unschedule_root_watch=_unschedule_root_watch,
            save_roots_state=_save_roots_state,
            track_cache=state.track_cache,
            dir_color_fn=_dir_color,
            dir_anchors_fn=_visible_dir_anchors,
            resolve_virtual_path=_resolve,
            virtual_from_abs=_virtual_from_abs,
            dist_dir=state.dist_dir,
            layout_evaluation_dir=os.path.join(state.data_dir, "layout-evaluation"),
            job_queue=state.job_queue,
            workers=state.workers,
            clusters=state.clusters,
            similarity_index=state.similarity,
            enqueue_library_work=enqueue_library_work,
            enqueue_clustering=enqueue_clustering,
            enqueue_supervised=enqueue_supervised,
            enqueue_analysis=_enqueue_analysis,
            on_library_changed=_notify_library_changed,
            on_view_projected=_prefetch_views,
            users=users,
            library_registry=registry,
            sync_user_roots=_sync_user_library_roots,
            scoped_root_ids=_scoped_root_ids,
            uploads=uploads,
            tempo_corrections=tempo_corrections,
            analysis_deps=ANALYSIS_DEPS,
            maest_mod=maest_mod,
            mert_mod=mert_mod,
            genre_full_enabled=genre_full_enabled,
            mert_enabled=mert_enabled,
            rhythm_version=RHYTHM_VERSION,
            structure_version=STRUCTURE_VERSION,
        ),
    )
    app.extensions["trackspace_state"] = state
    app.extensions["trackspace_users"] = users
    app.extensions["trackspace_libraries"] = registry
    app.extensions["trackspace_uploads"] = uploads
    app.extensions["trackspace_tempo_corrections"] = tempo_corrections
    # Lifecycle hooks ``main()`` runs after CLI parsing. They close over the
    # state and watch deps, so expose them rather than leaking a module global.
    app.extensions["trackspace_lifecycle"] = {
        "load_roots_state": _load_roots_state,
        "schedule_root_watch": _schedule_root_watch,
        "sync_user_roots": _sync_user_library_roots,
        "backfill_purged_analysis": _backfill_purged_analysis,
        "backfill_mert_analysis": _backfill_mert_analysis,
        "backfill_clap_analysis": _backfill_clap_analysis,
        "preload_tsne_fits": _preload_tsne_fits,
        "prebake_layouts": _prebake_layouts,
    }
    return app


# ---------------------------------------------------------------------------
# Background maintenance
# ---------------------------------------------------------------------------

def _load_clap_model(state: TrackspaceState, lifecycle: dict[str, Any]) -> None:
    """Load AllMusicCaps in the background, then backfill any missing rows."""
    print("Loading AllMusicCaps model in background (this may take a moment on first run)…")
    embeddings.load_model()
    if clap_mod.is_model_ready():
        print("AllMusicCaps model ready.")
        try:
            queued = lifecycle["backfill_clap_analysis"]()
            missing = sum(int(v) for v in queued.values())
            if missing:
                print(f"Backfill: queued {missing} AllMusicCaps job(s)")
        except Exception:
            log.exception("post-load AllMusicCaps backfill failed")
    else:
        print(f"AllMusicCaps not available: {clap_mod.load_error()}")
    # Workers gate on model readiness; nudge them once it flips.
    state.workers.wake(KIND_CLAP)
    state.workers.wake(KIND_LAYOUT)


def _start_gc_thread(state: TrackspaceState, interval: int = 600) -> None:
    """Prune TrackCache entries whose files no longer exist, every *interval* seconds."""
    def _loop() -> None:
        while True:
            time.sleep(interval)
            pruned = state.track_cache.prune_missing()
            if pruned:
                log.info("GC: pruned %d stale cache entr%s", pruned, "y" if pruned == 1 else "ies")
    threading.Thread(target=_loop, daemon=True, name="trackspace-gc").start()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Trackspace server")
    parser.add_argument(
        "root",
        nargs="?",
        default=None,
        help="Optional initial music root (otherwise use persisted roots only; no implicit cwd)",
    )
    parser.add_argument(
        "-p",
        "--port",
        type=int,
        default=5111,
        help="Local admin port (writable, bound to 127.0.0.1)",
    )
    parser.add_argument(
        "--user-port",
        type=int,
        default=5112,
        help="Shared user port (accounts/uploads; admin ops blocked), e.g. the cloudflared target",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host for the read-only user port (the admin port is always loopback)",
    )
    parser.add_argument("--no-clap", action="store_true",
                        help="Skip eager AllMusicCaps model loading at startup")
    parser.add_argument("--no-maest", action="store_true",
                        help="Skip eager MAEST model loading at startup")
    parser.add_argument(
        "--no-genre-full",
        action="store_true",
        help="Disable the genre_full blocks (Genre is the default): the MAEST "
        "layer-7 block and the independent MERT worker. The legacy default recipe "
        "is retained internally for compatibility.",
    )
    parser.add_argument(
        "--no-mert",
        action="store_true",
        help="Disable MERT even when genre_full is active (layer-7 still runs).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow MERT's repo-specific custom modeling code (reviewed at the pin). "
        "Required to run MERT; the CC-BY-NC licence is accepted by default for this "
        "personal project.",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow fetching uncached MERT weights; default keeps local_files_only.",
    )
    parser.add_argument(
        "--tempo-evidence",
        action="store_true",
        help="Enable the experimental per-track grid tempo-evidence job "
        "(writes only the versioned tempo_grid cache; does not change tempo output).",
    )
    args = parser.parse_args()
    if args.user_port == args.port:
        parser.error("--user-port must differ from --port")

    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    configure_runtime_logging()

    # Build the process state *after* CLI parsing (not at import time) so that
    # importing ``backend.app`` has no side effects, and purge stale cache rows
    # before the app starts serving.
    state = TrackspaceState.create()
    # Genre is the default; ``--no-genre-full`` opts out.
    genre_full_enabled = not args.no_genre_full
    # MERT is only wired when Genre is on, the user did not --no-mert, AND trusted
    # ``--trust-remote-code``. The CC-BY-NC licence is accepted by default for this
    # personal project (the module gate stays off standalone), but without trust the
    # worker can never pass its readiness gate, so enqueueing MERT jobs would leave
    # them pending forever — the gates must keep MERT off entirely.
    mert_enabled = (
        genre_full_enabled
        and not args.no_mert
        and args.trust_remote_code
    )
    # MERT security gates are set from the CLI before the app is built so the
    # worker's model-readiness gate can never pass without them. The licence is
    # accepted by default (personal project); trust and download stay explicit.
    mert_mod.set_licence_acceptance(True)
    mert_mod.set_trust_remote_code(args.trust_remote_code)
    mert_mod.set_allow_download(args.allow_download)
    if genre_full_enabled and not mert_enabled:
        if args.no_mert:
            print("MERT disabled: --no-mert set (layer-7 still runs).")
        else:
            print(
                "MERT disabled: pass --trust-remote-code to run the independent "
                "MERT encoder (layer-7 still runs)."
            )
    app = build_app(
        state,
        clap_enabled=not args.no_clap,
        genre_full_enabled=genre_full_enabled,
        mert_enabled=mert_enabled,
        maest_autoload=not args.no_maest,
        tempo_evidence_enabled=args.tempo_evidence,
    )
    lifecycle = app.extensions["trackspace_lifecycle"]
    startup_purges = _purge_stale_embedding_cache_rows(state)
    # A changed MAEST checkpoint invalidates the whole MAEST family (maest +
    # layer-7 together, never unrelated blocks). The on-disk checkpoint fingerprint
    # is known at startup, so reconcile it here and fold any purge into the backfill.
    if maest_mod.reconcile_checkpoint(state.feature_cache):
        for src in ("maest", "maest_logits", "maest_excerpts", "maest_layer7"):
            startup_purges[src] = startup_purges.get(src, 0) or 1
    if supervised_mod.reconcile_run_id(
        state.feature_cache,
        state.data_dir,
        {
            "clap": EMBEDDING_VERSION,
            "features": FEATURES_VERSION,
            "maest": MAEST_VERSION,
            "rhythm": RHYTHM_VERSION,
        },
    ):
        print("Supervised head is stale for current encoders — cache invalidated; retrain needed")

    cli_root = os.path.abspath(args.root) if args.root else None
    state.music_root = cli_root or ""
    lifecycle["load_roots_state"](cli_root)
    if state.roots:
        print(f"Trackspace serving roots: {', '.join(state.roots.values())}")
    else:
        print("Trackspace: no library roots — add folders in the sidebar (or pass a path on the CLI)")

    from backend.fingerprint import _FPCALC
    if _FPCALC:
        print(f"fpcalc: {_FPCALC}")
    else:
        print("WARNING: fpcalc not found — fingerprinting disabled. Install: brew install chromaprint")

    state.observer = Observer()
    state.observer.daemon = True
    state.observer.start()
    for rid in list(state.roots.keys()):
        lifecycle["schedule_root_watch"](rid)

    _start_gc_thread(state)

    pruned = state.track_cache.prune_missing()
    if pruned:
        print(f"Cache: pruned {pruned} stale entr{'y' if pruned == 1 else 'ies'}")
    # Completed jobs are never pruned otherwise (61k rows after a few sessions);
    # drop the older ones at startup so the queue table stays bounded.
    purged = state.job_queue.purge_done(older_than=7 * 24 * 3600)
    if purged:
        print(f"Queue: pruned {purged} completed job(s)")
    for name, n in startup_purges.items():
        if n:
            print(
                f"{name}: purged {n} stale v<{SOURCE_VERSIONS.get(name, '?')} "
                f"entr{'y' if n == 1 else 'ies'} (on load)"
            )
    print(
        f"Versions: AllMusicCaps={EMBEDDING_VERSION} "
        f"Features={FEATURES_VERSION} MAEST={MAEST_VERSION} "
        f"Layer7={MAEST_LAYER7_VERSION} MERT={MERT_VERSION} "
        f"Rhythm={RHYTHM_VERSION} Structure={STRUCTURE_VERSION} "
        f"TempoEvidence={tempo_evidence.VERSION}"
    )

    # Any jobs left 'running' by a previous process are reclaimed so the queue
    # resumes instead of stalling on leases owned by a dead worker. One server
    # owns jobs.db, so every running row at startup is an interrupted job — even
    # if its lease has not expired yet.
    reclaimed = state.job_queue.reclaim_all_running()
    if reclaimed:
        print(f"Queue: reclaimed {reclaimed} interrupted job(s) from a previous run")
    q_stats = state.job_queue.stats()
    if q_stats.outstanding:
        print(f"Queue: resuming {q_stats.outstanding} outstanding job(s)")

    state.workers.start_all()

    def _bg_preload_tsne_fits():
        """Warm the openTSNE fit cache so the first projection transforms."""
        try:
            lifecycle["preload_tsne_fits"]()
        except Exception:
            log.exception("startup openTSNE fit preload failed")
    threading.Thread(
        target=_bg_preload_tsne_fits, daemon=True, name="trackspace-tsne-preload"
    ).start()

    # The cluster store is in-memory, so a restart with an already-analysed library
    # has no drain event to trigger a re-cluster and `/api/clusters` would report
    # nothing until the user pressed "Rebuild clusters". Self-heal one run here; the
    # queue's single "library" dedupe key collapses it with any drain or manual
    # request. When a startup purge is about to refill clustering inputs, wait for
    # those drains instead of clustering (and warming five lens layouts) twice.
    purged_kinds = _kinds_for_purged_sources(startup_purges)
    cluster_inputs_purged = bool(set(purged_kinds) & set(CLUSTER_INPUT_KINDS))
    try:
        have_maest_rows = state.feature_cache.count("maest", MAEST_VERSION) > 0
    except Exception:
        have_maest_rows = True

    def _startup_cluster_libraries() -> list[str]:
        registry = app.extensions.get("trackspace_libraries")
        if registry is None:
            return [LEGACY_LIBRARY_ID]
        ids: list[str] = []
        if registry.root_ids_for(LEGACY_LIBRARY_ID):
            ids.append(LEGACY_LIBRARY_ID)
        for info in registry.libraries():
            if not info.is_legacy and info.root_ids:
                ids.append(info.id)
        return ids

    def _enqueue_startup_clusters(reason: str) -> None:
        for lib in _startup_cluster_libraries():
            enqueue_clustering(state.job_queue, reason=reason, library=lib)
        state.workers.wake(KIND_CLUSTER)

    if not cluster_inputs_purged and have_maest_rows:
        _enqueue_startup_clusters("startup")
        # Pre-bake the default 2-D views while the user has not opened a map.
        # Skip after a version purge: the backfill moves layout revisions, and
        # the cluster drain queues the layout pass once the data is current.
        if not any(int(n or 0) > 0 for n in startup_purges.values()):
            try:
                queued_layouts = lifecycle["prebake_layouts"]()
                if queued_layouts:
                    print(
                        f"Layouts: queued {queued_layouts} startup pre-bake job(s)"
                    )
            except Exception:
                log.exception("layout pre-bake: could not enqueue")

    def _bg_backfill_analysis():
        """Self-heal a source-version bump: re-queue what the purge just blanked."""
        try:
            queued = lifecycle["backfill_purged_analysis"](startup_purges)
            outstanding = sum(int(v) for v in queued.values())
            if outstanding:
                detail = ", ".join(f"{k}={v}" for k, v in sorted(queued.items()))
                print(f"Backfill: queued {outstanding} purged per-track job(s) ({detail})")
            elif cluster_inputs_purged and have_maest_rows:
                # Nothing was queued (e.g. all tracks missing) — still warm the
                # in-memory cluster result if there is anything to cluster.
                _enqueue_startup_clusters("startup-backfill")
        except Exception:
            log.exception("startup analysis backfill failed")
    threading.Thread(
        target=_bg_backfill_analysis, daemon=True, name="trackspace-backfill"
    ).start()

    if not args.no_clap:
        def _bg_load_clap():
            _load_clap_model(state, lifecycle)
        threading.Thread(target=_bg_load_clap, daemon=True).start()
    if not args.no_maest:
        def _bg_load_maest():
            print("Loading MAEST model in background…")
            maest_mod.load_model()
            if maest_mod.is_model_ready():
                # Reconcile + backfill here, not just at startup: the checkpoint
                # file may be missing on disk at startup and only downloaded by
                # this load. Without this handshake, rows cached under an older
                # checkpoint would survive untouched once the new one arrives.
                if maest_mod.reconcile_checkpoint(state.feature_cache):
                    print("MAEST checkpoint changed; purged stale MAEST-family rows")
                    try:
                        queued = lifecycle["backfill_purged_analysis"](
                            {
                                "maest": 1,
                                "maest_logits": 1,
                                "maest_excerpts": 1,
                                "maest_layer7": 1,
                            }
                        )
                        outstanding = sum(int(v) for v in queued.values())
                        if outstanding:
                            detail = ", ".join(
                                f"{k}={v}" for k, v in sorted(queued.items())
                            )
                            print(
                                f"Backfill: queued {outstanding} MAEST job(s) "
                                f"({detail})"
                            )
                    except Exception:
                        log.exception("post-load MAEST backfill failed")
                maest_mod.warmup()
                print("MAEST model ready.")
            else:
                print(f"MAEST not available: {maest_mod.load_error()}")
            # Workers gate on model readiness; nudge them once it flips.
            state.workers.wake(KIND_MAEST)
        threading.Thread(target=_bg_load_maest, daemon=True).start()
    if mert_enabled:
        def _bg_load_mert():
            print("Loading MERT model in background (CC-BY-NC, opt-in)…")
            mert_mod.load_model()
            if mert_mod.is_model_ready():
                mert_mod.warmup()
                print("MERT model ready.")
                try:
                    queued = lifecycle["backfill_mert_analysis"]()
                    missing = sum(int(v) for v in queued.values())
                    if missing:
                        print(f"Backfill: queued {missing} MERT job(s)")
                except Exception:
                    log.exception("post-load MERT backfill failed")
            else:
                print(f"MERT not available: {mert_mod.load_error()}")
            # Workers gate on model readiness; nudge them once it flips.
            state.workers.wake(KIND_MERT)
        threading.Thread(target=_bg_load_mert, daemon=True).start()

    def _bg_warm_audio_features():
        print("Warming audio feature pipeline…")
        audio_features.warmup_audio_features()
        rhythm_mod.warmup_rhythm_features()
        print("Audio feature pipeline warm.")
    threading.Thread(target=_bg_warm_audio_features, daemon=True).start()

    from werkzeug.serving import make_server

    admin_server = make_server("127.0.0.1", args.port, app, threaded=True)
    user_server = make_server(
        args.host,
        args.user_port,
        ReadOnlyMiddleware(app),
        threaded=True,
    )
    print(f"Trackspace admin (writable): http://127.0.0.1:{args.port}")
    print(f"Trackspace user (shared): http://{args.host}:{args.user_port}")
    threading.Thread(
        target=admin_server.serve_forever,
        daemon=True,
        name="trackspace-admin",
    ).start()
    threading.Thread(
        target=user_server.serve_forever,
        daemon=True,
        name="trackspace-user",
    ).start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        admin_server.shutdown()
        user_server.shutdown()
        state.close()


if __name__ == "__main__":
    main()
