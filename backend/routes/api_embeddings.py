from __future__ import annotations

import json as _json
import logging
import queue
import threading
from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import replace
from typing import Any, Protocol
from urllib.parse import parse_qsl

from flask import Blueprint, jsonify, request

from backend.embeddings import landmark_projection as landmark_mod
from backend.embeddings import supervised as supervised_mod
from backend.embeddings.clap_describe import (
    AXES,
    TEMPORAL_POLES,
    AxisDirections,
    CaptionEmbeddingCache,
)
from backend.embeddings.mood import MOOD_AXES, mood_positions
from backend.embeddings.layout import track_set_key as _track_set_token
from backend.embeddings.projection_config import (
    FROZEN_SOURCES,
    GENRE_FULL_LENS,
    PROJECTION_MAP_METHODS,
    projection_tuning_deviations,
    projection_tuning_kwargs,
)
from backend.jobs import (
    KIND_CLAP,
    KIND_FEATURES,
    KIND_INGEST,
    KIND_MAEST,
    KIND_MERT,
    KIND_STRUCTURE,
    KIND_TEMPO,
)
from backend.services.embedding_status_cache import EmbeddingStatusCache
from backend.services.lens_layout import (
    compute_lens_projection,
    gauge_scope_for,
    versions_tuple,
)
from backend.services.library_context import current_library_id
from backend.services.projection_priority import (
    ProjectionFlights,
    ProjectionSlot,
    ProjectionSuperseded,
    projection_slot,
)
from backend.services.projection_request import (
    effective_source_weights,
    projection_settings_payload,
)
from backend.services.read_only import is_read_only_request
from backend.services.redaction import redact_error
from backend.services.request_validation import (
    ApiValidationError,
    one_of,
    opt_bool,
    opt_str,
    opt_str_list,
    parse_json_body,
    require_str_list,
)
from backend.services.status_payload import (
    analysis_progress,
    embeddings_models_payload,
    models_status,
)
from backend.sse import SSEClientDisconnected, next_sse_event

log = logging.getLogger(__name__)

#: Per-track stages the coverage panel may retrigger individually. The
#: library-wide tail stages (supervise/cluster) are triggered by their own routes.
#: ``mert`` is only enqueued when the server opted into genre_full; a retrigger
#: for it on a disabled server simply enqueues nothing.
RETRIGGER_STAGES: tuple[str, ...] = (
    KIND_INGEST,
    KIND_FEATURES,
    KIND_STRUCTURE,
    KIND_MAEST,
    KIND_MERT,
    KIND_CLAP,
)

#: Projection fit scopes. ``library`` fits "my library" roots only and places any
#: visible external roots onto that chart by Nyström extension; ``all`` fits every
#: visible track (the old external-inclusive behaviour). The default is ``library``,
#: so toggling "Show external" never moves the library layout.
FIT_SCOPES: tuple[str, ...] = ("library", "all")

#: Maximum paths accepted by a scope-subset projection POST.
MAX_PROJECTION_PATHS = 20000
#: Revision salt for scope-subset layouts computed with the shared library semantic
#: basis (distinct from the earlier subset-local-basis cache entries).
SUBSET_CONTEXT_SALT = "subset-semantic-context-v3-local"


class _Broadcaster(Protocol):
    def subscribe(self, *, maxsize: int = 2000) -> queue.Queue[dict[str, Any]]: ...
    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None: ...


def create_api_embeddings_blueprint(
    *,
    embeddings_mod: Any,
    embedding_version: int,
    features_version: int,
    feature_cache: Any,
    source_versions_cls: type,
    batch_fetch_maps: Callable[..., Any],
    coverage_payload: Callable[..., Any],
    layout_revision_for_projection: Callable[..., str | None],
    status_cache: EmbeddingStatusCache,
    library_mtime_signature: Callable[[str, bool], str],
    track_infos_cached: Callable[[str, bool, str], list[dict[str, Any]]],
    projection_query_fingerprint: Callable[[Any], str],
    parse_projection_params_fn: Callable[..., Any],
    build_track_infos_fn: Callable[..., list[dict[str, Any]]],
    library_root_ids: Callable[[], list[str]],
    resolve_virtual_path: Callable[[str], str],
    virtual_from_abs_path: Callable[[str], str],
    broadcast_embed_event: Callable[[dict[str, Any]], None],
    emit_decode_warning_once: Callable[[str, str, set[str]], None],
    broadcaster: _Broadcaster,
    sse_response: Callable[[Any], Any],
    enqueue_analysis: Callable[..., dict[str, int]],
    job_queue: Any,
    maest_mod: Any,
    mert_mod: Any,
    genre_full_enabled: bool,
    mert_enabled: bool,
    rhythm_version: int,
    structure_version: int,
    on_view_projected: Callable[[dict[str, Any]], None] | None = None,
    executor: Executor | None = None,
    caption_cache: CaptionEmbeddingCache | None = None,
    visible_root_ids: Callable[[], list[str]] | None = None,
) -> Blueprint:
    bp = Blueprint("api_embeddings", __name__)
    caption_cache = caption_cache or CaptionEmbeddingCache()
    projection_flights = ProjectionFlights()

    def _event_allowed(event: dict[str, Any], allowed: set[str] | None) -> bool:
        if allowed is None:
            return True
        p = event.get("path") if isinstance(event, dict) else None
        if not isinstance(p, str) or not p or "/" not in p:
            return True
        return p.split("/", 1)[0] in allowed

    def _allowed_roots() -> set[str] | None:
        fn = visible_root_ids or library_root_ids
        if fn is None:
            return None
        try:
            return set(fn())
        except Exception:
            return None

    def _cached_infos(
        folder: str, recursive: bool, *, include_external: bool = True
    ) -> list[dict[str, Any]]:
        """Library infos via the shared signature-keyed cache when wired.

        Several user-facing routes (status, projection, generate, problems) all
        need the same path+fingerprint list; reusing the cached snapshot avoids a
        full tree walk + metadata read per request. Test blueprints that omit the
        cache callbacks fall back to their injected builder.
        """
        if track_infos_cached is not None and library_mtime_signature is not None:
            try:
                lib_sig = library_mtime_signature(folder, recursive)
                infos = track_infos_cached(folder, recursive, lib_sig)
            except Exception:
                infos = None
            if infos is not None:
                if include_external:
                    return infos
                ids = set(library_root_ids())
                return [
                    t for t in infos if t["path"].split("/", 1)[0] in ids
                ]
        if include_external:
            return build_track_infos_fn(folder, recursive)
        return build_track_infos_fn(folder, recursive, include_external=False)

    def _fit_scope(req: Any) -> str:
        raw = (req.args.get("fit_scope") or "library").strip().lower()
        one_of(raw, FIT_SCOPES, field="fit_scope")
        return raw

    def _split_fit_scope(
        infos: list[dict[str, Any]],
        *,
        rel: str,
        include_external: bool,
        fit_scope: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Split *infos* into the fitted chart and the Nyström-placed extra tracks.

        The library scope keeps the chart on "my library" roots: when external
        tracks are visible they are *placed* onto it rather than refitting the map
        (which would move every library dot). A specific folder is always its own
        scope, and ``fit_scope=all`` keeps the old external-inclusive fit.
        """
        if fit_scope == "all" or not include_external or rel:
            return infos, []
        library_ids = set(library_root_ids())
        fit = [t for t in infos if t["path"].split("/", 1)[0] in library_ids]
        fit_paths = {t["path"] for t in fit}
        place = [t for t in infos if t["path"] not in fit_paths]
        if place and len(fit) < 2:
            # A chart needs at least two fitted tracks to preserve. With fewer,
            # there is no library chart to keep still, so fit the visible tracks
            # together instead of placing externals onto an unfittable chart.
            return infos, []
        return fit, place

    def _place_into_chart(
        *,
        base_infos: list[dict[str, Any]],
        place_infos: list[dict[str, Any]],
        base_positions: list[dict[str, Any]],
        proj: Any,
        revision: str | None,
        weights0: dict[str, float],
    ) -> list[dict[str, Any]]:
        """Nyström-extend *place_infos* into the chart fitted for *base_infos*.

        The fitted chart is cached per revision, so a repeat request only pays the
        ``O(N*M*S)`` evaluation. ``evaluate`` reproduces the base positions at
        ``w0`` and extends the extra tracks in the same frame.
        """
        model = landmark_mod.landmark_model_for(
            revision,
            base_infos,
            feature_cache,
            base_positions,
            sources=proj.sources,
            feature_mask=proj.feature_mask,
            features_blend=proj.features_blend,
            required_sources=proj.required_sources,
            weights0=weights0,
            place_infos=place_infos,
        )
        if model is None:
            return []
        g = model.evaluate(weights0)
        first_placed = len(base_positions)
        return [
            {
                "path": model.paths[i],
                "x": float(g[i, 0]),
                "y": float(g[i, 1]),
                **({"z": float(g[i, 2])} if g.shape[1] == 3 else {}),
            }
            for i in range(first_placed, len(model.paths))
        ]

    @bp.route("/api/embeddings/stream")
    def api_embeddings_stream():
        q = broadcaster.subscribe(maxsize=2000)
        # Streaming generators run after Flask pops the request context; capture
        # the shared-port flag and library scope before yielding.
        read_only = is_read_only_request()
        allowed_roots = _allowed_roots()
        environ = request.environ

        def generate():
            try:
                # "Is work running" is now a queue question, not a process flag.
                if not _analysis_progress()[0]:
                    yield "event: done\ndata: {}\n\n"
                    return
                while True:
                    try:
                        event = next_sse_event(q, environ)
                    except SSEClientDisconnected:
                        break
                    if event is None:
                        yield ": keepalive\n\n"
                        continue
                    etype = event.get("type", "progress")
                    if etype == "drained":
                        # Workers drain per kind, so the first drained event
                        # (e.g. features) must not end the stream while MAEST
                        # is still running. Only a fully idle queue is terminal.
                        if _analysis_progress()[0]:
                            continue
                        yield "event: done\ndata: {}\n\n"
                        break
                    if etype == "progress":
                        # Per-job worker events carry no queue totals; merge in
                        # the aggregate the frontend renders as "done/total".
                        _running, progress = _analysis_progress()
                        if progress:
                            event = {**event, **progress}
                    if read_only and isinstance(event, dict):
                        # Shared port: do not leak another library's track paths.
                        if not _event_allowed(event, allowed_roots):
                            continue
                    yield f"event: {etype}\ndata: {_json.dumps(event)}\n\n"
            finally:
                broadcaster.unsubscribe(q)

        return sse_response(generate())

    def _versions() -> Any:
        return source_versions_cls(
            embedding_version,
            features_version,
            maest_mod.MAEST_VERSION,
            rhythm_version,
            supervised_mod.cache_version(feature_cache),
            structure_version,
            maest_layer7=maest_mod.MAEST_LAYER7_VERSION,
            mert_l19=mert_mod.MERT_VERSION,
        )

    def _analysis_progress() -> tuple[bool, dict[str, int] | None]:
        return analysis_progress(job_queue)

    def _model_flags() -> dict[str, Any]:
        payload = embeddings_models_payload(
            models_status(embeddings_mod, maest_mod, mert_mod),
            genre_full_enabled=genre_full_enabled,
        )
        if is_read_only_request():
            for key in ("maest_error", "clap_error", "mert_error"):
                if key in payload:
                    payload[key] = redact_error(payload[key])
        return payload

    def _failed_fingerprints(infos: list[dict[str, Any]]) -> dict[str, set[str]]:
        """Source name → fingerprints whose stage job terminally failed.

        The queue keys on track path, so map back through *infos*. A failed track
        that has a cache row anyway (a duplicate fingerprint analysed via another
        path) is left in — coverage ignores failures already covered.
        """
        by_kind = job_queue.failed_keys_by_kind()
        if not by_kind:
            return {}
        fp_by_path = {
            t["path"]: t["fingerprint"] for t in infos if t.get("fingerprint")
        }
        sources_by_kind = {
            KIND_FEATURES: ("features", "rhythm"),
            KIND_MAEST: ("maest", "maest_layer7"),
            KIND_MERT: ("mert_l19",),
            KIND_CLAP: ("clap",),
            KIND_STRUCTURE: ("structure",),
            KIND_TEMPO: ("tempo_grid",),
        }
        out: dict[str, set[str]] = {}
        for kind, sources in sources_by_kind.items():
            keys = by_kind.get(kind)
            if not keys:
                continue
            fps = {fp_by_path[k] for k in keys if k in fp_by_path}
            for source in sources:
                out.setdefault(source, set()).update(fps)
        return out

    mood_directions: dict[tuple[str, str], AxisDirections] = {}
    mood_directions_lock = threading.Lock()

    def _mood_axis(name: str, default: str) -> Any:
        raw = (request.args.get(name) or default).strip().lower()
        axis = next((a for a in AXES if a.pos == raw), None)
        if axis is None:
            raise ApiValidationError(f"unknown {name} axis {raw!r}")
        return axis

    def _mood_direction_encoder(axes: tuple[Any, Any]) -> AxisDirections:
        key = (axes[0].pos, axes[1].pos)
        with mood_directions_lock:
            encoder = mood_directions.get(key)
            if encoder is None:
                encoder = AxisDirections(axes, caption_cache=caption_cache)
                mood_directions[key] = encoder
            return encoder

    @bp.get("/api/lenses/mood")
    def api_mood():
        """Fixed axes, no fitting or audio inference. External visibility stays local."""
        axes = (
            _mood_axis("x", MOOD_AXES[0].pos),
            _mood_axis("y", MOOD_AXES[1].pos),
        )
        if axes[0].pos == axes[1].pos:
            raise ApiValidationError("x and y mood axes must differ")
        if not embeddings_mod.is_model_ready():
            return jsonify(ok=False, error="Mood needs the semantic model to be ready"), 503
        directions = _mood_direction_encoder(axes).directions(
            embeddings_mod.generate_text_embeddings
        )
        if directions is None:
            return jsonify(ok=False, error="Mood directions unavailable"), 503
        infos = _cached_infos("", True)
        fps = [t["fingerprint"] for t in infos if t.get("fingerprint")]
        vectors = feature_cache.get_all("clap", fps, version=embedding_version)
        segments = None
        if any(axis.pos in TEMPORAL_POLES for axis in axes):
            segments = feature_cache.get_all("clap_segments", fps, version=embedding_version)
        positions = mood_positions(infos, vectors, directions, axes, segments)
        if not positions:
            return (
                jsonify(
                    ok=False,
                    error="Mood axes is waiting for AllMusicCaps analysis/embeddings to finish",
                ),
                503,
            )
        return jsonify(
            ok=True,
            positions=positions,
            x=axes[0].pos,
            y=axes[1].pos,
            axes=[
                {
                    "pos": a.pos,
                    "neg": a.neg,
                    "reliability": a.reliability,
                    "category": a.category,
                }
                for a in AXES
            ],
        )

    @bp.route("/api/embeddings/status")
    def api_embeddings_status():
        if request.args.get("models_only") == "1":
            running, progress = _analysis_progress()
            return jsonify({
                **_model_flags(),
                "generating": running,
                "progress": progress if running else None,
            })

        rel = request.args.get("folder", "")
        recursive = request.args.get("recursive", "1") == "1"
        lib_sig = library_mtime_signature(rel, recursive)
        infos = track_infos_cached(rel, recursive, lib_sig)

        versions = _versions()
        write_epoch = feature_cache.write_epoch()
        proj_fp = projection_query_fingerprint(request)
        # The configured gauge scope is part of the coordinate revision, so it must
        # also key the status cache: a role/root change re-scopes the frame without
        # touching a file, and a cached revision from the old scope would otherwise
        # keep the client on the previous frame's coordinates.
        scope = gauge_scope_for(library_root_ids())

        running, progress = _analysis_progress()

        def _scope_infos(
            all_infos: list[dict[str, Any]], dims: int
        ) -> list[dict[str, Any]]:
            """Infos in the projection *fit* scope.

            External roots are analysed (and covered) like library roots. By
            default they are placed onto the library chart rather than fitted into
            it, so the revision must match the fitted track set — otherwise the
            client would treat the library layout as stale and refetch it on every
            external toggle.
            """
            # A 3-D chart always fits every visible track (see the projection route).
            if request.args.get("include_external") == "1" and (
                _fit_scope(request) == "all" or dims == 3
            ):
                return all_infos
            ids = set(library_root_ids())
            return [t for t in all_infos if t["path"].split("/", 1)[0] in ids]

        def _compute() -> tuple[dict[str, Any], str | None]:
            fps = [t["fingerprint"] for t in infos if t.get("fingerprint")]
            maps = batch_fetch_maps(feature_cache, fps, versions)
            # ``for_status`` lets the capability bootstrap query a genre recipe on
            # a disabled server without a 400, so the client can learn
            # ``genre_full_enabled`` (absent in the payload) and reconcile away.
            proj = parse_projection_params_fn(
                request, default_when_no_method=False, for_status=True
            )
            coverage = coverage_payload(
                infos,
                maps,
                versions,
                failed_by_source=_failed_fingerprints(infos),
                genre_full_enabled=genre_full_enabled,
                mert_enabled=mert_enabled,
                library_root_ids=library_root_ids(),
            )
            coverage["required_sources"] = list(proj.required_sources)
            return (
                coverage,
                layout_revision_for_projection(
                    _scope_infos(infos, proj.dims),
                    maps,
                    proj,
                    cache_versions=versions_tuple(
                        versions,
                        getattr(proj, "recipe_id", None),
                        getattr(proj, "sources", None),
                    ),
                    gauge_scope=scope,
                ),
            )

        layout_revision: str | None = None
        if running:
            # Coverage moves constantly during a run; caching it would serve
            # numbers that are already wrong by the time they are rendered.
            base, layout_revision = _compute()
        else:
            # The queue epoch is part of the key: coverage reports terminal job
            # failures, which can change while no analysis is running (e.g. the
            # last retry of a broken track fails). Without the epoch a cached
            # payload would keep reporting those jobs as pending.
            queue_epoch = job_queue.epoch() if hasattr(job_queue, "epoch") else 0
            cov_key = (lib_sig, write_epoch, proj_fp, scope, queue_epoch)
            cached_cov = status_cache.get_status_coverage(cov_key)
            if cached_cov is not None:
                base, layout_revision = cached_cov
            else:
                base, layout_revision = _compute()
                status_cache.put_status_coverage(
                    cov_key, base=base, layout_revision=layout_revision
                )

        payload = {
            **base,
            **_model_flags(),
            "generating": running,
            "progress": progress if running else None,
        }
        if layout_revision is not None:
            payload["layout_revision"] = layout_revision
        return jsonify(payload)

    @bp.route("/api/embeddings/generate", methods=["POST"])
    def api_embeddings_generate():
        """Queue outstanding analysis work.

        Kept for backward compatibility with the existing frontend call site;
        the actual execution is owned by the durable job queue, so this is now
        an idempotent "make sure this work is scheduled" request rather than a
        "start a background thread" one. Repeated calls are harmless.

        ``stages`` optionally restricts the request to specific per-track stages
        (the coverage panel's per-stage retrigger); it defaults to every stage.
        """
        data = parse_json_body(required=False)
        folder = opt_str(data, "folder", "")
        recursive = opt_bool(data, "recursive", True)
        priority_paths = opt_str_list(data, "priority_paths")
        stages = opt_str_list(data, "stages")
        for stage in stages:
            one_of(stage, RETRIGGER_STAGES, field="stages")

        infos = _cached_infos(folder, recursive)
        # ``paths`` restricts the request to specific tracks (the broken-files view's
        # per-row retry); an empty list means the whole folder.
        paths = opt_str_list(data, "paths")
        if paths:
            wanted = set(paths)
            infos = [t for t in infos if t.get("path") in wanted]
        queued = enqueue_analysis(
            infos=infos,
            priority_paths=priority_paths,
            force=opt_bool(data, "force", False),
            kinds=tuple(stages) or None,
            # An explicit stage / per-track / force retrigger is the user asking
            # for failed jobs again; the frontend's automatic keep-warm generate
            # (no stages, no paths, no force) must not revive them, or a broken
            # file would be retried on every enqueue forever.
            revive_failed=bool(stages or paths or opt_bool(data, "force", False)),
        )
        return jsonify({"ok": True, "queued": queued})

    @bp.route("/api/analysis/problems")
    def api_analysis_problems():
        """Tracks that cannot be analysed: no fingerprint, or a terminal job failure.

        The coverage panel shows only *counts*; this is the actionable list behind them,
        so a damaged file can be found, re-encoded, or deleted. Only live ingestion
        and analysis stages on tracks still in the library count: bookkeeping failures
        (preview matching) and stale rows for removed/moved files are not broken tracks.
        """
        infos = _cached_infos("", True)
        present_paths = {t["path"] for t in infos}
        unfingerprinted = [t["path"] for t in infos if not t.get("fingerprint")]
        analysis_kinds = {
            KIND_INGEST,
            KIND_FEATURES,
            KIND_STRUCTURE,
            KIND_MAEST,
            KIND_MERT,
            KIND_CLAP,
        }
        by_path: dict[str, dict[str, Any]] = {}
        for f in job_queue.failures(None, limit=1000):
            if f["kind"] not in analysis_kinds or f["key"] not in present_paths:
                continue
            entry = by_path.setdefault(
                f["key"], {"path": f["key"], "kinds": [], "errors": []}
            )
            if f["kind"] not in entry["kinds"]:
                entry["kinds"].append(f["kind"])
            if f.get("error"):
                err = (
                    redact_error(f["error"])
                    if is_read_only_request()
                    else f["error"]
                )
                if err not in entry["errors"]:
                    entry["errors"].append(err)
        return jsonify(
            {
                "ok": True,
                "unfingerprinted": unfingerprinted,
                "failed": list(by_path.values()),
            }
        )

    @bp.route("/api/embeddings/projection-settings")
    def api_embeddings_projection_settings():
        """Describe the effective projection config for the current query.

        This is the cheap read-only companion to ``/api/embeddings/projection``:
        the same query parser, but no library scan, model load or fit.
        It exists so the View options panel can show every source influence
        (including fixed/disabled blocks) without inferring the rules client-side.
        ``for_status`` mirrors the status bootstrap: a disabled genre_full request
        is still described (capabilities say it is unavailable) instead of a 400.
        """
        proj = parse_projection_params_fn(
            request, default_when_no_method=True, for_status=True
        )
        return jsonify(
            projection_settings_payload(
                proj,
                genre_full_enabled=genre_full_enabled,
                mert_enabled=mert_enabled,
            )
        )

    @bp.route("/api/embeddings/projection", methods=["GET", "POST"])
    @bp.route("/api/embeddings/umap", methods=["GET", "POST"])  # backward compat alias
    def api_embeddings_projection():
        rel = request.args.get("folder", "")
        recursive = request.args.get("recursive", "1") == "1"
        # External roots stay out of the default fit; the External toggle
        # requests them explicitly with include_external=1. fit_scope decides
        # whether they join the fit or are Nyström-placed onto the library chart.
        include_external = request.args.get("include_external") == "1"
        proj = parse_projection_params_fn(request, default_when_no_method=True)

        # POST carries a ``paths`` subset: a scope refinement fits a fresh
        # PCA→t-SNE on exactly those tracks (isolated fit key, no Nyström split).
        paths_filter: set[str] | None = None
        if request.method == "POST":
            data = parse_json_body()
            raw_paths = require_str_list(
                data, "paths", max_items=MAX_PROJECTION_PATHS
            )
            paths_filter = {p.strip() for p in raw_paths if p.strip()}
            if not paths_filter:
                raise ApiValidationError("field 'paths' must not be empty")

        # Streaming preview while analysis still fills the library: compute the
        # layout for the tracks eligible right now but do not persist it or warm
        # the other lenses (see ``compute_projection``'s ``draft`` contract).
        draft = request.args.get("draft") == "1"
        with_jacobian = request.args.get("jacobian", "") == "1" and not draft

        # 3-D is a single always-fit-all chart: there is no per-lens switching to
        # stabilise and no Nyström placement, so fit_scope is forced to "all"
        # (the raw value is still validated by _fit_scope, so junk stays a 400).
        # The 3-D layout's alignment reference below uses that raw value.
        raw_fit_scope = _fit_scope(request)
        fit_scope = "all" if proj.dims == 3 else raw_fit_scope
        all_infos = _cached_infos(
            rel,
            recursive,
            include_external=include_external or paths_filter is not None,
        )
        subset_key: str | None = None
        semantic_context_infos: list[dict[str, Any]] | None = None
        if paths_filter is not None:
            infos = [t for t in all_infos if t.get("path") in paths_filter]
            fit_infos, place_infos = infos, []
            # Reuse the main map's library fit context (folder directions / semantic
            # basis) for the subset; append any requested tracks outside that fit
            # context so every requested row is present in the gathered matrix.
            fit_context, _ = _split_fit_scope(
                all_infos,
                rel=rel,
                include_external=include_external,
                fit_scope=fit_scope,
            )
            ctx_paths = {t["path"] for t in fit_context}
            semantic_context_infos = fit_context + [
                t for t in infos if t["path"] not in ctx_paths
            ]
            # Isolate the subset fit from the library fit cache; keep the
            # track-set hash stable regardless of request path order.
            subset_key = _track_set_token(
                [t["path"] for t in infos], sort=True
            )
        else:
            infos = all_infos
            fit_infos, place_infos = _split_fit_scope(
                infos,
                rel=rel,
                include_external=include_external,
                fit_scope=fit_scope,
            )

        # The client keys its pending layout by its query string, so echo it here:
        # with two requests overlapping, a stale phase must not overwrite the newer
        # request's progress.
        query = request.query_string.decode("utf-8", "replace")

        def _layout_progress(phase: str, done: int = 0, total: int = 0) -> None:
            # The layout is a plain request, not a queued job, so its phases ride
            # the embed stream rather than the queue's stage_progress.
            broadcast_embed_event({
                "type": "layout_progress",
                "phase": phase,
                "done": int(done),
                "total": int(total),
                "query": query,
            })

        pversions = _versions()
        weights0 = effective_source_weights(proj)

        def _compute_one(
            cancel_event: threading.Event | None,
            fit_proj: Any,
            fit_infos: list[dict[str, Any]],
            place_infos: list[dict[str, Any]],
            *,
            align_ref: list[dict[str, Any]] | None = None,
            report_progress: bool = True,
            slot: ProjectionSlot | None = None,
        ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
            """Fitted positions for *fit_proj* plus any Nyström-placed tracks.

            Shared by the plain 2-D path and the 3-D alignment reference, so the
            reference is exactly the layout a ``dims=2`` request with the same
            query would return.
            """

            def _check_cancel() -> None:
                if cancel_event is not None and cancel_event.is_set():
                    raise ProjectionSuperseded()

            def _on_progress(phase: str, done: int, total: int) -> None:
                _check_cancel()
                if report_progress:
                    _layout_progress(phase, done, total)

            def _compute():
                _check_cancel()
                on_progress = (
                    _on_progress
                    if report_progress or cancel_event is not None
                    else None
                )
                fit_positions, revision = compute_lens_projection(
                    fit_infos,
                    feature_cache,
                    fit_proj,
                    embeddings_mod=embeddings_mod,
                    batch_fetch_maps=batch_fetch_maps,
                    layout_revision_for_projection=layout_revision_for_projection,
                    source_versions=pversions,
                    embedding_version=embedding_version,
                    on_progress=on_progress,
                    align_ref=align_ref,
                    # One workspace family for every lens and every view: the
                    # configured library roots, never the requested folder's paths.
                    library_root_ids=library_root_ids(),
                    fit_key_suffix=subset_key,
                    semantic_context_infos=semantic_context_infos,
                    revision_salt=(
                        SUBSET_CONTEXT_SALT if subset_key is not None else None
                    ),
                    local_focus=subset_key is not None,
                    slot=slot,
                    **({"draft": True} if draft else {}),
                )
                _check_cancel()
                placed_positions = (
                    _place_into_chart(
                        base_infos=fit_infos,
                        place_infos=place_infos,
                        base_positions=fit_positions,
                        proj=fit_proj,
                        revision=revision,
                        weights0=weights0,
                    )
                    if place_infos
                    else []
                )
                _check_cancel()
                return fit_positions + placed_positions, fit_positions, revision

            return _compute()

        def _compute_request(
            cancel_event: threading.Event | None,
        ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
            """Run the whole projection request (including the 3-D reference pair).

            One task per request lets identical concurrent requests coalesce into
            one future, and lets the 3-D pair hold a single projection slot inside
            the worker thread.
            """
            if proj.dims == 3:
                ref_proj = replace(proj, dims=2)
                if paths_filter is not None:
                    ref_fit_infos, ref_place_infos = infos, []
                else:
                    ref_fit_infos, ref_place_infos = _split_fit_scope(
                        infos,
                        rel=rel,
                        include_external=include_external,
                        fit_scope=raw_fit_scope,
                    )
                align_ref: list[dict[str, Any]] | None = None
                # Hold one user projection slot around the 2-D reference + 3-D fit
                # so a background prefetch cannot slide between them. The slot
                # acquires lazily, so a fully cached pair still returns without
                # waiting.
                with projection_slot(
                    user=True, cancel_event=cancel_event if draft else None
                ) as shared_slot:
                    try:
                        _ref_positions, _ref_fit, _ref_revision = _compute_one(
                            cancel_event,
                            ref_proj,
                            ref_fit_infos,
                            ref_place_infos,
                            report_progress=False,
                            slot=shared_slot,
                        )
                        # Only the *fitted* reference tracks: placed externals
                        # carry Nyström approximation error, so aligning a 3-D fit
                        # to them would bake that error into the head-on frame. A
                        # reference with no fitted tracks is no reference.
                        align_ref = (
                            [
                                {"path": p["path"], "x": p["x"], "y": p["y"]}
                                for p in _ref_fit
                            ]
                            if _ref_fit
                            else None
                        )
                    except ProjectionSuperseded:
                        raise
                    except Exception:
                        log.warning(
                            "3-D projection: 2-D reference layout failed; leaving the "
                            "3-D layout ungauged",
                            exc_info=True,
                        )
                        align_ref = None
                    if cancel_event is not None and cancel_event.is_set():
                        raise ProjectionSuperseded()
                    return _compute_one(
                        cancel_event,
                        proj,
                        fit_infos,
                        place_infos,
                        align_ref=align_ref,
                        slot=shared_slot,
                    )
            if draft:
                with projection_slot(
                    user=True, cancel_event=cancel_event
                ) as draft_slot:
                    return _compute_one(
                        cancel_event,
                        proj,
                        fit_infos,
                        place_infos,
                        align_ref=None,
                        slot=draft_slot,
                    )
            return _compute_one(
                cancel_event,
                proj,
                fit_infos,
                place_infos,
                align_ref=None,
            )

        def _flight_base_key() -> Any:
            # ``draft`` is intentionally excluded: a full request for the same
            # view supersedes a streaming draft preview.
            params = tuple(
                sorted(
                    (k, v)
                    for k, v in parse_qsl(query, keep_blank_values=True)
                    if k != "draft"
                )
            )
            return (
                current_library_id(),
                params,
                subset_key,
                _track_set_token(
                    [t["path"] for t in all_infos], sort=True
                ),
            )

        if executor is not None:
            future, cancel_token = projection_flights.submit(
                _flight_base_key(),
                executor=executor,
                compute=_compute_request,
                draft=draft,
            )
            if draft:
                while not future.done():
                    if cancel_token.wait(0.05):
                        return jsonify({"positions": [], "revision": None})
                if cancel_token.is_set():
                    if not future.cancelled():
                        try:
                            future.exception()
                        except Exception:
                            pass
                    return jsonify({"positions": [], "revision": None})
            try:
                positions, fit_positions, revision = future.result()
            except ProjectionSuperseded:
                if draft:
                    return jsonify({"positions": [], "revision": None})
                raise
        else:
            positions, fit_positions, revision = _compute_request(None)

        # The current view is ready: warm every other built-in lens/view variant
        # in the background so switching views is a cache hit instead of a cold
        # fit. Only full-map requests for the whole library trigger this; PCA
        # previews, Jacobian drags and folder slices are transient.
        if (
            on_view_projected is not None
            and not with_jacobian
            and not draft
            and paths_filter is None
            and proj.method in PROJECTION_MAP_METHODS
            and rel == ""
            and recursive
            and len(fit_positions) >= 2
        ):
            try:
                on_view_projected(
                    {
                        "dims": proj.dims,
                        "fit_scope": raw_fit_scope,
                        "include_external": include_external,
                        "method": proj.method,
                        "tsne_n_iter": proj.tsne_n_iter,
                        "tsne_early_exaggeration_iter": (
                            proj.tsne_early_exaggeration_iter
                        ),
                        "perplexity": proj.perplexity,
                        "tuning": projection_tuning_deviations(proj),
                        # Carry the request's weight vector so the prefetched
                        # revision matches the view the client actually asks
                        # for; only the lens that owns it applies it.
                        "source_weights": (
                            dict(proj.source_weights)
                            if proj.source_weights is not None
                            else None
                        ),
                        "weights_lens": (
                            GENRE_FULL_LENS.id
                            if proj.recipe_id == "genre_full"
                            else "combined"
                            if proj.sources == FROZEN_SOURCES
                            else None
                        ),
                    }
                )
            except Exception:
                log.exception("view projection: background prefetch trigger failed")

        if not with_jacobian:
            return jsonify({"positions": positions, "revision": revision})

        # The base layout is fetched and drawn first (above); the Jacobian is a
        # separate, slower pass. The landmark extension differentiates a *fixed*,
        # smooth function of the weights, so its derivative is exact rather than
        # refit noise (an independent refit lands in a different local optimum).
        # It also carries the placed tracks, so a weight drag moves them with the
        # chart instead of dropping them until release.
        _layout_progress("chart", 0, 0)
        model = landmark_mod.landmark_model_for(
            revision,
            fit_infos,
            feature_cache,
            fit_positions,
            sources=proj.sources,
            feature_mask=proj.feature_mask,
            features_blend=proj.features_blend,
            required_sources=proj.required_sources,
            weights0=weights0,
            place_infos=place_infos,
        )
        if model is None:
            # Too few tracks to fit a chart. For 2-D, fall back to the refit finite
            # difference (correct for PCA, noisy for t-SNE). For 3-D that refit is
            # the 7 per-source full fits of the expensive Jacobian pass, so instead
            # the exact base layout is returned with an empty Jacobian: the frontend
            # holds the exact positions and weight-drag preview is unavailable (a
            # release still recomputes exactly).
            if proj.dims == 3:
                return jsonify({
                    "positions": positions,
                    "revision": revision,
                    "weights": weights0,
                    "jacobian": {},
                })
            _positions, jacobian = embeddings_mod.compute_projection(
                fit_infos,
                feature_cache,
                version=embedding_version,
                method=proj.method,
                context_tags=proj.tag_names,
                context_folders=proj.explicit_folders if proj.explicit_folders else None,
                scale_folders=proj.scale_folders,
                folder_boost=proj.folder_boost,
                folder_depth_boost=proj.folder_depth_boost,
                sources=proj.sources,
                feature_mask=proj.feature_mask,
                features_blend=proj.features_blend,
                layout_revision=revision,
                source_weights=weights0,
                required_sources=proj.required_sources,
                with_jacobian=True,
                dims=proj.dims,
                recipe_id=getattr(proj, "recipe_id", None),
                tsne_n_iter=getattr(proj, "tsne_n_iter", None),
                tsne_early_exaggeration_iter=getattr(proj, "tsne_early_exaggeration_iter", None),
                perplexity=getattr(proj, "perplexity", None),
                gauge_scope=gauge_scope_for(library_root_ids()),
                **projection_tuning_kwargs(proj),
            )
        else:
            _layout_progress("jacobian", 0, 0)
            jacobian = model.jacobian(weights0)
        return jsonify({
            "positions": positions,
            "revision": revision,
            "weights": weights0,
            "jacobian": {
                s: [[float(v) for v in row] for row in arr]
                for s, arr in jacobian.items()
            },
        })

    return bp
