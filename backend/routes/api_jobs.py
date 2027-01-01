"""HTTP surface for the analysis queue and clustering results.

The queue is the single source of truth for "what is the server doing" — these
endpoints read aggregate SQL counts rather than in-process counters, so the
numbers stay correct across restarts and cannot drift from reality.
"""

from __future__ import annotations

import json as _json
import logging
from collections.abc import Callable
from typing import Any

from flask import Blueprint, jsonify, request

from backend.embeddings.clustering import (
    CLUSTER_GENRE_FULL_WEIGHTS,
    CLUSTER_RECIPE_IDS,
    DEFAULT_WEIGHTS,
)
from backend.embeddings.projection_config import (
    FEATURES_BLEND_MAX,
    FEATURES_BLEND_MIN,
    FROZEN_FEATURE_MASK,
    recipe_for,
)
from backend.tuning import FROZEN_FEATURES_BLEND
from backend.jobs import (
    JOB_KINDS,
    KIND_CLAP,
    KIND_CLUSTER,
    KIND_FEATURES,
    KIND_MAEST,
    KIND_STRUCTURE,
    KIND_SUPERVISED,
    kind_label,
)
from backend.services.read_only import is_read_only_request
from backend.services.redaction import redact_error
from backend.services.request_validation import (
    ApiValidationError,
    one_of,
    opt_bool,
    opt_int,
    opt_str,
    opt_str_list,
    opt_weight_map,
    parse_json_body,
    weight_map,
)
from backend.services.status_payload import jobs_models_payload, models_status
from backend.services.track_infos import resolve_track_infos
from backend.sse import SSEClientDisconnected, next_sse_event

log = logging.getLogger(__name__)


def create_api_jobs_blueprint(
    *,
    job_queue: Any,
    workers: Any,
    clusters: Any,
    build_track_infos_fn: Callable[[str, bool], list[dict[str, Any]]],
    track_infos_cached: Callable[[str, bool, str], list[dict[str, Any]]] | None = None,
    library_mtime_signature: Callable[[str, bool], str] | None = None,
    enqueue_library_work: Callable[..., dict[str, int]],
    enqueue_clustering: Callable[..., int],
    enqueue_supervised: Callable[..., int],
    analysis_deps: Any,
    broadcaster: Any,
    sse_response: Callable[[Any], Any],
    maest_mod: Any,
    genre_full_enabled: bool = False,
    embeddings_mod: Any = None,
    library_root_ids: Callable[[], list[str]] | None = None,
    visible_root_ids: Callable[[], list[str]] | None = None,
) -> Blueprint:
    bp = Blueprint("api_jobs", __name__)

    def _allowed_root_ids() -> set[str] | None:
        """Root ids of the selected library, or ``None`` when unscoped.

        ``None`` means the blueprint was wired without a scoping resolver (unit
        tests / minimal apps); callers then keep the pre-multi-library behaviour
        instead of filtering everything out.
        """
        fn = visible_root_ids or library_root_ids
        if fn is None:
            return None
        try:
            return set(fn())
        except Exception:
            return None

    def _path_in_scope(path: Any, allowed: set[str] | None) -> bool:
        if allowed is None:
            return True
        if not isinstance(path, str) or not path:
            return True
        if "/" not in path:
            return True  # singleton key ("library", lens ids, ...)
        return path.split("/", 1)[0] in allowed

    def _queue_payload() -> dict[str, Any]:
        by_kind = job_queue.stats_by_kind()
        kinds: dict[str, Any] = {}
        for kind in JOB_KINDS:
            st = by_kind.get(kind)
            counts = (st.as_dict() if st else {
                "pending": 0, "running": 0, "done": 0, "failed": 0,
                "total": 0, "finished": 0, "outstanding": 0,
            })
            entry: dict[str, Any] = dict(counts)
            entry["label"] = kind_label(kind)
            progress = job_queue.progress(kind)
            if progress:
                entry["last"] = progress
            stage = job_queue.stage_progress(kind)
            if stage:
                entry["stage"] = stage
            kinds[kind] = entry

        outstanding = sum(k["outstanding"] for k in kinds.values())
        total = sum(k["total"] for k in kinds.values())
        finished = sum(k["finished"] for k in kinds.values())
        return {
            "kinds": kinds,
            "order": list(JOB_KINDS),
            "outstanding": outstanding,
            "total": total,
            "finished": finished,
            "active": outstanding > 0,
            "epoch": job_queue.epoch(),
        }

    def _status_payload() -> dict[str, Any]:
        """One complete status snapshot: queue + models + clusters.

        Used by both the poll and the SSE ``snapshot`` event so a client that
        connects mid-run gets the same authoritative view without a follow-up
        request.
        """
        payload = _queue_payload()
        models = jobs_models_payload(models_status(embeddings_mod, maest_mod))
        if is_read_only_request():
            for key in ("maest_error", "clap_error"):
                if key in models:
                    models[key] = redact_error(models[key])
        payload["models"] = models
        payload["clusters"] = {
            "available": clusters.get() is not None,
            "revision": clusters.revision(),
        }
        return payload

    @bp.route("/api/jobs/status")
    def api_jobs_status():
        return jsonify(_status_payload())

    @bp.route("/api/jobs/failures")
    def api_jobs_failures():
        kind = request.args.get("kind") or None
        if kind is not None:
            one_of(kind, JOB_KINDS, field="kind")
        limit = opt_int(request.args, "limit", 50, lo=1, hi=200)
        failures = job_queue.failures(kind, limit=limit)
        if is_read_only_request():
            # Shared port: scope failure rows to the selected library so one
            # user cannot see another library's filenames (the queue is global).
            allowed = _allowed_root_ids()
            failures = [
                f
                for f in failures
                if not isinstance(f, dict)
                or not f.get("key")
                or _path_in_scope(f.get("key"), allowed)
            ]
            failures = [
                (
                    {**f, "error": redact_error(f.get("error"))}
                    if isinstance(f, dict) and "error" in f
                    else f
                )
                for f in failures
            ]
        return jsonify({"failures": failures})

    @bp.route("/api/jobs/enqueue", methods=["POST"])
    def api_jobs_enqueue():
        """Queue outstanding analysis for the library (idempotent)."""
        data = parse_json_body(required=False)
        folder = opt_str(data, "folder", "")
        recursive = opt_bool(data, "recursive", True)
        force = opt_bool(data, "force", False)
        priority_paths = opt_str_list(data, "priority_paths")
        kinds = opt_str_list(
            data, "kinds", [KIND_FEATURES, KIND_STRUCTURE, KIND_MAEST, KIND_CLAP]
        )
        for kind in kinds:
            one_of(kind, JOB_KINDS, field="kinds")

        infos = resolve_track_infos(
            folder,
            recursive,
            build_track_infos_fn=build_track_infos_fn,
            track_infos_cached=track_infos_cached,
            library_mtime_signature=library_mtime_signature,
        )
        queued = enqueue_library_work(
            job_queue,
            infos,
            deps=analysis_deps,
            kinds=tuple(kinds),
            priority_paths=priority_paths,
            force=force,
            revive_failed=force,
        )
        workers.wake()
        return jsonify({"ok": True, "queued": queued, "queue": _queue_payload()})

    @bp.route("/api/jobs/retry", methods=["POST"])
    def api_jobs_retry():
        data = parse_json_body(required=False)
        kind = data.get("kind") or None
        if kind is not None:
            one_of(kind, JOB_KINDS, field="kind")
        n = job_queue.retry_failed(kind)
        workers.wake(kind)
        return jsonify({"ok": True, "retried": n, "queue": _queue_payload()})

    @bp.route("/api/jobs/stream")
    def api_jobs_stream():
        """SSE feed of queue progress.

        Always emits an initial snapshot so a client connecting mid-run (or
        after a reload) renders correct state immediately rather than waiting
        for the next job to finish.
        """
        q = broadcaster.subscribe(maxsize=4000)
        # The streaming generator runs after Flask pops the request context, so
        # capture request-scoped state (port flag, library scope, snapshot) now.
        read_only = is_read_only_request()
        allowed_roots = _allowed_root_ids()
        snapshot = _json.dumps({"type": "snapshot", **_status_payload()})
        environ = request.environ

        def generate():
            try:
                yield f"event: snapshot\ndata: {snapshot}\n\n"
                while True:
                    try:
                        event = next_sse_event(q, environ)
                    except SSEClientDisconnected:
                        break
                    if event is None:
                        yield ": keepalive\n\n"
                        continue
                    etype = event.get("type", "progress")
                    if read_only and isinstance(event, dict):
                        # Shared port: never relay another library's track paths.
                        if not _path_in_scope(event.get("path"), allowed_roots):
                            continue
                    yield f"event: {etype}\ndata: {_json.dumps(event)}\n\n"
            finally:
                broadcaster.unsubscribe(q)

        return sse_response(generate())

    # ── clustering ────────────────────────────────────────────

    def _has_cached_cluster_inputs() -> bool:
        """False when MAEST hasn't produced any cached rows yet (nothing to cluster)."""
        fc = getattr(analysis_deps, "feature_cache", None)
        ver = getattr(analysis_deps, "maest_version", None)
        if fc is None or not isinstance(ver, int):
            return True
        try:
            return int(fc.count("maest", ver)) > 0
        except Exception:
            return True

    @bp.route("/api/clusters")
    def api_clusters():
        """Cluster assignments at one resolution, plus the level summary."""
        result = clusters.get()
        if result is None:
            # Self-heal: the store is in-memory, so a restart (or a transient
            # empty cluster run) can leave it blank. Rebuild automatically
            # instead of nagging the user; the queue's per-library dedupe key
            # collapses repeat requests.
            if _has_cached_cluster_inputs():
                enqueue_clustering(job_queue, reason="clusters-missing")
                workers.wake(KIND_CLUSTER)
            return jsonify({"available": False, "assignments": {}, "levels": []})

        raw = request.args.get("resolution")
        try:
            resolution = float(raw) if raw is not None else None
        except ValueError:
            resolution = None

        level = (
            result.level(resolution)
            if resolution is not None
            else result.levels[len(result.levels) // 2]
        )
        if level is None:
            return jsonify({"available": False, "assignments": {}, "levels": []})

        return jsonify({
            "available": True,
            "revision": result.revision,
            "resolution": level.resolution,
            "resolutions": [lv.resolution for lv in result.levels],
            "n_clusters": level.n_clusters,
            "names": {str(k): v for k, v in level.names.items()},
            "sizes": {str(k): v for k, v in level.sizes.items()},
            "centroid_paths": {
                str(k): v for k, v in level.centroid_paths.items()
            },
            "modularity": level.modularity,
            "levels": [lv.as_dict() for lv in result.levels],
            "tree": result.tree(),
            # External tracks carry nearest-library-cluster labels alongside the
            # fitted library rows; sizes/names/tree/centroids stay library-only.
            "paths": list(result.paths) + list(result.external_paths),
            "level_labels": [
                {
                    "resolution": lv.resolution,
                    "labels": lv.labels.tolist()
                    + [
                        int(v)
                        for v in result.external_labels.get(lv.resolution, [])
                    ],
                }
                for lv in result.levels
            ],
            "weights": result.weights,
            "sources_used": result.sources_used,
        })

    @bp.route("/api/clusters/summary")
    def api_clusters_summary():
        return jsonify(clusters.summary())

    @bp.route("/api/clusters/rebuild", methods=["POST"])
    def api_clusters_rebuild():
        """Queue a re-cluster, optionally changing the source weights.

        An absent ``weights`` field keeps the current setting (defaults on a fresh
        server), so the plain "rebuild" button stays a re-run rather than a reset.
        A supplied map is validated, stored, and applied by the worker when it runs.

        An explicit ``recipe`` (``default`` / ``genre_full``) fixes the source set.
        ``recipe=default`` restores the frozen defaults (and, as before, is mutually
        exclusive with ``weights`` — a recipe is authoritative). ``recipe=genre_full``
        may *also* carry a ``weights`` override: only the genre recipe's canonical
        keys are valid, the vector is completed from the genre defaults, and an
        all-zero vector is rejected. The override replaces the canonical genre vector
        but keeps the recipe's identity (gated by ``genre_full_enabled``).
        """
        data = parse_json_body(required=False)
        if "features_blend" in data or "features_mask" in data:
            current = (
                clusters.feature_recipe()
                if hasattr(clusters, "feature_recipe")
                else None
            )
            if current is not None:
                mask, blend = current
                mask = [float(v) for v in mask]
            else:
                mask = [float(v) for v in FROZEN_FEATURE_MASK]
                blend = float(FROZEN_FEATURES_BLEND)
            raw_blend = data.get("features_blend")
            if raw_blend is not None:
                try:
                    blend = float(raw_blend)
                except (TypeError, ValueError):
                    raise ApiValidationError(
                        "field 'features_blend' must be a number"
                    ) from None
                if not (
                    FEATURES_BLEND_MIN <= blend <= FEATURES_BLEND_MAX
                ):
                    raise ApiValidationError(
                        f"field 'features_blend' must be between "
                        f"{FEATURES_BLEND_MIN:g} and {FEATURES_BLEND_MAX:g}"
                    )
            raw_mask = data.get("features_mask")
            if raw_mask is not None:
                text = str(raw_mask).strip()
                want = int(FROZEN_FEATURE_MASK.size)
                if len(text) != want or any(c not in "01" for c in text):
                    raise ApiValidationError(
                        f"field 'features_mask' must be a {want}-character "
                        "0/1 string"
                    )
                mask = [1.0 if c == "1" else 0.0 for c in text]
            clusters.set_feature_recipe(mask, blend)
        recipe = opt_str(data, "recipe", default="").strip().lower()
        if recipe:
            one_of(recipe, CLUSTER_RECIPE_IDS, field="recipe")
            if recipe == "genre_full":
                if not genre_full_enabled:
                    raise ApiValidationError(
                        "genre_full recipe is not enabled on this server"
                    )
                genre_recipe = recipe_for(recipe)
                raw_weights = data.get("weights")
                if raw_weights is None:
                    clusters.set_weights(dict(CLUSTER_GENRE_FULL_WEIGHTS))
                else:
                    validated = weight_map(
                        raw_weights,
                        allowed=genre_recipe.sources,
                        defaults={
                            s: float(genre_recipe.weights[s])
                            for s in genre_recipe.sources
                        },
                        field="weights",
                    )
                    # Complete back to the genre recipe's full vector (e.g.
                    # ``features: 0``) so the override keeps the same key set.
                    completed = dict(genre_recipe.weights)
                    completed.update(validated)
                    clusters.set_weights(completed)
            else:  # recipe == "default"
                if data.get("weights") is not None:
                    raise ApiValidationError(
                        "provide either 'recipe' or 'weights', not both"
                    )
                clusters.set_weights(None)
        else:
            weights = opt_weight_map(
                data, "weights", allowed=DEFAULT_WEIGHTS, defaults=DEFAULT_WEIGHTS
            )
            if weights is not None:
                clusters.set_weights(weights)
        n = enqueue_clustering(job_queue, reason="manual")
        workers.wake(KIND_CLUSTER)
        return jsonify({"ok": True, "queued": n, "weights": clusters.weights()})

    @bp.route("/api/supervised/train", methods=["POST"])
    def api_supervised_train():
        """Queue one folder-supervised head training run.

        Library-wide and idempotent: the job dedupes on ``"library"``, so a
        double-click cannot queue two training runs. ``folders`` (optional) restricts
        the training labels to those virtual folders; omitted/empty trains on all
        roots. Skipped (too few labelled folders) is reported by the job's own
        detail, not here.
        """
        data = parse_json_body(required=False)
        folders = opt_str_list(data, "folders", max_items=256)
        n = enqueue_supervised(job_queue, reason="manual", folders=folders or None)
        workers.wake(KIND_SUPERVISED)
        return jsonify({"ok": True, "queued": n, "folders": folders})

    @bp.route("/api/clusters/track")
    def api_clusters_track():
        """Per-track cluster membership and top Discogs styles (inspection aid)."""
        path = request.args.get("path", "")
        result = clusters.get()
        if not path or result is None:
            return jsonify({"available": False})
        labels_at: list[tuple[Any, int]] | None = None
        if path in result.paths:
            idx = result.paths.index(path)
            labels_at = [
                (lv, int(lv.labels[idx])) for lv in result.levels
            ]
        elif path in result.external_paths:
            idx = result.external_paths.index(path)
            labels_at = []
            for lv in result.levels:
                ext = result.external_labels.get(lv.resolution, [])
                if idx < len(ext):
                    labels_at.append((lv, int(ext[idx])))
        if labels_at is None:
            return jsonify({"available": False})

        levels = [
            {
                "resolution": lv.resolution,
                "cluster": cid,
                "name": lv.names.get(cid, ""),
                "size": lv.sizes.get(cid, 0),
            }
            for lv, cid in labels_at
        ]
        return jsonify({"available": True, "path": path, "levels": levels})

    return bp
