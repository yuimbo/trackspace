"""Queue-side helpers for the analysis pipeline: presence checks and enqueueing.

Decides which per-track work is still outstanding (filtered against the cache
before enqueueing) and requests library-wide follow-up jobs (clustering,
layouts, supervised training) with per-library dedupe keys and payload tags.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from backend import tempo_evidence
from backend.embeddings.mert_layers import MERT_LAYER_SOURCES
from backend.embeddings.projection_config import (
    DEFAULT_PROJECTION_METHOD,
    FROZEN_SOURCE_WEIGHTS,
    GENRE_FULL_LENS,
    recipe_for,
)
from backend.jobs import (
    JobQueue,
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
from backend.services.library_context import (
    LEGACY_LIBRARY_ID,
    current_library_id,
)

if TYPE_CHECKING:
    from backend.services.analysis_pipeline import AnalysisDeps

log = logging.getLogger(__name__)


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
    tempo_enabled = bool(getattr(deps, "tempo_evidence_enabled", False))
    if KIND_TEMPO in kinds and tempo_enabled:
        wanted_versions[tempo_evidence.SOURCE] = deps.tempo_evidence_version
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
    have_tempo = presence.get(tempo_evidence.SOURCE, set())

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

    # Grid tempo evidence is experimental and opt-in: disabled servers never
    # accumulate pending work for a stage whose worker is not registered.
    if KIND_TEMPO in kinds and tempo_enabled:
        items = [
            (t["path"], _track_job_payload(t["path"]))
            for t in infos
            if t.get("fingerprint")
            and (force or t["fingerprint"] not in have_tempo)
        ]
        queued[KIND_TEMPO] = queue.enqueue_many(
            KIND_TEMPO,
            items,
            priority=106,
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
            KIND_TEMPO,
            KIND_MAEST,
            KIND_MERT,
            KIND_CLAP,
        ):
            if kind in kinds and (kind != KIND_CLAP or deps.clap_enabled):
                if kind != KIND_MERT or deps.mert_enabled:
                    if kind != KIND_TEMPO or tempo_enabled:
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
