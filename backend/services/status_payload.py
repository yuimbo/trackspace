"""Shared status primitives for the analysis pipeline.

The queue, model readiness, and generating-progress booleans used to be computed
independently by ``/api/jobs/*`` and ``/api/embeddings/*``. Both surfaces read the
same definitions here so they cannot disagree about whether work is running or
which model is ready.
"""

from __future__ import annotations

from typing import Any

from backend.jobs import KIND_CLAP, KIND_FEATURES, KIND_MAEST, KIND_MERT

#: Per-track embedding stages that count as "generating embeddings". The
#: library-wide tail (supervise/cluster/layout) and metadata stages (structure)
#: are tracked by the queue snapshot but do not drive the embedding stream.
GENERATING_KINDS: tuple[str, ...] = (
    KIND_FEATURES,
    KIND_MAEST,
    KIND_MERT,
    KIND_CLAP,
)


def _ready(checker: Any) -> bool:
    fn = getattr(checker, "is_model_ready", None)
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def _error(checker: Any) -> str | None:
    fn = getattr(checker, "load_error", None)
    if fn is None:
        return None
    try:
        err = fn()
    except Exception:
        return None
    return str(err) if err else None


def models_status(
    embeddings_mod: Any,
    maest_mod: Any,
    mert_mod: Any | None = None,
) -> dict[str, Any]:
    """Canonical readiness map: ``{clap, maest, mert}`` → ``{ready, error}``."""
    return {
        "clap": {"ready": _ready(embeddings_mod), "error": _error(embeddings_mod)},
        "maest": {"ready": _ready(maest_mod), "error": _error(maest_mod)},
        "mert": {"ready": _ready(mert_mod), "error": _error(mert_mod)},
    }


def jobs_models_payload(models: dict[str, Any]) -> dict[str, Any]:
    """The compact ``models`` block on ``/api/jobs/status``."""
    return {
        "maest_ready": bool(models["maest"]["ready"]),
        "maest_error": models["maest"]["error"],
        "clap_ready": bool(models["clap"]["ready"]),
        "clap_error": models["clap"]["error"],
    }


def embeddings_models_payload(
    models: dict[str, Any], *, genre_full_enabled: bool
) -> dict[str, Any]:
    """The flat model flags ``/api/embeddings/status`` has always exposed."""
    payload: dict[str, Any] = {
        "model_ready": bool(models["clap"]["ready"]),
        "maest_model_ready": bool(models["maest"]["ready"]),
        "maest_error": models["maest"]["error"],
    }
    if genre_full_enabled:
        payload["genre_full_enabled"] = True
        payload["mert_model_ready"] = bool(models["mert"]["ready"])
        payload["mert_error"] = models["mert"]["error"]
    return payload


def analysis_progress(job_queue: Any) -> tuple[bool, dict[str, int] | None]:
    """Generation state derived from the queue, not an in-process flag.

    Counting rows means the answer survives restarts and cannot get stuck
    ``True`` if a worker dies mid-batch. Only :data:`GENERATING_KINDS` count —
    the embedding stream uses this to decide when generation is done.
    """
    by_kind = job_queue.stats_by_kind()
    done = 0
    total = 0
    running = False
    for kind in GENERATING_KINDS:
        st = by_kind.get(kind)
        if st is None:
            continue
        done += st.finished
        total += st.total
        if st.outstanding > 0:
            running = True
    return running, ({"done": done, "total": total} if total else None)
