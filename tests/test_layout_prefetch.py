"""The layout-prefetch job warms each projection lens behind the scenes.

The route and the job must agree on ``layout_revision`` (that is what makes the
warm entry the one the client later reads), so the parity test below pins the
params the frontend sends for a per-source lens.
"""

from __future__ import annotations

import os
from typing import cast

import pytest

from backend.embeddings.projection_config import (
    GENRE_FULL_RECIPE_WEIGHTS,
    PROJECTION_LENS_IDS,
    PROJECTION_LENSES,
)
from backend.jobs import Job, JobQueue, KIND_LAYOUT
from backend.services import analysis_pipeline as ap
from backend.services.analysis_pipeline import (
    AnalysisDeps,
    enqueue_layouts,
    make_layout_handler,
)
from backend.services.projection_request import (
    parse_projection_params,
    projection_params_for_lens,
)

_NO_DEPS = cast(AnalysisDeps, None)


class _Req:
    def __init__(self, args: dict[str, str]):
        self.args = args


def _job(lens: str, job_id: int = 1) -> Job:
    return Job(
        id=job_id,
        kind=KIND_LAYOUT,
        dedupe_key=lens,
        payload={"lens": lens, "reason": "test"},
        attempts=0,
        priority=300,
    )


@pytest.fixture()
def queue(tmp_path):
    return JobQueue(os.path.join(tmp_path, "jobs.db"))


def test_lens_ids_cover_the_projection_lenses():
    import json
    from pathlib import Path

    assert PROJECTION_LENS_IDS == tuple(l.id for l in PROJECTION_LENSES)
    registry_path = (
        Path(__file__).resolve().parents[1]
        / "frontend"
        / "src"
        / "lib"
        / "lens-registry.json"
    )
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    projection = [e for e in registry["lenses"] if e["kind"] == "projection"]
    expected = tuple(e.get("job_id", e["id"]) for e in projection)
    assert PROJECTION_LENS_IDS == expected


def test_layout_handler_prefetches_each_job():
    seen: list[str] = []
    handler = make_layout_handler(
        lambda lens, view: seen.append(lens) or 12
    )
    out = handler([_job("combined"), _job("clap", 2)])
    assert seen == ["combined", "clap"]
    assert out[1].ok is True
    assert out[1].detail == {"lens": "combined", "n_tracks": 12}
    assert out[2].ok is True


def test_layout_handler_reports_a_failure_without_raising():
    def _boom(lens: str, view) -> int:
        raise RuntimeError("no vectors")

    handler = make_layout_handler(_boom)
    out = handler([_job("clap")])
    assert out[1].ok is False
    assert "RuntimeError" in (out[1].error or "")


def test_layout_handler_emits_phase_progress():
    phases: list[tuple] = []
    seen: list[str] = []

    def prefetch(lens: str, view) -> int:
        # The phase is published before the fit starts, not after it completes.
        assert phases[-1] == (f"layout {lens}", 0, 0)
        seen.append(lens)
        return 7

    handler = make_layout_handler(
        prefetch,
        emit=lambda phase, done, total: phases.append((phase, done, total)),
    )
    handler([_job("combined"), _job("clap", 2)])
    assert seen == ["combined", "clap"]
    assert phases == [("layout combined", 0, 0), ("layout clap", 0, 0)]


def test_enqueue_layouts_is_per_lens_and_deduped(queue):
    assert enqueue_layouts(queue, PROJECTION_LENS_IDS) == 8
    # A second drain collapses onto the same dedupe keys.
    assert enqueue_layouts(queue, PROJECTION_LENS_IDS) == 0
    pending = queue.claim(KIND_LAYOUT, limit=10)
    assert {j.dedupe_key for j in pending} == set(PROJECTION_LENS_IDS)
    assert all(j.priority == 300 for j in pending)


def test_enqueue_layouts_view_variants_have_distinct_keys(queue):
    # A 3-D / external / custom-budget view gets its own job, not the default
    # 2-D lens row; the route passes those options for the other views.
    view = {
        "dims": 3,
        "fit_scope": "library",
        "include_external": False,
        "tsne_n_iter": 100,
        "tsne_early_exaggeration_iter": 100,
    }
    assert enqueue_layouts(
        queue, ["genre_full"], reason="view-request", view=view
    ) == 1
    # Same view does not duplicate; the default view is a separate job.
    assert enqueue_layouts(
        queue, ["genre_full"], reason="view-request", view=view
    ) == 0
    assert enqueue_layouts(queue, ["genre_full"]) == 1
    pending = queue.claim(KIND_LAYOUT, limit=10)
    keys = {j.dedupe_key for j in pending}
    assert "genre_full" in keys
    assert any(k.startswith("genre_full|d3|") for k in keys)
    variant = next(j for j in pending if j.dedupe_key.startswith("genre_full|"))
    assert variant.payload["view"] == view


def test_timbre_lens_params_match_the_named_client_query():
    """The prefetch must build the exact params a named-lens request parses to."""
    lens = next(l for l in PROJECTION_LENSES if l.id == "clap")
    warm = projection_params_for_lens(lens.sources, lens.weights)
    client = parse_projection_params(_Req({"lens": "timbre"}))
    assert warm.sources == client.sources == ("mert_l14",)
    assert warm.required_sources == client.required_sources == ("mert_l14",)
    assert warm.source_weights == client.source_weights


def test_harmony_lens_params_match_the_named_client_query():
    lens = next(l for l in PROJECTION_LENSES if l.id == "harmony")
    warm = projection_params_for_lens(lens.sources, lens.weights)
    client = parse_projection_params(_Req({"lens": "harmony"}))
    assert warm.sources == client.sources == ("mert_l4",)
    assert warm.required_sources == client.required_sources == ("mert_l4",)
    assert warm.source_weights == client.source_weights
    assert warm.source_weights is not None
    assert warm.source_weights["mert_l4"] == 1.0


def test_combined_lens_params_match_the_default_query():
    lens = next(l for l in PROJECTION_LENSES if l.id == "combined")
    warm = projection_params_for_lens(lens.sources, lens.weights)
    client = parse_projection_params(_Req({}))
    assert warm.sources == client.sources
    assert warm.source_weights is None
    assert client.source_weights is None


def _weights_spec(weights: dict[str, float]) -> str:
    return ",".join(f"{k}:{v}" for k, v in weights.items())


def test_enqueue_layouts_returns_zero_for_no_lenses(queue):
    assert enqueue_layouts(queue, []) == 0


def test_view_weights_encode_only_their_own_lens_and_override_defaults():
    from backend.services.analysis_pipeline import (
        _layout_view_key,
        _view_source_weights,
    )

    weights = {
        "maest_logits": 0.40,
        "maest": 0.20,
        "maest_layer7": 0.25,
        "mert_l19": 0.15,
        "mert_l23": 0.075,
        "rhythm": 0.0,
        "clap": 0.0,
        "supervised": 0.0,
        "features": 0.0,
    }
    view = {
        "dims": 2,
        "fit_scope": "library",
        "include_external": False,
        "source_weights": weights,
        "weights_lens": "genre_full",
    }
    # Only genre_full consumes the genre weight vector.
    assert _view_source_weights("genre_full", view) == weights
    assert _view_source_weights("combined", view) is None
    assert "w=" in _layout_view_key("genre_full", view)
    assert "w=" not in _layout_view_key("combined", view)
    # The canonical recipe weights collapse onto the bare default key.
    default_view = {**view, "source_weights": dict(GENRE_FULL_RECIPE_WEIGHTS)}
    assert _view_source_weights("genre_full", default_view) is None
    assert _layout_view_key("genre_full", default_view) == _layout_view_key(
        "genre_full", None
    )


def test_view_request_priority_raises_a_pending_startup_prebake(queue):
    assert enqueue_layouts(queue, ["genre_full"], reason="startup", priority=400) == 1
    # Same key already pending: no new row, but the user-view priority wins.
    assert enqueue_layouts(queue, ["genre_full"], reason="view-request") == 0
    job = queue.claim(KIND_LAYOUT, limit=1)[0]
    assert job.priority == 300
    assert job.payload["reason"] == "startup"
