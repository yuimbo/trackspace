"""Per-library scoping primitives: context, cluster stores, queue payloads.

These guard the multi-library seams that the HTTP/upload flows build on:
the ContextVar default, non-legacy job tagging/dedupe keys, isolated cluster
stores, and the empty-library gather tuple shape used by clustering routes.
"""

from __future__ import annotations


from backend.jobs import KIND_CLUSTER, KIND_LAYOUT, KIND_SUPERVISED, JobQueue
from backend.services.analysis_pipeline import (
    LibraryClusterStores,
    enqueue_clustering,
    enqueue_layouts,
    enqueue_supervised,
    gather_source_blocks,
)
from backend.services.library_context import (
    LEGACY_LIBRARY_ID,
    current_library_id,
    library_context,
)


def test_library_context_defaults_to_legacy_and_restores():
    assert current_library_id() == LEGACY_LIBRARY_ID
    with library_context("abc123"):
        assert current_library_id() == "abc123"
        with library_context(None):
            assert current_library_id() == LEGACY_LIBRARY_ID
        assert current_library_id() == "abc123"
    assert current_library_id() == LEGACY_LIBRARY_ID


def test_library_cluster_stores_are_isolated():
    stores = LibraryClusterStores()
    legacy = stores.for_library("legacy")
    other = stores.for_library("libA")
    assert legacy is not other
    legacy.set_weights({"maest": 0.5})
    assert other.weights() is None
    with library_context("libA"):
        stores.set_weights({"clap": 0.9})
        assert stores.weights() == {"clap": 0.9}
        assert stores.get() is None
    assert stores.weights() == {"maest": 0.5}


def test_enqueue_followups_tag_non_legacy_library_and_keep_legacy_keys(tmp_path):
    queue = JobQueue(str(tmp_path / "jobs.db"))
    # Legacy keys stay bare for backwards-compatible queue rows.
    assert enqueue_clustering(queue, reason="r") == 1
    assert enqueue_clustering(queue, reason="r") == 0
    assert enqueue_layouts(queue, ["genre_full"], reason="r") == 1
    assert enqueue_supervised(queue, reason="r") == 1
    assert enqueue_supervised(queue, reason="r") == 0

    # A user library gets its own dedupe keys + payload tag, independent of
    # the legacy singletons.
    with library_context("libA"):
        assert enqueue_clustering(queue, reason="r") == 1
        assert enqueue_layouts(queue, ["genre_full"], reason="r") == 1
        assert enqueue_supervised(queue, reason="r") == 1

    c = queue.claim(KIND_CLUSTER, limit=5)
    assert len(c) == 2
    legacy_job = next(j for j in c if j.dedupe_key == "library")
    user_job = next(j for j in c if j.dedupe_key != "library")
    assert "library" not in legacy_job.payload
    assert user_job.payload["library"] == "libA"

    l = queue.claim(KIND_LAYOUT, limit=5)
    assert len(l) == 2
    assert {j.payload.get("library") for j in l} == {None, "libA"}

    s = queue.claim(KIND_SUPERVISED, limit=5)
    assert len(s) == 2
    assert {j.payload.get("library") for j in s} == {None, "libA"}


def test_empty_gather_honours_with_source_prep():
    """Empty libraries must return the 4-tuple when source prep was requested.

    Clustering/similarity/folder anchors always unpack 4 values when they pass
    ``with_source_prep=True``; the early no-fingerprints/no-MAEST returns used
    to drop the fourth element and 500 on an empty library.
    """

    class _Deps:
        feature_cache = None
        clap_version = 0
        layer7_enabled = False
        mert_enabled = False
        clap_enabled = True
        mert_version = 0
        maest_layer7_version = 0

    result = gather_source_blocks(
        _Deps(), [], clap_version=0, with_source_prep=True
    )
    assert len(result) == 4
    paths, blocks, logits, prep = result
    assert paths == [] and blocks == {} and logits is None
    assert prep.transforms == {}

    result3 = gather_source_blocks(_Deps(), [], clap_version=0)
    assert len(result3) == 3
    assert result3[2] is None
