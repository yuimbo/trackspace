"""Zero-shot CLAP descriptions: ranking, prompt-bank caching, and route gating.

The route is built with stub dependencies, so these exercise the real validation and
scoring paths without loading a model or a feature cache.
"""

from __future__ import annotations

import numpy as np
import pytest
from flask import Flask

from backend.embeddings.clap_describe import (
    FACET_CUSTOM,
    FACET_GENRE,
    FACET_LIBRARY,
    FACET_MOOD,
    Axis,
    AxisDirections,
    CaptionEmbeddingCache,
    Prompt,
    PromptBank,
    PromptBankCache,
    centroid_vector,
    cluster_name_candidates,
    coordinates,
    merge_prompts,
    rank_descriptions,
)
from backend.factory import _register_error_handlers
from backend.routes.api_describe import create_api_describe_blueprint


def _app(*blueprints) -> Flask:
    app = Flask(__name__)
    _register_error_handlers(app)
    for bp in blueprints:
        app.register_blueprint(bp)
    app.testing = True
    return app


_PROMPTS = (
    Prompt(FACET_GENRE, "a techno track"),
    Prompt(FACET_MOOD, "a calm track"),
)

_AXES = (
    Axis("sparse", "dense", mean=0.0, std=1.0, reliability=1.0),
    Axis("dark", "bright", mean=0.0, std=1.0, reliability=10.0),
)

# ─── ranking ────────────────────────────────────────────────


def test_rank_orders_by_cosine_descending():
    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    prompts = (
        Prompt(FACET_GENRE, "a"),
        Prompt(FACET_GENRE, "b"),
        Prompt(FACET_GENRE, "c"),
    )
    out = rank_descriptions(np.array([1.0, 0.0]), matrix, prompts, limit=3)
    assert [r["text"] for r in out] == ["a", "c", "b"]
    assert out[0]["score"] == 1.0
    assert out[0]["facet"] == FACET_GENRE


def test_rank_normalises_unnormalised_inputs():
    """Cached CLAP rows are segment means, not unit vectors."""
    matrix = np.array([[10.0, 0.0], [0.0, 3.0]], dtype=np.float32)
    prompts = (Prompt(FACET_GENRE, "a"), Prompt(FACET_GENRE, "b"))
    out = rank_descriptions(np.array([5.0, 0.0]), matrix, prompts, limit=2)
    assert out[0]["text"] == "a"
    assert abs(out[0]["score"] - 1.0) < 1e-6
    assert abs(out[1]["score"]) < 1e-6


def test_rank_limit_and_shape_mismatch():
    matrix = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    out = rank_descriptions(np.array([1.0, 0.0]), matrix, _PROMPTS, limit=1)
    assert len(out) == 1
    # A matrix whose rows/columns do not match the bank or vector yields nothing.
    bad = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    assert rank_descriptions(np.array([1.0, 0.0]), bad, _PROMPTS, limit=2) == []


def test_rank_uses_local_neighbor_contrast():
    matrix = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    prompts = (Prompt(FACET_GENRE, "shared"), Prompt(FACET_MOOD, "distinctive"))
    # The track matches both phrases equally; its neighbour matches "shared" fully.
    out = rank_descriptions(
        np.array([0.7, 0.7]),
        matrix,
        prompts,
        limit=2,
        neighbors=np.array([[1.0, 0.0]], dtype=np.float32),
    )
    assert [r["text"] for r in out] == ["distinctive", "shared"]
    assert out[0]["contrast"] == pytest.approx(2**-0.5)
    assert out[1]["contrast"] == pytest.approx(2**-0.5 - 1)


def test_rank_diversifies_away_from_near_duplicate_phrases():
    matrix = np.array(
        [[1.0, 0.0], [0.995, -0.1], [0.0, 1.0]], dtype=np.float32
    )
    prompts = (
        Prompt(FACET_GENRE, "primary"),
        Prompt(FACET_GENRE, "near duplicate"),
        Prompt(FACET_MOOD, "orthogonal"),
    )
    out = rank_descriptions(np.array([0.8, 0.6]), matrix, prompts, limit=3)
    assert out[0]["text"] == "primary"
    # "near duplicate" has a higher raw score than "orthogonal" but is penalised
    # for pointing the same direction as the already-selected phrase.
    assert out[1]["text"] == "orthogonal"
    assert out[2]["text"] == "near duplicate"


def test_rank_min_similarity_keeps_only_the_best_weak_phrase():
    matrix = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    prompts = (Prompt(FACET_GENRE, "good"), Prompt(FACET_MOOD, "weak"))
    out = rank_descriptions(
        np.array([1.0, 0.2]),
        matrix,
        prompts,
        limit=2,
        min_similarity=0.5,
    )
    assert [r["text"] for r in out] == ["good"]
    # Even when every phrase is below the floor, the top phrase is retained.
    weak = rank_descriptions(
        np.array([0.2, 0.2]),
        matrix,
        prompts,
        limit=2,
        min_similarity=0.9,
    )
    assert [r["text"] for r in weak] == ["good"]


def test_rank_localizes_each_phrase_on_its_best_segment():
    matrix = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    segments = np.array([[0.0, 1.0], [0.8, 0.6]], dtype=np.float32)
    positions = np.array([0.2, 0.8], dtype=np.float32)
    out = rank_descriptions(
        np.array([1.0, 0.0]),
        matrix,
        _PROMPTS,
        limit=2,
        segments=segments,
        positions=positions,
    )
    assert [r["text"] for r in out] == ["a calm track", "a techno track"]
    assert out[0]["section"] == pytest.approx(0.2)
    assert abs(out[1]["score"] - 0.8) < 1e-6
    assert out[1]["section"] == pytest.approx(0.8)


def test_rank_ignores_absent_segments_and_falls_back_without_them():
    matrix = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    segments = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    positions = np.array([np.nan, 0.8], dtype=np.float32)
    out = rank_descriptions(
        np.array([0.1, 0.2]),
        matrix,
        _PROMPTS,
        limit=2,
        segments=segments,
        positions=positions,
    )
    # The absent first segment never wins; both phrases resolve to segment 2.
    assert all(r["section"] == pytest.approx(0.8) for r in out)
    pooled = rank_descriptions(np.array([1.0, 0.0]), matrix, _PROMPTS, limit=2)
    assert pooled[0]["text"] == "a techno track"
    assert all(r["section"] is None for r in pooled)


def test_prompt_bank_encodes_once_and_caches():
    calls: list[list[str]] = []

    def embed(texts: list[str]) -> np.ndarray:
        calls.append(texts)
        return np.ones((len(texts), 2), dtype=np.float32)

    bank = PromptBank(_PROMPTS)
    first = bank.matrix(embed)
    second = bank.matrix(embed)
    assert first is not None
    assert first is second
    assert calls == [["a techno track", "a calm track"]]
    # Rows are unit-normalised.
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-6)


def test_mood_description_encodes_caption_and_returns_clickable_label():
    bank = PromptBank([Prompt(FACET_MOOD, "a euphoric track")])

    def embed(texts):
        assert texts == ["The melody has a joyful, uplifting and euphoric feel."]
        return np.ones((1, 2))

    result = rank_descriptions(np.ones(2), bank.matrix(embed), bank.prompts)
    assert result[0]["text"] == "a euphoric track"


def test_caption_blend_preserves_display_order_and_normalizes_each_variant():
    prompts = (
        Prompt(FACET_GENRE, "a dub track", (0.5, "echoes")),
        Prompt(FACET_MOOD, "a tense track", (1.0, "suspense")),
    )

    def embed(texts):
        assert texts == ["a dub track", "a tense track, featuring suspense",
                         "a dub track, featuring echoes"]
        return np.array([[10, 0], [1, 0], [0, 1]])

    matrix = PromptBank(prompts).matrix(embed)
    np.testing.assert_allclose(matrix, [[2**-0.5, 2**-0.5], [1, 0]], atol=1e-6)


def test_prompt_bank_returns_none_when_encoder_unavailable():
    bank = PromptBank(_PROMPTS)
    assert bank.matrix(lambda texts: None) is None


def test_merge_prompts_keeps_base_cues_and_appends_library_and_custom():
    base = (Prompt(FACET_GENRE, "a techno track", (0.5, "a kick")),)
    merged = merge_prompts(
        base,
        library_names=("Deep House", "deep house", "A Techno Track"),
        custom_phrases=("mysig låt", "Deep House", "  "),
    )
    assert [(p.facet, p.text) for p in merged] == [
        (FACET_GENRE, "a techno track"),
        (FACET_LIBRARY, "Deep House"),
        (FACET_CUSTOM, "mysig låt"),
    ]
    assert merged[0].cue == (0.5, "a kick")


def test_cluster_name_candidates_splits_joins_dedupes_and_skips_generic():
    from types import SimpleNamespace

    result = SimpleNamespace(
        levels=[
            SimpleNamespace(
                names={0: "Deep House / House", 1: "Techno", 2: "Cluster 4"}
            ),
            SimpleNamespace(names={0: "House", 3: "Trance / Deep House"}),
        ]
    )
    assert cluster_name_candidates(result) == (
        "Deep House",
        "House",
        "Techno",
        "Trance",
    )
    assert cluster_name_candidates(None) == ()


def test_prompt_bank_cache_reuses_unchanged_captions_across_phrase_sets():
    calls: list[list[str]] = []

    def embed(texts):
        calls.append(list(texts))
        return np.ones((len(texts), 2), dtype=np.float32)

    prompts_a = _PROMPTS
    prompts_b = merge_prompts(_PROMPTS, custom_phrases=("b",))
    prompts_c = merge_prompts(_PROMPTS, custom_phrases=("c",))
    cache = PromptBankCache(max_entries=2)

    first = cache.matrix(prompts_a, embed)
    second = cache.matrix(prompts_a, embed)
    assert first is second
    assert calls == [["a techno track", "a calm track"]]

    # Each phrase edit encodes only the new caption, never the shared base bank.
    cache.matrix(prompts_b, embed)
    assert calls[-1] == ["b"]
    cache.matrix(prompts_a, embed)
    cache.matrix(prompts_c, embed)
    assert calls[-1] == ["c"]
    assert len(calls) == 3

    # prompts_b's assembled bank was evicted, but its captions are still resident.
    reassembled = cache.matrix(prompts_b, embed)
    assert len(calls) == 3
    assert reassembled is not None
    assert reassembled.shape == (3, 2)


def test_prompt_bank_cache_evicts_lru_bank_entries():
    prompts_a = _PROMPTS
    prompts_b = merge_prompts(_PROMPTS, custom_phrases=("b",))
    prompts_c = merge_prompts(_PROMPTS, custom_phrases=("c",))
    cache = PromptBankCache(max_entries=2)

    bank_a = cache.bank(prompts_a)
    bank_b = cache.bank(prompts_b)
    assert cache.bank(prompts_a) is bank_a
    cache.bank(prompts_c)
    assert cache.bank(prompts_a) is bank_a
    assert cache.bank(prompts_b) is not bank_b


def test_caption_cache_evicts_lru_and_reencodes_only_evicted_captions():
    calls: list[list[str]] = []

    def embed(texts):
        calls.append(list(texts))
        return np.ones((len(texts), 2), dtype=np.float32)

    one = (Prompt(FACET_GENRE, "one"),)
    two = (Prompt(FACET_GENRE, "two"),)
    three = (Prompt(FACET_GENRE, "three"),)
    cache = PromptBankCache(max_entries=1, max_captions=2)

    cache.matrix(one, embed)
    cache.matrix(two, embed)
    # Re-using "one" touches it, so adding "three" evicts "two" instead.
    cache.matrix(one, embed)
    cache.matrix(three, embed)
    assert calls == [["one"], ["two"], ["three"]]
    cache.matrix(one, embed)
    assert len(calls) == 3
    cache.matrix(two, embed)
    assert calls[-1] == ["two"]
    assert len(calls) == 4


def test_prompt_bank_cache_reuses_cue_blend_captions_across_phrase_sets():
    calls: list[list[str]] = []
    vectors = {
        "a dub track": [1.0, 0.0],
        "a dub track, featuring echoes": [0.0, 1.0],
        "new": [1.0, 1.0],
    }

    def embed(texts):
        calls.append(list(texts))
        return np.array([vectors[t] for t in texts], dtype=np.float32)

    base = (Prompt(FACET_GENRE, "a dub track", (0.5, "echoes")),)
    extended = merge_prompts(base, custom_phrases=("new",))
    cache = PromptBankCache(max_entries=2)

    first = cache.matrix(base, embed)
    assert calls == [["a dub track", "a dub track, featuring echoes"]]
    second = cache.matrix(extended, embed)
    assert calls[-1] == ["new"]
    assert np.allclose(second[0], first[0])
    assert np.allclose(second[0], [2**-0.5, 2**-0.5], atol=1e-6)


def test_prompt_bank_cache_is_thread_safe_and_encodes_shared_captions_once():
    import time
    from concurrent.futures import ThreadPoolExecutor

    calls: list[list[str]] = []

    def embed(texts):
        calls.append(list(texts))
        time.sleep(0.01)
        return np.array(
            [[float(sum(map(ord, t))), 1.0] for t in texts], dtype=np.float32
        )

    cache = PromptBankCache(max_entries=4)
    prompts_x = merge_prompts(_PROMPTS, custom_phrases=("x",))
    prompts_y = merge_prompts(_PROMPTS, custom_phrases=("y",))
    phrase_sets = (_PROMPTS, prompts_x, prompts_y)
    with ThreadPoolExecutor(max_workers=6) as pool:
        matrices = list(
            pool.map(lambda i: cache.matrix(phrase_sets[i % 3], embed), range(12))
        )

    encoded = [text for batch in calls for text in batch]
    for caption in ("a techno track", "a calm track", "x", "y"):
        assert encoded.count(caption) == 1
    assert all(
        matrix is not None and matrix.shape == (len(phrase_sets[i % 3]), 2)
        for i, matrix in enumerate(matrices)
    )


def test_caption_cache_is_thread_safe_for_overlapping_caption_sets():
    import time
    from concurrent.futures import ThreadPoolExecutor

    calls: list[list[str]] = []

    def embed(texts):
        calls.append(list(texts))
        time.sleep(0.01)
        return np.array(
            [[float(sum(map(ord, t))) + 1.0, 1.0] for t in texts],
            dtype=np.float32,
        )

    cache = CaptionEmbeddingCache(max_entries=32)
    batches = (
        ("a", "b"),
        ("b", "c"),
        ("a", "c"),
        ("a", "d"),
        ("b", "d"),
    )
    with ThreadPoolExecutor(max_workers=5) as pool:
        matrices = list(
            pool.map(lambda i: cache.matrix(batches[i % len(batches)], embed), range(20))
        )
    encoded = [text for batch in calls for text in batch]
    for caption in ("a", "b", "c", "d"):
        assert encoded.count(caption) == 1
    assert all(m is not None and m.shape == (2, 2) for m in matrices)


def test_axis_directions_reuse_shared_caption_cache_and_distinct_poles_only():
    calls: list[list[str]] = []

    def embed(texts):
        calls.append(list(texts))
        return np.array(
            [[float(sum(map(ord, t))) + 1.0, 2.0] for t in texts],
            dtype=np.float32,
        )

    cache = CaptionEmbeddingCache(max_entries=4)
    axes = (
        Axis("dark", "bright", 0.0, 1.0, 1.0, captions=("A dark mix", "A bright mix")),
        Axis("warm", "cold", 0.0, 1.0, 1.0),
    )
    first = AxisDirections(axes, caption_cache=cache)
    dirs = first.directions(embed)
    assert dirs is not None and dirs.shape == (2, 2)
    assert calls == [["A dark mix", "warm music", "A bright mix", "cold music"]]

    # A second axes set sharing the cache encodes neither overlapping pole.
    overlapping = AxisDirections(axes[:1], caption_cache=cache)
    shared_dirs = overlapping.directions(embed)
    assert shared_dirs is not None
    np.testing.assert_allclose(shared_dirs[0], dirs[0])
    assert len(calls) == 1

    # Only the new poles are encoded for an extended axes set.
    extended = AxisDirections(
        axes + (Axis("solo", "choral", 0.0, 1.0, 1.0),),
        caption_cache=cache,
    )
    extended_dirs = extended.directions(embed)
    assert extended_dirs is not None and extended_dirs.shape == (3, 2)
    assert calls[-1] == ["solo music", "choral music"]
    assert len(calls) == 2


def test_caption_cache_vector_lru_evicts_least_recently_used():
    calls: list[list[str]] = []

    def embed(texts):
        calls.append(list(texts))
        return np.array(
            [[float(sum(map(ord, t))) + 1.0, 1.0] for t in texts],
            dtype=np.float32,
        )

    cache = CaptionEmbeddingCache(max_entries=2)
    one = cache.vector("one", embed)
    cache.vector("two", embed)
    assert cache.vector("one", embed) is not None
    np.testing.assert_allclose(cache.vector("one", embed), one)
    cache.vector("three", embed)
    assert calls == [["one"], ["two"], ["three"]]
    cache.vector("one", embed)
    assert len(calls) == 3
    cache.vector("two", embed)
    assert calls[-1] == ["two"]


def test_caption_cache_keys_by_text_checkpoint_identity(monkeypatch):
    from backend.embeddings import allmusiccaps

    identity = {"value": "checkpoint-a"}
    monkeypatch.setattr(
        allmusiccaps, "text_checkpoint_identity", lambda: identity["value"]
    )
    calls: list[list[str]] = []

    def embed(texts):
        calls.append(list(texts))
        dim = 2 if identity["value"] == "checkpoint-a" else 3
        row = [1.0, 0.0, 0.0][:dim]
        if identity["value"] != "checkpoint-a":
            row = [0.0, 1.0, 0.0]
        return np.array([row for _ in texts], dtype=np.float32)

    cache = CaptionEmbeddingCache()
    first = cache.vector("same caption", embed)
    again = cache.vector("same caption", embed)
    assert first is not None and again is not None
    np.testing.assert_allclose(first, [1.0, 0.0])
    np.testing.assert_allclose(again, first)
    assert calls == [["same caption"]]

    # A new checkpoint identity must not reuse the old tower's vector, even though
    # the caption text (and output dimension) changed.
    identity["value"] = "checkpoint-b"
    swapped = cache.vector("same caption", embed)
    assert swapped is not None
    np.testing.assert_allclose(swapped, [0.0, 1.0, 0.0])
    assert calls == [["same caption"], ["same caption"]]

    # The same checkpoint identity reuses the freshly encoded vector.
    cache.vector("same caption", embed)
    assert len(calls) == 2


def test_caption_cache_does_not_cache_unavailable_encoder(monkeypatch):
    from backend.embeddings import allmusiccaps

    monkeypatch.setattr(allmusiccaps, "text_checkpoint_identity", lambda: "cp-a")
    cache = CaptionEmbeddingCache()
    assert cache.matrix(["a"], lambda texts: None) is None
    calls: list[list[str]] = []

    def embed(texts):
        calls.append(list(texts))
        return np.ones((len(texts), 2), dtype=np.float32)

    assert cache.matrix(["a"], embed) is not None
    assert calls == [["a"]]


def test_prompt_bank_rebuilds_on_checkpoint_change(monkeypatch):
    from backend.embeddings import allmusiccaps

    identity = {"value": "checkpoint-a"}
    monkeypatch.setattr(
        allmusiccaps, "text_checkpoint_identity", lambda: identity["value"]
    )
    calls: list[list[str]] = []

    def embed(texts):
        calls.append(list(texts))
        row = [1.0, 0.0] if identity["value"] == "checkpoint-a" else [0.0, 1.0]
        return np.array([row for _ in texts], dtype=np.float32)

    prompts = (Prompt(FACET_GENRE, "a techno track"),)
    cache = PromptBankCache(max_entries=2)
    first = cache.matrix(prompts, embed)
    second = cache.matrix(prompts, embed)
    assert first is not None and second is first
    assert calls == [["a techno track"]]

    identity["value"] = "checkpoint-b"
    third = cache.matrix(prompts, embed)
    assert third is not None and third is not first
    np.testing.assert_allclose(third, [[0.0, 1.0]], atol=1e-6)
    assert calls == [["a techno track"], ["a techno track"]]


def test_axis_directions_rebuild_on_checkpoint_change(monkeypatch):
    from backend.embeddings import allmusiccaps

    identity = {"value": "checkpoint-a"}
    monkeypatch.setattr(
        allmusiccaps, "text_checkpoint_identity", lambda: identity["value"]
    )
    calls: list[list[str]] = []

    def embed(texts):
        calls.append(list(texts))
        if identity["value"] == "checkpoint-a":
            rows = {"pole a": [1.0, 0.0], "pole b": [-1.0, 0.0]}
        else:
            rows = {"pole a": [0.0, 1.0], "pole b": [0.0, -1.0]}
        return np.array([rows[t] for t in texts], dtype=np.float32)

    axes = (Axis("dark", "bright", 0.0, 1.0, 1.0, captions=("pole a", "pole b")),)
    dirs = AxisDirections(axes, caption_cache=CaptionEmbeddingCache())
    first = dirs.directions(embed)
    second = dirs.directions(embed)
    assert first is not None and second is first
    np.testing.assert_allclose(first, [[1.0, 0.0]], atol=1e-6)
    assert len(calls) == 1

    identity["value"] = "checkpoint-b"
    swapped = dirs.directions(embed)
    assert swapped is not None and swapped is not first
    np.testing.assert_allclose(swapped, [[0.0, 1.0]], atol=1e-6)
    assert len(calls) == 2


# ─── coordinates ──────────────────────────────────────────


def test_coordinates_weight_by_reliability_and_label_the_pole():
    directions = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    out = coordinates(np.array([0.5, 2.0]), directions, _AXES, limit=2)
    # Both axes are z=+2 raw, but the reliable axis is weighted first.
    assert out[0]["axis"] == "dark <-> bright"
    assert out[0]["pole"] == "dark"
    assert out[0]["percentile"] > 0.8
    assert out[1]["axis"] == "sparse <-> dense"


def test_coordinates_negative_leaning_pole():
    directions = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    out = coordinates(np.array([-3.0, 0.0]), directions, _AXES, limit=1)
    assert out[0]["pole"] == "dense"
    assert out[0]["percentile"] < 0.2


def test_coordinates_shape_mismatch_is_empty():
    directions = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    assert coordinates(np.array([1.0, 0.0]), directions, _AXES, limit=2) == []


def test_coordinates_localize_non_structural_axes_on_best_segment():
    directions = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    segments = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    positions = np.array([0.2, 0.8], dtype=np.float32)
    out = coordinates(
        np.array([0.0, 0.0]),
        directions,
        _AXES,
        limit=2,
        segments=segments,
        positions=positions,
    )
    by_axis = {c["axis"]: c for c in out}
    assert by_axis["dark <-> bright"]["z"] == pytest.approx(1.0)
    assert by_axis["dark <-> bright"]["section"] == pytest.approx(0.8)
    assert by_axis["sparse <-> dense"]["z"] == pytest.approx(1.0)
    assert by_axis["sparse <-> dense"]["section"] == pytest.approx(0.2)


def test_coordinates_keep_temporal_poles_whole_track():
    axes = (
        Axis("repetitive", "evolving", mean=0.0, std=1.0, reliability=1.0),
        Axis("dark", "bright", mean=0.0, std=1.0, reliability=10.0),
    )
    directions = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    segments = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    positions = np.array([0.2, 0.8], dtype=np.float32)
    out = coordinates(
        np.array([0.5, 0.5]),
        directions,
        axes,
        limit=2,
        stability=np.array([-1.5], dtype=np.float32),
        segments=segments,
        positions=positions,
    )
    by_axis = {c["axis"]: c for c in out}
    assert by_axis["repetitive <-> evolving"]["z"] == pytest.approx(-1.5)
    assert by_axis["repetitive <-> evolving"]["section"] is None
    assert by_axis["dark <-> bright"]["z"] == pytest.approx(1.0)
    assert by_axis["dark <-> bright"]["section"] == pytest.approx(0.8)


def test_coordinates_pooled_fallback_has_no_section():
    directions = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    out = coordinates(np.array([0.5, 2.0]), directions, _AXES, limit=2)
    assert all(c["section"] is None for c in out)


def test_centroid_vector_averages_unit_directions():
    out = centroid_vector(
        [
            np.array([10.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
        ]
    )
    assert out is not None
    assert abs(float(out[0]) - float(out[1])) < 1e-6
    assert abs(float(np.linalg.norm(out)) - 1.0) < 1e-6
    assert centroid_vector([]) is None


# ─── route ─────────────────────────────────────────────────


#: Deterministic per-text vectors: bank phrases and axis poles get distinct
#: directions, so ranking and coordinates are assertable without a model.
_VECS = {
    "a techno track": [1.0, 0.0],
    "a calm track": [0.0, 1.0],
    "a weak match": [0.2, 0.98],
    "sparse music": [1.0, 0.0],
    "dense music": [-1.0, 0.0],
    "dark music": [0.0, 1.0],
    "bright music": [0.0, -1.0],
}


class _FakeClap:
    def __init__(self, *, ready: bool = True, error: str | None = None, vec=_PROMPTS):
        self._ready = ready
        self._error = error
        self._vec = vec
        self.queries: list[list[str]] = []

    def is_model_ready(self) -> bool:
        return self._ready

    def load_error(self) -> str | None:
        return self._error

    def generate_text_embeddings(self, texts):
        self.queries.append(texts)
        if self._vec is None:
            return None
        if self._vec is not _PROMPTS:
            return self._vec
        return np.array(
            [_VECS.get(t, [1.0, 0.0]) for t in texts], dtype=np.float32
        )


class _FakeCache:
    def __init__(self, rows=None, segments=None, positions=None):
        self.rows = {"fp-a": np.array([1.0, 0.0], dtype=np.float32)} if rows is None else rows
        self.segments = segments or {}
        self.positions = positions or {}

    def get_all(self, source, fps, version=None):
        src = {
            "clap": self.rows,
            "clap_segments": self.segments,
            "clap_segment_pos": self.positions,
        }[source]
        return {fp: src[fp] for fp in fps if fp in src}


def _client(*, clap=None, cache=None, fingerprint: str | None = "fp-a", clusters=None):
    bp = create_api_describe_blueprint(
        clap_mod=clap or _FakeClap(),
        feature_cache=cache or _FakeCache(),
        embedding_version=3,
        resolve_virtual_path=lambda p: p,
        cached_read_all=lambda p: {"fingerprint": fingerprint} if fingerprint else {},
        bank=PromptBank(_PROMPTS),
        axis_directions=AxisDirections(_AXES),
        clusters=clusters,
    )
    return _app(bp).test_client()


def test_describe_ranks_a_cached_track():
    c = _client()
    body = c.get("/api/tracks/describe?path=a.mp3").get_json()
    assert body["ok"] is True
    assert body["n_descriptions"] == 2
    assert body["results"][0]["text"] == "a techno track"
    assert body["results"][0]["facet"] == FACET_GENRE


def test_describe_falls_back_to_segment_mean():
    segments = {"fp-a": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)}
    c = _client(cache=_FakeCache(rows={}, segments=segments))
    body = c.get("/api/tracks/describe?path=a.mp3").get_json()
    assert body["ok"] is True
    assert body["results"][0]["text"] == "a techno track"


def test_describe_passes_the_bank_to_the_encoder():
    clap = _FakeClap()
    c = _client(clap=clap)
    c.get("/api/tracks/describe?path=a.mp3")
    # The bank is encoded first, then the positive poles, then the negative poles.
    assert clap.queries[0] == ["a techno track", "a calm track"]
    assert clap.queries[1] == [
        "sparse music",
        "dark music",
        "dense music",
        "bright music",
    ]


def test_describe_returns_coordinates():
    c = _client()
    body = c.get("/api/tracks/describe?path=a.mp3").get_json()
    assert body["ok"] is True
    assert {co["axis"] for co in body["coordinates"]} == {
        "sparse <-> dense",
        "dark <-> bright",
    }
    assert all(co["section"] is None for co in body["coordinates"])


def test_describe_localizes_phrases_and_coordinates_on_cached_segments():
    segments = {
        "fp-a": np.array([[0.0, 1.0], [0.8, 0.6]], dtype=np.float32),
    }
    positions = {"fp-a": np.array([0.2, 0.8], dtype=np.float32)}
    c = _client(
        cache=_FakeCache(
            rows={"fp-a": np.array([1.0, 0.0], dtype=np.float32)},
            segments=segments,
            positions=positions,
        )
    )
    body = c.get("/api/tracks/describe?path=a.mp3").get_json()
    assert body["ok"] is True
    assert body["results"][0]["text"] == "a calm track"
    assert body["results"][0]["section"] == pytest.approx(0.2)
    assert body["results"][1]["text"] == "a techno track"
    assert body["results"][1]["section"] == pytest.approx(0.8)
    coords = {co["axis"]: co for co in body["coordinates"]}
    assert coords["dark <-> bright"]["z"] == pytest.approx(1.0)
    assert coords["dark <-> bright"]["section"] == pytest.approx(0.2)
    assert coords["sparse <-> dense"]["z"] == pytest.approx(0.8)
    assert coords["sparse <-> dense"]["section"] == pytest.approx(0.8)


def test_describe_localizes_without_positions_but_omits_section():
    segments = {"fp-a": np.array([[0.0, 1.0], [0.8, 0.6]], dtype=np.float32)}
    c = _client(
        cache=_FakeCache(
            rows={"fp-a": np.array([1.0, 0.0], dtype=np.float32)},
            segments=segments,
        )
    )
    body = c.get("/api/tracks/describe?path=a.mp3").get_json()
    assert body["results"][0]["text"] == "a calm track"
    assert all(r["section"] is None for r in body["results"])
    assert all(co["section"] is None for co in body["coordinates"])


def test_describe_limit_is_applied():
    c = _client()
    body = c.get("/api/tracks/describe?path=a.mp3&limit=1").get_json()
    assert len(body["results"]) == 1


def test_describe_contrasts_against_the_tracks_neighbors():
    rows = {
        "fp-a": np.array([0.7, 0.7], dtype=np.float32),
        "fp-b": np.array([1.0, 0.0], dtype=np.float32),
    }
    bp = create_api_describe_blueprint(
        clap_mod=_FakeClap(),
        feature_cache=_FakeCache(rows=rows),
        embedding_version=3,
        resolve_virtual_path=lambda p: p,
        cached_read_all=lambda p: {
            "fingerprint": "fp-b" if p == "b.mp3" else "fp-a"
        },
        bank=PromptBank(_PROMPTS),
        axis_directions=AxisDirections(_AXES),
        neighbor_paths_fn=lambda path: ["b.mp3"] if path == "a.mp3" else [],
    )
    body = _app(bp).test_client().get("/api/tracks/describe?path=a.mp3").get_json()
    assert [r["text"] for r in body["results"]] == [
        "a calm track",
        "a techno track",
    ]
    assert body["results"][0]["contrast"] == pytest.approx(2**-0.5)
    assert body["results"][1]["contrast"] == pytest.approx(2**-0.5 - 1)


def test_describe_drops_phrases_below_the_similarity_floor():
    # "a weak match" scores 0.20 against fp-a's [1, 0]; only the top survives.
    bp = create_api_describe_blueprint(
        clap_mod=_FakeClap(),
        feature_cache=_FakeCache(),
        embedding_version=3,
        resolve_virtual_path=lambda p: p,
        cached_read_all=lambda p: {"fingerprint": "fp-a"},
        bank=PromptBank(
            (Prompt(FACET_GENRE, "a techno track"), Prompt(FACET_GENRE, "a weak match"))
        ),
        axis_directions=AxisDirections(_AXES),
    )
    body = _app(bp).test_client().get("/api/tracks/describe?path=a.mp3").get_json()
    assert [r["text"] for r in body["results"]] == ["a techno track"]


def test_describe_unknown_track_is_404():
    c = _client(fingerprint=None)
    r = c.get("/api/tracks/describe?path=ghost.mp3")
    assert r.status_code == 404
    assert r.get_json()["ok"] is False


def test_describe_without_cached_embedding_is_404():
    c = _client(cache=_FakeCache(rows={}))
    r = c.get("/api/tracks/describe?path=a.mp3")
    assert r.status_code == 404
    assert "AllMusicCaps" in r.get_json()["error"]


def test_describe_missing_path_is_400():
    c = _client()
    r = c.get("/api/tracks/describe")
    assert r.status_code == 400
    assert "path" in r.get_json()["error"]


@pytest.mark.parametrize("limit", ["abc", "0", "21"])
def test_describe_bad_limit_is_400(limit):
    c = _client()
    assert c.get(f"/api/tracks/describe?path=a.mp3&limit={limit}").status_code == 400


def test_describe_model_not_ready_is_503():
    c = _client(clap=_FakeClap(ready=False))
    r = c.get("/api/tracks/describe?path=a.mp3")
    assert r.status_code == 503
    assert "loading" in r.get_json()["error"]


def test_describe_model_load_error_is_surfaced():
    c = _client(clap=_FakeClap(ready=False, error="ImportError: no torch"))
    r = c.get("/api/tracks/describe?path=a.mp3")
    assert r.status_code == 503
    assert r.get_json()["error"] == "ImportError: no torch"


def test_describe_text_encoder_failure_is_503():
    c = _client(clap=_FakeClap(vec=None))
    r = c.get("/api/tracks/describe?path=a.mp3")
    assert r.status_code == 503
    assert r.get_json()["ok"] is False


def test_describe_ranks_library_cluster_names_as_candidates():
    from types import SimpleNamespace

    clusters = SimpleNamespace(
        get=lambda: SimpleNamespace(
            levels=[SimpleNamespace(names={0: "Deep House / House"})]
        )
    )
    c = _client(clusters=clusters)
    body = c.get("/api/tracks/describe?path=a.mp3").get_json()
    assert body["ok"] is True
    assert body["n_descriptions"] == 4
    assert any(
        r["text"] == "Deep House" and r["facet"] == FACET_LIBRARY
        for r in body["results"]
    )


def test_describe_accepts_repeated_custom_phrases_on_get():
    c = _client()
    r = c.get(
        "/api/tracks/describe",
        query_string=[("path", "a.mp3"), ("phrases", "my vibe"), ("phrases", "my vibe")],
    )
    body = r.get_json()
    assert body["ok"] is True
    assert body["n_descriptions"] == 3
    assert any(
        r["text"] == "my vibe" and r["facet"] == FACET_CUSTOM
        for r in body["results"]
    )


def test_describe_accepts_custom_phrases_on_selection_post():
    c = _client()
    body = c.post(
        "/api/tracks/describe",
        json={"paths": ["a.mp3"], "phrases": ["my vibe"]},
    ).get_json()
    assert body["ok"] is True
    assert any(
        r["text"] == "my vibe" and r["facet"] == FACET_CUSTOM
        for r in body["results"]
    )


def test_describe_caches_encoded_prompts_per_phrase_set():
    clap = _FakeClap()
    c = _client(clap=clap)
    c.get("/api/tracks/describe?path=a.mp3&phrases=my+vibe")
    encoded = len(clap.queries)
    c.get("/api/tracks/describe?path=a.mp3&phrases=my+vibe")
    assert len(clap.queries) == encoded
    c.get("/api/tracks/describe?path=a.mp3&phrases=other+vibe")
    assert len(clap.queries) == encoded + 1


def test_describe_encodes_only_new_captions_when_phrases_change():
    clap = _FakeClap()
    c = _client(clap=clap)
    c.get("/api/tracks/describe?path=a.mp3")
    encoded = len(clap.queries)
    c.get("/api/tracks/describe?path=a.mp3&phrases=my+vibe")
    assert len(clap.queries) == encoded + 1
    assert clap.queries[-1] == ["my vibe"]
    c.get(
        "/api/tracks/describe",
        query_string=[
            ("path", "a.mp3"),
            ("phrases", "my vibe"),
            ("phrases", "other vibe"),
        ],
    )
    assert len(clap.queries) == encoded + 2
    assert clap.queries[-1] == ["other vibe"]


def test_describe_rejects_too_many_custom_phrases():
    c = _client()
    r = c.get(
        "/api/tracks/describe",
        query_string=[("path", "a.mp3")]
        + [("phrases", f"phrase {i}") for i in range(33)],
    )
    assert r.status_code == 400
    assert "too many" in r.get_json()["error"]


def test_describe_rejects_too_long_custom_phrase():
    c = _client()
    r = c.get(
        "/api/tracks/describe",
        query_string=[("path", "a.mp3"), ("phrases", "x" * 81)],
    )
    assert r.status_code == 400
    assert "too long" in r.get_json()["error"]


# ─── selection centroid ───────────────────────────────────


def test_describe_selection_ranks_the_selection_centroid():
    rows = {
        "fp-a": np.array([1.0, 0.0], dtype=np.float32),
        "fp-b": np.array([1.0, 0.0], dtype=np.float32),
        "fp-c": np.array([0.0, 1.0], dtype=np.float32),
    }
    bp = create_api_describe_blueprint(
        clap_mod=_FakeClap(),
        feature_cache=_FakeCache(rows=rows),
        embedding_version=3,
        resolve_virtual_path=lambda p: p,
        cached_read_all=lambda p: {"fingerprint": f"fp-{p[0]}"},
        bank=PromptBank(_PROMPTS),
        axis_directions=AxisDirections(_AXES),
    )
    c = _app(bp).test_client()
    body = c.post(
        "/api/tracks/describe", json={"paths": ["a.mp3", "b.mp3", "c.mp3"]}
    ).get_json()
    assert body["ok"] is True
    assert body["results"][0]["text"] == "a techno track"
    assert body["described"] == 3
    assert body["total_tracks"] == 3


def test_describe_selection_skips_tracks_without_embeddings():
    bp = create_api_describe_blueprint(
        clap_mod=_FakeClap(),
        feature_cache=_FakeCache(rows={"fp-a": np.array([1.0, 0.0], dtype=np.float32)}),
        embedding_version=3,
        resolve_virtual_path=lambda p: p,
        cached_read_all=lambda p: {"fingerprint": "fp-a"} if p == "a.mp3" else {"fingerprint": "fp-x"},
        bank=PromptBank(_PROMPTS),
        axis_directions=AxisDirections(_AXES),
    )
    c = _app(bp).test_client()
    body = c.post(
        "/api/tracks/describe", json={"paths": ["a.mp3", "missing.mp3"]}
    ).get_json()
    assert body["ok"] is True
    assert body["described"] == 1
    assert body["total_tracks"] == 2
    assert body["results"][0]["text"] == "a techno track"


def test_describe_selection_with_no_cached_embeddings_is_empty():
    bp = create_api_describe_blueprint(
        clap_mod=_FakeClap(),
        feature_cache=_FakeCache(rows={}),
        embedding_version=3,
        resolve_virtual_path=lambda p: p,
        cached_read_all=lambda p: {"fingerprint": "fp-a"},
        bank=PromptBank(_PROMPTS),
        axis_directions=AxisDirections(_AXES),
    )
    body = _app(bp).test_client().post(
        "/api/tracks/describe", json={"paths": ["a.mp3"]}
    ).get_json()
    assert body["ok"] is True
    assert body["results"] == []
    assert body["described"] == 0
    assert body["total_tracks"] == 1


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"paths": "a.mp3"},
        {"paths": []},
        {"paths": [1]},
        {"paths": ["a.mp3"], "limit": 0},
    ],
)
def test_describe_selection_bad_payload_is_400(payload):
    c = _client()
    r = c.post("/api/tracks/describe", json=payload)
    assert r.status_code == 400
