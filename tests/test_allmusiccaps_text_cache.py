"""AllMusicCaps text embeddings are memoised per model + exact text list."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch

from backend.embeddings import allmusiccaps as amc


class _FakeModel:
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    def forward_text(self, texts: list[str]) -> torch.Tensor:
        self.calls.append(tuple(texts))
        rows = [
            np.arange(1, amc.EMBEDDING_DIM + 1, dtype=np.float32)
            + (i * 1000.0)
            for i in range(len(texts))
        ]
        return torch.from_numpy(np.stack(rows, axis=0))


def _setup(monkeypatch, model: _FakeModel):
    monkeypatch.setattr(amc, "_loaded", True)
    monkeypatch.setattr(amc, "_model", model)
    monkeypatch.setattr(amc, "_text_embed_cache", OrderedDict())


def test_text_embeddings_cached_and_unit_normalised(monkeypatch):
    model = _FakeModel()
    _setup(monkeypatch, model)
    texts = ["dark techno", "ambient"]
    first = amc.generate_text_embeddings(texts)
    assert first is not None
    assert first.shape == (2, amc.EMBEDDING_DIM)
    np.testing.assert_allclose(np.linalg.norm(first, axis=1), 1.0, rtol=1e-5)
    assert model.calls == [tuple(texts)]

    second = amc.generate_text_embeddings(texts)
    assert second is not None
    np.testing.assert_array_equal(first, second)
    assert model.calls == [tuple(texts)]
    # The returned array is a copy, so mutating it cannot poison the memo.
    second[0, 0] = 999.0
    third = amc.generate_text_embeddings(texts)
    assert third is not None
    assert third[0, 0] != 999.0

    amc.generate_text_embeddings(["jazz"])
    assert len(model.calls) == 2


def test_text_embedding_cache_is_bounded_and_model_scoped(monkeypatch):
    model = _FakeModel()
    _setup(monkeypatch, model)
    monkeypatch.setattr(amc, "_TEXT_EMBED_CACHE_MAX", 2)
    amc.generate_text_embeddings(["a"])
    amc.generate_text_embeddings(["b"])
    amc.generate_text_embeddings(["c"])
    assert len(amc._text_embed_cache) == 2
    # "a" was evicted, "c" is hit.
    amc.generate_text_embeddings(["c"])
    amc.generate_text_embeddings(["a"])
    assert [c for c in model.calls] == [("a",), ("b",), ("c",), ("a",)]

    other = _FakeModel()
    monkeypatch.setattr(amc, "_model", other)
    amc.generate_text_embeddings(["a"])
    assert other.calls == [("a",)]


def test_text_checkpoint_identity_tracks_checkpoint_and_version(monkeypatch):
    orig_id = amc.ALLMUSIC_MODEL_ID
    orig_rev = amc.ALLMUSIC_REVISION
    orig_ver = amc.EMBEDDING_VERSION
    base = amc.text_checkpoint_identity()
    assert orig_id in base and orig_rev in base

    monkeypatch.setattr(amc, "ALLMUSIC_MODEL_ID", "other/model")
    assert amc.text_checkpoint_identity() != base
    monkeypatch.setattr(amc, "ALLMUSIC_MODEL_ID", orig_id)

    monkeypatch.setattr(amc, "ALLMUSIC_REVISION", "other-revision")
    assert amc.text_checkpoint_identity() != base
    monkeypatch.setattr(amc, "ALLMUSIC_REVISION", orig_rev)

    monkeypatch.setattr(amc, "EMBEDDING_VERSION", orig_ver + 1)
    assert amc.text_checkpoint_identity() != base
