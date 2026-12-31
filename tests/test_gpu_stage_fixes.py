"""GPU-stage fixes: layer-7 gating, split-retry chunks, decode-ahead, MERT batch env."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from backend.embeddings import allmusiccaps as clap_mod
from backend.embeddings import maest as maest_mod
from backend.embeddings import mert as mert_mod
from backend.embeddings.chunked_inference import (
    iter_decoded_chunks,
    run_chunks_with_split_retry,
)


# ── helpers ───────────────────────────────────────────────────


def test_split_retry_halves_chunk_and_preserves_order():
    items = list("abcdefgh")
    seen: list[list[str]] = []
    errors: list[tuple[list[str], str]] = []

    def run(chunk):
        seen.append(list(chunk))
        if len(chunk) > 1 or chunk == ["d"]:
            raise RuntimeError(f"bad {chunk}")
        return [f"ok:{c}" for c in chunk]

    out = run_chunks_with_split_retry(
        items,
        run,
        max_batch=4,
        on_error=lambda chunk, exc: errors.append((chunk, str(exc))),
    )
    # Chunk abcd fails -> ab fails -> a, b; cd fails -> c, d(bad fails at size 1).
    # Then efgh splits down to e, f, g, h all good.
    assert [item for chunk, _ in out for item in chunk] == [
        "a", "b", "c", "e", "f", "g", "h",
    ]
    assert [res for _, res in out] == [
        ["ok:a"], ["ok:b"], ["ok:c"],
        ["ok:e"], ["ok:f"], ["ok:g"], ["ok:h"],
    ]
    assert errors == [(["d"], "bad ['d']")]
    # Recursive splits only retry failed halves, never re-run good ones.
    assert seen.count(["a"]) == 1
    assert ["a", "b", "c", "d"] in seen


def test_iter_decoded_chunks_preserves_boundaries_and_warnings():
    paths = ["p1", "p2", "p3"]
    decoded = {
        "p1": [1, 2],
        "p2": [3, 4, 5],
        "p3": [6],
    }
    warnings: list[tuple[str, str]] = []

    def decode(path):
        return decoded[path], f"warn-{path}"

    chunks = list(
        iter_decoded_chunks(
            paths,
            decode,
            max_batch=3,
            on_warning=lambda p, msg: warnings.append((p, msg)),
            prefetch_chunks=1,
        )
    )
    assert [[item for _, item in chunk] for chunk in chunks] == [
        [1, 2, 3],
        [4, 5, 6],
    ]
    assert [path for chunk in chunks for path, _ in chunk] == [
        "p1", "p1", "p2", "p2", "p2", "p3",
    ]
    assert warnings == [
        (p, f"warn-{p}") for p in paths
    ]


def test_iter_decoded_chunks_propagates_decode_errors():
    def decode(path):
        if path == "bad":
            raise ValueError("boom")
        return [path], None

    with pytest.raises(ValueError, match="boom"):
        list(iter_decoded_chunks(["ok", "bad"], decode, max_batch=4))


# ── MAEST layer-7 gating + split retry ────────────────────────


class _RecordingL7Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hook_registrations = 0

    def register_forward_hook(self, *args, **kwargs):
        self.hook_registrations += 1
        return super().register_forward_hook(*args, **kwargs)

    def forward(self, hidden):
        return hidden


class _FakeMaestModel:
    def __init__(self, fail_batch_over_one=False):
        self.blocks = [torch.nn.Identity() for _ in range(7)]
        self.blocks[maest_mod.MAEST_LAYER7_BLOCK] = _RecordingL7Block()
        self.fail_batch_over_one = fail_batch_over_one

    def __call__(self, mel, *, melspectrogram_input=False):
        assert melspectrogram_input is True
        batch = mel.shape[0]
        if self.fail_batch_over_one and batch > 1:
            raise RuntimeError("chunk boom")
        hidden = torch.zeros(batch, 4, maest_mod.MAEST_EMBED_DIM)
        self.blocks[maest_mod.MAEST_LAYER7_BLOCK](hidden)
        logits = torch.zeros(batch, maest_mod.MAEST_LOGIT_DIM)
        emb = torch.zeros(batch, maest_mod.MAEST_EMBED_DIM)
        return logits, emb


def _install_fake_maest(monkeypatch, model):
    monkeypatch.setattr(maest_mod, "_loaded", True)
    monkeypatch.setattr(maest_mod, "_device", "cpu")
    monkeypatch.setattr(maest_mod, "_model", model)
    monkeypatch.setattr(maest_mod, "_mel", lambda wave: wave)
    monkeypatch.setattr(
        maest_mod,
        "_load_excerpts",
        lambda path: ([np.ones(8, dtype=np.float32)], "decode note"),
    )


def test_maest_skips_layer7_hook_when_disabled(monkeypatch):
    model = _FakeMaestModel()
    _install_fake_maest(monkeypatch, model)
    block = model.blocks[maest_mod.MAEST_LAYER7_BLOCK]
    warns: list[tuple[str, str]] = []

    out = maest_mod.analyze_batch(
        ["a"], capture_layer7=False, on_decode_warning=lambda p, m: warns.append((p, m))
    )
    result = out["a"]
    assert result is not None
    assert result.layer7 is None
    assert result.excerpt_layer7 is None
    assert result.embedding.shape == (maest_mod.MAEST_EMBED_DIM,)
    assert block.hook_registrations == 0
    assert not block._forward_hooks
    assert warns == [("a", "decode note")]


def test_maest_captures_layer7_by_default_and_gated(monkeypatch):
    model = _FakeMaestModel()
    _install_fake_maest(monkeypatch, model)
    block = model.blocks[maest_mod.MAEST_LAYER7_BLOCK]

    result = maest_mod.analyze_batch(["a"])["a"]
    assert result is not None
    assert result.layer7.shape == (maest_mod.MAEST_LAYER7_DIM,)
    assert result.excerpt_layer7.shape == (1, maest_mod.MAEST_LAYER7_DIM)
    assert block.hook_registrations == 1
    assert not block._forward_hooks


def test_maest_split_retry_recovers_tracks_from_failed_chunk(monkeypatch):
    model = _FakeMaestModel(fail_batch_over_one=True)
    _install_fake_maest(monkeypatch, model)

    out = maest_mod.analyze_batch(["a", "b"], max_batch=12, capture_layer7=False)
    assert out["a"] is not None
    assert out["b"] is not None


# ── MERT forward-hook pooling + split retry ───────────────────


def test_mert_run_forward_layers_retains_only_pooled_vectors():
    model = mert_fake()
    input_values, attention_mask = mert_heterogeneous_batch()
    # Homogeneous single row so one forward/fire is expected.
    layers, mask = mert_mod._run_forward_layers(
        model,
        input_values[:1],
        attention_mask[:1],
        blocks=mert_mod.MERT_LAYER_BLOCKS,
        expected_shape=(1, 4, mert_mod.MERT_EMBED_DIM),
    )
    assert mask is not None
    for block in mert_mod.MERT_LAYER_BLOCKS:
        assert layers[block].ndim == 2
        assert tuple(layers[block].shape) == (1, mert_mod.MERT_EMBED_DIM)


def test_mert_split_retry_recovers_tracks_from_failed_chunk(monkeypatch):
    model = mert_fake(fail_batch_over_one=True)
    _reset_mert(monkeypatch, model)
    monkeypatch.setattr(
        mert_mod,
        "_load_excerpts",
        lambda path: ([np.ones(1920, dtype=np.float32)], None),
    )
    layers = mert_mod.analyze_batch_layers_excerpts(["a", "b"], max_batch=12)
    assert layers["a"] is not None
    assert layers["b"] is not None


# ── AllMusicCaps split retry ──────────────────────────────────


class _FakeClapModel:
    def __init__(self):
        self.calls = 0

    def forward_audio(self, inputs):
        self.calls += 1
        if inputs.shape[0] > 1:
            raise RuntimeError("clap chunk boom")
        return torch.ones(inputs.shape[0], clap_mod.EMBEDDING_DIM)


def test_allmusiccaps_split_retry_recovers_tracks_from_failed_chunk(monkeypatch):
    model = _FakeClapModel()
    monkeypatch.setattr(clap_mod, "_loaded", True)
    monkeypatch.setattr(clap_mod, "_device", "cpu")
    monkeypatch.setattr(clap_mod, "_model", model)
    monkeypatch.setattr(
        clap_mod,
        "_load_audio_segments",
        lambda path: (
            [np.ones(8, dtype=np.float32), np.ones(8, dtype=np.float32)],
            [0.2, 0.8],
            None,
        ),
    )
    out = clap_mod.analyze_batch_segments(["a", "b"], max_batch=12)
    for path in ("a", "b"):
        entry = out[path]
        assert entry is not None
        vecs, positions = entry
        assert vecs.shape == (2, clap_mod.EMBEDDING_DIM)
        np.testing.assert_allclose(positions, [0.2, 0.8])
    # 2 tracks x 2 segments = 4 in one chunk -> fail, split 2+2 fail, split to 4 singles.
    assert model.calls >= 4


# ── MERT batch env wiring ─────────────────────────────────────


def test_mert_batch_env_is_independent_of_maest(monkeypatch):
    from backend import app as app_mod

    monkeypatch.delenv("TRACKSPACE_MERT_BATCH", raising=False)
    monkeypatch.delenv("TRACKSPACE_MAEST_BATCH", raising=False)
    assert app_mod._mert_batch_size() == app_mod.DEFAULT_MERT_BATCH == 4
    monkeypatch.setenv("TRACKSPACE_MAEST_BATCH", "9")
    assert app_mod._maest_batch_size() == 9
    assert app_mod._mert_batch_size() == 4
    monkeypatch.setenv("TRACKSPACE_MERT_BATCH", "2")
    assert app_mod._mert_batch_size() == 2


# ── local fake mirrors of tests/test_mert.py ──────────────────


class _FakeBlock(torch.nn.Module):
    def __init__(self, index, fail_batch_over_one=False):
        super().__init__()
        self.index = index
        self.fail_batch_over_one = fail_batch_over_one

    def forward(self, hidden, positions=None):
        if self.fail_batch_over_one and hidden.shape[0] > 1:
            raise RuntimeError("mert chunk boom")
        return hidden + self.index


class _FakeConfig:
    def __init__(self, hidden, ratio):
        self.hidden_size = hidden
        self.inputs_to_logits_ratio = ratio


class _FakeMert2:
    def __init__(self, fail_batch_over_one=False):
        self.layers = [
            _FakeBlock(i, fail_batch_over_one) for i in range(24)
        ]
        self.config = _FakeConfig(mert_mod.MERT_EMBED_DIM, 960)

    def _encode(self, input_values):
        g, samples = input_values.shape
        feat = samples // self.config.inputs_to_logits_ratio
        seed = input_values[:, 0]
        frame = torch.arange(feat, dtype=torch.float32)
        hidden = (
            (seed[:, None] + frame[None, :])[:, :, None]
            .expand(g, feat, self.config.hidden_size)
            .float()
        )
        for block in self.layers:
            hidden = block(hidden)
        return hidden

    def __call__(self, input_values, attention_mask=None, output_hidden_states=False):
        batch, samples = input_values.shape
        if attention_mask is not None:
            lengths = attention_mask.bool().sum(dim=1)
            feature_lengths = lengths // self.config.inputs_to_logits_ratio
            maximum = int(feature_lengths.max().item())
            feature_mask = (
                torch.arange(maximum)[None, :] < feature_lengths[:, None]
            )
            hidden = None
            for length in torch.unique(lengths, sorted=True).tolist():
                indices = torch.where(lengths == length)[0]
                gh = self._encode(
                    input_values.index_select(0, indices)[:, :length]
                )
                if hidden is None:
                    hidden = gh.new_zeros(batch, maximum, self.config.hidden_size)
                hidden = hidden.index_copy(0, indices, gh)
        else:
            hidden = self._encode(input_values)
            feature_mask = torch.ones(hidden.shape[:2], dtype=torch.bool)
        return type(
            "Out",
            (),
            {"feature_attention_mask": feature_mask, "hidden_states": None},
        )()


def mert_fake(fail_batch_over_one=False):
    return _FakeMert2(fail_batch_over_one)


def mert_heterogeneous_batch():
    ratio = 960
    lengths = [4 * ratio, 2 * ratio]
    samples = max(lengths)
    input_values = torch.zeros(2, samples)
    input_values[0, 0] = 2.0
    input_values[1, 0] = 5.0
    attention_mask = torch.zeros(2, samples, dtype=torch.int64)
    for i, length in enumerate(lengths):
        attention_mask[i, :length] = 1
    return input_values, attention_mask


def _reset_mert(monkeypatch, model):
    class _Extractor:
        def __call__(self, chunk, **kwargs):
            values = torch.zeros(len(chunk), 1920)
            return {
                "input_values": values,
                "attention_mask": torch.ones_like(values),
            }

    monkeypatch.setattr(mert_mod, "_loaded", True)
    monkeypatch.setattr(mert_mod, "_model", model)
    monkeypatch.setattr(mert_mod, "_device", "cpu")
    monkeypatch.setattr(mert_mod, "_extractor", _Extractor())
