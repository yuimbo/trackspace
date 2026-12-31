"""MERT (`m-a-p/MERT-v2-30s`) — independent 1024-D audio encoder, probe layers.

An independent music audio encoder (not a MAEST extension) whose L19 embedding is
the ``genre_full`` recipe's MERT block (weight .15). Production captures all 24
hidden layers in one forward so the cache holds the intermediate representations
for musical lenses and all-layer probes; L19 remains the genre_full block.

**Probe layers are captured with scoped hooks per homogeneous length subgroup.**
The pinned ``forward`` encodes each distinct waveform length separately
(``_encode`` per unique ``attention_mask`` length) and assembles the padded
per-layer states into the full batch (forward lines 343-356). To avoid
materialising the 24-state tuple, we bucket the already-decoded inputs by raw
sample length — the same key ``forward`` buckets on (``attention_mask.sum``,
line 334) — run one forward per homogeneous subgroup with
``output_hidden_states=False`` and scoped hooks on the requested blocks (each
fires exactly once per subgroup, since ``_encode`` loops the layers once), then
assemble the pooled vectors zero-padded exactly as the pinned forward does.
Block N is ``layers[N-1]`` (``hidden_states[0]`` = ``layers[0]`` = block 1,
config ``num_hidden_layers=24``); a partial capture stops before the block after
the last requested layer, while the full 24-layer capture runs to the final block.

**Licence and code gates.** MERT weights are CC-BY-NC 4.0 and the repo ships
custom modeling code, so nothing loads or runs until the caller explicitly accepts
the non-commercial licence AND ``trust_remote_code``. Weights are never
auto-downloaded by default (``local_files_only``); ``allow_download`` is an
explicit, separate opt-in. Accelerator dispatch at load, warmup, and inference all
run under the shared ``clap.inference_lock`` — there is no new accelerator lock.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from contextlib import ExitStack
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

from .audio_decode import load_resilient_audio_segments
from .allmusiccaps import inference_lock
from .chunked_inference import iter_decoded_chunks, run_chunks_with_split_retry
from .mert_layers import MERT_LAYER_BLOCKS
from .versions import MERT_VERSION

log = logging.getLogger(__name__)

MERT_REPO = "m-a-p/MERT-v2-30s"
#: Pinned 40-hex commit (never a branch). Custom modeling code is loaded verbatim
#: from this revision only.
MERT_REVISION = "0c0c8c6f6e04dcc39d96f94e0be9978a74848906"
MERT_SR = 24000
MERT_SEGMENT_SECONDS = 30
MERT_NUM_SEGMENTS = 3

MERT_EMBED_DIM = 1024
#: ``hidden_states[18]`` == ``layers[18]`` == one-based block 19: the pinned
#: ``_encode`` appends one state per layer, so ``hidden_states[0]`` is block 1 and
#: block N is ``hidden_states[N-1]`` (config ``num_hidden_layers=24``).
MERT_L19_INDEX = 18
MERT_L19_BLOCK = MERT_L19_INDEX + 1  # 19

#: Bump when MERT excerpt strategy, pooling, checkpoint, captured layers or
#: storage changes.
#: v2: masked mean pooled on-device (per homogeneous length subgroup) instead of
#: copying the full (B,T,1024) L19 to CPU and pooling with numpy.
#: v3: stored as float16 (decoded back to float32 on read) to halve the ~58 MB
#: column. Parity: cosine ≥ 0.9999995, max abs error ≤ 0.008 on the real cache.
#: v4: rebuild rotary frequencies after loading (Transformers 5.x).
#: v5: capture and store all probe layers L1/L4/L14/L16/L19/L23 in one forward.
#: v6: capture and store all 24 hidden layers in one forward.
#: v7: persist the per-excerpt stack (all 24 layers × excerpts) alongside the
#: pooled vectors.


_model = None
_extractor = None
_device = "cpu"
_model_lock = threading.Lock()
_loaded = False
_load_failed: str | None = None

#: Explicit security gates. All default off: MERT must never load or run without them.
_accept_noncommercial = False
_trust_remote_code = False
_allow_download = False


def is_model_ready() -> bool:
    return _loaded


def load_error() -> str | None:
    """Reason MERT is unavailable, or ``None`` when it loaded (or is untried)."""
    return _load_failed


def set_licence_acceptance(accepted: bool) -> None:
    """Explicitly accept the CC-BY-NC 4.0 licence for the MERT weights."""
    global _accept_noncommercial
    _accept_noncommercial = bool(accepted)


def set_trust_remote_code(trusted: bool) -> None:
    """Allow MERT's repo-specific custom modeling code, pinned to MERT_REVISION."""
    global _trust_remote_code
    _trust_remote_code = bool(trusted)


def set_allow_download(allowed: bool) -> None:
    """Allow fetching uncached weights; default keeps ``local_files_only``."""
    global _allow_download
    _allow_download = bool(allowed)


def licence_acceptance() -> bool:
    return _accept_noncommercial


def restore_rotary_embedding(model) -> None:
    """Apply the MERT-v2 authors' workaround before the first device move.

    Transformers 5 can replace the pinned non-persistent inv_freq buffer with
    uninitialised memory. Even finite outputs can then be wrong. Rebuilding the
    module also clears its cached sine/cosine tables. Keep the reviewed pin
    usable offline and verify the frequencies independently against the config.
    https://huggingface.co/m-a-p/MERT-v2-30s#quick-start
    """
    import torch

    cfg = model.config
    rotary = type(model.embed_positions)(cfg)
    dim = cfg.hidden_size // cfg.num_attention_heads
    expected = torch.tensor(
        [cfg.rotary_embedding_base ** (-i / dim) for i in range(0, dim, 2)],
        dtype=torch.float32,
    )
    freq = rotary.inv_freq
    if freq.shape != expected.shape or freq.dtype != expected.dtype or not torch.allclose(
        freq, expected, rtol=1e-6, atol=0
    ):
        raise RuntimeError("MERT rotary frequencies do not match the model config")
    model.embed_positions = rotary


def load_model() -> None:
    """Load MERT once, after the explicit licence/trust gates; never raises."""
    global _model, _extractor, _device, _loaded, _load_failed
    if _loaded:
        return
    with _model_lock:
        if _loaded:
            return
        # Gates are checked before any transformers import so a non-accepted server
        # never pays the model-load import cost or touches the HF cache.
        if not _accept_noncommercial:
            _load_failed = (
                "MERT weights are CC-BY-NC 4.0; the licence must be accepted "
                "before loading"
            )
            log.warning("MERT unavailable — %s", _load_failed)
            return
        if not _trust_remote_code:
            _load_failed = (
                "MERT ships repo-specific modeling code; pass --trust-remote-code "
                "(pinned to the exact MERT_REVISION)"
            )
            log.warning("MERT unavailable — %s", _load_failed)
            return
        try:
            from transformers import AutoFeatureExtractor, AutoModel
        except ImportError as e:
            _load_failed = f"transformers not installed: {e}"
            log.warning("MERT unavailable — %s", _load_failed)
            return

        try:
            log.info("Loading MERT %s @ %s …", MERT_REPO, MERT_REVISION)
            kw = dict(
                revision=MERT_REVISION,
                trust_remote_code=_trust_remote_code,
                local_files_only=not _allow_download,
            )
            extractor = AutoFeatureExtractor.from_pretrained(MERT_REPO, **kw)
            model = AutoModel.from_pretrained(MERT_REPO, **kw)
            restore_rotary_embedding(model)
            model.eval()
            import torch

            if torch.cuda.is_available():
                _device = "cuda"
            elif torch.backends.mps.is_available():
                _device = "mps"
            else:
                _device = "cpu"
            # Weight dispatch to the accelerator is itself a device op; run it under
            # the shared inference lock so it cannot race mlx-vis/CLAP/MAEST.
            with inference_lock:
                _model = model.to(_device)
            _extractor = extractor
            _loaded = True
            _load_failed = None
            log.info("MERT model loaded (device=%s).", _device)
        except Exception as e:
            _load_failed = f"{type(e).__name__}: {e}"
            log.exception("MERT model load failed")


def mask_pool(hidden, mask) -> np.ndarray:
    """Masked temporal mean: average *hidden* frames where *mask* is 1.

    Ported from the genre-space extractor (``backend/experiments/genre_space/
    extractors.py``) so production pooling is byte-identical to the benchmark.
    Accepts numpy arrays or torch tensors, batched (B, T, D) + (B, T) or single
    (T, D) + (T,). Raises ValueError on shape mismatch, non-binary or all-zero
    masks, or non-finite hidden values.
    """
    import torch

    if isinstance(hidden, torch.Tensor):
        hidden = hidden.detach().cpu().numpy()
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()
    h, m = np.asarray(hidden), np.asarray(mask)
    if h.ndim == 3 and m.ndim == 2:
        if h.shape[:2] != m.shape:
            raise ValueError(f"hidden {h.shape} and mask {m.shape} temporal dims differ")
        valid = m.sum(axis=1, keepdims=True)
        pooled = (h * m[..., None]).sum(axis=1) / np.maximum(valid, 1.0)
    elif h.ndim == 2 and m.ndim == 1:
        if h.shape[0] != m.shape[0]:
            raise ValueError(f"hidden {h.shape} and mask {m.shape} temporal dims differ")
        valid = m.sum()
        pooled = (h * m[:, None]).sum(axis=0) / max(valid, 1.0)
    else:
        raise ValueError(f"unsupported shapes: hidden {h.shape}, mask {m.shape}")
    if not np.isin(m, (0, 1)).all():
        raise ValueError("mask must be binary (0/1)")
    if not np.isfinite(h).all():
        raise ValueError("hidden contains non-finite values")
    if np.any(valid == 0):
        raise ValueError("mask marks no valid frame for at least one excerpt")
    return np.asarray(pooled, dtype=np.float32)


class _StopAfterLayers(Exception):
    """Internal unwind signal: the last requested layer is captured."""


def _run_forward_layers(
    model, input_dev, attn_dev, blocks=MERT_LAYER_BLOCKS, *, expected_shape=None
):
    """One homogeneous-subgroup forward; return ``{block: pooled tensor}`` and mask.

    Registers a scoped forward hook on each requested block's layer and runs the
    forward with ``output_hidden_states=False`` so no 24-state tuple is built. Each
    hook pools the block output over time immediately and retains only the
    ``(B, MERT_EMBED_DIM)`` vector, so the full ``(B, T, 1024)`` activations are
    never held for all 24 blocks. Within a homogeneous subgroup every excerpt has
    the same valid frame count, so the temporal mean is over all frames. A
    homogeneous group encodes exactly once (the pinned ``_encode`` loops the layers
    once per ``forward``), so every hook must fire exactly once; any other count
    means the layer layout changed and we raise loudly rather than silently pooling
    garbage. A pre-hook on the layer after the last requested block aborts the
    forward so later blocks are never computed. All hooks are removed in a
    ``finally`` even if the forward raises.
    """
    import torch

    blocks = tuple(sorted(set(int(b) for b in blocks)))
    if not blocks:
        raise ValueError("MERT layer list is empty")
    last_index = blocks[-1] - 1
    if len(model.layers) <= last_index:
        raise ValueError(
            f"MERT has {len(model.layers)} layers; need more than {last_index} "
            f"(hidden_states[{last_index}])"
        )
    expected = None if expected_shape is None else tuple(expected_shape)

    captured: dict[int, "torch.Tensor | None"] = {b: None for b in blocks}
    calls = {b: 0 for b in blocks}

    def _make_hook(block: int):
        def _hook(_module, _args, output):
            calls[block] += 1
            if output.ndim != 3 or output.shape[-1] != MERT_EMBED_DIM:
                raise RuntimeError(
                    f"MERT L{block} hook saw unexpected block output shape "
                    f"{tuple(output.shape)}; the encoder layer layout changed"
                )
            if expected is not None and tuple(output.shape) != expected:
                raise ValueError(
                    f"MERT L{block} unexpected shape {tuple(output.shape)}; "
                    f"expected {expected}"
                )
            captured[block] = output.to(torch.float32).mean(dim=1)

        return _hook

    def _stop_hook(_module, _args):
        raise _StopAfterLayers()

    with ExitStack() as hooks, torch.inference_mode():
        for block in blocks:
            hooks.enter_context(
                model.layers[block - 1].register_forward_hook(_make_hook(block))
            )
        if len(model.layers) > last_index + 1:
            stop_layer = model.layers[last_index + 1]
            hooks.enter_context(stop_layer.register_forward_pre_hook(_stop_hook))
        try:
            out = model(
                input_values=input_dev,
                attention_mask=attn_dev,
                output_hidden_states=False,
            )
        except _StopAfterLayers:
            out = None
    for block in blocks:
        if calls[block] != 1:
            raise RuntimeError(
                f"MERT L{block} hook fired {calls[block]} times for one homogeneous "
                "group; the layer layout changed"
            )
        if captured[block] is None:
            raise RuntimeError(f"MERT L{block} hook produced no output")
    mask = None if out is None else getattr(out, "feature_attention_mask", None)
    if mask is None:
        # The abort path skips the model's own feature_attention_mask return;
        # recompute the identical mask from the input lengths.
        ratio = int(model.config.inputs_to_logits_ratio)
        if attn_dev is None:
            lengths = torch.full(
                (input_dev.shape[0],),
                int(input_dev.shape[1]),
                dtype=torch.long,
                device=input_dev.device,
            )
        else:
            lengths = attn_dev.bool().sum(dim=1)
        feature_lengths = lengths // ratio
        maximum = int(feature_lengths.max().item())
        mask = (
            torch.arange(maximum, device=input_dev.device)[None, :]
            < feature_lengths[:, None]
        )
    return captured, mask


def _run_forward_l19(model, input_dev, attn_dev):
    """One homogeneous-subgroup forward; return its pooled L19 and feature mask."""
    layers, mask = _run_forward_layers(
        model, input_dev, attn_dev, blocks=(MERT_L19_BLOCK,)
    )
    return layers[MERT_L19_BLOCK], mask


def _extract_layers(
    model, input_dev, attn_dev, batch_len, blocks=MERT_LAYER_BLOCKS
) -> dict[int, "torch.Tensor"]:
    """Pooled probe vectors ``{block: (batch_len, 1024)}`` on CPU, pooled on-device.

    The pinned ``forward`` encodes each distinct raw sample length separately
    (``_encode`` per unique ``attention_mask.sum``). We bucket the already-decoded
    inputs by that same raw-length key and run one ``output_hidden_states=False``
    forward per homogeneous subgroup with scoped hooks on the requested blocks.
    Within a homogeneous subgroup every excerpt has the same valid frame count
    (``length // ratio``), so the masked temporal mean is simply the mean over
    that subgroup's frames; it is computed on the accelerator and ``index_copy``'d
    into a ``(batch_len, 1024)`` pooled batch per layer. Only pooled vectors cross
    to CPU — never the full ``(B, T, 1024)`` tensors. Validates the layer count,
    group/mask temporal dims, non-empty masks, and finiteness of the pooled vectors.

    Runs forwards sequentially under the caller's ``clap.inference_lock``.
    """
    import torch

    blocks = tuple(sorted(set(int(b) for b in blocks)))
    if not blocks:
        raise ValueError("MERT layer list is empty")
    ratio = int(model.config.inputs_to_logits_ratio)
    if attn_dev is None:
        lengths = torch.full(
            (batch_len,), int(input_dev.shape[1]), dtype=torch.long,
            device=input_dev.device,
        )
    else:
        lengths = attn_dev.bool().sum(dim=1)
    if lengths.shape[0] != batch_len:
        raise ValueError(
            f"MERT batch mismatch: {lengths.shape[0]} input rows vs batch_len {batch_len}"
        )

    pooled: dict[int, "torch.Tensor | None"] = {b: None for b in blocks}
    for length in torch.unique(lengths, sorted=True).tolist():
        expected_feat = length // ratio
        if expected_feat == 0:
            raise ValueError("mask marks no valid frame for at least one excerpt")
        indices = torch.where(lengths == length)[0]
        group_in = input_dev.index_select(0, indices)[:, :length]
        group_attn = (
            None if attn_dev is None else attn_dev.index_select(0, indices)[:, :length]
        )
        group_layers, group_mask = _run_forward_layers(
            model,
            group_in,
            group_attn,
            blocks,
            expected_shape=(indices.numel(), expected_feat, MERT_EMBED_DIM),
        )
        for block in blocks:
            tensor = group_layers[block]
            if (
                tensor.ndim != 2
                or tensor.shape[0] != indices.numel()
                or tensor.shape[1] != MERT_EMBED_DIM
            ):
                raise ValueError(
                    f"MERT L{block} unexpected shape {tuple(tensor.shape)}; "
                    f"expected ({indices.numel()}, {MERT_EMBED_DIM})"
                )
            if group_mask is not None and tuple(group_mask.shape) != (
                indices.numel(),
                expected_feat,
            ):
                raise ValueError(
                    f"MERT mask {tuple(group_mask.shape)} and L{block} "
                    f"{tuple(tensor.shape)} temporal dims differ"
                )
            group_pooled = tensor.to(torch.float32)
            if pooled[block] is None:
                pooled[block] = group_pooled.new_zeros(batch_len, MERT_EMBED_DIM)
            pooled[block] = pooled[block].index_copy(0, indices, group_pooled)

    out: dict[int, "torch.Tensor"] = {}
    for block in blocks:
        values = pooled[block]
        if values is None:
            raise ValueError(
                f"MERT L{block} unexpected shape: no rows for batch_len {batch_len}"
            )
        values_cpu = values.detach().to("cpu", dtype=torch.float32)
        if not torch.isfinite(values_cpu).all():
            raise ValueError("hidden contains non-finite values")
        out[block] = values_cpu
    return out


def _extract_l19(model, input_dev, attn_dev, batch_len) -> "torch.Tensor":
    """Pooled L19 vector ``(batch_len, 1024)`` on CPU, pooled on-device."""
    return _extract_layers(
        model, input_dev, attn_dev, batch_len, blocks=(MERT_L19_BLOCK,)
    )[MERT_L19_BLOCK]


def _load_excerpts(path: str) -> tuple[list[np.ndarray], str | None]:
    """Decode up to three 30 s excerpts at 20/50/80 % (MERT sample rate)."""
    try:
        return load_resilient_audio_segments(
            path, sr=MERT_SR, segment_seconds=MERT_SEGMENT_SECONDS
        )
    except Exception as e:
        log.warning("MERT: failed to load audio %s: %s", path, e)
        return [], None


def analyze_batch_layers_excerpts(
    paths: list[str],
    *,
    on_decode_warning: Callable[[str, str], None] | None = None,
    max_batch: int = 12,
    blocks: tuple[int, ...] = MERT_LAYER_BLOCKS,
) -> dict[str, dict[int, np.ndarray] | None]:
    """Per-excerpt probe-layer vectors ``{block: (n_excerpts, 1024)}`` per track.

    Returns ``None`` for a track that produced no usable result. Matches
    :func:`analyze_batch_layers` except the excerpt axis is preserved instead of
    mean-pooled.
    """
    blocks = tuple(sorted(set(int(b) for b in blocks)))
    results: dict[str, dict[int, np.ndarray] | None] = {p: None for p in paths}
    if not paths or not blocks:
        return results

    if not _loaded:
        load_model()
    if not _loaded:
        return results

    def _decode_track(path: str) -> tuple[list[np.ndarray], str | None]:
        segments, warn = _load_excerpts(path)
        items = [
            np.asarray(seg, dtype=np.float32)
            for seg in segments[:MERT_NUM_SEGMENTS]
            if seg.size != 0
        ]
        return items, warn

    per_track: dict[str, dict[int, list[np.ndarray]]] = {
        p: {block: [] for block in blocks} for p in paths
    }

    def _run_chunk(chunk: list[tuple[str, np.ndarray]]):
        # Feature extraction stays on CPU (returns float tensors); the
        # transformer forward runs under the shared accelerator lock.
        feats = _extractor(
            [audio for _, audio in chunk],
            sampling_rate=MERT_SR,
            return_attention_mask=True,
            padding=True,
            do_normalize=False,
            return_tensors="pt",
        )
        input_values = feats["input_values"]
        attention_mask = (
            feats["attention_mask"]
            if feats.get("attention_mask") is not None
            else None
        )
        with inference_lock:
            input_dev = input_values.to(_device)
            attn_dev = (
                attention_mask.to(_device)
                if attention_mask is not None
                else None
            )
            # Each layer is pooled on-device inside its hook; only (B, 1024)
            # per layer is copied to CPU while still holding the lock.
            return {
                block: tensor.numpy()
                for block, tensor in _extract_layers(
                    _model, input_dev, attn_dev, len(chunk), blocks
                ).items()
            }

    def _on_error(chunk: list[tuple[str, np.ndarray]], exc: Exception) -> None:
        log.warning("MERT batch inference failed (%d excerpts): %s", len(chunk), exc)

    for chunk in iter_decoded_chunks(
        paths,
        _decode_track,
        max_batch=max_batch,
        on_warning=on_decode_warning,
    ):
        for sub_chunk, pooled in run_chunks_with_split_retry(
            chunk,
            _run_chunk,
            max_batch=len(chunk),
            on_error=_on_error,
        ):
            for i, (p, _audio) in enumerate(sub_chunk):
                for block in blocks:
                    per_track[p][block].append(pooled[block][i])

    for p in paths:
        if not any(per_track[p][block] for block in blocks):
            continue
        layer_excerpts: dict[int, np.ndarray] = {}
        valid = True
        for block in blocks:
            vecs = per_track[p][block]
            if not vecs:
                valid = False
                break
            stacked = np.stack(vecs, axis=0).astype(np.float32)
            if not np.isfinite(stacked).all():
                valid = False
                break
            layer_excerpts[block] = stacked
        if valid:
            results[p] = layer_excerpts

    return results


def analyze_batch_layers(
    paths: list[str],
    *,
    on_decode_warning: Callable[[str, str], None] | None = None,
    max_batch: int = 12,
    blocks: tuple[int, ...] = MERT_LAYER_BLOCKS,
) -> dict[str, dict[int, np.ndarray] | None]:
    """Pooled probe-layer vectors ``{block: vector}`` per track, or ``None`` on failure."""
    blocks = tuple(sorted(set(int(b) for b in blocks)))
    excerpts = analyze_batch_layers_excerpts(
        paths,
        on_decode_warning=on_decode_warning,
        max_batch=max_batch,
        blocks=blocks,
    )
    results: dict[str, dict[int, np.ndarray] | None] = {}
    for p in paths:
        per_block = excerpts.get(p)
        if per_block is None:
            results[p] = None
            continue
        layer_vectors: dict[int, np.ndarray] = {}
        valid = True
        for block in blocks:
            pooled_vec = per_block[block].mean(axis=0).astype(np.float32)
            if not np.isfinite(pooled_vec).all() or np.all(pooled_vec == 0.0):
                valid = False
                break
            layer_vectors[block] = pooled_vec
        results[p] = layer_vectors if valid else None
    return results


def analyze_batch(
    paths: list[str],
    *,
    on_decode_warning: Callable[[str, str], None] | None = None,
    max_batch: int = 12,
) -> dict[str, np.ndarray | None]:
    """Pooled MERT layer-19 vector per track, or ``None`` when a track failed."""
    layers = analyze_batch_layers(
        paths,
        on_decode_warning=on_decode_warning,
        max_batch=max_batch,
        blocks=(MERT_L19_BLOCK,),
    )
    return {
        path: None if vectors is None else vectors[MERT_L19_BLOCK]
        for path, vectors in layers.items()
    }


def warmup() -> None:
    """Run one tiny forward so the first real batch is not paying init cost."""
    if not _loaded:
        load_model()
    if not _loaded:
        return
    try:
        import torch

        silence = np.zeros(MERT_SR * MERT_SEGMENT_SECONDS, dtype=np.float32)
        feats = _extractor(
            [silence],
            sampling_rate=MERT_SR,
            return_attention_mask=True,
            padding=True,
            do_normalize=False,
            return_tensors="pt",
        )
        with inference_lock:
            with torch.inference_mode():
                _model(
                    input_values=feats["input_values"].to(_device),
                    attention_mask=(
                        feats["attention_mask"].to(_device)
                        if feats.get("attention_mask") is not None
                        else None
                    ),
                )
    except Exception as e:
        log.debug("MERT warmup skipped: %s", e)
