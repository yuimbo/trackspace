"""MAEST (`discogs-maest-30s-pw-129e-519l`) — genre-aware embeddings + 519 style logits.

Primary genre model per the microgenre attack plan: trained on a Discogs
style taxonomy, so its 519 logits already describe each track as a fuzzy point
in genre space. Both outputs are cached — the logits are frequently *more*
useful for microgenre clustering than the hidden embedding.

Two design points worth knowing:

**Mel on CPU, transformer on GPU.** ``torchaudio``'s STFT window stays on CPU
under MPS (``stft input and window must be on the same device``), so the mel
front end is always run on CPU and only the transformer is moved to the
accelerator. This is not a workaround for a bug in our code — it is how the
model must be driven on Apple Silicon.

**Excerpt-level vectors are pooled, not concatenated.** Three 30 s excerpts at
20/50/80 % are embedded as one batch and mean-pooled (plan §2/§4). Per-excerpt
embeddings, logits and layer-7 vectors are kept in the returned
:class:`MaestAnalysis` and persisted by the analysis stage, so callers can
detect genre-spanning tracks or experiment with pooling without re-running
inference.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from .audio_decode import load_resilient_audio_segments
from .allmusiccaps import inference_lock
from .chunked_inference import iter_decoded_chunks, run_chunks_with_split_retry
from .versions import MAEST_LAYER7_VERSION, MAEST_VERSION

log = logging.getLogger(__name__)

MAEST_ARCH = "discogs-maest-30s-pw-129e-519l"
#: ``configs.default_cfgs`` key in the installed maest_infer (underscore form),
#: used to locate the checkpoint file in the torch.hub cache for fingerprinting.
MAEST_CFG_KEY = "discogs_maest_30s_pw_129e_519l"
MAEST_SR = 16000
#: Plan §2 — three 30 s excerpts instead of whole tracks.
MAEST_SEGMENT_SECONDS = 30
MAEST_NUM_SEGMENTS = 3

MAEST_EMBED_DIM = 768
MAEST_LOGIT_DIM = 519
#: Zero-based transformer block of the one-based 7th layer (of 12).
MAEST_LAYER7_BLOCK = 6
#: Native ``cat(cls, dist, patch-mean)`` of block 6 — 3 × 768, not Essentia's 768.
MAEST_LAYER7_DIM = 3 * MAEST_EMBED_DIM

#: Bump when excerpt strategy, pooling, or the checkpoint changes.
#: v2: persist per-excerpt embeddings, style logits and layer-7 vectors.

#: Algorithm version for the ``maest_layer7`` cache column. Coupled to MAEST via
#: the checkpoint fingerprint (see :func:`reconcile_checkpoint`): a changed
#: checkpoint invalidates layer-7 and maest together, never one alone.
#: v2: stored as float16 (decoded back to float32 on read) to halve the ~137 MB
#: column. Parity: cosine ≥ 0.9999997, max abs error ≤ 0.016 on the real cache.


#: The MAEST family of cache sources, purged together on a checkpoint change.
_MAEST_FAMILY_SOURCES = ("maest", "maest_logits", "maest_excerpts", "maest_layer7")
#: feature_meta key recording the checkpoint fingerprint last used to write rows.
_CHECKPOINT_META_KEY = "maest_checkpoint_sha256"

_model = None
_mel = None
_device = "cpu"
_model_lock = threading.Lock()
#: Shared process-wide accelerator lock (defined in ``clap``): serialises MAEST
#: against CLAP audio/text and mlx-vis so no two frameworks dispatch to MPS/Metal
#: concurrently — see ``audio_pipeline.md``. Imported, not redefined, on purpose.
_loaded = False
_load_failed: str | None = None
_checkpoint_sha256: str | None = None


@dataclass(frozen=True)
class MaestAnalysis:
    """Pooled track-level MAEST outputs plus the per-excerpt vectors.

    ``layer7`` is the pooled native 2304-D ``cat(cls, dist, patch-mean)`` of block 6
    (one-based layer 7), captured single-pass from the same full forward that yields
    ``embedding``/``logits`` — not a second model pass. By default
    ``analyze_batch`` fills it, and the scoped block-6 hook raises loudly (never
    silently degrades) if the transformer block layout is unexpected, so a
    successful default result carries layer-7. Callers that do not need it can
    pass ``capture_layer7=False`` and receive ``None``.
    """

    embedding: np.ndarray  # (768,)
    logits: np.ndarray  # (519,)
    excerpt_embeddings: np.ndarray  # (n_excerpts, 768)
    num_excerpts: int
    layer7: np.ndarray | None = None  # (2304,) pooled; always set by analyze_batch
    excerpt_logits: np.ndarray | None = None  # (n_excerpts, 519)
    excerpt_layer7: np.ndarray | None = None  # (n_excerpts, 2304)


def is_model_ready() -> bool:
    return _loaded


def load_error() -> str | None:
    """Reason MAEST is unavailable, or ``None`` when it loaded (or is untried)."""
    return _load_failed


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _checkpoint_cache_path() -> Path | None:
    """Path of the frozen checkpoint in the torch.hub cache, or ``None``."""
    try:
        from maest_infer import configs
        from torch.hub import get_dir

        url = configs.default_cfgs[MAEST_CFG_KEY]["url"]
        return Path(get_dir()) / "checkpoints" / Path(urlparse(url).path).name
    except Exception:
        return None


def checkpoint_fingerprint() -> str | None:
    """Streaming SHA-256 of the frozen checkpoint file, or ``None`` if unknown.

    Computed from the on-disk torch.hub cache file (memoised), so it is available
    even before the model object is loaded and never trusts a registry value. It is
    the manifest fingerprint that couples the whole MAEST family's cache identity: a
    changed checkpoint changes this fingerprint, and :func:`reconcile_checkpoint`
    invalidates ``maest`` + ``maest_layer7`` together.
    """
    global _checkpoint_sha256
    if _checkpoint_sha256 is not None:
        return _checkpoint_sha256
    path = _checkpoint_cache_path()
    if path is not None and path.is_file():
        try:
            _checkpoint_sha256 = _sha256_file(path)
            return _checkpoint_sha256
        except OSError:
            return None
    return None


def reconcile_checkpoint(feature_cache) -> bool:
    """Blank the MAEST-family cache rows when the checkpoint fingerprint changed.

    Returns ``True`` when a mismatch was found and the family was purged (and the
    new fingerprint recorded); ``False`` when the checkpoint is unknown (not on
    disk) or already matches, so callers can run it unconditionally at startup and
    from the post-load handshake without a guard. Enforcement is deliberately
    version-agnostic: a checkpoint swap must invalidate every MAEST row, whatever
    its algorithm version.

    The purge and the fingerprint write are one atomic cache transaction (see
    ``FeatureCache.reconcile_source_fingerprint``), so a failure cannot leave the
    family blanked with a stale recorded fingerprint — the recorded value is only
    advanced when the purge itself committed.
    """
    sha = checkpoint_fingerprint()
    if sha is None:
        return False
    return feature_cache.reconcile_source_fingerprint(
        _CHECKPOINT_META_KEY, sha, _MAEST_FAMILY_SOURCES
    )


def load_model() -> None:
    """Load MAEST once; safe to call from several threads."""
    global _model, _mel, _device, _loaded, _load_failed
    if _loaded:
        return
    with _model_lock:
        if _loaded:
            return
        try:
            import torch
            from maest_infer import get_maest
        except ImportError as e:
            _load_failed = f"maest-infer not installed: {e}"
            log.warning("MAEST unavailable — %s", _load_failed)
            return

        try:
            log.info("Loading MAEST model %s …", MAEST_ARCH)
            model = get_maest(arch=MAEST_ARCH)
            model.eval()
            model.init_melspectrogram()

            if torch.cuda.is_available():
                _device = "cuda"
            elif torch.backends.mps.is_available():
                _device = "mps"
            else:
                _device = "cpu"
            # Weight dispatch to the accelerator is itself a device op; run it under
            # the shared inference lock so it cannot race mlx-vis/CLAP/MERT.
            with inference_lock:
                _model = model.to(_device)

            # The mel front end must run on CPU: torchaudio's STFT requires the
            # input and the window buffer on the same device, and `model.to()`
            # would have dragged the window onto MPS. Detach it from the model
            # and force it back to CPU, then clear the attribute so a stray
            # waveform-input call can never re-enter the GPU mel path.
            _mel = model.melspectrogram.to("cpu")
            model.melspectrogram = None
            _loaded = True
            _load_failed = None
            log.info("MAEST model loaded (device=%s).", _device)
        except Exception as e:
            _load_failed = f"{type(e).__name__}: {e}"
            log.exception("MAEST model load failed")


def _load_excerpts(path: str) -> tuple[list[np.ndarray], str | None]:
    """Decode up to three 30 s excerpts at 20/50/80 % of the track."""
    try:
        return load_resilient_audio_segments(
            path, sr=MAEST_SR, segment_seconds=MAEST_SEGMENT_SECONDS
        )
    except Exception as e:
        log.warning("MAEST: failed to load audio %s: %s", path, e)
        return [], None


def _pad_or_trim(audio: np.ndarray, target_len: int) -> np.ndarray:
    """Force an excerpt to exactly *target_len* samples so a batch can stack."""
    n = int(audio.shape[0])
    if n == target_len:
        return audio
    if n > target_len:
        return audio[:target_len]
    out = np.zeros(target_len, dtype=np.float32)
    out[:n] = audio
    return out


@contextlib.contextmanager
def _capture_layer7(model) -> Iterator[dict]:
    """Yield a dict filled with block-6 layer-7 during an otherwise-unmodified forward.

    Registers a scoped forward hook on exactly ``model.blocks[MAEST_LAYER7_BLOCK]``
    (one-based layer 7) that records ``cat(cls, dist, patch-mean)`` of the block's
    output — the same tensor the benchmark's two-pass ``transformer_block=6`` path
    returns. The hook is removed in a ``finally`` even if the forward raises, so it can
    never leak onto a later call. On a wrong submodule the block output shape differs,
    and the hook raises loudly rather than silently capturing garbage.
    """
    import torch

    captured: dict = {}

    def _hook(_module, _args, output):
        if output.ndim != 3 or output.shape[-1] != MAEST_EMBED_DIM or output.shape[1] < 3:
            raise RuntimeError(
                f"MAEST layer-7 hook saw unexpected block output shape {tuple(output.shape)}; "
                "the transformer block layout changed"
            )
        cls = output[:, 0, :]
        dist = output[:, 1, :]
        feats = output[:, 2:, :].mean(dim=1)
        captured["layer7"] = torch.cat([cls, dist, feats], dim=1)

    handle = model.blocks[MAEST_LAYER7_BLOCK].register_forward_hook(_hook)
    try:
        yield captured
    finally:
        handle.remove()


def analyze(
    path: str,
    *,
    on_decode_warning: Callable[[str], None] | None = None,
) -> MaestAnalysis | None:
    """Run MAEST on one track, returning pooled embedding + logits."""
    results = analyze_batch([path], on_decode_warning=_single_warn(on_decode_warning))
    return results.get(path)


def _single_warn(
    cb: Callable[[str], None] | None,
) -> Callable[[str, str], None] | None:
    if cb is None:
        return None

    def _fn(_path: str, message: str) -> None:
        cb(message)

    return _fn


def analyze_batch(
    paths: list[str],
    *,
    on_decode_warning: Callable[[str, str], None] | None = None,
    max_batch: int = 12,
    capture_layer7: bool = True,
) -> dict[str, MaestAnalysis | None]:
    """Analyse several tracks, batching excerpt inference across tracks.

    Decoding runs ahead on a bounded helper thread while the current excerpt
    chunk's forward runs under ``inference_lock``. Inference is grouped into
    batches of at most *max_batch* excerpts so GPU memory stays bounded while
    still amortising kernel-launch cost (measured ~9x faster than per-excerpt
    calls on MPS). With *capture_layer7* disabled the block-6 hook, its CPU
    transfer/pooling and per-excerpt layer-7 are skipped.
    """
    results: dict[str, MaestAnalysis | None] = {p: None for p in paths}
    if not paths:
        return results

    if not _loaded:
        load_model()
    if not _loaded:
        return results

    import torch

    target_len = MAEST_SR * MAEST_SEGMENT_SECONDS

    def _decode_track(path: str) -> tuple[list[np.ndarray], str | None]:
        segments, warn = _load_excerpts(path)
        items: list[np.ndarray] = []
        for seg in segments[:MAEST_NUM_SEGMENTS]:
            if seg.size == 0:
                continue
            items.append(
                _pad_or_trim(np.asarray(seg, dtype=np.float32), target_len)
            )
        return items, warn

    per_track_emb: dict[str, list[np.ndarray]] = {p: [] for p in paths}
    per_track_logits: dict[str, list[np.ndarray]] = {p: [] for p in paths}
    per_track_layer7: dict[str, list[np.ndarray]] = {p: [] for p in paths}

    def _run_chunk(chunk: list[tuple[str, np.ndarray]]):
        wave = torch.from_numpy(
            np.stack([audio for _, audio in chunk], axis=0)
        )
        # Mel on CPU by design; only the transformer runs on the accelerator.
        mel = _mel(wave)
        with inference_lock:
            mel_dev = mel.to(_device)
            if capture_layer7:
                with torch.inference_mode():
                    # Scoped hook captures layer-7 from the SAME full forward that
                    # returns logits + embedding — single-pass, removed in a finally.
                    with _capture_layer7(_model) as captured:
                        logits, emb = _model(mel_dev, melspectrogram_input=True)
                    layer7_t = captured.get("layer7")
            else:
                with torch.inference_mode():
                    logits, emb = _model(mel_dev, melspectrogram_input=True)
                layer7_t = None
            logits_np = logits.detach().to("cpu").numpy().astype(np.float32)
            emb_np = emb.detach().to("cpu").numpy().astype(np.float32)
            layer7_np = (
                None
                if layer7_t is None
                else layer7_t.detach().to("cpu").numpy().astype(np.float32)
            )
        return emb_np, logits_np, layer7_np

    def _on_error(chunk: list[tuple[str, np.ndarray]], exc: Exception) -> None:
        log.warning("MAEST batch inference failed (%d excerpts): %s", len(chunk), exc)

    for chunk in iter_decoded_chunks(
        paths,
        _decode_track,
        max_batch=max_batch,
        on_warning=on_decode_warning,
    ):
        for sub_chunk, (emb_np, logits_np, layer7_np) in run_chunks_with_split_retry(
            chunk,
            _run_chunk,
            max_batch=len(chunk),
            on_error=_on_error,
        ):
            for i, (p, _audio) in enumerate(sub_chunk):
                per_track_emb[p].append(emb_np[i])
                per_track_logits[p].append(logits_np[i])
                if layer7_np is not None:
                    per_track_layer7[p].append(layer7_np[i])

    for p in paths:
        embs = per_track_emb.get(p) or []
        lgts = per_track_logits.get(p) or []
        if not embs or not lgts:
            continue
        stacked = np.stack(embs, axis=0).astype(np.float32)
        stacked_logits = np.stack(lgts, axis=0).astype(np.float32)
        layer7 = None
        excerpt_layer7 = None
        l7s = per_track_layer7.get(p) or []
        if l7s:
            excerpt_layer7 = np.stack(l7s, axis=0).astype(np.float32)
            layer7 = excerpt_layer7.mean(axis=0).astype(np.float32)
        results[p] = MaestAnalysis(
            embedding=stacked.mean(axis=0).astype(np.float32),
            logits=stacked_logits.mean(axis=0).astype(np.float32),
            excerpt_embeddings=stacked,
            num_excerpts=len(embs),
            layer7=layer7,
            excerpt_logits=stacked_logits,
            excerpt_layer7=excerpt_layer7,
        )

    return results


_labels_cache: list[str] | None = None


def discogs_style_labels() -> list[str]:
    """The 519 Discogs ``Genre---Style`` label names, or ``[]`` if unavailable."""
    global _labels_cache
    if _labels_cache is not None:
        return _labels_cache
    try:
        from maest_infer.discogs_labels import discogs_519labels

        _labels_cache = list(discogs_519labels)
    except Exception as e:
        log.debug("MAEST label table unavailable: %s", e)
        _labels_cache = []
    return _labels_cache


def top_styles(logits: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
    """Highest-scoring Discogs style labels for one logit vector.

    Used for cluster naming and track inspection (plan §16). Returns an empty
    list if the label table is unavailable rather than raising.
    """
    labels = discogs_style_labels()
    if not labels:
        return []

    v = np.asarray(logits, dtype=np.float32).reshape(-1)
    if v.size == 0:
        return []
    n = min(len(labels), v.size)
    idx = np.argsort(-v[:n])[: max(1, k)]
    return [(str(labels[int(i)]), float(v[int(i)])) for i in idx]


def warmup() -> None:
    """Run one tiny forward pass so the first real batch is not paying init cost."""
    if not _loaded:
        load_model()
    if not _loaded:
        return
    try:
        import torch

        silence = np.zeros(MAEST_SR * MAEST_SEGMENT_SECONDS, dtype=np.float32)
        wave = torch.from_numpy(silence[None, :])
        mel = _mel(wave)
        with inference_lock:
            with torch.inference_mode():
                _model(mel.to(_device), melspectrogram_input=True)
    except Exception as e:
        log.debug("MAEST warmup skipped: %s", e)
