"""AllMusicCaps (``mtg-upf/allmusiccaps_all_layers``) — production audio + text encoder.

Replaces LAION CLAP as Trackspace's semantic audio-text source. The model is a
non-commercial (CC BY-NC-SA 4.0) OMAR-RQ audio encoder + all-layer weighted
projection with a frozen MPNet text tower. Audio is 24 kHz / 10 s segments; the
text and audio embeddings share one 512-D space.

The persisted cache source key stays ``clap`` (its columns are ``clap_embedding``,
``clap_segments``, ``clap_segment_pos``) for schema compatibility, but its version
is bumped so old CLAP rows are purged and regenerated with AllMusicCaps. The old
``backend.embeddings.clap`` module remains only as the offline evaluation baseline.

All accelerator dispatch shares ``inference_lock`` with MAEST, MERT and layout.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Callable

import numpy as np

from .audio_decode import load_resilient_audio_segments_with_positions
from .chunked_inference import iter_decoded_chunks, run_chunks_with_split_retry
from .versions import EMBEDDING_VERSION

log = logging.getLogger(__name__)

ALLMUSIC_MODEL_ID = "mtg-upf/allmusiccaps_all_layers"
#: Pinned official model-card revision (never a branch).
ALLMUSIC_REVISION = "57d0a28c37cffd715ce2419f9768eb496d702b7e"
ALLMUSIC_SR = 24000
SEGMENT_SECONDS = 10
NUM_SEGMENTS = 3
EMBEDDING_DIM = 512
#: Persisted source key/columns retained for cache-schema compatibility. The
#: model identity is carried by EMBEDDING_VERSION.
CACHE_SOURCE = "clap"

#: Bump whenever the model checkpoint, segment strategy, pooling or storage
#: changes. v6: first AllMusicCaps production source (CLAP was v5).


def text_checkpoint_identity() -> str:
    """Identity of the text tower that produces caption/query vectors.

    Used by ``clap_describe.CaptionEmbeddingCache`` to key cached caption vectors:
    a different checkpoint/revision or embedding version must never reuse rows
    produced by the previous text tower.
    """
    return (
        f"{ALLMUSIC_MODEL_ID}@{ALLMUSIC_REVISION}"
        f":text-v{EMBEDDING_VERSION}"
    )


_model = None
_device = "cpu"
_model_lock = threading.Lock()
#: Small bounded memo for text queries: the same prompts/tags recur on every
#: search and semantic-weighting pass. Keyed on model identity + exact text list;
#: values hold the model ref so its id cannot be recycled under a live entry.
_TEXT_EMBED_CACHE_MAX = 128
_text_embed_cache: OrderedDict[
    tuple[int, tuple[str, ...]], tuple[object, np.ndarray]
] = OrderedDict()
_text_embed_lock = threading.Lock()
#: Shared process-wide accelerator lock (also imported by MAEST/MERT/layout).
inference_lock = threading.Lock()
_loaded = False
_load_failed: str | None = None


def is_model_ready() -> bool:
    return _loaded


def load_error() -> str | None:
    """Reason AllMusicCaps is unavailable, or ``None`` if it loaded (or untried)."""
    return _load_failed


def _as_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _unit_rows(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32)


def load_model() -> None:
    """Load AllMusicCaps into GPU/CPU memory (never raises)."""
    global _model, _device, _loaded, _load_failed
    if _loaded:
        return
    with _model_lock:
        if _loaded:
            return
        try:
            import torch
            from amclap import get_model
            from huggingface_hub import hf_hub_download

            _device = _as_device()
            log.info(
                "Loading AllMusicCaps %s @ %s (%s) …",
                ALLMUSIC_MODEL_ID,
                ALLMUSIC_REVISION[:12],
                _device,
            )
            try:
                cfg = hf_hub_download(
                    ALLMUSIC_MODEL_ID, "config.gin", revision=ALLMUSIC_REVISION,
                    local_files_only=True,
                )
                hf_hub_download(
                    ALLMUSIC_MODEL_ID, "model.ckpt", revision=ALLMUSIC_REVISION,
                    local_files_only=True,
                )
            except Exception:
                # Match the legacy CLAP loader: cached first, then network.
                cfg = hf_hub_download(
                    ALLMUSIC_MODEL_ID, "config.gin", revision=ALLMUSIC_REVISION
                )
                hf_hub_download(
                    ALLMUSIC_MODEL_ID, "model.ckpt", revision=ALLMUSIC_REVISION
                )
            # The fresh model is not shared yet (``_model`` is assigned below
            # under ``_model_lock``), so construction/dispatch need not hold the
            # shared inference lock while another model stage is forwarding.
            model = get_model(config_file=cfg, device=_device)
            model.eval()
            _model = model
            _loaded = True
            _load_failed = None
            # Drop memo entries that hold the previous model object on reload.
            with _text_embed_lock:
                _text_embed_cache.clear()
            log.info("AllMusicCaps model loaded (device=%s).", _device)
        except Exception as e:
            _load_failed = f"{type(e).__name__}: {e}"
            log.exception("AllMusicCaps model load failed")


def _load_audio_segments(
    path: str,
) -> tuple[list[np.ndarray], list[float], str | None]:
    """Decode three fixed 10 s, 24 kHz excerpts for AllMusicCaps."""
    try:
        segments, positions, warn = load_resilient_audio_segments_with_positions(
            path, sr=ALLMUSIC_SR, segment_seconds=SEGMENT_SECONDS,
        )
    except Exception as e:
        log.warning("Failed to load audio %s: %s", path, e)
        return [], [], None
    fixed = ALLMUSIC_SR * SEGMENT_SECONDS
    out: list[np.ndarray] = []
    out_pos: list[float] = []
    for seg, pos in zip(segments, positions):
        arr = np.asarray(seg, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            continue
        if arr.size < fixed:
            arr = np.pad(arr, (0, fixed - arr.size))
        elif arr.size > fixed:
            arr = arr[:fixed]
        out.append(arr)
        out_pos.append(float(pos))
    return out, out_pos, warn


def analyze_batch(
    paths: list[str],
    *,
    on_decode_warning: Callable[[str, str], None] | None = None,
    max_batch: int = 12,
) -> dict[str, np.ndarray | None]:
    """Mean-pooled AllMusicCaps embedding per track."""
    detailed = analyze_batch_segments(
        paths, on_decode_warning=on_decode_warning, max_batch=max_batch,
    )
    out: dict[str, np.ndarray | None] = {}
    for p, entry in detailed.items():
        out[p] = None if entry is None else np.mean(entry[0], axis=0).astype(np.float32)
    return out


def analyze_batch_segments(
    paths: list[str],
    *,
    on_decode_warning: Callable[[str, str], None] | None = None,
    max_batch: int = 12,
) -> dict[str, tuple[np.ndarray, np.ndarray] | None]:
    """Embed tracks, returning per-segment unit vectors and centre fractions."""
    results: dict[str, tuple[np.ndarray, np.ndarray] | None] = {p: None for p in paths}
    if not paths:
        return results
    if not _loaded:
        load_model()
    if not _loaded:
        return results

    import torch

    def _decode_track(path: str) -> tuple[list[tuple[np.ndarray, float]], str | None]:
        segments, positions, warn = _load_audio_segments(path)
        items = [
            (seg, float(pos))
            for seg, pos in zip(segments[:NUM_SEGMENTS], positions[:NUM_SEGMENTS])
        ]
        return items, warn

    per_track: dict[str, tuple[list[np.ndarray], list[float]]] = {
        p: ([], []) for p in paths
    }
    model = _model
    if model is None:
        return results

    def _run_chunk(chunk: list[tuple[str, tuple[np.ndarray, float]]]):
        inputs = torch.from_numpy(
            np.stack([entry[0] for _, entry in chunk], axis=0)
        ).to(_device)
        with inference_lock:
            with torch.inference_mode():
                outputs = model.forward_audio(inputs)
            emb = outputs.detach().cpu().float().numpy()
        if emb.shape != (len(chunk), EMBEDDING_DIM):
            raise ValueError(
                f"unexpected AllMusicCaps audio output {emb.shape} for {len(chunk)} segments"
            )
        return _unit_rows(emb)

    def _on_error(
        chunk: list[tuple[str, tuple[np.ndarray, float]]], exc: Exception
    ) -> None:
        log.warning(
            "AllMusicCaps batch inference failed (%d segments): %s", len(chunk), exc
        )

    for chunk in iter_decoded_chunks(
        paths,
        _decode_track,
        max_batch=max_batch,
        on_warning=on_decode_warning,
    ):
        for sub_chunk, emb in run_chunks_with_split_retry(
            chunk,
            _run_chunk,
            max_batch=len(chunk),
            on_error=_on_error,
        ):
            for i, (p, (_seg, pos)) in enumerate(sub_chunk):
                per_track[p][0].append(emb[i])
                per_track[p][1].append(pos)

    for p in paths:
        seg_embs, seg_positions = per_track.get(p) or ([], [])
        if seg_embs:
            results[p] = (
                np.asarray(seg_embs, dtype=np.float32),
                np.asarray(seg_positions, dtype=np.float32),
            )
    return results


def generate_text_embeddings(texts: list[str]) -> np.ndarray | None:
    """Encode text queries with AllMusicCaps' MPNet text tower (unit rows)."""
    if not _loaded or not texts:
        return None
    model = _model
    if model is None:
        return None
    key = (id(model), tuple(texts))
    with _text_embed_lock:
        cached = _text_embed_cache.get(key)
        if cached is not None:
            _text_embed_cache.move_to_end(key)
            return cached[1].copy()
    try:
        import torch

        with inference_lock:
            with torch.inference_mode():
                outputs = model.forward_text(list(texts))
            tensor = outputs.detach().cpu().float().numpy()
        mat = np.asarray(tensor, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[0] != len(texts) or mat.shape[1] != EMBEDDING_DIM:
            log.warning(
                "AllMusicCaps text encoder returned %s for %d texts", mat.shape, len(texts)
            )
            return None
        units = _unit_rows(mat)
        with _text_embed_lock:
            _text_embed_cache[key] = (model, units)
            _text_embed_cache.move_to_end(key)
            while len(_text_embed_cache) > _TEXT_EMBED_CACHE_MAX:
                _text_embed_cache.popitem(last=False)
        return units.copy()
    except Exception as e:
        log.warning("AllMusicCaps text embedding failed: %s", e)
        return None


def generate_embedding(
    path: str,
    *,
    on_decode_warning: Callable[[str], None] | None = None,
) -> np.ndarray | None:
    """Mean-pooled multi-segment AllMusicCaps embedding, or None on failure."""

    def _warn(_p: str, message: str) -> None:
        on_decode_warning(message)

    results = analyze_batch(
        [path], on_decode_warning=_warn if on_decode_warning else None
    )
    return results.get(path)



