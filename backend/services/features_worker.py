"""Child-process entry point for the CPU-bound ``features`` stage.

The stage is independent per track, but it cannot be parallelised across *threads*:
madmom's BLSTM forward pass is GIL-bound, so several features threads do not run
in parallel and actively convoy (measured on one track: 0.8 s at 1 thread, 2.5 s at
2, 10.5 s at 4). The stage is parallelised across **processes** instead, which
scales near-linearly.

This module is deliberately import-light: a spawned child imports it (and only it) to
reach the two feature extractors, without pulling in torch or the embeddings
package's layout / projection stack. ``warm()`` is the pool initializer, so each
child builds its madmom processors once rather than on its first track.
"""

from __future__ import annotations

import logging
import os
from typing import Any

log = logging.getLogger(__name__)

#: Native thread env vars pinned to 1 in every spawned features child. Without
#: this each child's numpy/OpenBLAS/MKL/VecLib/madmom imports spawn a full set of
#: native threads, so N processes oversubscribe the CPU by N×. Must be applied
#: before numpy/librosa/madmom are imported in the child (see ``warm``).
_NATIVE_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def compute_track_features_with_modules(
    abs_path: str,
    *,
    audio_mod: Any,
    rhythm_mod: Any,
) -> dict[str, Any]:
    """Decode the 30 s excerpt once and feed both feature extractors.

    The 6-D audio features need a 20 s window while rhythm uses 30 s; cropping
    the central 20 s from the already-decoded rhythm excerpt avoids a second
    decode per track. Callers fall back to the per-module batch helpers when
    either module lacks the shared-decode hooks (e.g. test fakes).
    """
    out: dict[str, Any] = {
        "features": None,
        "rhythm": None,
        "warnings": {},
        "error": None,
    }
    try:
        audio, sr, warn, meta_dur = rhythm_mod.load_rhythm_audio_excerpt_with_meta(
            abs_path
        )
        if audio is None or sr is None or len(audio) == 0:
            if warn:
                out["warnings"][abs_path] = warn
            return out
        if warn:
            out["warnings"][abs_path] = warn
        feature_audio = audio
        short_max = audio_mod._FEATURE_EXCERPT_SECONDS * 1.25
        if meta_dur is not None and meta_dur > short_max:
            max_len = int(round(audio_mod._FEATURE_EXCERPT_SECONDS * sr))
            if audio.shape[0] > max_len:
                start = (audio.shape[0] - max_len) // 2
                feature_audio = audio[start : start + max_len]
        out["features"] = audio_mod.extract_audio_features_from_audio(
            feature_audio, int(sr)
        )
        out["rhythm"] = rhythm_mod.extract_rhythm_features_from_audio(audio, int(sr))
    except Exception as e:  # noqa: BLE001 — reported per job, never raised
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def compute_track_features(
    abs_path: str,
    *,
    want_features: bool,
    want_rhythm: bool,
) -> dict[str, Any]:
    """Decode and compute the requested blocks for one track.

    Runs in a pool child (or in-process when the pool is disabled). Returns plain
    numpy arrays so the parent owns both the cache write and the decode-warning
    relay; a failure is reported in ``error`` rather than raised, so one bad track
    cannot take down a batch.
    """
    out: dict[str, Any] = {
        "features": None,
        "rhythm": None,
        "warnings": {},
        "error": None,
    }
    try:
        if want_features and want_rhythm:
            from backend.embeddings import librosa_audio_features, rhythm_features

            if hasattr(rhythm_features, "load_rhythm_audio_excerpt_with_meta") and hasattr(
                librosa_audio_features, "extract_audio_features_from_audio"
            ):
                return compute_track_features_with_modules(
                    abs_path,
                    audio_mod=librosa_audio_features,
                    rhythm_mod=rhythm_features,
                )
        if want_features:
            from backend.embeddings import librosa_audio_features

            warns: dict[str, str] = {}
            out["features"] = librosa_audio_features.generate_audio_features_batch(
                [abs_path], decode_warnings=warns
            ).get(abs_path)
            out["warnings"].update(warns)
        if want_rhythm:
            from backend.embeddings import rhythm_features

            warns = {}
            out["rhythm"] = rhythm_features.generate_rhythm_features_batch(
                [abs_path], decode_warnings=warns
            ).get(abs_path)
            out["warnings"].update(warns)
    except Exception as e:  # noqa: BLE001 — reported per job, never raised
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def warm() -> None:
    """Pool initializer: build this child's decoders and madmom processors once."""
    # Set thread limits before anything pulls in numpy/BLAS/madmom. The child is
    # spawned, so it inherits the parent env; overwrite rather than setdefault so
    # an inherited host value cannot reintroduce oversubscription.
    for name in _NATIVE_THREAD_ENV:
        os.environ[name] = "1"

    from backend.runtime_logging import configure_runtime_logging

    configure_runtime_logging()
    try:
        from backend.embeddings import librosa_audio_features, rhythm_features

        librosa_audio_features.warmup_audio_features()
        rhythm_features.warmup_rhythm_features()
    except Exception:
        log.debug("features worker warmup skipped", exc_info=True)
