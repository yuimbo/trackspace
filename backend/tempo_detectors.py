"""Audio-only adapters for optional beat and tempo detectors used offline."""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np

VERSION = 1
SAMPLE_RATE = 44100
DETECTORS = ("beat_this", "madmom_downbeat", "essentia_multifeature", "essentia_percival")


def tempo_from_beats(beats):
    """Report a median BPM and interval consistency for a local section."""
    times = np.asarray(beats, dtype=float)
    if times.ndim != 1 or len(times) < 5 or not np.isfinite(times).all():
        return None, None
    intervals = np.diff(times)
    if (intervals <= 0).any():
        return None, None
    period = float(np.median(intervals))
    bpm = 60. / period
    if not 35 <= bpm <= 300:
        return None, None
    consistency = float(np.mean(np.abs(intervals / period - 1) <= .05))
    return bpm, consistency


def beat_result(beats, downbeats):
    bpm, confidence = tempo_from_beats(beats)
    return dict(bpm=bpm, confidence=confidence,
                beats=np.round(beats, 4).tolist(), downbeats=np.round(downbeats, 4).tolist())


def _beat_this(checkpoint, device):
    from beat_this.inference import Audio2Beats
    if checkpoint is None or not Path(checkpoint).is_file():
        raise ValueError("Beat This! requires a local checkpoint (--beat-this-checkpoint)")
    infer = Audio2Beats(checkpoint_path=str(checkpoint), device=device)
    return lambda audio: beat_result(*infer(audio, SAMPLE_RATE))


def _madmom():
    from backend.embeddings.madmom_tempo import _apply_madmom_runtime_shims
    _apply_madmom_runtime_shims()
    from madmom.audio.signal import Signal
    from madmom.features.downbeats import DBNDownBeatTrackingProcessor, RNNDownBeatProcessor
    from madmom.ml.nn import NeuralNetworkEnsemble

    # Use one downbeat model for the offline library benchmark. Its
    # activations carry different information from the cached beat-only model.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"dtype\(\): align should be passed.*")
        infer = RNNDownBeatProcessor()
    infer[1] = NeuralNetworkEnsemble([infer[1][0][0]])
    decode = DBNDownBeatTrackingProcessor(beats_per_bar=[3, 4], fps=100)

    def decode_results(process, inputs):
        # madmom 0.16 converts (path array, score) pairs with np.asarray.
        # Explicit object rows keep this valid on current NumPy.
        for path, score in map(process, inputs):
            row = np.empty(2, dtype=object)
            row[0], row[1] = path, score
            yield row

    decode.map = decode_results

    def estimate(audio):
        activations = infer(Signal(audio, sample_rate=SAMPLE_RATE))
        grid = decode(activations)
        return beat_result(grid[:, 0], grid[grid[:, 1] == 1, 0])

    return estimate


def _essentia(multifeature):
    from essentia import log, standard
    log.infoActive = False
    if multifeature:
        estimate = standard.RhythmExtractor2013(method="multifeature", minTempo=45, maxTempo=220)

        def infer(audio):
            bpm, beats, confidence, estimates, _ = estimate(audio)
            return dict(bpm=float(bpm), confidence=float(confidence),
                        beats=np.round(beats, 4).tolist(),
                        candidates=np.asarray(estimates, dtype=float).tolist())

        return infer
    def infer(audio):
        # This algorithm retains streaming state between calls in some
        # Essentia builds, including the native macOS wheel.
        estimate = standard.PercivalBpmEstimator(
            sampleRate=SAMPLE_RATE, hopSize=512, frameSizeOSS=512, hopSizeOSS=64,
            minBPM=50, maxBPM=210,
        )
        return dict(bpm=float(estimate(audio)))

    return infer


def build(detector, *, checkpoint=None, device="cpu"):
    if detector == "beat_this":
        return _beat_this(checkpoint, device)
    if detector == "madmom_downbeat":
        return _madmom()
    if detector in ("essentia_multifeature", "essentia_percival"):
        return _essentia(detector == "essentia_multifeature")
    raise ValueError(f"Unknown detector {detector!r}")
