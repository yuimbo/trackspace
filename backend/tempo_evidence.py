"""Versioned per-track grid pulse evidence from :mod:`backend.tempo_grid`.

The offline tempo benchmarks export whole-library JSON snapshots. This module
owns a compact float32 blob (stored as a versioned FeatureCache source) so the
analysis pipeline can fill the same evidence for new or changed files without
rerunning a whole-library benchmark.

The blob layout is header + descriptors + candidate triples. ``encode(None)``
writes a non-empty abstain marker (short/silent audio): it is stored so the job
does not recompute the track forever, while readers treat it as absent evidence.
An empty/missing cache blob is always absent.
"""

from __future__ import annotations

import math

import numpy as np

#: FeatureCache source name for the cached grid evidence.
SOURCE = "tempo_grid"

#: Cache/evidence format version. Bump when the blob layout, extraction
#: configuration, or ``tempo_grid.VERSION`` semantics change.
VERSION = 1

#: Extraction settings matching the offline tempo-grid benchmark defaults.
WINDOW = 32.0
POSITIONS = (0.25, 0.55, 0.8)

_HEADER_LEN = 7
_STATUS, _N_CANDIDATES, _N_DESCRIPTORS, _BPM, _CONFIDENCE, _STABILITY, _SEGMENTS = range(7)
_ABSTAIN = np.array([0, 0, 0, math.nan, 0, 0, 0], dtype=np.float32)


def _number(value: object) -> float:
    return float(value) if type(value) in (float, int) and math.isfinite(value) else math.nan


def encode(result: dict | None) -> np.ndarray:
    """Serialise one :func:`tempo_grid.analyse` result to a float32 blob.

    ``None`` (no usable audio/grid) encodes as a non-empty abstain record so the
    job's presence check treats the track as analysed. Readers decode it as
    absent evidence.
    """
    if result is None:
        return _ABSTAIN.copy()
    descriptors = [float(v) for v in result.get("descriptors") or []]
    candidates = [
        row for row in result.get("candidates") or []
        if isinstance(row, dict)
    ]
    values = [
        1.0,
        float(len(candidates)),
        float(len(descriptors)),
        _number(result.get("bpm")),
        _number(result.get("confidence")),
        _number(result.get("stability")),
        _number(result.get("segments")),
        *descriptors,
    ]
    for row in candidates:
        values.extend(
            (
                _number(row.get("bpm")),
                _number(row.get("score")),
                _number(row.get("stability")),
            )
        )
    return np.asarray(values, dtype=np.float32)


def decode(blob: np.ndarray | None) -> dict | None:
    """Decode a cached blob back to a tempo-grid-shaped dict, or ``None``.

    Empty, malformed, and abstain records all read as absent evidence.
    """
    if blob is None:
        return None
    arr = np.asarray(blob, dtype=np.float32).reshape(-1)
    if arr.size < _HEADER_LEN or not math.isfinite(float(arr[_STATUS])):
        return None
    if float(arr[_STATUS]) < 0.5:
        return None
    n_candidates = int(round(float(arr[_N_CANDIDATES])))
    n_descriptors = int(round(float(arr[_N_DESCRIPTORS])))
    if n_candidates < 0 or n_descriptors < 0:
        return None
    if arr.size != _HEADER_LEN + n_descriptors + 3 * n_candidates:
        return None
    bpm = float(arr[_BPM])
    candidates = []
    offset = _HEADER_LEN + n_descriptors
    for i in range(n_candidates):
        base = offset + 3 * i
        candidates.append({
            "bpm": float(arr[base]),
            "score": float(arr[base + 1]),
            "stability": float(arr[base + 2]),
        })
    segments = float(arr[_SEGMENTS])
    return {
        "bpm": bpm if math.isfinite(bpm) else None,
        "confidence": float(arr[_CONFIDENCE]),
        "stability": float(arr[_STABILITY]),
        "segments": int(round(segments)) if math.isfinite(segments) else 0,
        "descriptors": [float(v) for v in arr[_HEADER_LEN:_HEADER_LEN + n_descriptors]],
        "candidates": candidates,
    }


def compute(path: str) -> dict | None:
    """Analyse one file with the same extraction settings as the benchmark."""
    from backend import tempo_grid

    return tempo_grid.analyse(path, window=WINDOW, positions=POSITIONS)


def read_evidence(
    cache: object,
    fingerprints,
    *,
    version: int = VERSION,
) -> dict[str, dict]:
    """Decode current-version evidence for *fingerprints*; absent rows are omitted."""
    fps = list(fingerprints)
    if not fps:
        return {}
    rows = cache.get_all(SOURCE, fps, version=version)
    out: dict[str, dict] = {}
    for fingerprint, blob in rows.items():
        decoded = decode(blob)
        if decoded is not None:
            out[fingerprint] = decoded
    return out
