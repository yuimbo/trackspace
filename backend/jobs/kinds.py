"""Canonical job-kind names for the analysis pipeline.

Kept in a leaf module so enqueuers, workers, and HTTP routes all agree on the
same strings without importing each other.

Pipeline order (each stage's output feeds the next):

    ingest    → transcode uploaded lossless audio to 320k CBR MP3 (CPU, parallel)
    scan      → ID3 metadata + Chromaprint fingerprint (cheap, CPU, parallel)
    features  → classical DSP / rhythm descriptors (CPU, librosa + madmom)
    structure → intro/drop/break timestamps (CPU, whole-track loudness envelope)
    tempo     → beat-grid pulse evidence, opt-in experimental (CPU, tempo_grid)
    maest     → MAEST embedding + 519 genre logits (GPU, batched)
    mert      → MERT layer-19 embedding (GPU, batched, opt-in CC-BY-NC)
    clap      → AllMusicCaps audio embedding (GPU, batched; text encoder shared with layout)
    supervise → folder-supervised projection head over cached vectors (CPU, singleton)
    cluster   → kNN graph + multi-resolution Leiden (whole-library, singleton)
    layout    → warm the per-lens 2-D projections (CPU/GPU, singleton per lens)
"""

from __future__ import annotations

KIND_INGEST = "ingest"
KIND_SCAN = "scan"
KIND_FEATURES = "features"
KIND_STRUCTURE = "structure"
KIND_TEMPO = "tempo"
KIND_MAEST = "maest"
KIND_MERT = "mert"
KIND_CLAP = "clap"
KIND_SUPERVISED = "supervise"
KIND_CLUSTER = "cluster"
KIND_LAYOUT = "layout"

#: Ordered by pipeline position — status UIs render them in this order.
JOB_KINDS: tuple[str, ...] = (
    KIND_INGEST,
    KIND_SCAN,
    KIND_FEATURES,
    KIND_STRUCTURE,
    KIND_TEMPO,
    KIND_MAEST,
    KIND_MERT,
    KIND_CLAP,
    KIND_SUPERVISED,
    KIND_CLUSTER,
    KIND_LAYOUT,
)

_LABELS: dict[str, str] = {
    KIND_INGEST: "Import / transcode",
    KIND_SCAN: "Library scan",
    KIND_FEATURES: "Audio features",
    KIND_STRUCTURE: "Track structure",
    KIND_TEMPO: "Tempo evidence",
    KIND_MAEST: "MAEST analysis",
    KIND_MERT: "MERT analysis",
    KIND_CLAP: "AllMusicCaps analysis",
    KIND_SUPERVISED: "Folder supervision",
    KIND_CLUSTER: "Clustering",
    KIND_LAYOUT: "View layouts",
}


def kind_label(kind: str) -> str:
    """Human-readable name for a job kind."""
    return _LABELS.get(kind, kind)
