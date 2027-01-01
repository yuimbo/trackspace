"""Read-only check of corrected MERT neighbourhoods against musical proxies.

Run with ``python -m backend.experiments.musical_lenses data/genre-space/rotary-v4``
using the local AllMusicCaps snapshot. Results are descriptor agreement, not human labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from backend.embeddings.clap_describe import (
    AxisDirections,
    CaptionEmbeddingCache,
    offline_caption_cache,
)
from backend.embeddings.feature_encoding import camelot_xy
from backend.embeddings.mert_layers import MERT_PROBE_BLOCKS
from backend.embeddings.mood import MOOD_AXES, mood_coordinates

LAYERS = MERT_PROBE_BLOCKS


def load_corrected(root: Path):
    cohort = json.loads((root / "cohort.json").read_text())
    meta = json.loads((root / "vectors/mert.json").read_text())
    if meta["checkpoint"].get("rotary") != "rebuilt_from_config_v1":
        raise ValueError("Requires corrected rotary extraction")
    if meta["manifest_dataset_id"] != cohort["dataset_id"]:
        raise ValueError("Wrong cohort")
    file = root / "vectors/mert.npz"
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != meta["artifact"]["sha256"]:
            raise ValueError("Artifact digest mismatch")
    with np.load(file, allow_pickle=False) as data:
        tracks = {t["fp"]: t for t in cohort["tracks"]}
        ordered = [tracks[fp] for fp in data["fingerprints"]]
        layers = {f"L{i}": data[f"mert_l{i}"] for i in LAYERS}
    return ordered, layers


def read_cache(path: Path, tracks):
    from backend.embeddings.allmusiccaps import EMBEDDING_VERSION
    from backend.embeddings.librosa_audio_features import FEATURES_VERSION
    from backend.embeddings.rhythm_features import RHYTHM_VERSION

    # Read the same row intersection for every layer. Never instantiate a
    # migrating FeatureCache or start backfill from an offline experiment.
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = [
            db.execute(
                """SELECT features, rhythm, clap_embedding FROM audio_features
                   WHERE fingerprint=? AND features_version=? AND rhythm_version=?
                   AND version=? AND length(features)=24 AND length(rhythm)=56
                   AND length(clap_embedding)=1024""",
                (t["fp"], FEATURES_VERSION, RHYTHM_VERSION, EMBEDDING_VERSION),
            ).fetchone()
            for t in tracks
        ]
    keep = [i for i, row in enumerate(rows) if row]
    if not keep:
        raise ValueError("No matching current feature rows")
    matrices = [
        np.stack([np.frombuffer(rows[i][col], dtype=dtype) for i in keep]).astype(
            np.float32
        )
        for col, dtype in enumerate((np.float32, np.float32, np.float16))
    ]
    return keep, matrices


def local_directions(caption_cache: CaptionEmbeddingCache | None = None):
    # One batched text forward. The model is already staged in the HF cache.
    from backend.embeddings import allmusiccaps

    allmusiccaps.load_model()
    if not allmusiccaps.is_model_ready():
        raise RuntimeError(allmusiccaps.load_error() or "AllMusicCaps model unavailable")
    return AxisDirections(
        MOOD_AXES,
        caption_cache=(
            caption_cache
            if caption_cache is not None
            else offline_caption_cache()
        ),
    ).directions(allmusiccaps.generate_text_embeddings)


def score(neighbours, proxies, dev, held, k=5):
    """Mean distance reduction from random dev candidates to k nearest dev tracks."""
    if len(dev) < k or not len(held):
        raise ValueError("Too few tracks")
    distances = {}
    for name, x in proxies.items():
        scale = np.maximum(x[dev].std(axis=0), 1e-8)
        d = cdist(x[held] / scale, x[dev] / scale)
        if not np.isfinite(d).all() or d.mean() <= 0:
            raise ValueError(f"Invalid target: {name}")
        distances[name] = d
    results = {}
    for name, x in neighbours.items():
        x = x - x[dev].mean(axis=0)
        d = cdist(x[held], x[dev], metric="cosine")
        if not np.isfinite(d).all():
            raise ValueError(f"Invalid source: {name}")
        nearest = np.argsort(d, axis=1, kind="stable")[:, :k]
        results[name] = {
            label: round(
                100
                * (
                    1
                    - np.take_along_axis(target, nearest, axis=1).mean()
                    / target.mean()
                ),
                2,
            )
            for label, target in distances.items()
        }
    return results


def evaluate(root: Path, db: Path, *, caption_cache: CaptionEmbeddingCache | None = None):
    tracks, layers = load_corrected(root)
    keep, (features, rhythm, clap) = read_cache(db, tracks)
    rows = [tracks[i] for i in keep]
    dev = np.array([i for i, t in enumerate(rows) if t["split"] == "dev"], dtype=int)
    held = np.array(
        [i for i, t in enumerate(rows) if t["split"] == "heldout"], dtype=int
    )
    if {rows[i]["group"] for i in held} & {rows[i]["group"] for i in dev}:
        raise ValueError("Groups overlap")
    mood = mood_coordinates(clap, local_directions(caption_cache))
    proxies = {
        "rhythm": rhythm[:, [0, 1, 2, 3, 4, 5, 6, 13]],
        "timbre": rhythm[:, [7, 8, 9, 10]],
        "mood": mood,
        "harmony": np.array([camelot_xy(*x[1:4]) for x in features]),
    }
    sources = {key: x[keep] for key, x in layers.items()}
    return {
        "dev": len(dev),
        "heldout": len(held),
        "excluded_cache": len(tracks) - len(rows),
        "mood_p10_p50_p90": np.percentile(mood, [10, 50, 90], axis=0)
        .round(3)
        .tolist(),
        "mood_axis_corr": round(float(np.corrcoef(mood.T)[0, 1]), 3),
        "distance_reduction_pct_at_5": score(
            {**sources, "AllMusicCaps": clap, "DSP": rhythm}, proxies, dev, held
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--db", type=Path, default=Path("data/audio_features.db"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root, args.db), indent=2, allow_nan=False))
