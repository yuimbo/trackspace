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
    FACET_BANK,
    FACET_GENRE,
    AxisDirections,
    CaptionEmbeddingCache,
    offline_caption_cache,
)
from backend.embeddings.feature_encoding import camelot_xy
from backend.embeddings.mert_layers import MERT_PROBE_BLOCKS
from backend.embeddings.mood import MOOD_AXES, mood_coordinates

LAYERS = MERT_PROBE_BLOCKS
DB_LAYERS = ("mert_l22",)
MIN_SIMILARITY = 0.35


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


def read_mert_layers(path: Path, tracks):
    """Read production MERT probe layers missing from the v4 export (all-or-nothing)."""
    from backend.embeddings.versions import MERT_VERSION

    columns = ", ".join(DB_LAYERS)
    checks = " AND ".join(f"length({layer})=2048" for layer in DB_LAYERS)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = [
            db.execute(
                f"""SELECT {columns} FROM audio_features
                    WHERE fingerprint=? AND mert_version=? AND {checks}""",
                (t["fp"], MERT_VERSION),
            ).fetchone()
            for t in tracks
        ]
    if not all(rows):
        return {}
    return {
        layer.replace("mert_l", "L"): np.stack(
            [np.frombuffer(row[i], dtype=np.float16) for row in rows]
        ).astype(np.float32)
        for i, layer in enumerate(DB_LAYERS)
    }


def _unit_rows(x):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


def blend(a, b, weight_a):
    """Production-style cosine blend: unit rows scaled by sqrt(weight), concatenated."""
    weight_a = float(weight_a)
    if not 0.0 < weight_a < 1.0:
        raise ValueError("Blend weights must both be in (0, 1)")
    return np.concatenate(
        [
            _unit_rows(a) * np.sqrt(weight_a, dtype=np.float32),
            _unit_rows(b) * np.sqrt(1.0 - weight_a, dtype=np.float32),
        ],
        axis=1,
    ).astype(np.float32)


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


def facet_bank():
    return [
        (facet, text)
        for facet, texts in FACET_BANK.items()
        for text in texts
    ]


def text_matrix(texts, batch_size=64):
    """Unit caption rows via AllMusicCaps, in deterministic batches."""
    from backend.embeddings import allmusiccaps

    rows = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        vectors = allmusiccaps.generate_text_embeddings(batch)
        if vectors is None:
            return None
        rows.append(np.asarray(vectors, dtype=np.float32))
    return _unit_rows(np.vstack(rows))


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


def genre_metrics(neighbours, labels, dev, held, k=5, ndcg_k=10):
    """Held-out folder-genre retrieval among dev candidates (same centring as score)."""
    labels = np.asarray(labels, dtype=object)
    results = {}
    for name, x in neighbours.items():
        centered = x - x[dev].mean(axis=0)
        d = cdist(centered[held], centered[dev], metric="cosine")
        if not np.isfinite(d).all():
            raise ValueError(f"Invalid source: {name}")
        ranked = np.argsort(d, axis=1, kind="stable")
        precisions = []
        ndcgs = []
        for row, query in enumerate(held):
            truth = labels[query]
            candidates = labels[dev[ranked[row, :ndcg_k]]]
            rel = candidates == truth
            p = rel[:k].mean() if len(rel[:k]) else 0.0
            precisions.append(p)
            n_rel = min(ndcg_k, int((labels[dev] == truth).sum()))
            if n_rel:
                discounts = 1.0 / np.log2(np.arange(2, ndcg_k + 2))
                dcg = float((rel * discounts[: len(rel)]).sum())
                idcg = float(discounts[:n_rel].sum())
                ndcgs.append(dcg / idcg)
            else:
                ndcgs.append(0.0)
        by_label = {}
        for query, p in zip(held, precisions):
            by_label.setdefault(labels[query], []).append(p)
        results[name] = {
            "p5_micro": round(100 * float(np.mean(precisions)), 2),
            "p5_macro": round(
                100 * float(np.mean([np.mean(v) for v in by_label.values()])), 2
            ),
            "ndcg10": round(100 * float(np.mean(ndcgs)), 2),
        }
    return results


def describe_audit(sims, prompts, rows, held):
    """Audit AllMusicCaps FACET_BANK top matches at the production threshold."""
    from backend.experiments.search_eval.queries import GENRES

    top = np.argmax(sims, axis=1)
    top_sim = sims[np.arange(len(sims)), top]
    eligible = sims >= MIN_SIMILARITY
    top_counts = {}
    facet_counts = {}
    for idx in top:
        facet, text = prompts[int(idx)]
        top_counts[text] = top_counts.get(text, 0) + 1
        facet_counts[facet] = facet_counts.get(facet, 0) + 1
    genre_indices = np.array(
        [i for i, (facet, _) in enumerate(prompts) if facet == FACET_GENRE]
    )
    genre_top = genre_indices[np.argmax(sims[:, genre_indices], axis=1)]

    def short_tag(text):
        tag = text.removeprefix("an ").removeprefix("a ")
        return tag.removesuffix(" track")

    genre_hits = 0
    genre_total = 0
    for row_idx, row in enumerate(rows):
        expected = GENRES.get(row["label"], (None, None))[0]
        if expected is None:
            continue
        genre_total += 1
        if short_tag(prompts[int(genre_top[row_idx])][1]) == expected:
            genre_hits += 1
    held_set = set(int(i) for i in held)
    held_hits = sum(
        1
        for row_idx in held_set
        if GENRES.get(rows[row_idx]["label"], (None, None))[0] is not None
        and short_tag(prompts[int(genre_top[row_idx])][1])
        == GENRES[rows[row_idx]["label"]][0]
    )
    held_total = sum(
        1 for row_idx in held_set if rows[row_idx]["label"] in GENRES
    )
    ordered = sorted(top_counts.items(), key=lambda item: (-item[1], item[0]))
    return {
        "prompts": len(prompts),
        "threshold": MIN_SIMILARITY,
        "tracks_top1_ge_threshold_pct": round(
            100 * float((top_sim >= MIN_SIMILARITY).mean()), 2
        ),
        "prompt_pairs_ge_threshold_pct": round(
            100 * float(eligible.mean()), 2
        ),
        "tracks_any_ge_threshold_pct": round(
            100 * float(eligible.any(axis=1).mean()), 2
        ),
        "eligible_prompts_per_track_p50": float(np.median(eligible.sum(axis=1))),
        "top1_prompt_counts": dict(ordered[:12]),
        "top1_facet_counts": dict(
            sorted(facet_counts.items(), key=lambda item: (-item[1], item[0]))
        ),
        "top_genre_prompt_exact_tag": {
            "all": [genre_hits, genre_total],
            "heldout": [held_hits, held_total],
        },
    }


def evaluate(root: Path, db: Path, *, caption_cache: CaptionEmbeddingCache | None = None):
    tracks, layers = load_corrected(root)
    keep, (features, rhythm, clap) = read_cache(db, tracks)
    rows = [tracks[i] for i in keep]
    layers = {key: x[keep] for key, x in layers.items()}
    layers.update(read_mert_layers(db, rows))
    dev = np.array([i for i, t in enumerate(rows) if t["split"] == "dev"], dtype=int)
    held = np.array(
        [i for i, t in enumerate(rows) if t["split"] == "heldout"], dtype=int
    )
    if {rows[i]["group"] for i in held} & {rows[i]["group"] for i in dev}:
        raise ValueError("Groups overlap")
    cache = caption_cache if caption_cache is not None else offline_caption_cache()
    mood = mood_coordinates(clap, local_directions(cache))
    prompts = facet_bank()
    bank = text_matrix([text for _, text in prompts])
    descriptors = _unit_rows(clap) @ bank.T if bank is not None else None
    proxies = {
        "rhythm": rhythm[:, [0, 1, 2, 3, 4, 5, 6, 13]],
        "timbre": rhythm[:, [7, 8, 9, 10]],
        "mood": mood,
        "harmony": np.array([camelot_xy(*x[1:4]) for x in features]),
    }
    if descriptors is not None:
        proxies["descriptor"] = descriptors
    sources = dict(layers)
    sources["AllMusicCaps"] = clap
    if "L14" in layers:
        sources["L14+AllMusicCaps@70/30"] = blend(layers["L14"], clap, 0.7)
        sources["L14+AllMusicCaps@50/50"] = blend(layers["L14"], clap, 0.5)
        sources["L14+AllMusicCaps@30/70"] = blend(layers["L14"], clap, 0.3)
    if "L16" in layers:
        sources["L16+AllMusicCaps@70/30"] = blend(layers["L16"], clap, 0.7)
        sources["L16+AllMusicCaps@50/50"] = blend(layers["L16"], clap, 0.5)
        sources["L16+AllMusicCaps@30/70"] = blend(layers["L16"], clap, 0.3)
    if "L23" in layers:
        sources["L23+AllMusicCaps@70/30"] = blend(layers["L23"], clap, 0.7)
        sources["L23+AllMusicCaps@50/50"] = blend(layers["L23"], clap, 0.5)
    if "L22" in layers:
        sources["L22+AllMusicCaps@70/30"] = blend(layers["L22"], clap, 0.7)
        sources["L22+AllMusicCaps@50/50"] = blend(layers["L22"], clap, 0.5)
    labels = [row["label"] for row in rows]
    result = {
        "dev": len(dev),
        "heldout": len(held),
        "excluded_cache": len(tracks) - len(rows),
        "mood_p10_p50_p90": np.percentile(mood, [10, 50, 90], axis=0)
        .round(3)
        .tolist(),
        "mood_axis_corr": round(float(np.corrcoef(mood.T)[0, 1]), 3),
        "distance_reduction_pct_at_5": score(
            {**sources, "DSP": rhythm}, proxies, dev, held
        ),
        "genre_holdout": genre_metrics(sources, labels, dev, held),
    }
    if descriptors is not None:
        result["describe_audit"] = describe_audit(
            descriptors, prompts, rows, held
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--db", type=Path, default=Path("data/audio_features.db"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root, args.db), indent=2, allow_nan=False))
