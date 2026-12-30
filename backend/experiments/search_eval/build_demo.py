"""Build the local demo payload from aligned evaluation vectors.

Writes one JSON file containing the leaderboard, per-query top-five rankings for
the four encoders, the steering report and precomputed steered top-five examples.
The demo server strips track paths before sending the payload to the browser.
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

from . import steering
from .queries import AXES, GENRES, MEASURED, prompts
from .score import (
    FUSIONS, GROUPS, MODELS, compare, fuse, load_scores, paired_delta,
    summarize, unit,
)

MODEL_META = [
    dict(id="clap", name="CLAP", full="LAION larger_clap_music_and_speech",
         license="check upstream", color="#8f9bb3",
         revision="195c3a3e68faebb3e2088b9a79e79b43ddbda76b",
         role="Legacy baseline (replaced in production)"),
    dict(id="allmusic", name="AllMusicCaps", full="mtg-upf/allmusiccaps_all_layers",
         license="CC BY-NC-SA 4.0", color="#4ade80",
         revision="57d0a28c37cffd715ce2419f9768eb496d702b7e",
         role="Production model (v6)"),
    dict(id="figma", name="FIGMA", full="nishitanand/FIGMA",
         license="CC BY-NC 4.0", color="#fbbf24",
         revision="ed03b15ada20dc77f7b75d338176bec8b0f42b0a",
         role="Fine-grained candidate"),
    dict(id="muq", name="MuQ-MuLan", full="OpenMuQ/MuQ-MuLan-large",
         license="CC BY-NC 4.0", color="#a78bfa",
         revision="2e01c796b71dca71b45251384c04cd7b237c9020",
         role="Existing music-text candidate"),
]
MODEL_ORDER = [m["id"] for m in MODEL_META]
PROMPT_BANK = prompts()
PROMPT_IX = {p: i for i, p in enumerate(PROMPT_BANK)}
STEER_ALPHAS = (-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0)


def _hit(idx, seg, rank, score, grade, records):
    rec = records[int(idx)]
    return dict(fp=rec["fp"], rank=int(rank), score=round(float(score), 4),
                section=round(float(rec["positions"][int(seg)]), 3),
                grade=int(grade))


def _top_hits(query_vec, audio, records, genre, k=5):
    q = unit(np.asarray(query_vec, dtype=np.float32))
    n = audio.shape[0]
    flat = audio.reshape(-1, audio.shape[-1])
    values = (q @ flat.T).reshape(n, audio.shape[1])
    best = values.argmax(axis=1)
    scores = values[np.arange(n), best]
    order = np.argsort(-scores, kind="stable")[:k]
    return [_hit(i, best[i], rank, scores[i],
                 1 if records[int(i)]["label"] == genre else 0, records)
            for rank, i in enumerate(order, 1)]


def _comparisons(results):
    specs = {
        "allmusic_vs_clap": ("allmusic", "clap"),
        "allmusic_vs_figma": ("allmusic", "figma"),
        "allmusic_vs_muq": ("allmusic", "muq"),
        "allmusic_figma_fusion_vs_allmusic": ("allmusic+figma", "allmusic"),
    }
    return {
        name: {group: paired_delta(results[a], results[b], group)
               for group in GROUPS}
        for name, (a, b) in specs.items()
    }


def build(folder, cohort, steering_model="allmusic"):
    records = json.loads((folder / "manifest.json").read_text())["records"]
    cohort_tracks = json.loads(Path(cohort).read_text())["tracks"]
    by_fp = {t["fp"]: t for t in cohort_tracks}
    tracks = {}
    for rec in records:
        source = by_fp[rec["fp"]]
        path = Path(source["path"])
        tracks[rec["fp"]] = dict(
            path=str(path), title=path.stem, label=rec["label"],
            duration=round(float(source.get("duration_seconds", 0)), 1),
            bpm=round(float(rec["bpm"]), 1),
        )

    raw = {name: load_scores(folder, records, name) for name in MODELS}
    tables = dict(raw)
    for label, parts in FUSIONS.items():
        tables[label] = fuse(raw, parts)
    results = compare(records, tables)
    summary = {name: summarize(rows) for name, rows in results.items()}

    cost = {}
    for name in MODELS:
        stats = json.loads(str(np.load(folder / f"{name}.npz")["stats"]))
        cost[name] = dict(
            load_seconds=round(stats["load_seconds"], 2),
            text_median_ms=round(stats["warm_ms"][0], 1),
            audio_seconds=(round(stats["audio_seconds"], 1)
                           if "audio_seconds" in stats else None),
            peak_rss_gb=round(stats["peak_rss_bytes"] / 1e9, 2),
        )

    queries = []
    for qi, row in enumerate(results[MODELS[0]]):
        prompt_index = PROMPT_IX[row["query"]]
        group = row["kind"] if row["kind"] in ("short", "descriptive") else "compound"
        entry = dict(kind=group,
                     axis=row["kind"] if group == "compound" else None,
                     label=row["label"], text=row["query"], metrics={}, hits={})
        for name in MODELS:
            model_row = results[name][qi]
            entry["metrics"][name] = [round(float(v), 4) for v in model_row["metrics"]]
            entry["hits"][name] = [
                _hit(idx, seg, rank, tables[name][prompt_index, idx, seg], grade, records)
                for rank, (idx, seg, grade) in enumerate(model_row["hits"][:5], 1)
            ]
        queries.append(entry)

    with np.load(folder / f"{steering_model}.npz", allow_pickle=False) as data:
        if data["queries"].tolist() != PROMPT_BANK:
            raise ValueError("different query manifest")
        audio, text = unit(data["audio"]), unit(data["text"])
    steering_report = steering.evaluate(
        folder, steering_model, alphas=(0.25, 0.5, 1.0, 2.0), seed_stride=5
    )
    directions = {axis: steering.axis_direction(text, PROMPT_BANK, axis) for axis in AXES}
    bases = [dict(genre=genre, text=tag) for genre, (tag, _desc) in GENRES.items()]
    rankings = {}
    for gi, (genre, (tag, _desc)) in enumerate(GENRES.items()):
        qvec = text[PROMPT_IX[tag]]
        for axis, direction in directions.items():
            for alpha in STEER_ALPHAS:
                q = steering.steer(qvec, direction, alpha)
                rankings[f"{gi}|{axis}|{alpha:g}"] = _top_hits(
                    q, audio, records, genre
                )

    return dict(
        meta=dict(
            generated_at=date.today().isoformat(),
            cohort_tracks=len(records), source_cohort=len(cohort_tracks),
            excluded=len(cohort_tracks) - len(records), segments=3,
            scored_query_count=len(queries), prompt_count=len(PROMPT_BANK),
            models=MODEL_META, model_order=MODEL_ORDER,
            groups={"short": "Short tags", "descriptive": "Descriptive",
                    "compound": "Compound", "all": "All queries"},
            fusions=list(FUSIONS),
            steering=dict(
                model=steering_model, axes=[
                    dict(id=axis, label=axis.title(), neg=AXES[axis][0],
                         pos=AXES[axis][1], proxy=axis in MEASURED)
                    for axis in AXES
                ], alphas=list(STEER_ALPHAS),
            ),
            cost=cost,
        ),
        tracks=tracks,
        summary=summary,
        comparisons=_comparisons(results),
        search=dict(models=MODEL_ORDER, queries=queries),
        steering=dict(
            baseline=steering_report["baseline"],
            evaluators=steering_report["evaluators"],
            table=dict(query=steering_report["query"], seed=steering_report["seed"]),
            examples=dict(bases=bases, alphas=list(STEER_ALPHAS), rankings=rankings),
        ),
    )


def main(folder, cohort, out, steering_model):
    payload = build(folder, cohort, steering_model)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB), "
          f"{len(payload['search']['queries'])} queries, "
          f"{len(payload['steering']['examples']['rankings'])} steered variants")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="aligned vectors folder")
    parser.add_argument("--cohort", type=Path,
                        default=Path("data/genre-space/first/cohort.json"))
    parser.add_argument("--out", type=Path,
                        default=Path("data/search_eval/demo.json"))
    parser.add_argument("--steering-model", default="allmusic")
    args = parser.parse_args()
    main(**vars(args))
