"""Paired retrieval metrics. Uses folder and signal proxies, never listening labels."""
import argparse
import json
from pathlib import Path

import numpy as np

from .queries import AXES, GENRES, MEASURED, prompts

MODELS = ("clap", "allmusic", "figma", "muq")
FUSIONS = {
    "allmusic+figma": ("allmusic", "figma"),
    "clap+figma": ("clap", "figma"),
    "clap+allmusic": ("clap", "allmusic"),
    "clap+muq": ("clap", "muq"),
    "clap+allmusic+figma": ("clap", "allmusic", "figma"),
    "allfour": MODELS,
}
GROUPS = ("short", "descriptive", "compound", "all")


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("invalid vector")
    return x / norm


def standardize(x):
    return (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True).clip(min=1e-8)


def fuse(tables, names):
    """Equal-weight average of per-query z-scored segment scores."""
    shape = tables[names[0]].shape
    parts = [standardize(tables[n].reshape(len(prompts()), -1)) for n in names]
    return (sum(parts) / len(parts)).reshape(shape)


def measures(scores, grade):
    order = np.argsort(-scores, kind="stable")
    discounts = 1 / np.log2(np.arange(2, 12))
    gain = 2.0 ** grade - 1
    dcg = gain[order[:10]] @ discounts
    ideal = np.sort(gain)[::-1][:10] @ discounts
    relevant = grade == grade.max()
    return [dcg / ideal, relevant[order[:5]].mean(),
            relevant[order[:10]].sum() / relevant.sum()]


def cases(records):
    labels = np.array([r["label"] for r in records])
    for label, (tag, description) in GENRES.items():
        genre = (labels == label).astype(int)
        if genre.sum() < 5:
            raise ValueError(f"insufficient examples for {label}")
        yield label, "short", tag, genre
        yield label, "descriptive", description, genre
        for axis in MEASURED:
            value = np.array([r[axis] for r in records])
            median = np.median(value[genre > 0])
            for sign, p in zip((-1, 1), AXES[axis]):
                hit = sign * (value - median) >= 0
                yield label, axis, f"{tag}, {p}", genre * (1 + hit)


def load_scores(folder, records, name):
    with np.load(folder / f"{name}.npz", allow_pickle=False) as data:
        if data["ids"].tolist() != [r["fp"] for r in records] or data["queries"].tolist() != prompts():
            raise ValueError("different cohorts or queries")
        tracks, text = unit(data["audio"]), unit(data["text"])
        scores = text @ tracks.reshape(-1, tracks.shape[-1]).T
        return scores.reshape(len(text), len(tracks), 3)


def compare(records, tables):
    ix = {p: i for i, p in enumerate(prompts())}
    results = {}
    for model, scores in tables.items():
        rows = []
        for label, kind, query, grade in cases(records):
            row = scores[ix[query]]
            best = row.max(-1)
            rows.append(dict(label=label, kind=kind, query=query,
                             metrics=measures(best, grade),
                             hits=[[int(i), int(row[i].argmax()), int(grade[i])]
                                   for i in np.argsort(-best, kind="stable")[:10]]))
        results[model] = rows
    return results


def group_of(row):
    return row["kind"] if row["kind"] in ("short", "descriptive") else "compound"


def summarize(rows):
    result = {}
    for group in GROUPS:
        selected = rows if group == "all" else [r for r in rows if group_of(r) == group]
        result[group] = np.mean([r["metrics"] for r in selected], axis=0).tolist()
    for axis in MEASURED:
        selected = [r for r in rows if r["kind"] == axis]
        result[axis] = np.mean([r["metrics"] for r in selected], axis=0).tolist()
    return result


def label_means(rows, group="all"):
    names = sorted({r["label"] for r in rows})
    means = []
    for name in names:
        selected = [r for r in rows if r["label"] == name
                    and (group == "all" or group_of(r) == group)]
        means.append(np.mean([r["metrics"] for r in selected], axis=0))
    return np.array(means)


def paired_delta(rows_a, rows_b, group="all", samples=2000, seed=42):
    """Mean metric delta (a-b) with a 95% CI resampling genre folders as clusters."""
    diff = label_means(rows_a, group) - label_means(rows_b, group)
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, len(diff), size=(samples, len(diff)))
    boot = diff[indexes].mean(axis=1)
    return dict(delta=diff.mean(axis=0).tolist(),
                ci=np.percentile(boot, [2.5, 97.5], axis=0).T.tolist())


def main(folder, samples=2000):
    records = json.loads((folder / "manifest.json").read_text())["records"]
    names = [n for n in MODELS if (folder / f"{n}.npz").exists()]
    if not names:
        raise ValueError("no model embeddings found")
    tables = {name: load_scores(folder, records, name) for name in names}
    for label, parts in FUSIONS.items():
        if set(parts) <= set(names):
            tables[label] = fuse(tables, parts)
    results = compare(records, tables)
    stats = {name: json.loads(str(np.load(folder / f"{name}.npz")["stats"]))
             for name in names}
    summary = {name: summarize(rows) for name, rows in results.items()}
    deltas = {}
    for label, parts in FUSIONS.items():
        if label not in results:
            continue
        for part in parts:
            deltas[f"{label}-{part}"] = {
                group: paired_delta(results[label], results[part], group, samples)
                for group in GROUPS
            }
    print("model/group          NDCG@10   P@5  Recall@10")
    for name, groups in summary.items():
        for group in GROUPS:
            values = np.array(groups[group]) * 100
            print(f"{name + '/' + group:<22} {values[0]:8.2f} {values[1]:6.2f} {values[2]:10.2f}")
    print("\nfusion - component   group        dNDCG [95% CI]")
    for label, groups in deltas.items():
        for group in ("short", "descriptive", "compound"):
            d = groups[group]
            print(f"{label:<28} {group:<12} {100*d['delta'][0]:+6.2f} "
                  f"[{100*d['ci'][0][0]:+6.2f}, {100*d['ci'][0][1]:+6.2f}]")
    (folder / "results.json").write_text(json.dumps(results))
    (folder / "summary.json").write_text(json.dumps(
        dict(models=names, summary=summary, deltas=deltas, stats=stats), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--samples", type=int, default=2000)
    main(**vars(parser.parse_args()))
