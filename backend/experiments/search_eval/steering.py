"""Offline concept steering over a text-audio embedding (AllMusicCaps baseline).

Steering edits a query in the shared embedding space: ``q' = unit(q + alpha * d)``
where ``d`` is the contrast between the two text prompts of a musical axis. No new
encoder is trained and no production path is touched. The evaluation checks both
target movement and preservation on the fixed 499-track cohort.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .queries import AXES, GENRES, MEASURED, prompts
from .score import unit

DEFAULT_ALPHAS = (0.25, 0.5, 1.0, 2.0)


def axis_direction(text, queries, axis):
    ix = {p: i for i, p in enumerate(queries)}
    negative, positive = AXES[axis]
    return unit(text[ix[positive]] - text[ix[negative]])


def steer(vec, direction, alpha):
    return unit(np.asarray(vec) + float(alpha) * np.asarray(direction))


def top_k(query, audio, k=10, exclude=None):
    q = unit(np.atleast_2d(np.asarray(query, dtype=np.float32)))
    tracks = unit(np.asarray(audio, dtype=np.float32))
    scores = (q @ tracks.reshape(-1, tracks.shape[-1]).T).reshape(
        len(q), tracks.shape[0], tracks.shape[1]
    ).max(axis=2)
    if exclude is not None:
        scores[np.arange(len(q)), np.asarray(exclude)] = -np.inf
    return np.argsort(-scores, axis=1)[:, :k]


def _ndcg10(top, relevant, n_relevant):
    discounts = 1 / np.log2(np.arange(2, 12))
    return float((relevant[top] * discounts).sum()
                 / discounts[:min(n_relevant, 10)].sum())


def _jaccard(a, b):
    return np.mean([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(a, b)])


def _evaluator_scores(audio, text, queries, axis):
    values = unit(np.asarray(audio).mean(axis=1)) @ axis_direction(text, queries, axis)
    return (values - values.mean()) / values.std().clip(min=1e-8)


def _record_mode(metrics_by_sign, names):
    amplify, suppress = metrics_by_sign
    mean = {n: None if amplify[n] is None else (amplify[n] + suppress[n]) / 2
            for n in names}
    return {"amplify": amplify, "suppress": suppress, "mean": mean}


def evaluate(folder, model="allmusic", alphas=DEFAULT_ALPHAS, seed_stride=5):
    records = json.loads((folder / "manifest.json").read_text())["records"]
    queries = prompts()
    with np.load(folder / f"{model}.npz", allow_pickle=False) as data:
        if data["queries"].tolist() != queries:
            raise ValueError("different query manifest")
        audio, text = unit(data["audio"]), unit(data["text"])

    labels = np.array([r["label"] for r in records])
    genre_names = list(GENRES)
    genre_masks = [labels == g for g in genre_names]
    genre_counts = [int(mask.sum()) for mask in genre_masks]
    bases = []
    for gi, (tag, description) in enumerate(GENRES.values()):
        bases.extend([(tag, gi), (description, gi)])
    text_ix = {p: i for i, p in enumerate(queries)}

    proxies = {}
    for axis in MEASURED:
        values = np.array([r[axis] for r in records], dtype=np.float64)
        proxies[axis] = (values - values.mean()) / values.std().clip(min=1e-8)

    evaluator_axes = {}
    for path in sorted(folder.glob("*.npz")):
        name = path.stem
        if name == model or name.startswith(f"{model}_"):
            continue
        try:
            with np.load(path, allow_pickle=False) as data:
                if data["queries"].tolist() != queries:
                    continue
                ev_text = data["text"]
                ev_audio = unit(data["audio"])
                if ev_text.shape != text.shape or ev_audio.shape != audio.shape:
                    continue
                evaluator_axes[name] = {
                    axis: _evaluator_scores(ev_audio, ev_text, queries, axis)
                    for axis in AXES
                }
        except (KeyError, ValueError):
            continue

    base_top = top_k(text[[text_ix[p] for p, _ in bases]], audio)
    baseline_ndcg = float(np.mean([
        _ndcg10(base_top[i], genre_masks[gi], genre_counts[gi])
        for i, (_, gi) in enumerate(bases)
    ]))

    seeds_idx = np.arange(0, len(records), seed_stride)
    seeds = unit(audio[seeds_idx].mean(axis=1))
    seed_base = top_k(seeds, audio, exclude=seeds_idx)
    baseline_purity = float(np.mean(labels[seed_base] == labels[seeds_idx][:, None]))

    out = {"model": model, "baseline": {
        "query_genre_ndcg@10": baseline_ndcg,
        "seed_genre_purity@10": baseline_purity,
    }, "evaluators": sorted(evaluator_axes), "query": {}, "seed": {}}
    for axis in AXES:
        direction = axis_direction(text, queries, axis)
        ev_axes = [scores[axis] for scores in evaluator_axes.values()]
        out["query"][axis] = {}
        out["seed"][axis] = {}
        for alpha in alphas:
            q_runs, s_runs = [], []
            for sign in (-1, 1):
                ndcgs, q_overlaps, proxy_shifts, cross_shifts = [], [], [], []
                for i, (base_prompt, gi) in enumerate(bases):
                    top = top_k(steer(text[text_ix[base_prompt]], direction, sign * alpha),
                                audio)[0]
                    base = base_top[i]
                    ndcgs.append(_ndcg10(top, genre_masks[gi], genre_counts[gi]))
                    q_overlaps.append(_jaccard([top], [base]))
                    if axis in proxies:
                        proxy_shifts.append(sign * (
                            proxies[axis][top].mean() - proxies[axis][base].mean()))
                    if ev_axes:
                        cross_shifts.append(np.mean([
                            sign * (scores[top].mean() - scores[base].mean())
                            for scores in ev_axes
                        ]))
                q_runs.append(dict(
                    genre_ndcg10=float(np.mean(ndcgs)),
                    genre_ndcg10_delta=float(np.mean(ndcgs) - baseline_ndcg),
                    top10_overlap=float(np.mean(q_overlaps)),
                    target_proxy_shift=float(np.mean(proxy_shifts)) if proxy_shifts else None,
                    cross_model_shift=float(np.mean(cross_shifts)) if cross_shifts else None,
                ))

                top = top_k(steer(seeds, direction, sign * alpha), audio,
                            exclude=seeds_idx)
                seed_metrics = dict(
                    genre_purity10=float(np.mean(labels[top] == labels[seeds_idx][:, None])),
                    top10_overlap=float(_jaccard(top, seed_base)),
                    target_proxy_shift=None,
                    cross_model_shift=None,
                )
                if axis in proxies:
                    seed_metrics["target_proxy_shift"] = float(np.mean(
                        sign * (proxies[axis][top].mean(axis=1)
                                - proxies[axis][seed_base].mean(axis=1))))
                if ev_axes:
                    seed_metrics["cross_model_shift"] = float(np.mean([
                        sign * (scores[top].mean(axis=1)
                                - scores[seed_base].mean(axis=1)).mean()
                        for scores in ev_axes
                    ]))
                s_runs.append(seed_metrics)
            out["query"][axis][f"{alpha:g}"] = _record_mode(q_runs, list(q_runs[0]))
            out["seed"][axis][f"{alpha:g}"] = _record_mode(s_runs, list(s_runs[0]))
    return out


def _fmt(value):
    return "   n/a" if value is None else f"{value:+.2f}"


def main(folder, model, alphas, seed_stride):
    result = evaluate(folder, model, alphas, seed_stride)
    print("baseline", result["baseline"], "evaluators", result["evaluators"])
    print("query steering (amplify/suppress mean)")
    print("axis        alpha  proxy   cross   NDCG@10  overlap")
    for axis, by_alpha in result["query"].items():
        for alpha, split in by_alpha.items():
            m = split["mean"]
            print(f"{axis:<11} {alpha:>5}  {_fmt(m['target_proxy_shift'])}  "
                  f"{_fmt(m['cross_model_shift'])}  {m['genre_ndcg10']:7.3f}  "
                  f"{m['top10_overlap']:7.3f}")
    print("seed steering (amplify/suppress mean)")
    print("axis        alpha  proxy   cross   purity  overlap")
    for axis, by_alpha in result["seed"].items():
        for alpha, split in by_alpha.items():
            m = split["mean"]
            print(f"{axis:<11} {alpha:>5}  {_fmt(m['target_proxy_shift'])}  "
                  f"{_fmt(m['cross_model_shift'])}  {m['genre_purity10']:6.3f}  "
                  f"{m['top10_overlap']:7.3f}")
    (folder / "steering.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", default="allmusic")
    parser.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    parser.add_argument("--seed-stride", type=int, default=5)
    args = parser.parse_args()
    main(args.folder, args.model, args.alphas, args.seed_stride)
