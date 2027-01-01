"""Fit BPM candidate rankings with whole artists held out and ID3 used only as labels."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from backend import catalogue, key_predictions, tempo_rhythm_prior
from backend.benchmark_rhythm import TIMING, library, read_db
from backend.benchmark_tempo import sample
from backend.embeddings.versions import FEATURES_VERSION, RHYTHM_VERSION
from backend.tempo_resolver import resolve_tempo
from backend.tuning import BPM_HI, BPM_LO

TRACKERS = ("beat_this", "madmom_downbeat", "essentia_multifeature", "essentia_percival")
MODELS = ("linear", "boosted", "mlp")
THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.90)


def read_evidence(root, name):
    try:
        raw = json.loads((root / name).read_text())
    except (OSError, ValueError):
        return {}
    if (isinstance(raw, dict) and raw.get("version") == 1
            and raw.get("features_version") == FEATURES_VERSION
            and isinstance(raw.get("tracks"), dict)):
        return raw["tracks"]
    return {}


def valid_bpm(value):
    return type(value) in (float, int) and BPM_LO <= value <= BPM_HI


def numeric(value):
    return float(value) if type(value) in (float, int) and math.isfinite(value) else 0.


def distance(a, b):
    return abs(math.log2(a / b)) if valid_bpm(b) else 2.


@dataclass
class Recording:
    fp: str
    tag: float | None
    artist: str
    genre: str
    baseline: float
    local_bpm: float
    has_catalogue: bool
    grid_available: bool
    tracker_available: bool
    candidates: np.ndarray
    features: np.ndarray
    refinements: list[tuple[float, float]]


def cached_rhythm(root):
    with read_db(root / "audio_features.db") as db:
        return {
            fp: [numeric(float(value)) for value in np.frombuffer(blob, np.float32)[list(TIMING)]]
            for fp, blob in db.execute(
                "SELECT fingerprint, rhythm FROM audio_features "
                "WHERE rhythm_version=? AND length(rhythm)=56", (RHYTHM_VERSION,)
            )
        }


def recording(fp, tag, artist, genre, audio, sections, external, grid, trackers, rhythm=None):
    local = resolve_tempo(audio=audio, sections=sections)
    baseline = resolve_tempo(audio=audio, sections=sections, catalogue=external)
    if not local or not baseline:
        return None
    detector_rows = [trackers.get(key, {}) for key in TRACKERS]
    grid_candidates = [(row["bpm"], numeric(row.get("score")), numeric(row.get("stability")))
                       for row in grid.get("candidates", []) if valid_bpm(row.get("bpm"))]
    sources = [local.bpm, audio, sections, grid.get("bpm")]
    sources += [row.get("bpm") for row in detector_rows]
    excerpt_bpms = [[section["bpm"] for section in row.get("excerpts", [])
                     if valid_bpm(section.get("bpm"))] for row in detector_rows]
    originals = [*sources, *(tempo for tempo, _, _ in grid_candidates[:8]),
                 *(tempo for excerpts in excerpt_bpms for tempo in excerpts)]
    candidates = []
    for factor in (1, .5, 2):
        for tempo in originals:
            if valid_bpm(tempo) and valid_bpm(tempo * factor):
                bpm = tempo * factor
                if all(distance(bpm, previous) > .008 for previous in candidates):
                    candidates.append(bpm)
    descriptors = [numeric(v) for v in grid.get("descriptors", [])][:32]
    descriptors += [0.] * (32 - len(descriptors))
    features = []
    for bpm in candidates:
        closest = min(grid_candidates, default=(0., 0., 0.), key=lambda row: distance(bpm, row[0]))
        features.append([
            math.log2(bpm / 120),
            *[distance(bpm, value) for value in sources],
            *[distance(bpm * factor, value) for value in sources for factor in (.5, 2)],
            *[numeric(row.get("confidence")) for row in detector_rows],
            *[sum(distance(bpm, tempo) <= .028 for tempo in excerpts) / 3
              for excerpts in excerpt_bpms],
            float(bool(grid_candidates)), distance(bpm, closest[0]), closest[1], closest[2],
            numeric(grid.get("confidence")), numeric(grid.get("stability")),
            *descriptors,
            float(rhythm is not None), *(rhythm if rhythm is not None else [0.] * len(TIMING)),
        ])
    # The catalogue remains a separate branch of the live resolver.
    refinements = [(tempo, stability) for tempo, score, stability in grid_candidates
                   if score >= .10 and numeric(grid.get("segments")) >= 2]
    return Recording(fp, tag, artist, genre, baseline.bpm, local.bpm, valid_bpm(external),
                     bool(grid_candidates), any(excerpt_bpms),
                     np.array(candidates), np.array(features), refinements)


def fit(rows, ids, method):
    x = np.concatenate([rows[i].features for i in ids])
    y = np.concatenate([np.abs(rows[i].candidates / rows[i].tag - 1) <= .01 for i in ids])
    if method == "boosted":
        model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, l2_regularization=3.)
    elif method == "linear":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    else:
        model = make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(32,), alpha=.03, early_stopping=True, max_iter=100, random_state=42))
    return model.fit(x, y)


def predictions(model, rows, ids, candidate_scores=None):
    if not len(ids):
        return {}
    joined = model.predict_proba(np.concatenate([rows[i].features for i in ids]))[:, 1]
    result = {}
    offset = 0
    for i in ids:
        candidates = rows[i].candidates
        scores = joined[offset:offset + len(candidates)]
        best = int(np.argmax(scores))
        result[i] = (float(candidates[best]), float(scores[best]))
        if candidate_scores is not None:
            candidate_scores[i] = scores
        offset += len(scores)
    return result


def refine(row, bpm, minimum_stability):
    if minimum_stability is None or row.has_catalogue:
        return bpm
    close = [value for value, stability in row.refinements
             if stability >= minimum_stability and distance(bpm, value) <= .008]
    return min(close, key=lambda value: distance(bpm, value), default=bpm)


def compare(rows, pred, threshold, genres=(), stability=None):
    result = {}
    for group in ("all", "slow", "fast", "grid", "trackers", "no_catalogue", *genres):
        base, selected, tags = [], [], []
        count = 0
        for i, (bpm, score) in pred.items():
            row = rows[i]
            if ((group == "slow" and row.tag >= 105) or (group == "fast" and row.tag < 160)
                    or (group == "grid" and not row.grid_available)
                    or (group == "trackers" and not row.tracker_available)
                    or (group == "no_catalogue" and row.has_catalogue)
                    or (group in genres and row.genre != group)):
                continue
            use = score >= threshold and not row.has_catalogue
            bpm = refine(row, bpm if use else row.baseline, stability)
            count += bpm != row.baseline
            tags.append(row.tag)
            base.append(row.baseline / row.tag)
            selected.append(bpm / row.tag)
        def counts(ratios):
            rel = np.array(ratios)[:, None] / [.5, 1, 2]
            compatible = np.abs(rel - 1) <= .04
            return dict(within_0_1_bpm=int((np.abs(rel[:, 1] - 1) * tags <= .1).sum()),
                        within_1pct=int((np.abs(rel[:, 1] - 1) <= .01).sum()),
                        within_4pct=int(compatible[:, 1].sum()),
                        octave_allowed=int(compatible.any(1).sum()))
        result[group] = dict(n=len(base), changed=count, baseline=counts(base), ranked=counts(selected))
    return result


def apply_rhythm_prior(rows, pred, scores, support, threshold, policy):
    adjusted = dict(pred)
    if policy is None:
        return adjusted
    for i, votes in support.items():
        row = rows[i]
        if row.has_catalogue:
            continue
        bpm, score = pred[i]
        anchor = bpm if score >= threshold else row.local_bpm
        alternate = tempo_rhythm_prior.metrical_alternative(
            row.candidates, scores[i], votes, anchor, policy["margin"], policy["minimum_score"],
        )
        if alternate != anchor:
            # The policy already applied its audio and agreement gates.
            adjusted[i] = (alternate, threshold)
    return adjusted


def rhythm_comparison(rows, predictions_by_fold, dev_splits, dev, test, models, threshold,
                      stability, vectors, timing):
    candidate_lists = [row.candidates for row in rows]
    development, scores, support = {}, {}, {}
    for train, validate in dev_splits:
        development.update(predictions(models[tuple(train)], rows, validate, scores))
        support.update(tempo_rhythm_prior.neighbour_support(
            rows, candidate_lists, train, validate, vectors, timing,
        ))
    best = None
    original = compare(rows, development, threshold, stability=stability)
    for margin in (.10, .20, .30, .40):
        for minimum_score in (.03, .10, .25, .40):
            policy = dict(margin=margin, minimum_score=minimum_score)
            adjusted = apply_rhythm_prior(rows, development, scores, support, threshold, policy)
            trial = compare(rows, adjusted, threshold, stability=stability)
            slow_delta = trial["slow"]["ranked"]["within_4pct"] - original["slow"]["ranked"]["within_4pct"]
            if slow_delta < 0:
                continue
            n4 = trial["all"]["ranked"]["within_4pct"]
            n1 = trial["all"]["ranked"]["within_1pct"]
            original_4 = original["all"]["ranked"]["within_4pct"]
            original_1 = original["all"]["ranked"]["within_1pct"]
            if n4 <= original_4 or n1 < original_1:
                continue
            rank = (n4 + n1, slow_delta, margin, minimum_score)
            if best is None or rank > best[0]:
                best = (rank, policy)
    test_predictions, test_scores, final_model = predictions_by_fold
    policy = best[1] if best else None
    holdout_support = tempo_rhythm_prior.neighbour_support(rows, candidate_lists, dev, test, vectors, timing)
    adjusted = apply_rhythm_prior(rows, test_predictions, test_scores, holdout_support, threshold, policy)
    comparison = compare(rows, adjusted, threshold,
                         genres=("Techno", "House", "Garage", "Dnb", "Dubstep"), stability=stability)
    return policy, comparison


def evaluate(rows, rhythm_vectors=None, timing=None):
    labelled = np.array([i for i, row in enumerate(rows) if row.artist and valid_bpm(row.tag)])
    artists = np.array([row.artist for row in rows])
    if len(set(artists[labelled])) < 10:
        raise ValueError("Need tagged recordings from at least ten named artists")
    outer = GroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = [(labelled[a], labelled[b]) for a, b in outer.split(labelled, groups=artists[labelled])]
    dev, test = splits[0]
    inner = GroupKFold(n_splits=4, shuffle=True, random_state=43)
    dev_splits = [(dev[a], dev[b]) for a, b in inner.split(dev, groups=artists[dev])]
    reports = {}
    best = None
    development_predictions = {}
    for method in MODELS:
        cv = {}
        for train, validate in dev_splits:
            cv.update(predictions(fit(rows, train, method), rows, validate))
        development_predictions[method] = cv
        reports[method] = {}
        for threshold in THRESHOLDS:
            stats = compare(rows, cv, threshold)["all"]
            reports[method][threshold] = stats
            score = (stats["ranked"]["within_4pct"] + stats["ranked"]["within_1pct"], threshold)
            if best is None or score > best[0]:
                best = (score, method, threshold)
    _, method, threshold = best
    cv = development_predictions[method]
    unrefined = reports[method][threshold]["ranked"]
    stability = None
    precise = unrefined["within_0_1_bpm"]
    for cutoff in (.9, .75):
        trial = compare(rows, cv, threshold, stability=cutoff)["all"]["ranked"]
        if (trial["within_0_1_bpm"] > precise
                and trial["within_1pct"] >= unrefined["within_1pct"]
                and trial["within_4pct"] >= unrefined["within_4pct"]):
            precise = trial["within_0_1_bpm"]
            stability = cutoff
    final_model = fit(rows, dev, method)
    test_scores = {} if rhythm_vectors else None
    test_predictions = predictions(final_model, rows, test, test_scores)
    report = compare(rows, test_predictions, threshold,
                     genres=("Techno", "House", "Garage", "Dnb", "Dubstep"), stability=stability)
    result = dict(model=method, threshold=threshold, grid_stability=stability, development=reports, holdout=report,
                  n_train=len(dev), n_test=len(test))
    if rhythm_vectors:
        models = {tuple(train): fit(rows, train, method) for train, _ in dev_splits}
        policy, comparison = rhythm_comparison(
            rows, (test_predictions, test_scores, final_model), dev_splits, dev, test, models,
            threshold, stability, rhythm_vectors, timing,
        )
        adopted = bool(policy and all(
            comparison[group]["ranked"][metric] >= report[group]["ranked"][metric]
            for group, metric in (("slow", "within_4pct"), ("all", "within_4pct"), ("all", "within_1pct"))
        ) and any(comparison["all"]["ranked"][metric] > report["all"]["ranked"][metric]
                  for metric in ("within_4pct", "within_1pct")))
        result["rhythm_prior"] = dict(policy=policy, adopted=adopted, holdout=comparison)
        if adopted:
            result["holdout"] = comparison
    return result, splits, final_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=key_predictions.data_dir())
    parser.add_argument("--evidence", choices=("all", "grid", "cached"), default="all",
                        help="Ablate external trackers or both new analyses")
    parser.add_argument("--export", action="store_true", help="Export only if the held-out comparison improves")
    parser.add_argument("--rhythm-prior", action="store_true",
                        help="Measure nearby artists' rhythm embeddings as an optional metrical prior")
    args = parser.parse_args()
    root = args.data_dir
    tracks = library(root)
    rhythm = cached_rhythm(root)
    if args.export and args.evidence != "all":
        parser.error("Export requires --evidence all")
    grid = read_evidence(root, "tempo_grid.json")
    trackers = read_evidence(root, "beat_trackers.json")
    sections = key_predictions.tempo_snapshot(root)
    cat = catalogue.read(root / catalogue.FILENAME)
    rows = []
    for fp, _, tag, audio in sample(root, None, 42, True):
        external = cat["records"].get(cat["by_fp"].get(fp), {}).get("bpm")
        genre, artist = tracks.get(fp, ("", ""))
        row = recording(fp, tag, artist, genre, audio, sections.get(fp),
                        external, grid.get(fp, {}) if args.evidence != "cached" else {},
                        trackers.get(fp, {}) if args.evidence == "all" else {}, rhythm.get(fp))
        if row:
            row.grid_available = bool(grid.get(fp, {}).get("candidates"))
            row.tracker_available = bool(trackers.get(fp))
            rows.append(row)
    with threadpool_limits(1):
        rhythm_vectors = tempo_rhythm_prior.load_vectors(root) if args.rhythm_prior else None
        report, splits, final_model = evaluate(rows, rhythm_vectors, rhythm)
        holdout = report["holdout"]["all"]
        report["evidence"] = args.evidence
        report["library_rows"] = len(rows)
        report["grid_rows"] = sum(row.grid_available for row in rows)
        report["tracker_rows"] = sum(row.tracker_available for row in rows)
        better = (holdout["ranked"]["within_4pct"] > holdout["baseline"]["within_4pct"]
                  and holdout["ranked"]["within_1pct"] >= holdout["baseline"]["within_1pct"])
        if args.export and better:
            # An artist's own labels never contribute to their exported candidates.
            output = {}
            covered = set()
            prior = report.get("rhythm_prior", {})
            policy = prior.get("policy") if prior.get("adopted") else None

            def fold_predictions(model, train, scope):
                if policy is None:
                    return predictions(model, rows, scope)
                scores = {}
                unadjusted = predictions(model, rows, scope, scores)
                support = tempo_rhythm_prior.neighbour_support(
                    rows, [row.candidates for row in rows], train, scope, rhythm_vectors, rhythm,
                )
                return apply_rhythm_prior(rows, unadjusted, scores, support, report["threshold"], policy)

            for fold, (train, test) in enumerate(splits):
                held_out = {rows[i].artist for i in test}
                scope = [i for i, row in enumerate(rows) if row.artist in held_out]
                covered.update(scope)
                model = final_model if fold == 0 else fit(rows, train, report["model"])
                output.update(fold_predictions(model, train, scope))
            unlabelled = sorted(set(range(len(rows))) - covered)
            train = np.concatenate(splits[0])
            model = fit(rows, train, report["model"])
            output.update(fold_predictions(model, train, unlabelled))
            labelled = {i: output[i] for _, fold in splits for i in fold}
            report["cross_fitted"] = compare(
                rows, labelled, report["threshold"],
                genres=("Techno", "House", "Garage", "Dnb", "Dubstep"),
                stability=report["grid_stability"],
            )
            selected = {}
            for i, (bpm, score) in output.items():
                row = rows[i]
                if row.has_catalogue:
                    continue
                chosen = bpm if score >= report["threshold"] else row.local_bpm
                chosen = refine(row, chosen, report["grid_stability"])
                if chosen != row.local_bpm:
                    selected[row.fp] = chosen
            with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as handle:
                temporary = Path(handle.name)
                try:
                    json.dump(dict(version=1, features_version=FEATURES_VERSION, tracks=selected),
                              handle, allow_nan=False, separators=(",", ":"))
                    handle.close()
                    os.replace(temporary, root / "ranked_tempo.json")
                finally:
                    temporary.unlink(missing_ok=True)
            report["exported"] = len(selected)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
