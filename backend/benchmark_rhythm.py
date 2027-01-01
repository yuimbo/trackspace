"""Artist-disjoint Rhythm evaluation and offline, out-of-fold map export."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import normalize
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from backend.embeddings import rhythm_head
from backend.embeddings.versions import MERT_VERSION, RHYTHM_VERSION
from backend.key_predictions import data_dir

TARGETS = ("Techno", "House", "Garage", "Dnb", "Dubstep")
ALIASES = {"Deep House": "House", "Tech House": "House"}
# Timing descriptors only: onset, beat, pulse, syncopation, kick, complexity.
TIMING = (0, 1, 2, 3, 4, 5, 6, 13)


def read_db(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def library(root):
    roots = [Path(p) for p in json.loads((root / "roots.json").read_text())["roots"]]
    recordings = {}
    with read_db(root / "track_cache.db") as db:
        for path, mtime, row in db.execute("SELECT path,mtime,data FROM track_cache ORDER BY path"):
            p = Path(path)
            parent = next((r for r in roots if p.is_relative_to(r)), None)
            if parent is None:
                continue
            try:
                if abs(p.stat().st_mtime - mtime) > .01:
                    continue
            except OSError:
                continue
            info = json.loads(row)
            fp = info.get("fingerprint")
            if not fp:
                continue
            labels, artists = recordings.setdefault(fp, (set(), set()))
            if parent.name.casefold() == "genres" and p.parent != parent:
                folder = p.relative_to(parent).parts[0]
                labels.add(ALIASES.get(folder, folder))
            artist = (info.get("artist") or "").strip().casefold()
            if artist:
                artists.add(artist)
    # Ambiguous duplicates are projected but excluded from training.
    return {fp: (next(iter(labels)) if len(labels) == 1 else "",
                 min(artists, default="")) for fp, (labels, artists) in recordings.items()}


def load(root):
    tracks = library(root)
    fps, embeddings, timing = [], [], []
    with read_db(root / "audio_features.db") as db:
        for fp, l21, rhythm in db.execute(
            """SELECT fingerprint,mert_l21,rhythm FROM audio_features
               WHERE mert_version=? AND rhythm_version=? AND length(mert_l21)=2048
               AND length(rhythm)=56 ORDER BY fingerprint""", (MERT_VERSION, RHYTHM_VERSION)):
            if fp not in tracks:
                continue
            x = np.frombuffer(l21, np.float16).astype(np.float32)
            t = np.frombuffer(rhythm, np.float32)[list(TIMING)]
            if not np.isfinite(x).all() or not np.isfinite(t).all() or not x.any():
                continue
            fps.append(fp)
            embeddings.append(x)
            timing.append(t)
    if not fps:
        raise ValueError("No current L21 and rhythm rows for this library")
    labels, artists = zip(*(tracks[f] for f in fps))
    return np.array(fps), np.stack(embeddings), np.stack(timing), np.array(labels), np.array(artists)


def preprocess(x, t, train):
    base = normalize(x - x[train].mean(axis=0)) / np.sqrt(2.)
    z = ((t - t[train].mean(0)) / t[train].std(0).clip(min=1e-6)).clip(-3, 3)
    return base.astype('f'), z / np.sqrt(2 * t.shape[1])


def predict(features, y, train, test, method):
    if method == "linear":
        model = LogisticRegression(alpha=.03, class_weight="balanced", max_iter=500)
        model.fit(features[train], y[train])
    else:
        model = MLPClassifier(hidden_layer_sizes=(64,), activation="relu", alpha=.01,
                              batch_size=128, learning_rate_init=.003, random_state=42,
                              early_stopping=True, n_iter_no_change=8, max_iter=100)
        model.fit(features[train], y[train], sample_weight=compute_sample_weight("balanced", y[train]))
    classes = np.unique(y[y != ""])
    probs = np.zeros((len(test), len(classes)), dtype=np.float32)
    probs[:, np.searchsorted(classes, model.classes_)] = model.predict_proba(features[test])
    return probs


def head_block(probs, timing):
    # Square-root probabilities give a bounded Hellinger distance. Preserve
    # ambiguous and intermediate grooves instead of assigning hard classes.
    return np.column_stack((.55 * np.sqrt(probs), .20 * timing)).astype('f')


def neighbors(x):
    from scipy.spatial.distance import cdist
    d = cdist(x, x)
    np.fill_diagonal(d, np.inf)
    return d.argpartition(9)[:, :10]


def score(x, y, original):
    near = neighbors(x)
    same = (y[near] == y[:, None]).mean(1)
    per = {k: round(float(same[y == k].mean()), 4) for k in TARGETS if (y == k).any()}
    retained = (near[:, :, None] == original[:, None, :]).any(2).mean()
    return dict(macro=round(float(np.mean(list(per.values()))), 4), per=per,
                all_folders=round(float(same.mean()), 4), retention=round(float(retained), 4))


def split(y, groups):
    known = np.flatnonzero((y != "") & (groups != ""))
    if not all(len(set(groups[known[y[known] == k]])) >= 5 for k in TARGETS):
        raise ValueError("Need five named artists per target family under a GENRES root")
    for a, b in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(
            known, y[known], groups[known]):
        yield known[a], known[b]


def evaluate(x, t, y, groups, project=True):
    from openTSNE import TSNE
    train, test = next(split(y, groups))
    base, timing = preprocess(x, t, train)
    features = np.column_stack((base, .25 * timing))
    original = neighbors(base[test])
    matrices = {"l21": base[test], "timing": features[test]}
    for method in ("linear", "mlp"):
        probs = predict(features, y, train, test, method)
        matrices[method] = np.column_stack((base[test], head_block(probs, timing[test])))
    report = dict(train=len(train), test=len(test), counts={k:int((y[test]==k).sum()) for k in TARGETS})
    for name, mat in matrices.items():
        report[name] = dict(raw=score(mat, y[test], original))
        if project:
            coords = TSNE(perplexity=30, random_state=42, n_jobs=4).fit(mat)
            report[name]["map"] = score(coords, y[test], original)
        print(name, report[name], flush=True, file=sys.stderr)
    return report


def export(root, fps, x, t, y, groups, method):
    """Use artist-out-of-fold predictions, including for previously sorted music."""
    unlabelled = np.flatnonzero((y == "") | (groups == ""))
    width = np.unique(y[y != ""]).size + t.shape[1]
    if width > 256:
        raise ValueError("Too many top-level labels")
    vectors = np.zeros((len(y), width), np.float32)
    counts = np.zeros(len(y), int)
    reports = []
    for train, test in split(y, groups):
        base, timing = preprocess(x, t, train)
        # For an unsorted track by a known artist, exclude folds trained on
        # that artist. Unknown artists can use the average of all five.
        unseen = unlabelled[~np.isin(groups[unlabelled], groups[train])]
        idx = np.r_[test, unseen]
        features = np.column_stack((base, .25 * timing))
        probs = predict(features, y, train, idx, method)
        vectors[idx] += head_block(probs, timing[idx])
        counts[idx] += 1
        original = neighbors(base[test])
        combined = np.column_stack((base[test], vectors[test]))
        reports.append(dict(base=score(base[test], y[test], original),
                            learned=score(combined, y[test], original)))
    if not counts.all():
        raise ValueError("Unscored recordings in Rhythm export")
    vectors /= counts[:, None]
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as out:
        np.savez_compressed(out, fps=fps, vectors=vectors, method=method,
                            labels=np.unique(y[y != ""]),
                            versions=[rhythm_head.VERSION, MERT_VERSION, RHYTHM_VERSION])
    os.replace(out.name, root / rhythm_head.FILENAME)
    return dict(rows=len(fps), method=method, folds=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=data_dir())
    parser.add_argument("--export", choices=["linear", "mlp"])
    parser.add_argument("--skip-map", action="store_true", help="Only measure high-dimensional neighbours")
    args = parser.parse_args()
    with threadpool_limits(2):
        try:
            fps, x, t, y, g = load(args.data_dir)
            report = evaluate(x, t, y, g, not args.skip_map)
            if args.export:
                report["export"] = export(args.data_dir, fps, x, t, y, g, args.export)
        except (ValueError, sqlite3.Error, OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
