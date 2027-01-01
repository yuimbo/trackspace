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

from backend import tempo_grid
from backend.embeddings import rhythm_head
from backend.embeddings.versions import FEATURES_VERSION, MERT_VERSION, RHYTHM_VERSION
from backend.key_predictions import data_dir

TARGETS = ("Techno", "House", "Garage", "Dnb", "Dubstep")
ALIASES = {"Deep House": "House", "Tech House": "House"}
# Timing descriptors only: onset, beat, pulse, syncopation, kick, complexity.
TIMING = (0, 1, 2, 3, 4, 5, 6, 13)
PERCUSSION_WIDTH = len(tempo_grid.DESCRIPTORS)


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


def load_percussion(path, fps):
    snapshot = json.loads(path.read_text())
    if (not isinstance(snapshot, dict)
            or snapshot.get("version") != tempo_grid.VERSION
            or snapshot.get("features_version") != FEATURES_VERSION
            or snapshot.get("descriptors") != list(tempo_grid.DESCRIPTORS)
            or not isinstance(snapshot.get("tracks"), dict)):
        raise ValueError("Incompatible tempo grid snapshot")
    tracks = snapshot["tracks"]
    rows = np.zeros((len(fps), PERCUSSION_WIDTH), dtype=np.float32)
    covered = np.zeros(len(fps), dtype=bool)
    for i, fp in enumerate(fps):
        row = tracks.get(fp)
        if not isinstance(row, dict):
            continue
        try:
            values = np.asarray(row.get("descriptors"), dtype=np.float32)
        except (ValueError, TypeError):
            continue
        if values.shape == (PERCUSSION_WIDTH,) and np.isfinite(values).all():
            rows[i], covered[i] = values, True
    return rows, covered


def percussion_features(percussion, covered, train):
    known = train[covered[train]]
    z = np.zeros_like(percussion)
    if known.size:
        raw = percussion[known]
        z[covered] = ((percussion[covered] - raw.mean(0)) /
                      raw.std(0).clip(min=1e-6)).clip(-3, 3)
    return z / np.sqrt(2 * percussion.shape[1])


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
    k = min(10, len(x) - 1)
    return d.argpartition(k - 1)[:, :k]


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
    write_snapshot(root / rhythm_head.FILENAME, fps, vectors, y, method)
    return dict(rows=len(fps), method=method, folds=reports)


def write_snapshot(path, fps, vectors, labels, method, baseline_token=None):
    extra = {}
    if baseline_token is not None:
        extra = dict(baseline_token=baseline_token,
                     percussion_versions=[rhythm_head.PERCUSSION_VERSION, FEATURES_VERSION])
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        try:
            np.savez_compressed(out, fps=fps, vectors=vectors, method=method,
                                labels=np.unique(labels[labels != ""]),
                                versions=[rhythm_head.VERSION, MERT_VERSION, RHYTHM_VERSION],
                                **extra)
            os.replace(out.name, path)
        finally:
            Path(out.name).unlink(missing_ok=True)


def percussion_benchmark(fps, x, t, y, groups, percussion, covered, previous, project=True):
    """Compare the deployed model to a retrained head on identical artist folds."""
    width = np.unique(y[y != ""]).size + t.shape[1]
    augmented = np.zeros((len(fps), width + PERCUSSION_WIDTH), dtype=np.float32)
    original_rows = np.stack([previous.get(fp, np.zeros(width, dtype=np.float32)) for fp in fps])
    if original_rows.shape != (len(fps), width):
        raise ValueError("Refresh the baseline Rhythm head before measuring percussion")
    augmented[:, :width] = original_rows
    with_percussion = augmented.copy()
    unlabelled = np.flatnonzero((y == "") | (groups == ""))
    predictions = np.zeros_like(augmented)
    direct = np.zeros_like(percussion)
    counts = np.zeros(len(fps), dtype=int)
    reports = []
    for train, test in split(y, groups):
        base, timing = preprocess(x, t, train)
        p = percussion_features(percussion, covered, train)
        unseen = unlabelled[~np.isin(groups[unlabelled], groups[train])]
        idx = np.r_[test, unseen]
        idx = idx[covered[idx]]
        if len(idx):
            features = np.column_stack((base, .25 * timing, .35 * p))
            probs = predict(features, y, train, idx, "mlp")
            predictions[idx] += np.column_stack((head_block(probs, timing[idx]), .12 * p[idx]))
            direct[idx] += .12 * p[idx]
            counts[idx] += 1
        measured = test[counts[test] > 0]
        augmented[measured] = predictions[measured] / counts[measured, None]
        with_percussion[measured, width:] = direct[measured] / counts[measured, None]
        reference = neighbors(base[test])
        report = {"test": len(test), "covered": int(covered[test].sum())}
        for name, vectors in (("current", original_rows), ("direct", with_percussion),
                              ("mlp", augmented)):
            report[name] = {"raw": score(np.column_stack((base[test], vectors[test])), y[test], reference)}
            if project:
                coordinates = project_fold(fps[test], x[test], vectors[test])
                report[name]["map"] = score(coordinates, y[test], reference)
        reports.append(report)
        print(report, file=sys.stderr, flush=True)
    measured = counts > 0
    augmented[measured] = predictions[measured] / counts[measured, None]
    with_percussion[measured, width:] = direct[measured] / counts[measured, None]
    return {"mlp": augmented, "direct": with_percussion}, {
        "rows": len(fps), "covered": int(measured.sum()), "folds": reports,
    }


def project_fold(fps, x, vectors):
    from hashlib import sha256
    from types import SimpleNamespace
    from unittest.mock import patch

    from backend.embeddings import layout

    infos = [dict(path=fp, fingerprint=fp) for fp in fps]
    embeddings = dict(zip(fps, x))
    metadata = {}
    cache = SimpleNamespace(get_all=lambda source, fps, version: embeddings,
                            get_meta=metadata.get, set_meta=metadata.__setitem__)
    token = sha256(vectors.tobytes()).hexdigest()
    with patch.object(rhythm_head, "snapshot", return_value=(token, dict(zip(fps, vectors)))):
        rows = layout.compute_projection(infos, cache, sources=rhythm_head.SOURCES,
                                         method="hierarchical")
    coordinates = {row["path"]: (row["x"], row["y"]) for row in rows}
    return np.array([coordinates[fp] for fp in fps])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=data_dir())
    parser.add_argument("--export", choices=["linear", "mlp"])
    parser.add_argument("--skip-map", action="store_true", help="Only measure high-dimensional neighbours")
    parser.add_argument("--percussion", type=Path, help="Compare the existing head to a tempo-grid feature blend")
    parser.add_argument("--percussion-output", type=Path, help="Save the experimental head to a separate file")
    parser.add_argument("--percussion-mode", choices=["direct", "mlp"], default="direct",
                        help="Variant to save after evaluating both")
    args = parser.parse_args()
    if args.percussion_output and (not args.percussion or args.percussion_output.resolve() ==
                                   (args.data_dir / rhythm_head.FILENAME).resolve()):
        parser.error("--percussion-output requires --percussion and a separate output file")
    if args.percussion and args.export:
        parser.error("--percussion compares the existing export; omit --export")
    with threadpool_limits(2):
        try:
            fps, x, t, y, g = load(args.data_dir)
            if args.percussion:
                rows, covered = load_percussion(args.percussion, fps)
                previous = rhythm_head._load(args.data_dir / rhythm_head.FILENAME)
                if previous is None or not covered.any():
                    raise ValueError("Need a Rhythm export and matching percussion features")
                vectors, report = percussion_benchmark(fps, x, t, y, g, rows, covered,
                                                       previous[1], not args.skip_map)
                if args.percussion_output:
                    write_snapshot(args.percussion_output, fps, vectors[args.percussion_mode], y,
                                   f"{args.percussion_mode}-percussion",
                                   baseline_token=previous[0])
            else:
                report = evaluate(x, t, y, g, not args.skip_map)
                if args.export:
                    report["export"] = export(args.data_dir, fps, x, t, y, g, args.export)
        except (ValueError, sqlite3.Error, OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
