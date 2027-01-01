"""Benchmark local MERT keys against embedded tags, optionally exporting estimates."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import normalize

from backend import key_predictions as keys
from backend import fusion, metadata
from backend.embeddings.versions import FEATURES_VERSION, MERT_VERSION
from backend.tuning import BPM_HI, BPM_LO


def _read_db(path: Path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def references(root: Path) -> dict:
    """Only read local files already known to the library. Keep one row per recording."""
    roots = tuple(os.path.join(p, "") for p in json.loads((root / "roots.json").read_text())["roots"] if p)
    candidates = {}
    with _read_db(root / "track_cache.db") as db:
        for path, mtime, data in db.execute("SELECT path, mtime, data FROM track_cache ORDER BY path"):
            if not path.startswith(roots):
                continue
            info = json.loads(data)
            fp = info.get("fingerprint")
            if not fp or fp in candidates:
                continue
            try:
                stat = os.stat(path)
            except OSError:
                continue
            if getattr(stat, "st_blocks", 1) and abs(stat.st_mtime - mtime) < .01:
                candidates[fp] = path

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(candidates, pool.map(metadata.read_all, candidates.values())))


def cohort(root: Path, tags: dict):
    fps, embeddings, dsp, labels, groups, ratios = [], [], [], [], [], []
    with _read_db(root / "audio_features.db") as db:
        for fp, blob, features, version in db.execute(
            """SELECT fingerprint,mert_l4,features,features_version FROM audio_features
               WHERE mert_version=? AND length(mert_l4)=2048 ORDER BY fingerprint""",
            (MERT_VERSION,),
        ):
            if fp not in tags:
                continue
            row = tags[fp]
            x = np.frombuffer(blob, np.float16).astype(np.float32)
            if not np.isfinite(x).all() or not x.any():
                continue
            target = metadata.key_fifths_mode(row.get("embedded_key") or "")
            estimate = -1
            if version == FEATURES_VERSION and features and len(features) == 24:
                a = np.frombuffer(features, np.float32)
                if np.isfinite(a).all():
                    if a[1] or a[2]:
                        estimate = round(np.arctan2(a[2], a[1]) * 6 / np.pi) % 12 + 12 * int(a[3] < .5)
                    bpm = row.get("embedded_bpm")
                    if bpm:
                        ratios.append((BPM_LO + float(a[0]) * (BPM_HI - BPM_LO)) / bpm)
            fps.append(fp)
            embeddings.append(x)
            labels.append(target[0] + 12 * (1 - target[1]) if target else -1)
            dsp.append(estimate)
            groups.append((row.get("artist") or "").strip().casefold())
    if not embeddings:
        raise ValueError("No current local MERT L4 rows found")
    return (np.array(fps), np.stack(embeddings), np.array(labels),
            np.array(dsp), np.array(groups), np.asarray(ratios))


def load_excerpts(root: Path, fps: np.ndarray) -> np.ndarray:
    """Stream the cache once, retaining only requested L4 excerpt rows."""
    excerpts = np.zeros((len(fps), fusion.MAX_EXCERPTS, fusion.DIM), np.float32)
    positions = {fp: i for i, fp in enumerate(fps)}
    with _read_db(root / "audio_features.db") as db:
        for fp, blob in db.execute(
            "SELECT fingerprint,mert_excerpts FROM audio_features WHERE mert_version=?",
            (MERT_VERSION,),
        ):
            if fp in positions:
                rows = fusion.decode_l4(blob)
                excerpts[positions[fp], :len(rows)] = rows
    return excerpts


def metrics(truth, predicted):
    valid = predicted >= 0
    t, p = truth[valid], predicted[valid]
    same_mode = (t // 12) == (p // 12)
    fifth = same_mode & np.isin((t - p) % 12, [1, 11])
    relative = ~same_mode & ((t - 3 * (t >= 12) - p + 3 * (p >= 12)) % 12 == 0)
    parallel = ~same_mode & (t % 12 == p % 12)
    exact = t == p
    weighted = exact + .5 * fifth + .3 * relative + .2 * parallel

    def mean(a):
        return round(float(a.mean()), 4) if a.size else None

    return dict(n=len(t), exact=mean(exact), major=mean(exact[t < 12]),
                minor=mean(exact[t >= 12]), weighted=mean(weighted))


def fit(x, y):
    if np.unique(y).size != 24:
        raise ValueError("Training requires all 24 keys. Scan more tagged tracks first.")
    return LogisticRegression(alpha=.01, class_weight="balanced", max_iter=500).fit(normalize(x), y)


def map_check(raw, truth, dsp, model, fused_model=None):
    """Compare fresh 2D fits. Never consult the user's exported model."""
    from openTSNE import TSNE
    from scipy.spatial.distance import cdist

    from backend.embeddings.harmony import harmony_block
    from backend.embeddings.source_normalization import fit_source_transform

    transform = fit_source_transform(raw)
    if transform is None:
        raise ValueError("Insufficient MERT rows for map evaluation")
    base = transform.apply_block(raw)
    infos = [{"fingerprint": str(i)} for i in range(len(raw))]
    labels = {str(i): keys.LABELS[k] for i, k in enumerate(model) if k >= 0}
    estimates = {}
    for i, k in enumerate(dsp):
        if k >= 0:
            theta = k % 12 * np.pi / 6
            estimates[str(i)] = np.array([0, np.cos(theta), np.sin(theta), int(k < 12)])
    hidden = harmony_block(infos, lambda _: estimates, lookup=labels.get)
    tagged = harmony_block(
        [dict(info, embedded_key=keys.LABELS[k]) for info, k in zip(infos, truth)],
        lambda _: {}, lookup=lambda _: None,
    )

    def nearest(rows):
        distance = cdist(rows, rows)
        np.fill_diagonal(distance, np.inf)
        return distance.argpartition(9)[:, :10]

    original = nearest(base)
    report = {"n": len(raw)}
    variants = {"l4": base, "hidden_tags": np.column_stack((base, hidden)),
                "visible_tags": np.column_stack((base, tagged))}
    if fused_model is not None:
        fused_labels = {str(i): keys.LABELS[k] for i, k in enumerate(fused_model) if k >= 0}
        block = harmony_block(infos, lambda _: estimates, lookup=fused_labels.get)
        variants["hidden_tags_fusion"] = np.column_stack((base, block))
    for name, rows in variants.items():
        coords = TSNE(random_state=42, n_jobs=4, perplexity=30).fit(rows)
        near = nearest(coords)
        t, p = truth[:, None], truth[near]
        same = t == p
        fifth = (t // 12 == p // 12) & np.isin((t - p) % 12, [1, 11])
        relative = (t // 12 != p // 12) & ((t - 3 * (t >= 12) - p + 3 * (p >= 12)) % 12 == 0)
        kept = (near[:, :, None] == original[:, None, :]).any(axis=2)
        report[name] = dict(exact=round(float(same.mean()), 4),
                            compatible=round(float((same | fifth | relative).mean()), 4),
                            retention=round(float(kept.mean()), 4))
    return report


def evaluate(x, y, dsp, groups, ratios, map_size=0, *, excerpts=None):
    # Exclude unknown artists from both sides of the artist-disjoint test.
    known = np.flatnonzero((y >= 0) & (groups != ""))
    if np.unique(groups[known]).size < 2:
        raise ValueError("Evaluation requires key tags from at least two named artists")
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=42)
                       .split(known, groups=groups[known]))
    train, test = known[train], known[test]
    scores = fit(x[train], y[train]).predict_proba(normalize(x[test]))
    predicted = scores.argmax(axis=1)
    strong = scores.max(axis=1) >= keys.MIN_SCORE
    chosen = np.where(strong, predicted, dsp[test])
    report = dict(train=len(train), test=len(test), major=int((y[test] < 12).sum()),
                  dsp=metrics(y[test], dsp[test]), mert=metrics(y[test], predicted),
                  accepted=metrics(y[test][strong], predicted[strong]),
                  fallback=metrics(y[test], chosen))
    if excerpts is not None:
        fused = fusion.predict(x, y, dsp, groups, excerpts, train, test, fit)
        pred = fused.argmax(axis=1)
        accept = fused.max(axis=1) >= keys.MIN_SCORE
        resolved = np.where(accept, pred, chosen)
        report["fusion"] = dict(
            excerpt_counts=np.bincount(excerpts.any(axis=2).sum(axis=1), minlength=4).tolist(),
            model=metrics(y[test], pred),
            accepted=metrics(y[test][accept], pred[accept]),
            dsp_fallback=metrics(y[test], np.where(accept, pred, dsp[test])),
            fallback=metrics(y[test], resolved),
            improved=int(((chosen != y[test]) & (resolved == y[test])).sum()),
            regressed=int(((chosen == y[test]) & (resolved != y[test])).sum()),
        )
    if map_size:
        if not 100 <= map_size <= min(len(test), 3000):
            raise ValueError("Map size must be 100–3000 and fit within the held-out set")
        sample = np.random.default_rng(42).choice(len(test), map_size, replace=False)
        idx = test[sample]
        baseline = np.where(strong, predicted, -1)
        fused_keys = np.where(accept, pred, baseline)[sample] if excerpts is not None else None
        report["map"] = map_check(x[idx], y[idx], dsp[idx], baseline[sample], fused_keys)
    if ratios.size:
        report["bpm"] = dict(n=len(ratios), within_4pct=int((abs(ratios - 1) <= .04).sum()),
                             octave_allowed=int((abs(ratios[:, None] / [.5, 1, 2] - 1) <= .04).any(axis=1).sum()))
    return report


def export(root, fps, x, y, *, excerpts=None, dsp=None, groups=None):
    unknown = y < 0
    if not unknown.any():
        raise ValueError("No untagged tracks to predict")
    payload = dict(version=keys.VERSION, mert=MERT_VERSION)
    filename = keys.FILENAME
    if excerpts is None:
        scores = fit(x[~unknown], y[~unknown]).predict_proba(normalize(x[unknown]))
    else:
        scores = fusion.predict(x, y, dsp, groups, excerpts, np.flatnonzero(~unknown),
                                np.flatnonzero(unknown), fit)
        payload.update(fusion_version=fusion.VERSION, features=FEATURES_VERSION)
        filename = fusion.FILENAME
    payload["scores"] = dict(zip(fps[unknown].tolist(), scores.tolist()))
    with tempfile.NamedTemporaryFile(dir=root, mode="w", delete=False) as out:
        json.dump(payload, out, allow_nan=False)
    os.replace(out.name, root / filename)
    return int((scores.max(axis=1) >= keys.MIN_SCORE).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=keys.data_dir())
    parser.add_argument("--export", action="store_true", help="Replace the local prediction snapshot")
    parser.add_argument("--fusion", action="store_true",
                        help="Also evaluate pooled + excerpt + DSP fusion. With --export, "
                             "write fused_keys.json instead of key_predictions.json.")
    parser.add_argument("--map-size", type=int, default=0,
                        help="Also compare 2D neighbourhoods on this many held-out tracks")
    args = parser.parse_args()
    root = args.data_dir
    try:
        fps, x, y, dsp, groups, ratios = cohort(root, references(root))
        excerpts = load_excerpts(root, fps) if args.fusion else None
        report = evaluate(x, y, dsp, groups, ratios, args.map_size, excerpts=excerpts)
        report.update(tracks=len(y), tagged=int((y >= 0).sum()))
        if args.export:
            report["exported_above_threshold"] = export(
                root, fps, x, y, excerpts=excerpts, dsp=dsp, groups=groups,
            )
        print(json.dumps(report, indent=2))
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
