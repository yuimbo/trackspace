"""Cross-check Trackspace keys with an audio-only CNN and blind local reviews.

Run python -m backend.validate_keys --per-group 10 --review for the legacy
library. The HTML review file uses local file URLs. Keep it private.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import tempfile
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np

from backend import decode_stderr, key_predictions as keys, metadata
from backend.embeddings.versions import FEATURES_VERSION
from backend.services.library_context import LEGACY_LIBRARY_ID, current_library_id

GROUPS = ("major_tag", "minor_tag", "no_tag")
_LOCAL = threading.local()


def _db(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def sample(root, count, seed):
    """Sample equal numbers by tag mode plus untagged, excluding duplicate audio."""
    if current_library_id() != LEGACY_LIBRARY_ID:
        raise ValueError("This offline benchmark supports only the legacy library")
    # roots.json contains only legacy roots. Never enumerate other users' files.
    roots = tuple(Path(p).resolve() for p in json.loads((root / "roots.json").read_text())["roots"])
    dsp = {}
    with _db(root / "audio_features.db") as db:
        for fp, blob in db.execute(
            "SELECT fingerprint, features FROM audio_features WHERE features_version=? AND length(features)=24",
            (FEATURES_VERSION,),
        ):
            _, c, s, mode, _, _ = np.frombuffer(blob, np.float32)
            if np.isfinite([c, s, mode]).all() and (c or s):
                fifth = round(math.atan2(s, c) * 6 / math.pi) % 12
                dsp[fp] = keys.LABELS[fifth + (12 if mode < .5 else 0)]
    with _db(root / "track_cache.db") as db:
        candidates = db.execute(
            "SELECT path,mtime,json_extract(data,'$.fingerprint') FROM track_cache ORDER BY path"
        ).fetchall()
    rng = np.random.default_rng(seed)
    rng.shuffle(candidates)
    used, counts, rows = set(), Counter(), []
    fused = keys._load(root / keys.FUSED_FILENAME)
    pooled = keys._load(root / keys.FILENAME)
    for path, mtime, fp in candidates:
        if fp in used or fp not in dsp:
            continue
        p = Path(path)
        if not any(p.is_relative_to(r) for r in roots):
            continue
        try:
            if not any(p.resolve().is_relative_to(r) for r in roots):
                continue
            stat = p.stat()
            if abs(stat.st_mtime - mtime) > .01 or not getattr(stat, "st_blocks", 1):
                continue
        except OSError:
            continue
        used.add(fp)
        tag = metadata.read_all(path).get("embedded_key")
        group = "no_tag" if not tag else "minor_tag" if tag.endswith("m") else "major_tag"
        if counts[group] >= count:
            continue
        rows.append(dict(fp=fp, path=path, group=group, tag=tag, dsp=dsp[fp],
                         current=tag or fused.get(fp) or pooled.get(fp) or dsp[fp]))
        counts[group] += 1
        if len(rows) == count * len(GROUPS):
            break
    rng.shuffle(rows)
    return rows


def _processor():
    if not hasattr(_LOCAL, "cnn"):
        from backend.embeddings.madmom_tempo import _apply_madmom_runtime_shims
        _apply_madmom_runtime_shims()
        from madmom.features.key import CNNKeyRecognitionProcessor, KEY_LABELS
        _LOCAL.cnn = CNNKeyRecognitionProcessor()
        _LOCAL.labels = [metadata.normalize_key(k) for k in KEY_LABELS]
    return _LOCAL.cnn, _LOCAL.labels


def analyse(path):
    """Use only the waveform, independently of Trackspace's DSP and training."""
    cnn, labels = _processor()
    try:
        duration = decode_stderr.librosa_get_duration(path=path)
        if not math.isfinite(duration) or duration < 30:
            return []
    except Exception:
        return []
    sections = []
    for fraction in (.2, .5, .8):
        try:
            audio, _ = decode_stderr.librosa_load(
                path, offset=duration * fraction - 5, duration=10, sr=44100, mono=True,
            )
            if len(audio) < 9 * 44100 or not np.isfinite(audio).all() or np.max(np.abs(audio)) < .001:
                continue
            scores = cnn(audio).ravel()
            if scores.size == 24 and np.isfinite(scores).all():
                sections.append(dict(position=fraction, key=labels[int(scores.argmax())],
                                     scores=dict(zip(labels, scores.tolist()))))
        except Exception:
            continue
    return sections


def consensus(sections):
    votes = Counter(s["key"] for s in sections)
    return next((k for k, n in votes.items() if n >= 2), None)


def run(rows, workers):
    _processor()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (row, sections) in enumerate(zip(rows, pool.map(analyse, (r["path"] for r in rows)))):
            row["sections"] = sections
            row["cnn"] = consensus(sections)
            if (i + 1) % 12 == 0:
                print(f"Checked {i + 1} of {len(rows)}", flush=True)
    return rows


def save(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as out:
        json.dump(payload, out, allow_nan=False)
    os.replace(out.name, path)


def summarize(rows, reviews=None):
    """Report separate denominators. Uncertain reviews never count as errors."""
    def compare(subset):
        counts = {"sample": len(subset)}
        reference = [(row, row["cnn"] if reviews is None else reviews.get(row["fp"]))
                     for row in subset]
        certain = [(row, label) for row, label in reference if label in keys.LABELS]
        counts["labelled"] = len(certain)
        for field in ("current", "dsp", "tag", "cnn"):
            if field == "cnn" and reviews is None:
                continue
            pairs = [(r[field], label) for r, label in certain if r.get(field)]
            exact = sum(a == b for a, b in pairs)
            counts[field] = dict(n=len(pairs), exact=exact,
                                 agreement=round(exact / len(pairs), 4) if pairs else None)
        return counts

    return {group: compare([r for r in rows if r["group"] == group]) for group in GROUPS}


def read_reviews(path, rows):
    reviews = json.loads(path.read_text())
    known = {r["fp"] for r in rows}
    if not isinstance(reviews, dict) or not reviews:
        raise ValueError("Provide a non-empty fingerprint to key mapping")
    clean = {}
    for fp, value in reviews.items():
        if fp not in known:
            raise ValueError("Review does not match the saved sample")
        label = "?" if value == "?" else metadata.normalize_key(value)
        if label is None:
            raise ValueError("Use a musical key, Camelot code or ? for uncertainty")
        clean[fp] = label
    return clean


def write_review(path, rows):
    # No estimates, file tags or reference labels in the generated page.
    payload = [{"id": r["fp"], "url": Path(r["path"]).as_uri()} for r in rows]
    template = Path(__file__).with_name("key_review.html").read_text()
    contents = template.replace("__TRACK_LIST__", json.dumps(payload).replace("<", r"\u003c"))
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as out:
        out.write(contents)
    os.replace(out.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=keys.data_dir())
    parser.add_argument("--per-group", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--review", action="store_true", help="Write private blind review HTML")
    mode.add_argument("--score", type=Path, help="Compare the last run with listener labels")
    args = parser.parse_args()
    if min(args.per_group, args.workers) < 1:
        parser.error("Use positive sample and worker counts")
    root = args.data_dir
    snapshot = root / "key_validation.json"
    try:
        if args.score:
            rows = json.loads(snapshot.read_text())["rows"]
            reviews = read_reviews(args.score, rows)
            report = dict(reference="listener", reviewed=len(reviews),
                          uncertain=sum(v == "?" for v in reviews.values()),
                          groups=summarize(rows, reviews))
        else:
            rows = sample(root, args.per_group, args.seed)
            if not rows:
                parser.error("No locally available, analysed tracks in the legacy library")
            run(rows, args.workers)
            if not any(r["sections"] for r in rows):
                parser.error("No excerpts could be analysed. Check audio access and madmom.")
            save(snapshot, dict(version=1, seed=args.seed, rows=[
                {k: v for k, v in row.items() if k != "path"} for row in rows
            ]))
            if args.review:
                write_review(root / "key_review.html", rows)
            report = dict(reference="madmom audio-only consensus", groups=summarize(rows))
    except (OSError, sqlite3.Error, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
