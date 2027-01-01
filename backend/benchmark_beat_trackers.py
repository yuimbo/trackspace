"""Compare optional local detectors with Trackspace using hidden local tempo tags."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from backend import catalogue, decode_stderr, key_predictions, tempo_detectors
from backend.benchmark_tempo import consensus, metrics, sample
from backend.embeddings.versions import FEATURES_VERSION
from backend.tempo_resolver import resolve_tempo

_processors = {}


def _init(detectors, checkpoint, device):
    _processors.clear()
    for name in detectors:
        _processors[name] = tempo_detectors.build(name, checkpoint=checkpoint, device=device)


def _track(path):
    try:
        duration = decode_stderr.librosa_get_duration(path=path)
    except Exception:
        return {}
    if not math.isfinite(duration) or duration < 36:
        return {}
    length = min(20., duration * .30)
    excerpts = {key: [] for key in _processors}
    for fraction in (.2, .5, .8):
        offset = duration * fraction - length / 2
        try:
            audio, _ = decode_stderr.librosa_load(path, offset=offset, duration=length,
                                                 mono=True, sr=tempo_detectors.SAMPLE_RATE)
        except Exception:
            continue
        if not len(audio) or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-5:
            continue
        for name, predict in _processors.items():
            try:
                result = predict(audio)
                bpm = result.get("bpm")
                if bpm is not None and math.isfinite(bpm) and 35 <= bpm <= 300:
                    excerpts[name].append(dict(result, offset=offset, duration=length))
            except Exception as error:
                print(f"{name} skipped a section ({type(error).__name__})", file=sys.stderr)
    results = {}
    for detector, sections in excerpts.items():
        if not sections:
            continue
        vote = consensus([section["bpm"] for section in sections])
        result = dict(excerpts=sections, bpm=vote["bpm"] if vote else None, votes=vote["votes"] if vote else 0)
        confidence = [value for e in sections if (value := e.get("confidence")) is not None
                      and math.isfinite(value)]
        if confidence:
            result["confidence"] = float(np.median(confidence))
        results[detector] = result
    return results


def _resolved_baselines(root, rows):
    sections = key_predictions.tempo_snapshot(root)
    external = catalogue.read(root / catalogue.FILENAME)
    return {
        fp: resolve_tempo(
            audio=audio,
            sections=sections.get(fp),
            catalogue=external["records"].get(external["by_fp"].get(fp), {}).get("bpm"),
        ).bpm
        for fp, _, _, audio in rows
    }


def _report(rows, tracks, names, baseline=None):
    baseline = {} if baseline is None else baseline
    groups = {"all": [], "under_105": [], "105_to_159": [], "160_plus": []}
    for fp, _, tag, audio in rows:
        if tag and math.isfinite(tag) and 35 <= tag <= 300:
            row = (tag, audio, baseline.get(fp, audio), tracks.get(fp, {}))
            groups["all"].append(row)
            groups["under_105" if tag < 105 else "105_to_159" if tag < 160 else "160_plus"].append(row)
    report = {}
    for split, group in groups.items():
        stats = {
            "cached": metrics([audio / tag for tag, audio, _, _ in group]),
            "resolved": metrics([resolved / tag for tag, _, resolved, _ in group]),
        }
        for name in names:
            estimates = [(tag, audio, resolved, track.get(name, {}).get("bpm"))
                         for tag, audio, resolved, track in group]
            stats[name] = {
                "accepted": metrics([bpm / tag for tag, _, _, bpm in estimates if bpm is not None]),
                "paired_cached": metrics([audio / tag for tag, audio, _, bpm in estimates if bpm is not None]),
                "paired_resolved": metrics([resolved / tag for tag, _, resolved, bpm in estimates if bpm is not None]),
                "with_cached_fallback": metrics([(bpm if bpm is not None else audio) / tag
                                                 for tag, audio, _, bpm in estimates]),
                "with_resolved_fallback": metrics([(bpm if bpm is not None else resolved) / tag
                                                   for tag, _, resolved, bpm in estimates]),
            }
        report[split] = stats
    return report


def _export(path, tracks, detectors, processed=None):
    processed = set(tracks) if processed is None else processed
    if path.exists():
        previous = json.loads(path.read_text())
        if previous.get("version") == tempo_detectors.VERSION and previous.get("features_version") == FEATURES_VERSION:
            # Merge distinct detector runs over matching fingerprints while
            # preventing failed or abstaining newer estimates from going stale.
            for fingerprint, estimates in previous["tracks"].items():
                current = tracks.setdefault(fingerprint, {})
                for name, estimate in estimates.items():
                    if name not in detectors or fingerprint not in processed:
                        current[name] = estimate
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
    try:
        with temporary.open("w") as out:
            json.dump(dict(version=tempo_detectors.VERSION, features_version=FEATURES_VERSION, tracks=tracks),
                      out, allow_nan=False, separators=(",", ":"))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=key_predictions.data_dir())
    parser.add_argument("--detector", choices=tempo_detectors.DETECTORS, action="append")
    parser.add_argument("--beat-this-checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--include-untagged", action="store_true")
    parser.add_argument("--cohort", type=Path, help="JSON list of fingerprints to analyse")
    parser.add_argument("--export", type=Path, help="Write detector snapshot at this path")
    parser.add_argument("--score-snapshot", type=Path, help="Score an existing snapshot without decoding audio")
    args = parser.parse_args()
    if not args.detector and not args.score_snapshot:
        parser.error("Choose at least one detector or provide --score-snapshot")
    if args.limit < 1 or args.workers < 1:
        parser.error("limit and workers must be positive")
    rows = sample(args.data_dir, None if args.cohort else args.limit, args.seed,
                  args.include_untagged or args.cohort is not None)
    if args.cohort:
        selected = set(json.loads(args.cohort.read_text()))
        rows = [row for row in rows if row[0] in selected]
    if not rows:
        parser.error("No local recordings available for the selected sample")
    if args.score_snapshot:
        snapshot = json.loads(args.score_snapshot.read_text())
        if snapshot.get("version") != tempo_detectors.VERSION or snapshot.get("features_version") != FEATURES_VERSION:
            parser.error("Incompatible beat detector snapshot")
        tracks = snapshot["tracks"]
        names = args.detector or tempo_detectors.DETECTORS
        baseline = _resolved_baselines(args.data_dir, rows)
        print(json.dumps(dict(sampled=len(rows), report=_report(rows, tracks, names, baseline)), indent=2))
        return
    initargs = (args.detector, args.beat_this_checkpoint, args.device)
    if args.workers == 1:
        _init(*initargs)
        results = map(_track, (r[1] for r in rows))
        tracks = _collect(rows, results)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=initargs) as pool:
            tracks = _collect(rows, pool.map(_track, (r[1] for r in rows)))
    if args.export and tracks:
        _export(args.export, tracks, args.detector, {row[0] for row in rows})
    baseline = _resolved_baselines(args.data_dir, rows)
    print(json.dumps(dict(sampled=len(rows), report=_report(rows, tracks, args.detector, baseline)), indent=2))


def _collect(rows, results):
    tracks = {}
    for index, ((fp, _, _, _), result) in enumerate(zip(rows, results), start=1):
        if result:
            tracks[fp] = result
        if index % 20 == 0:
            print(f"Checked {index}/{len(rows)} tracks", file=sys.stderr, flush=True)
    return tracks


if __name__ == "__main__":
    main()
