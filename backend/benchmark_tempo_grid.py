"""Compare longer local beat-grid analysis with the current tag-hidden resolver."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import tempfile

from backend import catalogue, key_predictions, tempo_grid
from backend.benchmark_tempo import metrics, sample
from backend.embeddings.versions import FEATURES_VERSION
from backend.tempo_resolver import resolve_tempo
from backend.tuning import BPM_LO, BPM_HI


def choose(rows, limit, per_group, rhythm_priority, root):
    if rhythm_priority:
        from backend.benchmark_rhythm import library
        labelled = library(root)
        rows = [row for row in rows if all(labelled.get(row[0], ("", "")))]
    if not per_group:
        return rows[:limit]
    groups = {name: [] for name in ("slow", "middle", "fast", "untagged")}
    for row in rows:
        tag = row[2]
        group = band(tag)
        if len(groups[group]) < per_group:
            groups[group].append(row)
    return [row for group in groups.values() for row in group][:limit]


def band(tag):
    if type(tag) not in (int, float) or not BPM_LO <= tag <= BPM_HI:
        return "untagged"
    return "slow" if tag < 105 else "middle" if tag < 160 else "fast"


def precision_metrics(readings):
    results = metrics([bpm / tag for bpm, tag in readings])
    results["within_1pct"] = sum(abs(bpm / tag - 1) <= .01 for bpm, tag in readings)
    results["within_point_1_bpm"] = sum(abs(bpm - tag) <= .1 for bpm, tag in readings)
    return results


def _snapshot(path, tracks, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            json.dump(dict(version=tempo_grid.VERSION, features_version=FEATURES_VERSION,
                           config=config, descriptors=tempo_grid.DESCRIPTORS, tracks=tracks),
                      out, allow_nan=False, separators=(",", ":"))
            out.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def benchmark(rows, root, workers, config, output=None, reuse=False, checkpoint=100, report_only=False):
    cached = key_predictions.tempo_snapshot(root)
    catalogue_snapshot = catalogue.read(root / catalogue.FILENAME)
    references = {
        fp: catalogue_snapshot["records"].get(code, {}).get("bpm")
        for fp, code in catalogue_snapshot["by_fp"].items()
    }
    tracks = {}
    if report_only and (output is None or not output.is_file()):
        raise ValueError("No grid snapshot to score")
    if (reuse or report_only) and output is not None and output.exists():
        previous = json.loads(output.read_text())
        if (isinstance(previous, dict)
                and previous.get("version") == tempo_grid.VERSION
                and previous.get("features_version") == FEATURES_VERSION
                and isinstance(previous.get("tracks"), dict)
                and (report_only or previous.get("config") == config)):
            tracks.update(previous["tracks"])
        elif report_only:
            raise ValueError("Grid snapshot uses an incompatible analysis version")

    def extract(row):
        fp, path, _, audio = row
        try:
            return tempo_grid.analyse(path, (audio, cached.get(fp)), **config)
        except Exception:
            return None

    pending = [] if report_only else [row for row in rows if row[0] not in tracks]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (row, result) in enumerate(zip(pending, pool.map(extract, pending)), 1):
            if result is not None:
                tracks[row[0]] = result
            if checkpoint and i % checkpoint == 0:
                if output is not None:
                    _snapshot(output, tracks, config)
                print(f"Analysed {i}/{len(pending)} recordings ({len(tracks)} cached)", flush=True)
    if not report_only and output is not None and tracks:
        _snapshot(output, tracks, config)

    results = {}
    for group in ("all", "slow", "middle", "fast", "grid_paired"):
        baseline, direct, potential = [], [], []
        for fp, _, tag, audio in rows:
            row = tracks.get(fp, {})
            if band(tag) == "untagged" or group not in ("all", band(tag), "grid_paired"):
                continue
            if group == "grid_paired" and not row.get("bpm"):
                continue
            current = resolve_tempo(audio=audio, sections=cached.get(fp), catalogue=references.get(fp)).bpm
            baseline.append((current, tag))
            direct.append((row.get("bpm") or current, tag))
            possible = [current, *[candidate["bpm"] for candidate in row.get("candidates", [])]]
            nearest = min(possible, key=lambda value: abs(math.log(value / tag)))
            potential.append((nearest, tag))
        results[group] = dict(current=precision_metrics(baseline), grid_with_fallback=precision_metrics(direct),
                              best_possible_candidate=precision_metrics(potential))
    return dict(sampled=len(rows), grid_available=sum(bool(tracks.get(row[0], {}).get("bpm"))
                                                     for row in rows), **results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=key_predictions.data_dir())
    parser.add_argument("--limit", type=int, default=600)
    parser.add_argument("--per-group", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--window", type=float, default=32.)
    parser.add_argument("--positions", type=float, nargs="+", default=[.25, .55, .8])
    parser.add_argument("--rhythm-priority", action="store_true", help="Only sample artist-labelled GENRES tracks")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--output", type=Path, help="Override the default export location")
    parser.add_argument("--reuse", action="store_true", help="Reuse rows with the same extraction parameters")
    parser.add_argument("--report-only", action="store_true", help="Score an existing snapshot without decoding")
    args = parser.parse_args()
    if (args.limit < 1 or args.workers < 1 or not 10 <= args.window <= 300
            or any(not 0 <= position <= 1 for position in args.positions)
            or (args.per_group is not None and args.per_group < 1)):
        parser.error("Use positive limits and workers, a 10–300 second window and positions from 0 to 1.")
    root = args.data_dir
    rows = choose(sample(root, None, args.seed, include_untagged=True),
                  args.limit, args.per_group, args.rhythm_priority, root)
    if not rows:
        parser.error("No local recordings available for the requested cohort")
    output = args.output or (root / "tempo_grid.json" if args.export or args.report_only else None)
    config = dict(window=args.window, positions=args.positions)
    try:
        report = benchmark(rows, root, args.workers, config, output, args.reuse,
                           report_only=args.report_only)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
