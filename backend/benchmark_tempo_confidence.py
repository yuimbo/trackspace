"""Export tempo evidence and measure agreement bands with BPM tags withheld."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

from backend import catalogue, key_predictions, tempo_confidence
from backend.benchmark_tempo import sample
from backend.embeddings.versions import FEATURES_VERSION
from backend.tempo_resolver import ranked_snapshot, resolve_tempo
from backend.tuning import BPM_HI, BPM_LO


def _tracks(root, filename):
    # Raw detector exports share the evidence version and feature version.
    try:
        data = json.loads((root / filename).read_text())
        if data.get("version") == 1 and data.get("features_version") == FEATURES_VERSION:
            return data["tracks"]
    except (OSError, ValueError, KeyError, AttributeError):
        pass
    return {}


def bundle(root):
    grids = _tracks(root, "tempo_grid.json")
    trackers = _tracks(root, "beat_trackers.json")
    return {
        fp: {
            "grid": [[row.get("bpm"), row.get("score"), row.get("stability")]
                     for row in grids.get(fp, {}).get("candidates", [])],
            "trackers": [row.get("bpm") for row in trackers.get(fp, {}).values()],
        }
        for fp in grids.keys() | trackers.keys()
    }


def compare(rows, evidence, ranked, sections, references):
    results = {band: {level: Counter(n=0, matches=0) for level in
                      ("high", "medium", "low", "unknown")}
               for band in ("all", "slow", "middle", "fast")}
    for fp, _, tag, audio in rows:
        if type(tag) not in (int, float) or not BPM_LO <= tag <= BPM_HI:
            continue
        evidence_args = dict(audio=audio, sections=sections.get(fp), catalogue=references.get(fp))
        chosen = resolve_tempo(**evidence_args, ranked=ranked.get(fp))
        if chosen is None:
            continue
        assessment = tempo_confidence.assess(chosen.bpm, **evidence_args, evidence=evidence.get(fp))
        band = "slow" if tag < 105 else "middle" if tag < 160 else "fast"
        for scope in ("all", band):
            counts = results[scope][assessment.confidence]
            counts["n"] += 1
            counts["matches"] += abs(chosen.bpm / tag - 1) <= .04
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=key_predictions.data_dir())
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    root = args.data_dir
    records = bundle(root)
    raw = catalogue.read(root / catalogue.FILENAME)
    references = {fp: raw["records"].get(code, {}).get("bpm") for fp, code in raw["by_fp"].items()}
    rows = sample(root, None, 42, False)
    parsed = {fp: tempo_confidence.parse_evidence(row) for fp, row in records.items()}
    print(json.dumps(compare(rows, parsed, ranked_snapshot(root), key_predictions.tempo_snapshot(root),
                             references), indent=2))
    if args.export and records:
        with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as handle:
            path = Path(handle.name)
            try:
                json.dump(dict(version=tempo_confidence.VERSION, features_version=FEATURES_VERSION,
                               tracks=records), handle, separators=(",", ":"), allow_nan=False)
                handle.close()
                os.replace(path, root / tempo_confidence.FILENAME)
            finally:
                path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
