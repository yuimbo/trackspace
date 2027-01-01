"""Compare the active tempo snapshots with the original analysis, withholding ID3 BPM."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from backend import catalogue, key_predictions
from backend.benchmark_tempo import metrics, sample
from backend.tempo_resolver import resolve_tempo


def compare(rows, sections, references):
    """Same fingerprints and same denominator in each paired condition."""
    sources = Counter()
    ratios = {"all": [], "under_105": [], "105_to_159": [], "160_plus": [], "catalogue_available": []}
    octave_decisions = 0
    for fp, _, tag, audio in rows:
        if not tag:
            continue
        pulse = sections.get(fp)
        reference = references.get(fp)
        selected = resolve_tempo(audio=audio, sections=pulse, catalogue=reference)
        local = resolve_tempo(audio=audio, sections=pulse)
        sources[selected.source] += 1
        # Diagnostic count only. This tag-aware result is never scored.
        if resolve_tempo(audio=audio, sections=pulse, catalogue=reference, tag=tag) != selected:
            octave_decisions += 1
        triple = audio / tag, local.bpm / tag, selected.bpm / tag
        ratios["all"].append(triple)
        band = "under_105" if tag < 105 else "105_to_159" if tag < 160 else "160_plus"
        ratios[band].append(triple)
        if reference is not None:
            ratios["catalogue_available"].append(triple)

    report = {"tag_hidden_sources": dict(sources), "live_octave_decisions": octave_decisions}
    for group, values in ratios.items():
        report[group] = {
            label: metrics([v[i] for v in values])
            for i, label in enumerate(("cached", "sections_with_fallback", "resolved"))
        }
        report[group]["improved"] = sum(abs(a - 1) > .04 >= abs(b - 1) for a, _, b in values)
        report[group]["regressed"] = sum(abs(a - 1) <= .04 < abs(b - 1) for a, _, b in values)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=key_predictions.data_dir())
    args = parser.parse_args()
    root = args.data_dir
    rows = sample(root, limit=None, seed=42, include_untagged=False)
    if not rows:
        parser.error("No local tagged tracks with cached audio features")
    data = catalogue.read(root / catalogue.FILENAME)
    references = {
        fp: data["records"].get(code, {}).get("bpm")
        for fp, code in data["by_fp"].items()
    }
    print(json.dumps(compare(rows, key_predictions.tempo_snapshot(root), references), indent=2))


if __name__ == "__main__":
    main()
