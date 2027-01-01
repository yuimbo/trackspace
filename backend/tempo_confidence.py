"""Agreement between tempo estimates for the chosen metrical level."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from statistics import median
from typing import Literal

from backend.embeddings.versions import FEATURES_VERSION
from backend.tuning import BPM_HI, BPM_LO

FILENAME = "tempo_evidence.json"
VERSION = 1
Confidence = Literal["high", "medium", "low", "unknown"]


@dataclass(frozen=True)
class Evidence:
    grid: tuple[tuple[float, float, float], ...] = ()
    trackers: tuple[float, ...] = ()


@dataclass(frozen=True)
class Assessment:
    confidence: Confidence
    alternative: float | None = None


def _bpm(value) -> bool:
    return type(value) in (float, int) and BPM_LO <= value <= BPM_HI


def _unit(value) -> bool:
    return type(value) in (float, int) and 0 <= value <= 1


def _near(left: float, right: float) -> bool:
    return abs(left - right) <= .02 * min(left, right)


def _trackers_vote(values: tuple[float, ...]) -> float | None:
    for value in values:
        agreeing = [other for other in values if _near(value, other)]
        if len(agreeing) >= 2 and len(agreeing) > len(values) / 2:
            vote = float(median(agreeing))
            if all(_near(item, vote) for item in agreeing):
                return vote
    return None


def parse_evidence(row) -> Evidence:
    if not isinstance(row, dict):
        return Evidence()
    grid = row.get("grid")
    trackers = row.get("trackers")
    candidates = []
    for item in grid if isinstance(grid, list) else ():
        if (isinstance(item, list) and len(item) == 3 and _bpm(item[0])
                and _unit(item[1]) and _unit(item[2])):
            candidates.append(tuple(item))
    candidates.sort(key=lambda item: item[1], reverse=True)
    return Evidence(tuple(candidates), tuple(value for value in trackers if _bpm(value))
                    if isinstance(trackers, list) else ())


@lru_cache(maxsize=4)
def evidence_snapshot(root: Path) -> dict[str, Evidence]:
    try:
        raw = json.loads((root / FILENAME).read_text())
        if raw.get("version") == VERSION and raw.get("features_version") == FEATURES_VERSION:
            return {fp: parse_evidence(row) for fp, row in raw["tracks"].items()}
    except (OSError, ValueError, AttributeError, KeyError):
        pass
    return {}


def assess(bpm: float, *, audio=None, sections=None, catalogue=None, evidence=None) -> Assessment:
    """Rate corroboration at this BPM. Embedded tags and model scores never vote."""
    evidence = evidence or Evidence()
    # Group optional trackers into one vote. They typically listen to the same
    # excerpts, and Essentia's two algorithms should not dominate the summary.
    tracker = _trackers_vote(evidence.trackers)
    grid = [(value, score) for value, score, stability in evidence.grid if score >= .15 and stability >= .70]
    supported = bool(grid and any(_near(value, bpm) and score >= .75 * grid[0][1]
                                  for value, score in grid))
    competing = [(value, score) for value, score in grid if not _near(value, bpm)]
    dominant = grid[0][0] if grid and (len(grid) == 1 or grid[1][1] < .85 * grid[0][1]) else None
    votes = [value for value in (audio, sections, catalogue, tracker, dominant) if _bpm(value)]
    agrees = sum(_near(value, bpm) for value in votes)
    opposes = len(votes) - agrees
    if agrees >= 3 or (agrees >= 2 and opposes == 0):
        confidence = "high"
    elif agrees >= 2 or (agrees and supported) or (supported and opposes == 0):
        confidence = "medium"
    elif votes or supported:
        confidence = "low"
    else:
        confidence = "unknown"
    alternatives = list(dict.fromkeys(value for value in votes if not _near(value, bpm)))
    if competing:
        alternatives.append(competing[0][0])
    alternative = max(alternatives, default=None, key=lambda value: (
        sum(_near(other, value) for other in votes),
        any(_near(other, value) for other, _ in competing),
        any(_near(value * factor, bpm) for factor in (.5, 2)),
    ))
    return Assessment(confidence, round(alternative, 2) if alternative else None)
