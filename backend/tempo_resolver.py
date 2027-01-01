"""One display tempo per recording, preserving all raw estimates."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal, NamedTuple, TypeGuard

from backend.embeddings.versions import FEATURES_VERSION
from backend.tuning import BPM_HI, BPM_LO


class Tempo(NamedTuple):
    bpm: float
    source: Literal["catalogue", "sections", "audio", "tag", "ranked"]


def _valid(value: float | None) -> TypeGuard[float]:
    # The spiral has a finite radius. Never project malformed estimates onto its edge.
    return type(value) in (float, int) and BPM_LO <= value <= BPM_HI


def _agree(a: float, b: float) -> bool:
    return abs(a - b) <= 0.02 * min(a, b)


@lru_cache(maxsize=4)
def ranked_snapshot(root: Path) -> dict[str, float]:
    try:
        raw = json.loads((root / "ranked_tempo.json").read_text())
        if raw.get("version") == 1 and raw.get("features_version") == FEATURES_VERSION:
            return {fp: bpm for fp, bpm in raw["tracks"].items() if _valid(bpm)}
    except (OSError, ValueError, KeyError, AttributeError):
        pass
    return {}


def resolve_tempo(*, audio: float | None = None, sections: float | None = None,
                  catalogue: float | None = None, tag: float | None = None,
                  ranked: float | None = None) -> Tempo | None:
    """Prefer a matched catalogue tempo unless both local detectors disagree in unison.

    Tags can settle octave disputes, including a half/double reading of
    the beat tracker when the section detector follows a triplet pulse.
    They also stand in when there are no estimates.
    """
    estimates = []
    if _valid(catalogue):
        estimates.append(Tempo(catalogue, "catalogue"))
    if _valid(sections):
        estimates.append(Tempo(sections, "sections"))
    if _valid(audio):
        estimates.append(Tempo(audio, "audio"))
    if not estimates:
        if _valid(ranked):
            return Tempo(ranked, "ranked")
        return Tempo(tag, "tag") if _valid(tag) else None

    selected = estimates[0]
    if len(estimates) == 3:
        external, pulse, cached = estimates
        if (_agree(pulse.bpm, cached.bpm) and not _agree(external.bpm, pulse.bpm)
                and not _agree(external.bpm, cached.bpm)):
            selected = pulse
    # A dance-tempo prior can pull 87 or 174 BPM towards the triplet
    # subdivision at 116. Keep the beat tracker on this specific conflict.
    # An independently matched catalogue still has first priority.
    if (selected.source == "sections" and _valid(audio)
            and (_agree(selected.bpm * 3, audio * 2)
                 or _agree(selected.bpm * 3, audio * 4))):
        selected = Tempo(audio, "audio")
        if (not _valid(ranked) or ranked == audio or _valid(catalogue)) and _valid(tag) and (
                _agree(tag * 2, audio) or _agree(tag, audio * 2)):
            return Tempo(tag, "tag")
    if _valid(ranked) and not _valid(catalogue) and ranked != selected.bpm:
        if _valid(tag) and (_agree(tag * 2, ranked) or _agree(tag, ranked * 2)):
            for estimate in estimates:
                if _agree(tag, estimate.bpm):
                    return estimate
        return Tempo(ranked, "ranked")
    if _valid(tag) and not _agree(tag, selected.bpm):
        for other in estimates:
            if _agree(tag, other.bpm) and (
                _agree(other.bpm * 2, selected.bpm) or _agree(other.bpm, selected.bpm * 2)
            ):
                return other
    return selected
