"""One display tempo per recording, preserving all raw estimates."""
from __future__ import annotations

from typing import Literal, NamedTuple, TypeGuard

from backend.tuning import BPM_HI, BPM_LO


class Tempo(NamedTuple):
    bpm: float
    source: Literal["catalogue", "sections", "audio", "tag"]


def _valid(value: float | None) -> TypeGuard[float]:
    # The spiral has a finite radius. Never project malformed estimates onto its edge.
    return type(value) in (float, int) and BPM_LO <= value <= BPM_HI


def _agree(a: float, b: float) -> bool:
    return abs(a - b) <= 0.02 * min(a, b)


def resolve_tempo(*, audio: float | None = None, sections: float | None = None,
                  catalogue: float | None = None, tag: float | None = None) -> Tempo | None:
    """Prefer a matched catalogue tempo unless both local detectors disagree in unison.

    A file tag can settle half/double ambiguity between actual candidates, or
    stand in when there are no estimates. It cannot manufacture a new tempo
    from a conflicting estimate. All callers retain fractional resolution.
    """
    estimates = []
    if _valid(catalogue):
        estimates.append(Tempo(catalogue, "catalogue"))
    if _valid(sections):
        estimates.append(Tempo(sections, "sections"))
    if _valid(audio):
        estimates.append(Tempo(audio, "audio"))
    if not estimates:
        return Tempo(tag, "tag") if _valid(tag) else None

    selected = estimates[0]
    if len(estimates) == 3:
        external, pulse, cached = estimates
        if (_agree(pulse.bpm, cached.bpm) and not _agree(external.bpm, pulse.bpm)
                and not _agree(external.bpm, cached.bpm)):
            selected = pulse
    if _valid(tag) and not _agree(tag, selected.bpm):
        for other in estimates:
            if _agree(tag, other.bpm) and (
                _agree(other.bpm * 2, selected.bpm) or _agree(other.bpm, selected.bpm * 2)
            ):
                return other
    return selected
