"""Read ID3 metadata once, independently of audio analysis."""

from __future__ import annotations

import math
import re
from typing import Any

from mutagen.id3 import ID3

METADATA_VERSION = 2  # v1 cache rows held only artist/title and fingerprint
_FIFTHS = ("C", "G", "D", "A", "E", "B", "F#", "Db", "Ab", "Eb", "Bb", "F")


def key_fifths_mode(label: str | None) -> tuple[int, int] | None:
    """Return tonic in fifths from C and major=1 for musical, Camelot or Open Key."""
    if not isinstance(label, str):
        return None
    label = label.strip().replace("♭", "b").replace("♯", "#")
    wheel = re.fullmatch(r"(0?[1-9]|1[0-2])\s*([AaBbDdMm])", label)
    if wheel:
        code = wheel[2].lower()
        # Camelot 8B and Open Key 1d are C. Relative minors share the
        # wheel position but their actual tonic sits three fifths ahead.
        position = int(wheel[1]) - (8 if code in "ab" else 1)
        minor = code in "am"
        return (position + 3 * minor) % 12, int(not minor)
    note = re.fullmatch(r"([a-gA-G])([b#]?)\s*(M|m|(?i:maj(?:or)?|min(?:or)?))?", label)
    if not note:
        return None
    fifths = _FIFTHS.index(note[1].upper()) + {"#": 7, "b": -7, "": 0}[note[2]]
    minor = note[3] == "m" or (note[3] or "").lower() in ("min", "minor")
    return fifths % 12, int(not minor)


def normalize_key(label: str | None) -> str | None:
    """Use the same enharmonic spelling as the DSP display labels."""
    result = key_fifths_mode(label)
    if result is None:
        return None
    fifths, major = result
    return _FIFTHS[fifths] + ("" if major else "m")


def read_all(path: str) -> dict[str, Any]:
    """Read display tags and optional DJ metadata without decoding audio."""
    data: dict[str, Any] = {"artist": "", "title": "", "metadata_version": METADATA_VERSION}
    try:
        id3 = ID3(path)
    except Exception:
        return data

    def first(frame: str) -> str:
        values = getattr(id3.get(frame), "text", ())
        return str(values[0]).strip() if values else ""

    data["artist"] = first("TPE1")
    data["title"] = first("TIT2")
    for frame in ("TSRC", "TXXX:ISRC"):
        code = first(frame).upper().replace("-", "").replace(" ", "")
        if re.fullmatch(r"[A-Z]{2}[A-Z0-9]{3}[0-9]{7}", code):
            data["isrc"] = code
            break
    for frame in ("TKEY", "TXXX:INITIALKEY", "TXXX:InitialKey", "TXXX:KEY"):
        key = normalize_key(first(frame))
        if key:
            data["embedded_key"] = key
            break
    for frame in ("TBPM", "TXXX:BPM"):
        try:
            bpm = float(first(frame))
        except ValueError:
            continue
        if math.isfinite(bpm) and bpm > 0:
            data["embedded_bpm"] = bpm
            break
    return data
