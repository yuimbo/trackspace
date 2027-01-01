"""Read embedded metadata once, independently of audio analysis.

MP3 files keep the original ID3-only path byte-for-byte (cached rows stay
valid).  Other accepted audio formats are read through ``mutagen.File``.
"""

from __future__ import annotations

import math
import re
from typing import Any

from mutagen.id3 import ID3

from backend.services.audio_formats import extension, is_audio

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


def _first_id3(id3: ID3, frame: str) -> str:
    values = getattr(id3.get(frame), "text", ())
    return str(values[0]).strip() if values else ""


def _apply_id3(id3: ID3, data: dict[str, Any]) -> dict[str, Any]:
    data["artist"] = _first_id3(id3, "TPE1")
    data["title"] = _first_id3(id3, "TIT2")
    for frame in ("TSRC", "TXXX:ISRC"):
        code = _first_id3(id3, frame).upper().replace("-", "").replace(" ", "")
        if re.fullmatch(r"[A-Z]{2}[A-Z0-9]{3}[0-9]{7}", code):
            data["isrc"] = code
            break
    for frame in ("TKEY", "TXXX:INITIALKEY", "TXXX:InitialKey", "TXXX:KEY"):
        key = normalize_key(_first_id3(id3, frame))
        if key:
            data["embedded_key"] = key
            break
    for frame in ("TBPM", "TXXX:BPM"):
        try:
            bpm = float(_first_id3(id3, frame))
        except ValueError:
            continue
        if math.isfinite(bpm) and bpm > 0:
            data["embedded_bpm"] = bpm
            break
    return data


def _tag_strings(value: Any) -> list[str]:
    """Flatten a mutagen tag value (bytes/freeform/ASF attrs/lists) to strings."""
    if hasattr(value, "value"):  # mutagen.asf attribute wrappers
        return _tag_strings(value.value)
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value).split(b"\x00", 1)[0]
        try:
            return [raw.decode("utf-8")]
        except UnicodeDecodeError:
            return [raw.decode("latin-1")]
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            out.extend(_tag_strings(item))
        return out
    if value is None:
        return []
    return [str(value)]


def _norm_tag_key(key: Any) -> str:
    text = str(key).lower()
    # MP4 freeform keys: "----:com.apple.iTunes:ISRC" -> "isrc".
    if text.startswith("----:"):
        text = text.rsplit(":", 1)[-1]
    # ASF keys: "WM/InitialKey" -> "initialkey".
    if text.startswith("wm/"):
        text = text[3:]
    return text


def _apply_generic(tags: Any, data: dict[str, Any]) -> dict[str, Any]:
    entries: dict[str, list[str]] = {}
    if tags is not None:
        try:
            items = tags.items()
        except Exception:
            items = []
        for key, value in items:
            entries.setdefault(_norm_tag_key(key), []).extend(_tag_strings(value))

    def first(*keys: str) -> str:
        for key in keys:
            for value in entries.get(key, ()):
                if value.strip():
                    return value.strip()
        return ""

    data["artist"] = first("artist", "author", "\xa9art")
    data["title"] = first("title", "\xa9nam")
    code = first("isrc").upper().replace("-", "").replace(" ", "")
    if re.fullmatch(r"[A-Z]{2}[A-Z0-9]{3}[0-9]{7}", code):
        data["isrc"] = code
    key = normalize_key(first("initialkey", "key"))
    if key:
        data["embedded_key"] = key
    try:
        bpm = float(first("bpm"))
    except ValueError:
        bpm = float("nan")
    if math.isfinite(bpm) and bpm > 0:
        data["embedded_bpm"] = bpm
    return data


def _read_non_mp3(path: str, data: dict[str, Any]) -> dict[str, Any]:
    try:
        import mutagen

        audio = mutagen.File(path)
    except Exception:
        return data
    if audio is None:
        return data
    tags = getattr(audio, "tags", None)
    if isinstance(tags, ID3):
        return _apply_id3(tags, data)
    return _apply_generic(tags, data)


def read_all(path: str) -> dict[str, Any]:
    """Read display tags and optional DJ metadata without decoding audio."""
    data: dict[str, Any] = {"artist": "", "title": "", "metadata_version": METADATA_VERSION}
    if extension(path) != ".mp3" and is_audio(path):
        return _read_non_mp3(path, data)
    try:
        id3 = ID3(path)
    except Exception:
        return data
    return _apply_id3(id3, data)
