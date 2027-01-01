"""Single source of truth for audio file extensions and their storage class.

The library used to accept only ``.mp3``. With uploads, lossless files are
transcoded to 320 kbps CBR MP3 before entering the library and lossy non-MP3
files (m4a/aac/ogg/opus/...) are kept in their original format and decoded
natively (soundfile → librosa → ffmpeg fallback), so scanning, watching and the
upload classifier all need the same extension table.
"""

from __future__ import annotations

import os

#: Extensions served/stored/analysed as audio (includes lossless formats for
#: admin roots that already contain them; uploads transcode those to MP3).
LOSSLESS_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".flac",
        ".wav",
        ".wave",
        ".aiff",
        ".aif",
        ".alac",
        ".ape",
        ".wv",
        ".dsf",
        ".dff",
        ".tta",
    }
)
MP3_EXTENSIONS: frozenset[str] = frozenset({".mp3"})
#: Lossy non-MP3 formats kept in their original container. ``.m4a`` may hold
#: ALAC (lossless) or AAC; uploads probe the codec to decide whether to
#: transcode, while the library scanner accepts any of them.
LOSSY_EXTENSIONS: frozenset[str] = frozenset(
    {".m4a", ".aac", ".ogg", ".oga", ".opus", ".wma"}
)
AUDIO_EXTENSIONS: frozenset[str] = (
    MP3_EXTENSIONS | LOSSLESS_EXTENSIONS | LOSSY_EXTENSIONS
)
#: Accepted by the scanner (existing library files) but rejected for uploads:
#: browsers cannot play WMA in the `<audio>` preview and uploads have no
#: lossy transcode path.
UPLOAD_EXCLUDED_EXTENSIONS: frozenset[str] = frozenset({".wma"})

#: Classification tags returned by :func:`classify`.
CLASS_MP3 = "mp3"
CLASS_LOSSLESS = "lossless"
CLASS_LOSSY = "lossy"
CLASS_IGNORE = "ignore"


def extension(name: str) -> str:
    """Lower-cased extension of a path or filename (``".mp3"``), or ``""``."""
    return os.path.splitext(name or "")[1].lower()


def is_audio(name: str) -> bool:
    """True when *name* has an accepted audio extension."""
    return extension(name) in AUDIO_EXTENSIONS


def is_uploadable(name: str) -> bool:
    """True when *name* can be uploaded (audio and browser-previewable)."""
    return is_audio(name) and extension(name) not in UPLOAD_EXCLUDED_EXTENSIONS


def classify(name: str) -> str:
    """Classify *name* as mp3 / lossless / lossy / ignore.

    ``.m4a`` is classified as lossy by extension because AAC is the common
    case; the upload/transcode layer probes the codec to catch ALAC.
    """
    ext = extension(name)
    if ext in MP3_EXTENSIONS:
        return CLASS_MP3
    if ext in LOSSLESS_EXTENSIONS:
        return CLASS_LOSSLESS
    if ext in LOSSY_EXTENSIONS:
        return CLASS_LOSSY
    return CLASS_IGNORE


def replace_with_mp3(path: str) -> str:
    """Sibling ``.mp3`` path for a lossless source file."""
    base, _ext = os.path.splitext(path)
    return base + ".mp3"
