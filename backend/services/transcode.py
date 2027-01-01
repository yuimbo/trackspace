"""Lossless → MP3 transcoding and audio probing via ffmpeg/ffprobe.

Uploads and the durable ``ingest`` job use this module to turn lossless files
into 320 kbps CBR MP3s before they enter a library. All error messages raised
from here are client-safe (no absolute paths, no subprocess stderr dumps).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from typing import Any

from backend.services import audio_formats

log = logging.getLogger(__name__)

_ENV_FFMPEG = "TRACKSPACE_FFMPEG"
_ENV_FFPROBE = "TRACKSPACE_FFPROBE"


class TranscodeError(RuntimeError):
    """Client-safe transcoding failure."""


def _binary(name: str) -> str | None:
    env = (_ENV_FFMPEG if name == "ffmpeg" else _ENV_FFPROBE)
    configured = (os.environ.get(env) or "").strip()
    if configured:
        resolved = shutil.which(configured)
        return resolved or (configured if os.path.isfile(configured) else None)
    return shutil.which(name)


def ffmpeg_available() -> bool:
    """True when both ffmpeg and ffprobe can be resolved."""
    return _binary("ffmpeg") is not None and _binary("ffprobe") is not None


def probe_audio(path: str) -> dict[str, Any] | None:
    """Return a compact ffprobe summary for *path*, or ``None`` on failure."""
    probe = _binary("ffprobe")
    if probe is None:
        return None
    cmd = [
        probe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        path,
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    try:
        data = json.loads(proc.stdout or "{}")
    except (ValueError, TypeError):
        return None

    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    audio = next(
        (s for s in streams if s.get("codec_type") == "audio"), None
    )
    if audio is None:
        return None

    def _int(value: Any) -> int:
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return 0

    def _float(value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    bit_rate = _int(fmt.get("bit_rate")) or _int(audio.get("bit_rate"))
    duration = _float(fmt.get("duration"))
    if duration <= 0:
        duration = _float(audio.get("duration"))
    return {
        "duration": duration,
        "codec_name": str(audio.get("codec_name") or ""),
        "channels": _int(audio.get("channels")),
        "sample_rate": _int(audio.get("sample_rate")),
        "bit_rate": bit_rate,
        "has_video": any(s.get("codec_type") == "video" for s in streams),
    }


def is_lossless_container(path: str) -> bool:
    """Whether *path* must be transcoded to MP3 before entering a library.

    Classification is by extension, except ``.m4a`` which can hold either
    lossless ALAC/FLAC or lossy AAC — those are probed.
    """
    ext = audio_formats.extension(path)
    if ext in audio_formats.LOSSLESS_EXTENSIONS:
        return True
    if ext in audio_formats.MP3_EXTENSIONS:
        return False
    if ext == ".m4a":
        info = probe_audio(path)
        if not info:
            return False
        return info.get("codec_name") in ("alac", "flac")
    return False


def transcode_to_mp3(
    src: str,
    dest: str,
    *,
    bitrate: str = "320k",
    timeout: int = 1800,
) -> None:
    """Transcode *src* to a CBR MP3 at *dest* atomically.

    Encodes into a temporary sibling of *dest*, verifies the output with
    :func:`probe_audio`, then ``os.replace``s it into place. Raises
    :class:`TranscodeError` (a ``RuntimeError``) with a client-safe message on
    any failure and leaves no temporary file behind.
    """
    ffmpeg = _binary("ffmpeg")
    if ffmpeg is None:
        raise TranscodeError("ffmpeg is not installed")

    dest_dir = os.path.dirname(os.path.abspath(dest)) or "."
    os.makedirs(dest_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=".transcode-", suffix=".mp3", dir=dest_dir
    )
    os.close(fd)

    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        src,
        "-map",
        "0:a:0",
        "-map",
        "0:v?",
        "-map_metadata",
        "0",
        "-id3v2_version",
        "3",
        "-c:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        "-c:v",
        "copy",
        tmp_path,
    ]

    try:
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise TranscodeError("Transcode timed out") from None
        except OSError:
            raise TranscodeError("Could not start ffmpeg") from None
        if proc.returncode != 0:
            log.warning(
                "ffmpeg transcode failed (rc=%s): %s",
                proc.returncode,
                (proc.stderr or "").strip()[:500],
            )
            raise TranscodeError("Transcode failed")

        info = probe_audio(tmp_path)
        if not info:
            raise TranscodeError("Transcode output could not be verified")
        if info.get("codec_name") != "mp3":
            raise TranscodeError("Transcode output is not an MP3")
        if info.get("duration", 0) <= 0:
            raise TranscodeError("Transcode output has no audio duration")
        bit_rate = int(info.get("bit_rate") or 0)
        # CBR 320k ffprobe averages can wobble a little on very short files.
        if not (280_000 <= bit_rate <= 420_000):
            raise TranscodeError("Transcode output bitrate is unexpected")
        os.replace(tmp_path, dest)
        tmp_path = ""
    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
