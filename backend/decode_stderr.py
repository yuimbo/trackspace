"""Suppress libsndfile / libmpg123 chatter on the process stderr (fd 2).

Those libraries print ID3, Xing/VBR, and resync diagnostics directly to the C
runtime stderr, bypassing Python logging.  ``contextlib.redirect_stderr`` does
not help.  We temporarily ``dup2`` fd 2 to ``/dev/null`` or to an optional log
file while decoding.

``TRACKSPACE_DECODE_STDERR_LOG``
    If set to a filesystem path, captured output is appended there instead of
    discarded.  The directory is created as needed.

Redirection is process-wide and holds a lock so nested and concurrent decode
calls do not corrupt the saved fd.  Any other thread that writes to stderr
while the lock is held may interleave or briefly follow the redirected fd;
decode windows are typically short.

**The native MP3 open is not thread-safe.**  libsndfile's
``mpeg_decoder_init`` calls the global, non-thread-safe ``mpg123_init()`` on
*every* ``sf_open`` — libsndfile's own source flags this as
"*** FIXME - Threading issues ***".  Two analysis workers opening MP3s at once
(the ``features`` and ``maest`` stages do) race in mpg123's static layer-table
init and call through a half-written function pointer, killing the process with
SIGBUS.  ``_open_soundfile`` serialises the open; reads on an already-open
handle use per-handle state, so the expensive decode still runs in parallel.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from collections import OrderedDict
from contextlib import contextmanager
from typing import Iterator

import librosa as _librosa
import numpy as _np
import soundfile as _soundfile

_ENV_LOG = "TRACKSPACE_DECODE_STDERR_LOG"
_ENV_FFMPEG = "TRACKSPACE_FFMPEG"
_ENV_FFPROBE = "TRACKSPACE_FFPROBE"

#: Serialises the native libsndfile MP3 open across threads (see module docstring).
_DECODE_LOCK = threading.Lock()

#: Bounded in-process duration memo keyed ``(path, mtime_ns, size)``. The same
#: track is probed by several stages (features, rhythm, CLAP, MAEST, MERT,
#: structure); on VBR MP3s without a Xing header a probe can scan the whole file
#: under ``_DECODE_LOCK``. A content change bumps mtime/size so the key misses.
_DURATION_CACHE_MAX = 8192
_duration_cache: "OrderedDict[tuple[str, int, int], float]" = OrderedDict()
_duration_cache_lock = threading.Lock()


def _duration_cache_key(path: object) -> tuple[str, int, int] | None:
    try:
        p = os.fspath(path)
        st = os.stat(p)
    except (TypeError, OSError, ValueError):
        return None
    return (p, st.st_mtime_ns, st.st_size)


def _open_soundfile(path):
    """Open a native ``soundfile.SoundFile`` with the process-wide open lock held."""
    with _DECODE_LOCK:
        return _soundfile.SoundFile(path)


class _Silence:
    __slots__ = ()
    lock = threading.RLock()
    depth = 0
    saved_fd: int | None = None


def _open_target_fd() -> int:
    log_path = (os.environ.get(_ENV_LOG) or "").strip()
    if log_path:
        d = os.path.dirname(os.path.abspath(log_path))
        if d:
            os.makedirs(d, exist_ok=True)
        return os.open(
            log_path,
            os.O_WRONLY | os.O_APPEND | os.O_CREAT,
            0o644,
        )
    return os.open(os.devnull, os.O_WRONLY)


@contextmanager
def silence_c_stderr() -> Iterator[None]:
    """Redirect fd 2 for the duration of the block (reentrant)."""
    with _Silence.lock:
        _Silence.depth += 1
        if _Silence.depth == 1:
            _Silence.saved_fd = os.dup(2)
            tfd = _open_target_fd()
            os.dup2(tfd, 2)
            os.close(tfd)
    try:
        yield
    finally:
        with _Silence.lock:
            _Silence.depth -= 1
            if _Silence.depth == 0:
                saved = _Silence.saved_fd
                assert saved is not None
                os.dup2(saved, 2)
                os.close(saved)
                _Silence.saved_fd = None


def _find_ffmpeg() -> str:
    exe = (os.environ.get(_ENV_FFMPEG) or "").strip() or shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError(
            "ffmpeg is required to decode this audio format but was not found "
            f"(set {_ENV_FFMPEG} or install ffmpeg on PATH)"
        )
    return exe


def _find_ffprobe() -> str:
    exe = (os.environ.get(_ENV_FFPROBE) or "").strip() or shutil.which("ffprobe")
    if not exe:
        raise RuntimeError(
            "ffprobe is required to probe this audio format but was not found "
            f"(set {_ENV_FFPROBE} or install ffmpeg on PATH)"
        )
    return exe


def _ffprobe_sample_rate(path: str) -> int:
    proc = subprocess.run(
        [
            _find_ffprobe(),
            "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate",
            "-of", "default=nw=1:nk=1",
            path,
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffprobe failed for {path}: {detail}")
    try:
        return int(proc.stdout.decode("utf-8", "replace").strip().splitlines()[0])
    except (IndexError, ValueError) as exc:
        raise RuntimeError(f"ffprobe returned no sample rate for {path}") from exc


def _decode_with_ffmpeg(path, **kwargs):
    """Decode a file through ffmpeg's pipe, preserving librosa.load kwargs."""
    sr = kwargs.get("sr", 22050)
    mono = kwargs.get("mono", True)
    offset = kwargs.get("offset", 0.0) or 0.0
    duration = kwargs.get("duration")
    dtype = kwargs.get("dtype", _np.float32)

    channels = 1 if mono else 2
    if sr is None:
        sr = _ffprobe_sample_rate(os.fspath(path))
    sr = int(sr)

    cmd = [_find_ffmpeg(), "-v", "error", "-nostdin"]
    if offset:
        cmd += ["-ss", f"{float(offset):.6f}"]
    cmd += ["-i", os.fspath(path)]
    if duration is not None:
        cmd += ["-t", f"{float(duration):.6f}"]
    cmd += [
        "-vn",
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ac", str(channels),
        "-ar", str(sr),
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffmpeg failed to decode {path}: {detail}")
    samples = _np.frombuffer(proc.stdout, dtype=_np.float32)
    if mono:
        y = samples
    else:
        usable = (samples.size // channels) * channels
        y = samples[:usable].reshape(-1, channels).T
    y = y.astype(dtype, copy=False)
    return y, sr


def librosa_load(path, **kwargs):
    """Like :func:`librosa.load`, but serialising the native MP3 open.

    The open is hoisted out of :func:`librosa.load` so the open lock covers only
    ``sf_open``; the read (the expensive part) still runs unlocked.  Anything
    soundfile cannot open falls back to librosa's own loader, exactly as it would
    have without the hoist.  When both soundfile and librosa cannot decode
    (formats libsndfile does not support, e.g. m4a/AAC/WMA), an ffmpeg pipe
    decode is the last resort; MP3/FLAC/WAV behaviour is unchanged.
    """
    with silence_c_stderr():
        if isinstance(path, _soundfile.SoundFile):
            return _librosa.load(path, **kwargs)
        try:
            desc = _open_soundfile(path)
        except _soundfile.SoundFileRuntimeError:
            try:
                return _librosa.load(path, **kwargs)
            except Exception:
                return _decode_with_ffmpeg(path, **kwargs)
        try:
            return _librosa.load(desc, **kwargs)
        except Exception:
            desc.close()
            raise


def _mutagen_duration(path: str) -> float | None:
    try:
        import mutagen

        audio = mutagen.File(path)
        length = getattr(getattr(audio, "info", None), "length", None)
        if length is not None and float(length) > 0:
            return float(length)
    except Exception:
        return None
    return None


def _ffprobe_duration(path: str) -> float:
    proc = subprocess.run(
        [
            _find_ffprobe(),
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=nw=1:nk=1",
            path,
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffprobe failed to probe {path}: {detail}")
    try:
        return float(proc.stdout.decode("utf-8", "replace").strip().splitlines()[0])
    except (IndexError, ValueError) as exc:
        raise RuntimeError(f"ffprobe returned no duration for {path}") from exc


def librosa_get_duration(**kwargs):
    """Like :func:`librosa.get_duration` but serialising the native decode open.

    The open is hoisted so the process-wide lock covers only ``soundfile.info``'s
    native open, not librosa's whole dispatch: the previous form held the lock for
    its entire body (measured 0.79 ms/track warm, vs 0.13 ms/track here),
    serialising the ``features``/``structure``/``maest`` workers for no reason.
    Results are memoised per ``(path, mtime, size)`` so the stages that all probe
    the same track pay the open once.
    """
    path = kwargs.get("path")
    cache_key = _duration_cache_key(path) if isinstance(path, (str, os.PathLike)) else None
    if cache_key is not None:
        with _duration_cache_lock:
            hit = _duration_cache.get(cache_key)
            if hit is not None:
                _duration_cache.move_to_end(cache_key)
                return hit
    with silence_c_stderr():
        if isinstance(path, (str, os.PathLike)):
            try:
                with _DECODE_LOCK:
                    duration = _soundfile.info(path).duration
            except Exception:
                # librosa's own probe opens natively too, so it needs the same
                # lock.
                try:
                    with _DECODE_LOCK:
                        duration = _librosa.get_duration(**kwargs)
                except Exception:
                    # Formats libsndfile cannot open: container tags first,
                    # then ffprobe. Neither touches libsndfile, so no lock.
                    duration = _mutagen_duration(os.fspath(path))
                    if duration is None:
                        duration = _ffprobe_duration(os.fspath(path))
        else:
            duration = _librosa.get_duration(**kwargs)
    if cache_key is not None:
        with _duration_cache_lock:
            _duration_cache[cache_key] = duration
            _duration_cache.move_to_end(cache_key)
            while len(_duration_cache) > _DURATION_CACHE_MAX:
                _duration_cache.popitem(last=False)
    return duration
