"""Audio format table, scanner generalisation, ffmpeg decode fallback, and non-MP3 tags."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from backend import decode_stderr
from backend.metadata import METADATA_VERSION, read_all
from backend.services import audio_formats
from backend.services.virtual_paths import is_mp3, list_mp3s, list_mp3s_under_abs

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")


# ─── format table ────────────────────────────────────────────


def test_extension_sets_and_classification():
    for ext in (".mp3", ".MP3"):
        assert audio_formats.is_audio(f"x{ext}")
        assert audio_formats.classify(f"x{ext}") == audio_formats.CLASS_MP3
    for ext in (".flac", ".wav", ".aiff", ".aif", ".alac", ".ape", ".wv", ".dsf", ".dff", ".tta"):
        assert audio_formats.is_audio(f"x{ext}")
        assert audio_formats.classify(f"x{ext}") == audio_formats.CLASS_LOSSLESS
    for ext in (".m4a", ".aac", ".ogg", ".oga", ".opus", ".wma"):
        assert audio_formats.is_audio(f"x{ext}")
        assert audio_formats.classify(f"x{ext}") == audio_formats.CLASS_LOSSY
    for name in ("cover.jpg", "notes.txt", "x", "x.mp3.bak"):
        assert not audio_formats.is_audio(name)
        assert audio_formats.classify(name) == audio_formats.CLASS_IGNORE


def test_uploadable_excludes_wma_only():
    assert audio_formats.is_uploadable("x.mp3")
    assert audio_formats.is_uploadable("x.flac")
    assert audio_formats.is_uploadable("x.m4a")
    assert not audio_formats.is_uploadable("x.wma")
    assert not audio_formats.is_uploadable("X.WMA")
    assert not audio_formats.is_uploadable("cover.jpg")
    # WMA stays scannable for existing library files.
    assert audio_formats.is_audio("x.wma")
    assert audio_formats.classify("x.wma") == audio_formats.CLASS_LOSSY


def test_replace_with_mp3():
    assert audio_formats.replace_with_mp3("/lib/a/track.flac") == "/lib/a/track.mp3"
    assert audio_formats.replace_with_mp3("/lib/a/track.WAV") == "/lib/a/track.mp3"


def test_is_mp3_backcompat_alias():
    assert is_mp3("song.mp3")
    assert is_mp3("song.FLAC")
    assert not is_mp3("cover.jpg")


def test_scanner_lists_all_audio_formats(tmp_path):
    for name in ("a.mp3", "b.flac", "c.wav", "d.m4a", "e.opus", "cover.jpg", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "f.aiff").write_bytes(b"x")

    flat = list_mp3s_under_abs(str(tmp_path))
    assert [p.rsplit("/", 1)[-1] for p in flat] == ["a.mp3", "b.flac", "c.wav", "d.m4a", "e.opus"]

    recursive = list_mp3s_under_abs(str(tmp_path), recursive=True)
    assert sorted(p.rsplit("/", 1)[-1] for p in recursive) == [
        "a.mp3", "b.flac", "c.wav", "d.m4a", "e.opus", "f.aiff",
    ]

    paths = list_mp3s("", {"r": str(tmp_path)}, recursive=True)
    assert len(paths) == 6


# ─── decode fallback ─────────────────────────────────────────


def _sine(path, *, sr=8000, seconds=1.0, freq=440.0, amp=0.5, channels=1):
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    y = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    if channels == 2:
        y = np.stack([y, y], axis=1)
    sf.write(str(path), y, sr, subtype="PCM_16")
    return str(path)


@needs_ffmpeg
def test_ffmpeg_fallback_decode_preserves_kwargs(tmp_path, monkeypatch):
    """When soundfile and librosa both fail, ffmpeg decodes with sr/mono/offset/duration."""
    wav = _sine(tmp_path / "tone.wav", sr=8000, seconds=1.0)

    def _boom(path):
        raise decode_stderr._soundfile.SoundFileRuntimeError("unsupported")

    def _librosa_boom(*args, **kwargs):
        raise RuntimeError("librosa cannot decode this")

    monkeypatch.setattr(decode_stderr, "_open_soundfile", _boom)
    monkeypatch.setattr(decode_stderr._librosa, "load", _librosa_boom)

    y, sr = decode_stderr.librosa_load(wav, sr=4000, mono=True)
    assert sr == 4000
    assert y.dtype == np.float32
    assert abs(len(y) - 4000) <= 4
    assert 0.4 <= float(np.max(np.abs(y))) <= 0.6

    chunk, sr2 = decode_stderr.librosa_load(
        wav, sr=4000, mono=True, offset=0.25, duration=0.5
    )
    assert sr2 == 4000
    assert abs(len(chunk) - 2000) <= 4

    stereo, sr3 = decode_stderr.librosa_load(wav, sr=4000, mono=False)
    assert sr3 == 4000
    assert stereo.shape[0] == 2
    assert abs(stereo.shape[1] - 4000) <= 4


@needs_ffmpeg
def test_ffmpeg_fallback_decodes_m4a_end_to_end(tmp_path):
    """m4a is unsupported by libsndfile, so load + duration go through the fallback."""
    wav = _sine(tmp_path / "tone.wav", sr=8000, seconds=1.0)
    m4a = tmp_path / "tone.m4a"
    subprocess.run(
        [FFMPEG, "-y", "-v", "error", "-i", wav, "-c:a", "aac", "-b:a", "64k", str(m4a)],
        check=True,
    )

    y, sr = decode_stderr.librosa_load(str(m4a), sr=8000, mono=True)
    assert sr == 8000
    assert 0.7 <= len(y) / 8000 <= 1.3
    assert 0.3 <= float(np.max(np.abs(y))) <= 0.7

    duration = decode_stderr.librosa_get_duration(path=str(m4a))
    assert 0.8 <= duration <= 1.2

    offset, _sr = decode_stderr.librosa_load(
        str(m4a), sr=8000, mono=True, offset=0.2, duration=0.3
    )
    assert abs(len(offset) - 2400) <= 800


def test_ffmpeg_missing_raises_clear_error(tmp_path, monkeypatch):
    wav = _sine(tmp_path / "tone.wav")
    monkeypatch.setattr(
        decode_stderr,
        "_open_soundfile",
        lambda p: (_ for _ in ()).throw(
            decode_stderr._soundfile.SoundFileRuntimeError("unsupported")
        ),
    )
    monkeypatch.setattr(
        decode_stderr._librosa, "load", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no"))
    )
    monkeypatch.setenv("TRACKSPACE_FFMPEG", "")
    monkeypatch.setattr(decode_stderr.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        decode_stderr.librosa_load(wav, sr=8000, mono=True)


def test_ffprobe_duration_fallback(tmp_path, monkeypatch):
    wav = _sine(tmp_path / "tone.wav", sr=8000, seconds=0.75)
    monkeypatch.setattr(decode_stderr._soundfile, "info", lambda p: (_ for _ in ()).throw(RuntimeError("no")))
    monkeypatch.setattr(decode_stderr._librosa, "get_duration", lambda **k: (_ for _ in ()).throw(RuntimeError("no")))
    monkeypatch.setattr(decode_stderr, "_mutagen_duration", lambda p: None)
    monkeypatch.setattr(decode_stderr.shutil, "which", lambda name: name if name == "ffprobe" else None)
    duration = decode_stderr.librosa_get_duration(path=wav)
    assert abs(duration - 0.75) < 0.05


# ─── non-MP3 metadata ────────────────────────────────────────


def test_metadata_flac_vorbis_comments(tmp_path):
    from mutagen.flac import FLAC

    path = _sine(tmp_path / "track.flac", sr=8000, seconds=0.1)
    audio = FLAC(path)
    audio["artist"] = ["Artist Name"]
    audio["title"] = ["Title Name"]
    audio["isrc"] = ["US-ABC-24-00001"]
    audio["initialkey"] = ["8A"]
    audio["bpm"] = ["124.5"]
    audio.save()

    data = read_all(path)
    assert data == {
        "artist": "Artist Name",
        "title": "Title Name",
        "metadata_version": METADATA_VERSION,
        "isrc": "USABC2400001",
        "embedded_key": "Am",
        "embedded_bpm": 124.5,
    }


@needs_ffmpeg
def test_metadata_m4a_itunes_tags(tmp_path):
    from mutagen.mp4 import MP4, MP4FreeForm

    wav = _sine(tmp_path / "tone.wav", sr=8000, seconds=0.1)
    m4a = tmp_path / "track.m4a"
    subprocess.run(
        [FFMPEG, "-y", "-v", "error", "-i", wav, "-c:a", "aac", "-b:a", "64k", str(m4a)],
        check=True,
    )
    audio = MP4(str(m4a))
    audio.tags["\xa9ART"] = ["Artist Name"]
    audio.tags["\xa9nam"] = ["Title Name"]
    audio.tags["----:com.apple.iTunes:ISRC"] = [MP4FreeForm(b"USABC2400001")]
    audio.tags["----:com.apple.iTunes:initialkey"] = [MP4FreeForm(b"1d")]
    audio.tags["----:com.apple.iTunes:BPM"] = [MP4FreeForm(b"128")]
    audio.save()

    data = read_all(str(m4a))
    assert data["artist"] == "Artist Name"
    assert data["title"] == "Title Name"
    assert data["isrc"] == "USABC2400001"
    assert data["embedded_key"] == "C"
    assert data["embedded_bpm"] == 128.0
    assert data["metadata_version"] == METADATA_VERSION


def test_metadata_non_audio_still_empty(tmp_path):
    p = tmp_path / "notaudio.flac"
    p.write_bytes(b"not a real flac")
    assert read_all(str(p)) == {
        "artist": "",
        "title": "",
        "metadata_version": METADATA_VERSION,
    }
