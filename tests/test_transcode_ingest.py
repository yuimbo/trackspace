"""Tests for lossless→MP3 transcoding and the durable ingest job handler."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from backend.jobs.worker import Job
from backend.services import ingest as ingest_mod
from backend.services.transcode import (
    ffmpeg_available,
    is_lossless_container,
    probe_audio,
    transcode_to_mp3,
)

requires_ffmpeg = pytest.mark.skipif(
    not ffmpeg_available(), reason="ffmpeg/ffprobe not available"
)


def _ffmpeg(*args: str) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", *args],
        check=True,
        timeout=60,
        capture_output=True,
    )


def _make_wav(path: Path, *, metadata: bool = False) -> Path:
    args = [
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1",
        "-ac",
        "2",
        "-ar",
        "44100",
    ]
    if metadata:
        args.extend(["-metadata", "title=Test Song", "-metadata", "artist=Tester"])
    args.append(str(path))
    _ffmpeg(*args)
    return path


def _make_flac(path: Path, wav: Path | None = None) -> Path:
    if wav is None:
        _ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-c:a",
            "flac",
            str(path),
        )
    else:
        _ffmpeg("-i", str(wav), "-c:a", "flac", str(path))
    return path


def _make_mp3(path: Path) -> Path:
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "320k",
        str(path),
    )
    return path


def _tags(path: Path) -> dict[str, str]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    data = json.loads(proc.stdout)
    return dict((data.get("format") or {}).get("tags") or {})


@dataclass
class FakeDeps:
    vpath_to_abs: dict[str, str]
    abs_to_vpath: dict[str, str]
    calls: list[str] = field(default_factory=list)

    def resolve_virtual_path(self, vpath: str) -> str:
        self.calls.append(vpath)
        return self.vpath_to_abs[vpath]

    def virtual_from_abs(self, abs_path: str) -> str:
        return self.abs_to_vpath[abs_path]


def _job(job_id: int, vpath: str, library: str = "lib1") -> Job:
    return Job(
        id=job_id,
        kind="ingest",
        dedupe_key=f"{library}:{vpath}",
        payload={"path": vpath, "library": library},
        attempts=1,
        priority=0,
    )


@requires_ffmpeg
def test_transcode_to_mp3_valid_320k_with_tags(tmp_path):
    wav = _make_wav(tmp_path / "song.wav", metadata=True)
    info = probe_audio(str(wav))
    assert info is not None
    assert info["channels"] == 2
    assert info["sample_rate"] == 44100
    assert info["duration"] > 0.5
    assert info["codec_name"] == "pcm_s16le"
    assert info["has_video"] is False

    dest = tmp_path / "song.mp3"
    transcode_to_mp3(str(wav), str(dest))

    out = probe_audio(str(dest))
    assert out is not None
    assert out["codec_name"] == "mp3"
    assert out["channels"] == 2
    assert out["duration"] > 0
    assert 280_000 <= out["bit_rate"] <= 420_000
    tags = _tags(dest)
    assert tags.get("title") == "Test Song"
    assert tags.get("artist") == "Tester"
    assert list(tmp_path.glob(".transcode-*")) == []


def test_is_lossless_container_classification(tmp_path):
    assert is_lossless_container("song.flac") is True
    assert is_lossless_container("song.WAV") is True
    assert is_lossless_container("song.mp3") is False
    assert is_lossless_container("song.ogg") is False
    # Unprobeable m4a is kept as lossy rather than failing.
    fake = tmp_path / "song.m4a"
    fake.write_bytes(b"not audio")
    assert is_lossless_container(str(fake)) is False


@requires_ffmpeg
def test_is_lossless_container_probes_m4a_codec(tmp_path):
    alac = tmp_path / "alac.m4a"
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1",
        "-c:a",
        "alac",
        str(alac),
    )
    aac = tmp_path / "aac.m4a"
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1",
        "-c:a",
        "aac",
        str(aac),
    )
    assert is_lossless_container(str(alac)) is True
    assert is_lossless_container(str(aac)) is False


@requires_ffmpeg
def test_ingest_converts_flac_to_mp3_deletes_source_and_notifies(tmp_path):
    src = _make_flac(tmp_path / "song.flac")
    dest = tmp_path / "song.mp3"
    deps = FakeDeps(
        {"/lib/song.flac": str(src)}, {str(dest): "/lib/song.mp3"}
    )
    seen: list[tuple[str, str]] = []
    handler = ingest_mod.make_ingest_handler(
        deps, on_ingested=lambda lib, vp: seen.append((lib, vp))
    )

    results = handler([_job(1, "/lib/song.flac")])
    res = results[1]
    assert res.ok is True
    assert res.detail == {"converted": "/lib/song.mp3"}
    assert dest.is_file()
    assert not src.exists()
    assert seen == [("lib1", "/lib/song.mp3")]
    assert probe_audio(str(dest))["codec_name"] == "mp3"


@requires_ffmpeg
def test_ingest_mp3_is_noop_success(tmp_path):
    src = _make_mp3(tmp_path / "song.mp3")
    deps = FakeDeps({"/lib/song.mp3": str(src)}, {})
    seen: list[tuple[str, str]] = []
    handler = ingest_mod.make_ingest_handler(
        deps, on_ingested=lambda lib, vp: seen.append((lib, vp))
    )

    results = handler([_job(1, "/lib/song.mp3")])
    assert results[1].ok is True
    assert src.is_file()
    # Native files need no conversion but still notify the app so analysis is
    # queued for the newly uploaded track.
    assert seen == [("lib1", "/lib/song.mp3")]


def test_ingest_missing_file_is_permanent_failure(tmp_path):
    missing = tmp_path / "gone.flac"
    deps = FakeDeps({"/lib/gone.flac": str(missing)}, {})
    handler = ingest_mod.make_ingest_handler(deps)

    res = handler([_job(1, "/lib/gone.flac")])[1]
    assert res.ok is False
    assert res.retry is False
    assert res.error


def test_ingest_transcode_failure_keeps_source_retryable(tmp_path, monkeypatch):
    src = tmp_path / "song.flac"
    src.write_bytes(b"raw flac placeholder")
    dest = tmp_path / "song.mp3"
    deps = FakeDeps(
        {"/lib/song.flac": str(src)}, {str(dest): "/lib/song.mp3"}
    )
    monkeypatch.setattr(ingest_mod, "ffmpeg_available", lambda: True)
    monkeypatch.setattr(ingest_mod, "probe_audio", lambda _p: None)

    def boom(_src, _dest):
        raise RuntimeError("Transcode failed")

    monkeypatch.setattr(ingest_mod, "transcode_to_mp3", boom)
    seen: list[tuple[str, str]] = []
    handler = ingest_mod.make_ingest_handler(
        deps, on_ingested=lambda lib, vp: seen.append((lib, vp))
    )

    res = handler([_job(1, "/lib/song.flac")])[1]
    assert res.ok is False
    assert res.retry is True
    assert res.error == "Transcode failed"
    assert src.is_file()
    assert not dest.exists()
    assert seen == []


@requires_ffmpeg
def test_ingest_existing_valid_dest_deletes_source(tmp_path):
    src = _make_flac(tmp_path / "song.flac")
    dest = _make_mp3(tmp_path / "song.mp3")
    deps = FakeDeps(
        {"/lib/song.flac": str(src)}, {str(dest): "/lib/song.mp3"}
    )
    seen: list[tuple[str, str]] = []
    handler = ingest_mod.make_ingest_handler(
        deps, on_ingested=lambda lib, vp: seen.append((lib, vp))
    )

    res = handler([_job(1, "/lib/song.flac")])[1]
    assert res.ok is True
    assert res.detail == {"converted": "/lib/song.mp3"}
    assert not src.exists()
    assert dest.is_file()
    assert seen == [("lib1", "/lib/song.mp3")]


def test_ingest_ffmpeg_unavailable_permanent(tmp_path, monkeypatch):
    src = tmp_path / "song.flac"
    src.write_bytes(b"raw flac placeholder")
    deps = FakeDeps({"/lib/song.flac": str(src)}, {})
    monkeypatch.setattr(ingest_mod, "ffmpeg_available", lambda: False)
    handler = ingest_mod.make_ingest_handler(deps)

    res = handler([_job(1, "/lib/song.flac")])[1]
    assert res.ok is False
    assert res.retry is False
    assert src.is_file()
