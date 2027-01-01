import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from backend import find_duplicates as dup


def test_small_bit_errors_and_offset():
    frames = np.random.default_rng(42).integers(0, 2**32, 500).tolist()
    assert dup.similar(frames, [0, 1] + [n ^ 3 for n in frames])
    assert not dup.similar(frames, frames[::-1])


def test_verify_whole_recording():
    audio = np.random.default_rng(7).normal(size=160000).astype("f")
    assert dup.verified(audio, np.pad(audio * 0.8, (120, 0)))
    edited = audio.copy()
    edited[-4000:] = 0
    assert not dup.verified(audio, edited)
    assert not dup.verified(audio, audio[::-1])
    assert not dup.verified(audio * 0, audio * 0)
    assert not dup.verified(audio, audio[:-2000])


@pytest.mark.skipif(not dup._FPCALC or not shutil.which("ffmpeg"), reason="needs audio tools")
def test_scan_bitrate_pair(tmp_path, monkeypatch, capsys):
    for rate in ("128k", "256k"):
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
            "aevalsrc=sin(2*PI*(200+100*sin(t))*t)+0.4*sin(2*PI*(500+200*sin(2*t))*t):d=42",
            "-b:a", rate, str(tmp_path / f"{rate}.mp3"),
        ], check=True)
    monkeypatch.setattr(sys, "argv", ["find_duplicates", str(tmp_path)])
    assert dup.main() == 0
    assert json.loads(capsys.readouterr().out) == [
        str(tmp_path.resolve() / f"{rate}.mp3") for rate in ("128k", "256k")
    ]
