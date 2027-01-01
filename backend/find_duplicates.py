"""Read-only, offline search for near-identical recordings."""
import argparse
from array import array
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from .fingerprint import _FPCALC


def read_print(path):
    result = subprocess.run(
        [_FPCALC, "-raw", "-json", "-length", "0", str(path)],
        capture_output=True, check=True, timeout=300,
    )
    data = json.loads(result.stdout)
    frames = array("I", data["fingerprint"])
    # Avoid short excerpts and prints dominated by a single repeated frame.
    if len(frames) < 220 or len(set(frames)) < 100:
        return None
    return frames


def similar(a, b):
    """Allow a few frames of encoder delay and sparse bit changes."""
    for shift in range(-3, 4):
        i, j = max(shift, 0), max(-shift, 0)
        size = min(len(a) - i, len(b) - j)
        errors = 0
        for k in range(size):
            errors += (a[i + k] ^ b[j + k]).bit_count()
            if errors > 3 * (k + 32):
                break
        else:
            if errors <= 3 * size:
                return True
    return False


def waveform(path):
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path),
         "-map", "0:a:0", "-ac", "1", "-ar", "4000", "-f", "f32le", "-"],
        capture_output=True, check=True, timeout=300,
    )
    return np.frombuffer(result.stdout, dtype="<f4")


def verified(a, b):
    """Align once, then require waveform agreement throughout the recording."""
    if min(len(a), len(b)) < 30 * 4000 or abs(len(a) - len(b)) > 1000:
        return False
    mid = min(len(a), len(b)) // 2
    scores = np.correlate(a[mid - 5000:mid + 5000], b[mid - 4000:mid + 4000])
    shift = int(scores.argmax()) - 1000
    a, b = a[max(0, shift):], b[max(0, -shift):]
    size = min(len(a), len(b))
    active = 0
    for start in range(0, size, 8000):
        end = min(start + 8000, size)
        x, y = a[start:end], b[start:end]
        energy_x, energy_y = x @ x, y @ y
        if max(energy_x, energy_y) < len(x) * 1e-8:
            continue
        if not (x @ y > 0.97 * np.sqrt(energy_x * energy_y)):
            return False
        active += len(x)
    return active >= size * 0.8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder.resolve()
    if not folder.is_dir():
        parser.error("Expected a music folder")
    if not _FPCALC or not shutil.which("ffmpeg"):
        parser.error("Install Chromaprint (fpcalc) and ffmpeg")
    buckets = {}
    failed = False
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in {".mp3", ".wav", ".flac", ".m4a", ".ogg"} or not path.is_file():
            continue
        try:
            frames = read_print(path)
            if frames is None:
                continue
            audio = None
            for length in range(len(frames) - 3, len(frames) + 4):
                for other, candidate in buckets.get(length, ()):
                    if similar(frames, candidate):
                        if audio is None:
                            audio = waveform(path)
                        try:
                            reference = waveform(other)
                        except (OSError, subprocess.SubprocessError) as exc:
                            print(f"Scan incomplete for {other}: {exc}", file=sys.stderr)
                            failed = True
                            continue
                        if verified(audio, reference):
                            print(json.dumps([str(other), str(path)], ensure_ascii=False), flush=True)
            buckets.setdefault(len(frames), []).append((path, frames))
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            print(f"Scan incomplete for {path}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
