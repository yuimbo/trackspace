"""Offline comparison of multi-section BPM estimates and the cached detector.

Reads local ID3 tags only for scoring. No model downloads or feature-cache writes.
Run python -m backend.benchmark_tempo --limit 250 --export.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter1d

from backend import decode_stderr, key_predictions, metadata
from backend.embeddings.versions import FEATURES_VERSION
from backend.tuning import BPM_HI, BPM_LO

VERSION = key_predictions.TEMPO_VERSION
SR = 11025
HOP = 110
WINDOW = 512


def section_bpm(audio: np.ndarray) -> float | None:
    """Estimate a pulse from onset autocorrelation across four beat intervals."""
    if len(audio) < 10 * SR or not np.isfinite(audio).all():
        return None
    frames = np.lib.stride_tricks.sliding_window_view(audio, WINDOW)[::HOP]
    spectrum = np.abs(fft.rfft(frames * np.hanning(WINDOW).astype("f")))
    # Log compression before positive spectral differences keeps quieter
    # percussive events audible alongside a dominant kick drum.
    flux = np.maximum(np.diff(np.log1p(10 * spectrum), axis=0), 0).mean(axis=1)
    envelope = gaussian_filter1d(flux, 1)
    envelope -= envelope.mean()
    n = fft.next_fast_len(2 * len(envelope))
    ac = fft.irfft(np.abs(fft.rfft(envelope, n)) ** 2, n)
    if ac[0] <= 1e-8:
        return None
    ac /= ac[0]
    candidates = np.arange(60, 200.01, .25)
    lag = 60 * SR / (HOP * candidates)
    score = sum(np.interp(lag * i, np.arange(len(ac)), ac) * w
                for i, w in enumerate((.40, .25, .15, .20), 1))
    # Prefer plausible dance tempi when half/double pulses are both strong.
    score *= np.exp(-.5 * (np.log2(candidates / 125) / .55) ** 2)
    return float(candidates[score.argmax()]) if score.max() >= .1 else None


def consensus(excerpts: list[float | None]) -> dict | None:
    """Require a majority within 2%. Never resolve a tie from one window."""
    good = [b for b in excerpts if b is not None and math.isfinite(b) and b > 0]
    if len(good) < 2:
        return None
    center = float(np.median(good))
    votes = [b for b in good if abs(b / center - 1) <= .02]
    if len(votes) < 2:
        return None
    return dict(bpm=float(np.median(votes)), votes=len(votes), excerpts=excerpts)


def analyse(path: str) -> dict | None:
    try:
        duration = decode_stderr.librosa_get_duration(path=path)
        if not math.isfinite(duration) or duration < 36:
            return None
    except Exception:
        return None
    length = min(20., duration * .30)
    excerpts = []
    for fraction in (.2, .5, .8):
        try:
            audio, _ = decode_stderr.librosa_load(
                path, offset=duration * fraction - length / 2, duration=length, mono=True, sr=SR,
            )
            excerpts.append(section_bpm(audio))
        except Exception:
            excerpts.append(None)
    return consensus(excerpts)


def sample(root: Path, limit: int | None, seed: int, include_untagged: bool):
    """Shuffle distinct local fingerprints before reading tags. Skip online-only files."""
    roots = tuple(os.path.join(p, "") for p in json.loads((root / "roots.json").read_text())["roots"] if p)
    with closing(sqlite3.connect((root / "audio_features.db").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        cached = {}
        for fp, blob in db.execute(
            "SELECT fingerprint, features FROM audio_features WHERE features_version=? AND length(features)=24",
            (FEATURES_VERSION,),
        ):
            tempo = float(np.frombuffer(blob, np.float32)[0])
            if 0 <= tempo <= 1:
                cached[fp] = BPM_LO + tempo * (BPM_HI - BPM_LO)
    paths = {}
    cached_tags = {}
    with closing(sqlite3.connect((root / "track_cache.db").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for path, mtime, fp, version, tag in db.execute(
            """SELECT path, mtime, json_extract(data, '$.fingerprint'),
                      json_extract(data, '$.metadata_version'), json_extract(data, '$.embedded_bpm')
               FROM track_cache ORDER BY path"""
        ):
            if fp not in cached or fp in paths or not path.startswith(roots):
                continue
            try:
                st = os.stat(path)
            except OSError:
                continue
            if getattr(st, "st_blocks", 1) and abs(st.st_mtime - mtime) < .01:
                paths[fp] = path
                # A current row also records a missing tag. Avoid reopening
                # thousands of music files just to score a local snapshot.
                if version == metadata.METADATA_VERSION and st.st_mtime == mtime:
                    cached_tags[fp] = tag

    order = sorted(paths)
    np.random.default_rng(seed).shuffle(order)
    selected = []
    for fp in order:
        path = paths[fp]
        tag = cached_tags[fp] if fp in cached_tags else metadata.read_all(path).get("embedded_bpm")
        if tag or include_untagged:
            selected.append((fp, path, tag, cached[fp]))
            if len(selected) == limit:
                break
    return selected


def metrics(values):
    ratios = np.array(values)
    exact = np.abs(ratios - 1) <= .04
    octaves = np.abs(ratios[:, None] / [.5, 1., 2.] - 1) <= .04
    return dict(n=len(ratios), within_4pct=int(exact.sum()),
                octave_allowed=int(octaves.any(axis=1).sum()),
                half=int(octaves[:, 0].sum()), double=int(octaves[:, 2].sum()))


def benchmark(rows, workers):
    tracks = {}
    baseline, fused, paired_baseline, paired_fused = [], [], [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for (fp, _, ref, previous), result in zip(rows, pool.map(analyse, (r[1] for r in rows))):
            if result:
                tracks[fp] = result
            if ref:
                baseline.append(previous / ref)
                fused.append((result["bpm"] if result else previous) / ref)
                if result:
                    paired_baseline.append(previous / ref)
                    paired_fused.append(result["bpm"] / ref)
    return tracks, dict(sampled=len(rows), accepted=len(tracks), cached=metrics(baseline),
                        with_fallback=metrics(fused), accepted_cached=metrics(paired_baseline),
                        accepted_fusion=metrics(paired_fused))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=key_predictions.data_dir())
    parser.add_argument("--limit", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--include-untagged", action="store_true", help="Also analyse tracks without BPM tags")
    parser.add_argument("--export", action="store_true", help="Replace fused_tempo.json with accepted estimates")
    args = parser.parse_args()
    if args.limit < 1 or args.workers < 1:
        parser.error("limit and workers must be positive")
    root = args.data_dir
    rows = sample(root, args.limit, args.seed, args.include_untagged)
    if not rows:
        parser.error("No local recordings with matching current features")
    tracks, report = benchmark(rows, args.workers)
    if args.export and tracks:
        with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as out:
            json.dump(dict(version=VERSION, features_version=FEATURES_VERSION, tracks=tracks),
                      out, allow_nan=False)
        os.replace(out.name, root / "fused_tempo.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
