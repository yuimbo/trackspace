"""Freeze aligned 10 s excerpts and CLAP v5 references for local comparison."""
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from backend.embeddings.audio_decode import load_resilient_audio_segments_with_positions


def spectrum(wave):
    # Measured spectral centroid and sub-120 Hz energy fraction, independent of text.
    frames = wave[:len(wave) // 2048 * 2048].reshape(-1, 2048)
    power = (abs(np.fft.rfft(frames * np.hanning(2048))) ** 2).mean(axis=0)
    freq = np.fft.rfftfreq(2048, 1 / 24000)
    power /= max(power.sum(), 1e-12)
    return float(power @ freq), float(power[freq < 120].sum())


def prepare(cohort, database, out):
    tracks = json.loads(cohort.read_text())["tracks"]
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    records, failures, embeddings = [], [], []
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for i, t in enumerate(tracks):
            try:
                row = db.execute(
                    "SELECT clap_segments, clap_segment_pos, features FROM audio_features "
                    "WHERE fingerprint=? AND version=5 AND features_version=8", (t["fp"],)
                ).fetchone()
                if not row:
                    raise ValueError("missing reference")
                segs, pos, _ = load_resilient_audio_segments_with_positions(
                    t["path"], sr=24000, segment_seconds=10
                )
                if len(segs) != 3 or not np.allclose(pos, np.frombuffer(row[1], "<f4")):
                    raise ValueError("unmatched segments")
                # Resampling may differ by up to one sample; trim/pad only that rounding.
                if any(abs(len(s) - 240000) > 24 for s in segs):
                    raise ValueError("short segment")
                segs = [np.pad(s[:240000], (0, max(0, 240000 - len(s)))) for s in segs]
                emb = np.frombuffer(row[0], "<f2").reshape(3, 512).astype(np.float32)
                brightness, bass = np.mean([spectrum(s) for s in segs], axis=0)
                bpm = float(np.frombuffer(row[2], "<f4")[0]) * 190 + 60
                np.save(out / f"{t['fp']}.npy", np.stack(segs))
                records.append(dict(fp=t["fp"], label=t["label"], split=t["split"],
                                    positions=pos, bpm=bpm, brightness=brightness, bass=bass))
                embeddings.append(emb)
            except Exception as exc:
                failures.append([t["fp"], type(exc).__name__, str(exc)])
            if i % 50 == 0:
                print(i, len(records), failures[-1:], flush=True)
    if not records:
        raise RuntimeError("no aligned rows")
    np.save(out / "reference.npy", embeddings)
    (out / "manifest.json").write_text(json.dumps(dict(records=records, failures=failures)))
    print(len(records), "aligned tracks", len(failures), "excluded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("database", type=Path)
    parser.add_argument("out", type=Path)
    prepare(**vars(parser.parse_args()))
