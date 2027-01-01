"""Measure whether local Demucs drum separation helps on disputed tempos."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.signal import resample_poly

from backend import catalogue, decode_stderr, key_predictions, tempo_grid
from backend.benchmark_tempo import metrics, sample
from backend.benchmark_tempo_ranker import read_evidence, valid_bpm
from backend.embeddings.versions import FEATURES_VERSION
from backend.tempo_resolver import ranked_snapshot, resolve_tempo

MODEL = "htdemucs"
POSITIONS = (.32, .68)
VERSION = 1


def disputed(estimates):
    """Select by detector disagreement alone, before consulting reference tags."""
    valid = [bpm for bpm in estimates if valid_bpm(bpm)]
    return len(valid) >= 2 and max(valid) / min(valid) > 1.04


def choose(rows, sections, grids, trackers, ranked, refs, per_band):
    """Evaluate equal-sized reference bands with twice as many slow tracks."""
    counts = defaultdict(int)
    selected = []
    for fp, path, tag, audio in rows:
        if not valid_bpm(tag):
            continue
        extra = trackers.get(fp, {})
        grid = grids.get(fp, {})
        observed = [
            audio, sections.get(fp), grid.get("bpm"),
            *(row.get("bpm") for row in extra.values()),
        ]
        if not disputed(observed):
            continue
        group = "slow" if tag < 105 else "middle" if tag < 160 else "fast"
        limit = 2 * per_band if group == "slow" else per_band
        if counts[group] >= limit:
            continue
        counts[group] += 1
        baseline = resolve_tempo(audio=audio, sections=sections.get(fp),
                                 catalogue=refs.get(fp), ranked=ranked.get(fp)).bpm
        # The reference and ranked prediction are for scoring only.
        seeds = tuple(bpm for bpm in observed if valid_bpm(bpm))
        selected.append((fp, path, tag, baseline, seeds))
    return selected


def make_separator(device, threads):
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    torch.set_num_threads(threads)
    model = get_model(MODEL).eval().to(device)
    if model.samplerate != 4 * tempo_grid.SAMPLE_RATE:
        raise ValueError("Unexpected Demucs sample rate")
    drum_channel = model.sources.index("drums")

    def separate(wave):
        if wave.shape[0] == 1:
            wave = np.repeat(wave, 2, axis=0)
        wave = wave[:2]
        signal = torch.from_numpy(np.ascontiguousarray(wave))
        reference = signal.mean(0)
        mean, scale = reference.mean(), reference.std().clamp(min=1e-8)
        with torch.inference_mode():
            tracks = apply_model(model, ((signal - mean) / scale)[None],
                                 shifts=0, device=device, split=True)
        return (tracks[0, drum_channel].mean(0).cpu() * scale).numpy()

    return separate


def analyse(path, seeds, separate, window):
    sample_rate = 4 * tempo_grid.SAMPLE_RATE
    duration = decode_stderr.librosa_get_duration(path=path)
    if not math.isfinite(duration) or duration < 10:
        return None
    length = min(window, duration)
    offsets = {max(0., min(duration * center - length / 2, duration - length))
               for center in POSITIONS}
    drum_sections, mix_sections = [], []
    for offset in sorted(offsets):
        audio, _ = decode_stderr.librosa_load(
            path, sr=sample_rate, mono=False, offset=offset, duration=length, res_type="soxr_qq")
        wave = np.atleast_2d(audio)
        if not np.isfinite(wave).all() or np.max(np.abs(wave)) < 1e-6:
            continue
        mix = tempo_grid._section(resample_poly(wave.mean(0), 1, 4))
        drums = tempo_grid._section(resample_poly(separate(wave), 1, 4))
        if mix is not None and drums is not None:
            mix_sections.append(mix)
            drum_sections.append(drums)
    drum = tempo_grid.rank_sections(drum_sections, seeds)
    mix = tempo_grid.rank_sections(mix_sections, seeds)
    return dict(drum, full_mix=mix) if drum and mix else None


def write_snapshot(path, tracks, config):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(dict(version=VERSION, features_version=FEATURES_VERSION, config=config,
                           tracks=tracks), handle, separators=(",", ":"), allow_nan=False)
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def report(rows, tracks):
    results = {}
    groups = {
        "all": lambda _: True,
        "slow": lambda tag: tag < 105,
        "middle": lambda tag: 105 <= tag < 160,
        "fast": lambda tag: tag >= 160,
    }
    for group, includes in groups.items():
        scores = defaultdict(list)
        for fp, _, tag, baseline, _ in rows:
            if not includes(tag):
                continue
            row = tracks.get(fp, {})
            mix = row.get("full_mix") or {}
            drum = row.get("bpm") or baseline
            full_mix = mix.get("bpm") or baseline
            supported = any(abs(drum / c["bpm"] - 1) <= .02 for c in mix.get("candidates", []))
            gated = drum if supported and row.get("stability", 0.) >= .75 else baseline
            for key, bpm in (("current_resolver", baseline), ("full_mix_with_fallback", full_mix),
                             ("drums_with_fallback", drum), ("drums_supported_by_mix", gated)):
                scores[key].append(bpm / tag)
            # Oracle coverage is descriptive and never used to choose a tempo.
            for key, chords in (("full_mix_candidate_coverage", mix.get("candidates", [])),
                                ("drum_candidate_coverage", row.get("candidates", []))):
                closest = min([baseline, *(c["bpm"] for c in chords)],
                              key=lambda bpm: abs(bpm / tag - 1))
                scores[key].append(closest / tag)
        results[group] = {key: metrics(values) for key, values in scores.items()}
    return dict(sampled=len(rows), analysed=sum(fp in tracks for fp, *_ in rows), **results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=key_predictions.data_dir())
    parser.add_argument("--per-band", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window", type=float, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.per_band < 1 or args.threads < 1 or not 11 <= args.window <= 60:
        parser.error("Use positive limits and threads, and a window from 11 to 60 seconds")
    root = args.data_dir
    catalog = catalogue.read(root / catalogue.FILENAME)
    refs = {fp: catalog["records"].get(code, {}).get("bpm") for fp, code in catalog["by_fp"].items()}
    rows = choose(sample(root, None, args.seed, include_untagged=False),
                  key_predictions.tempo_snapshot(root), read_evidence(root, "tempo_grid.json"),
                  read_evidence(root, "beat_trackers.json"), ranked_snapshot(root), refs, args.per_band)
    if not rows:
        parser.error("No disputed recordings with usable local tags")
    config = dict(window=args.window, positions=list(POSITIONS), model=MODEL)
    tracks = {}
    if args.export and args.export.exists():
        raw = json.loads(args.export.read_text())
        if (raw.get("config") == config and raw.get("version") == VERSION
                and raw.get("features_version") == FEATURES_VERSION):
            tracks = raw["tracks"]
    if not args.report_only:
        separate = make_separator(args.device, args.threads)
        import sys
        for index, (fp, path, _, _, seeds) in enumerate(rows, 1):
            if fp not in tracks:
                try:
                    row = analyse(path, seeds, separate, args.window)
                    if row is not None:
                        tracks[fp] = row
                except (OSError, ValueError, RuntimeError) as error:
                    print(f"Skipped a recording ({type(error).__name__})", file=sys.stderr)
            if args.export and index % 8 == 0:
                write_snapshot(args.export, tracks, config)
                print(f"Analysed {index}/{len(rows)}", file=sys.stderr, flush=True)
        if args.export:
            write_snapshot(args.export, tracks, config)
    print(json.dumps(report(rows, tracks), indent=2))


if __name__ == "__main__":
    main()
