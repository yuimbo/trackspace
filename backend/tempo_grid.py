"""Local tempo candidates and percussion descriptors from longer audio sections."""
from __future__ import annotations

import math

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from backend import decode_stderr
from backend.tuning import BPM_HI, BPM_LO

VERSION = 1
SAMPLE_RATE = 11025
HOP = 110
FRAME_RATE = SAMPLE_RATE / HOP
WINDOW = 1024
BANDS = ((30, 180), (180, 1800), (1800, 5000))
DESCRIPTORS = (
    "relative_flux_low", "relative_flux_mid", "relative_flux_high",
    "ac_peak_low", "ac_peak_mid", "ac_peak_high",
    "onsets_per_second_low", "onsets_per_second_mid", "onsets_per_second_high",
    "beat_phase_concentration_low", "beat_phase_concentration_mid", "beat_phase_concentration_high",
)
BPMS = np.arange(BPM_LO, BPM_HI + .01, .1)


def onset_bands(audio: np.ndarray) -> np.ndarray:
    """Positive log-spectral flux, separating kick, midrange and hi-hat bands."""
    frames = np.lib.stride_tricks.sliding_window_view(audio, WINDOW)[::HOP]
    spectrum = np.abs(fft.rfft(frames * np.hanning(WINDOW).astype("f")))
    flux = np.maximum(np.diff(np.log1p(5. * spectrum), axis=0), 0.)
    hz = fft.rfftfreq(WINDOW, 1 / SAMPLE_RATE)
    return gaussian_filter1d(np.stack([
        flux[:, (hz >= low) & (hz < high)].mean(axis=1) for low, high in BANDS
    ]), .8, axis=-1)


def _correlation(onsets: np.ndarray) -> np.ndarray:
    centered = onsets - onsets.mean(axis=1, keepdims=True)
    size = fft.next_fast_len(2 * centered.shape[1])
    power = np.abs(fft.rfft(centered, size, axis=1)) ** 2
    ac = fft.irfft(power, size, axis=1)
    return ac / np.maximum(ac[:, :1], 1e-10)


def _phase_coherence(pulse: np.ndarray, bpm: float) -> tuple[float, float]:
    """Estimate periodic grid stability and phase drift across four blocks.

    Slope of unwrapped block phase gives a small fractional BPM correction.
    The fit uses global frame indices to compare identical grid phases.
    """
    t = np.arange(len(pulse)) / FRAME_RATE
    waves = pulse * np.exp(-2j * np.pi * t * bpm / 60)
    blocks = np.array_split(waves, 4)
    phases = np.array([block.sum() for block in blocks])
    strength = np.abs(phases).sum()
    if strength <= 1e-8:
        return bpm, 0.
    weights = np.abs(phases) / strength
    centers = np.array([block.mean() for block in np.array_split(t, 4)])
    angles = np.unwrap(np.angle(phases))
    centered = centers - np.dot(weights, centers)
    slope = np.dot(weights * centered, angles) / max(np.dot(weights, centered ** 2), 1e-10)
    fraction = slope * 60 / (2 * np.pi)
    # Large corrections can be an ambiguous phase wrap or tempo variation.
    if abs(fraction) > .01 * bpm:
        return bpm, float(abs(phases.sum()) / strength)
    coherent = abs(np.dot(weights, np.exp(1j * (angles - slope * centers))))
    return float(np.clip(bpm + fraction, BPM_LO, BPM_HI)), float(coherent)


def _section(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if len(audio) < 10 * SAMPLE_RATE or not np.isfinite(audio).all():
        return None
    bands = onset_bands(audio)
    if bands.sum() <= 1e-6:
        return None
    ac = _correlation(bands)
    lags = 60 * FRAME_RATE / BPMS
    # Long-lag agreement and multiple beat intervals resist single-hit flukes.
    weights = (.4, .25, .20, .15)
    score = np.array([
        sum(w * np.interp(lags * i, np.arange(len(row)), row)
            for i, w in enumerate(weights, 1))
        for row in ac
    ])
    return bands, score, ac


def _describe(bands: np.ndarray, ac: np.ndarray, bpm: float) -> np.ndarray:
    relative_flux = bands.mean(axis=1)
    relative_flux /= max(relative_flux.sum(), 1e-10)
    beat_lags = slice(int(60 * FRAME_RATE / BPM_HI), math.ceil(60 * FRAME_RATE / BPM_LO))
    ac_peak = np.maximum(0., ac[:, beat_lags].max(axis=1))
    onset_density = np.array([
        len(find_peaks(row, prominence=max(1e-8, float(row.std())))[0]) * FRAME_RATE / len(row)
        for row in bands
    ])
    wave = np.exp(-2j * np.pi * np.arange(bands.shape[1]) * bpm / (60 * FRAME_RATE))
    coherence = np.abs(np.sum(bands * wave, axis=1)) / np.maximum(bands.sum(axis=1), 1e-10)
    return np.concatenate([relative_flux, ac_peak, onset_density, coherence])


def rank_sections(sections, seed_bpms=()) -> dict | None:
    if not sections:
        return None
    combined = np.array([.50 * score[0] + .30 * score[1] + .20 * score[2]
                         for _, score, _ in sections])
    mean_score = combined.mean(axis=0)
    peaks = sorted(find_peaks(np.pad(mean_score, 1, constant_values=-1))[0] - 1,
                   key=lambda i: mean_score[i], reverse=True)
    # Keep separated peaks plus the nearest viable pulse around each existing
    # measurement and its half/double. No tags or catalogue in this extraction.
    indices = []
    for seed in seed_bpms:
        for bpm in (seed / 2, seed, seed * 2):
            nearby = [i for i in peaks if abs(BPMS[i] / bpm - 1) <= .03]
            if nearby and nearby[0] not in indices:
                indices.append(nearby[0])
    for i in peaks:
        if len(indices) >= 12:
            break
        if all(abs(BPMS[i] / BPMS[j] - 1) > .015 for j in indices):
            indices.append(i)

    pulses = []
    for (bands, _, _), score in zip(sections, combined, strict=True):
        # Weight band timing relative to each band's mean flux.
        normalized = bands / np.maximum(bands.mean(axis=1, keepdims=True), 1e-6)
        pulse = .5 * normalized[0] + .3 * normalized[1] + .2 * normalized[2]
        pulses.append((pulse, score))

    candidates = []
    for i in indices:
        bpm = float(BPMS[i])
        observations = []
        for pulse, score in pulses:
            refined, stability = _phase_coherence(pulse, bpm)
            observations.append(dict(bpm=refined, stability=stability, correlation=float(score[i])))
        correlation = float(mean_score[i])
        if correlation < .025:
            continue
        refined = float(np.median([row["bpm"] for row in observations]))
        agreement = np.mean([abs(row["bpm"] / refined - 1) < .003 for row in observations])
        stability = float(np.mean([row["stability"] for row in observations]) * agreement)
        score = max(0., min(1., correlation * (.65 + .35 * stability)))
        candidates.append(dict(bpm=refined, score=score, stability=stability, sections=observations))

    candidates.sort(key=lambda row: row["score"], reverse=True)
    best = candidates[0] if candidates else None
    descriptive_bpm = best["bpm"] if best else float(BPMS[int(np.argmax(mean_score))])
    descriptors = np.median([_describe(bands, ac, descriptive_bpm)
                             for bands, _, ac in sections], axis=0)
    return dict(bpm=best["bpm"] if best else None, confidence=best["score"] if best else 0.,
                stability=best["stability"] if best else 0., candidates=candidates,
                descriptors=descriptors.tolist(), segments=len(sections))


def analyse(path: str, seed_bpms=(), *, window=32., positions=(.25, .55, .8)) -> dict | None:
    duration = decode_stderr.librosa_get_duration(path=path)
    if not math.isfinite(duration) or duration < 10:
        return None
    length = min(window, duration)
    offsets = {max(0., min(duration * center - length / 2, duration - length)) for center in positions}
    sections = []
    for offset in sorted(offsets):
        audio, _ = decode_stderr.librosa_load(path, sr=SAMPLE_RATE, mono=True, offset=offset,
                                             duration=length, res_type="soxr_qq")
        section = _section(audio)
        if section is not None:
            sections.append(section)
    valid = (seed for seed in seed_bpms if type(seed) in (float, int) and BPM_LO <= seed <= BPM_HI)
    return rank_sections(sections, valid)
