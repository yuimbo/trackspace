// ─── Bass intensity onset ────────────────────────────────────
//
// Real-time musical reactivity for the audible-track pulse. An AnalyserNode on
// the preview transport taps the audio that is actually playing; each frame we
// read the bass band's intensity (dB-compressed FFT bytes) and high-pass it
// temporally (fast EMA minus slow EMA) for a smoother, less jittery onset
// signal than frame-to-frame spectral flux. The positive onset is normalized
// over a rolling 4 s window so its p80 maps to amplitude 1 and returned both
// smoothed (halo flare) and as the raw continuous impulse signal (rings).

/**
 * Bass band edges, in Hz: kick fundamentals through bassline harmonics. The
 * analyser branch is high-passed at 60 Hz first, so rumble below this never
 * skews detection.
 */
export const BASS_LOW_HZ = 60;
export const BASS_HIGH_HZ = 180;
/**
 * FFT size for the bass tap: a ~21 ms window at 48 kHz gives sharper temporal
 * response than a 4096-point FFT, with three bins spanning the bass band
 * (~47 Hz resolution) — enough to see kicks without blurring their timing.
 */
export const BASS_FFT_SIZE = 1024;

/** The slice of AnalyserNode the meter reads; lets tests stay audio-free. */
export interface AnalyserLike {
  fftSize: number;
  frequencyBinCount: number;
  context: { sampleRate: number };
  getByteFrequencyData(array: Uint8Array): void;
}

/** Fast/slow envelope cutoffs of the temporal high-pass on bass intensity. */
const FAST_TAU_S = 0.02;
const SLOW_TAU_S = 0.1;
/** How quickly the output envelope rises on an onset / falls between hits. */
const ATTACK_TAU_S = 0.012;
const RELEASE_TAU_S = 0.085;
/** Rolling normalization window: p80 over the last 4 s maps to amplitude 1. */
export const NORMALIZE_WINDOW_MS = 4000;
/** Floor for the p80 divisor so silence never amplifies noise to full scale. */
const P80_FLOOR = 0.002;
/** Ring buffer capacity; ≥ 4 s of frames at 240 Hz. */
const P80_CAPACITY = 1024;
/**
 * Time to fade detection in after playback (re)starts, so the hard cut from
 * silence to audio is never mistaken for a bass hit.
 */
export const DETECTION_FADE_S = 0.3;

/**
 * Frequency-bin range `[start, end)` covering `[lowHz, highHz]` for an FFT of
 * *fftSize* points at *sampleRate* Hz. Pure, so it is unit-tested directly.
 */
export function bassBandBins(
  sampleRate: number,
  fftSize: number,
  lowHz = BASS_LOW_HZ,
  highHz = BASS_HIGH_HZ,
): { start: number; end: number } {
  const bins = Math.max(2, Math.floor(fftSize / 2));
  const binHz = sampleRate > 0 ? sampleRate / fftSize : 0;
  if (!binHz) return { start: 1, end: Math.min(bins, 2) };
  const start = Math.min(bins - 1, Math.max(1, Math.floor(lowHz / binHz)));
  const end = Math.min(bins, Math.max(start + 1, Math.ceil(highHz / binHz)));
  return { start, end };
}

/**
 * Mean dB-compressed magnitude of `[start, end)` as 0..1 (byte spectra).
 * Pure, so it is unit-tested directly.
 */
export function bassIntensity(
  spectrum: ArrayLike<number>,
  start: number,
  end: number,
): number {
  const width = end - start;
  if (width <= 0) return 0;
  let sum = 0;
  for (let i = start; i < end; i++) sum += spectrum[i];
  return sum / (width * 255);
}

/**
 * Stateful bass-onset meter over one AnalyserNode. Call `readFrame()` once per
 * animation frame; it owns its buffers (no per-frame allocation).
 */
export class BassFluxMeter {
  private current: Uint8Array;
  private start: number;
  private end: number;
  /** Fast / slow EMA of bass intensity; their difference is the onset signal. */
  private fast = 0;
  private slow = 0;
  private value = 0;
  private lastMs = 0;
  private primed = false;
  private started = false;
  private fadeStartMs = 0;
  /** Rolling onset history for the p80 gain (circular, timestamped). */
  private winMs = new Float64Array(P80_CAPACITY);
  private winVal = new Float32Array(P80_CAPACITY);
  private winHead = 0;
  private winCount = 0;
  private p80Scratch = new Float32Array(P80_CAPACITY);

  constructor(private analyser: AnalyserLike) {
    const count = Math.max(1, analyser.frequencyBinCount);
    this.current = new Uint8Array(count);
    const fftSize = analyser.fftSize || BASS_FFT_SIZE;
    const sampleRate = analyser.context?.sampleRate || 48000;
    const bins = bassBandBins(sampleRate, fftSize);
    this.start = Math.min(count - 1, bins.start);
    this.end = Math.min(count, Math.max(this.start + 1, bins.end));
  }

  /**
   * Restart detection after a transport discontinuity (start, pause/resume,
   * seek): re-prime envelopes and history, then fade output back in.
   */
  reset(): void {
    this.primed = false;
    this.started = false;
    this.fast = 0;
    this.slow = 0;
    this.value = 0;
    this.winHead = 0;
    this.winCount = 0;
  }

  /** Advance one frame and return the smoothed 0..1 bass-onset level. */
  read(nowMs = performance.now()): number {
    return this.readFrame(nowMs).level;
  }

  /**
   * Advance one frame and return both the smoothed onset level and the actual
   * normalized onset value (0..1) as the continuous impulse signal that feeds
   * the ring history.
   */
  readFrame(nowMs = performance.now()): { level: number; impulse: number } {
    const a = this.analyser;
    a.getByteFrequencyData(this.current);
    if (!this.started) {
      this.started = true;
      this.fadeStartMs = nowMs;
    }
    const intensity = bassIntensity(this.current, this.start, this.end);
    if (!this.primed) {
      this.primed = true;
      this.fast = intensity;
      this.slow = intensity;
      this.lastMs = nowMs;
      return { level: 0, impulse: 0 };
    }
    const dt = Math.min(0.1, Math.max(0.001, (nowMs - this.lastMs) / 1000));
    this.lastMs = nowMs;
    // Temporal high-pass: smooth intensity fast for the present, slowly for
    // the baseline, and keep only the positive excursion above that baseline.
    this.fast += (intensity - this.fast) * (1 - Math.exp(-dt / FAST_TAU_S));
    this.slow += (intensity - this.slow) * (1 - Math.exp(-dt / SLOW_TAU_S));
    const onset = Math.max(0, this.fast - this.slow);
    this._pushOnset(nowMs, onset);
    const p80 = this._p80(nowMs);
    // Gain so the rolling p80 of the high-passed intensity maps to 1.0.
    const target = Math.min(1, onset / Math.max(p80, P80_FLOOR));

    const tau = target > this.value ? ATTACK_TAU_S : RELEASE_TAU_S;
    this.value += (target - this.value) * (1 - Math.exp(-dt / tau));
    const fadeT = Math.max(
      0,
      Math.min(1, (nowMs - this.fadeStartMs) / 1000 / DETECTION_FADE_S),
    );
    const fade = fadeT * fadeT * (3 - 2 * fadeT);
    return { level: this.value * fade, impulse: target * fade };
  }

  private _pushOnset(nowMs: number, onset: number): void {
    const slot = this.winHead;
    this.winMs[slot] = nowMs;
    this.winVal[slot] = onset;
    this.winHead = (slot + 1) % P80_CAPACITY;
    if (this.winCount < P80_CAPACITY) this.winCount++;
  }

  /** 80th percentile of onset samples in the last NORMALIZE_WINDOW_MS. */
  private _p80(nowMs: number): number {
    const cutoff = nowMs - NORMALIZE_WINDOW_MS;
    let n = 0;
    for (let i = 0; i < this.winCount; i++) {
      const slot =
        (this.winHead - 1 - i + P80_CAPACITY * 2) % P80_CAPACITY;
      if (this.winMs[slot] < cutoff) break;
      this.p80Scratch[n++] = this.winVal[slot];
    }
    if (!n) return 0;
    const sorted = this.p80Scratch.subarray(0, n);
    sorted.sort();
    const idx = Math.min(n - 1, Math.max(0, Math.ceil(0.8 * n) - 1));
    return sorted[idx];
  }
}
