import { describe, expect, it } from "vitest";
import {
  BASS_FFT_SIZE,
  BassFluxMeter,
  bassBandBins,
  bassIntensity,
  type AnalyserLike,
} from "./bass-flux";

describe("bassBandBins", () => {
  it("maps 60–180 Hz onto FFT bins", () => {
    // 48000 / 1024 ≈ 46.88 Hz per bin → bins 1..3 cover ~47–141 Hz.
    expect(bassBandBins(48000, BASS_FFT_SIZE)).toEqual({ start: 1, end: 4 });
  });

  it("clamps to the available bins and keeps at least one", () => {
    const high = bassBandBins(48000, 64, 30, 1e6);
    expect(high.end).toBe(32);
    const narrow = bassBandBins(8000, 4096, 30, 180);
    expect(narrow.end).toBeGreaterThan(narrow.start);
  });
});

describe("bassIntensity", () => {
  it("averages the band's byte magnitudes as 0..1", () => {
    expect(bassIntensity([0, 255, 255, 0], 1, 3)).toBe(1);
    expect(bassIntensity([0, 100, 200, 0], 1, 3)).toBeCloseTo(150 / 255);
  });

  it("returns zero for an empty band", () => {
    expect(bassIntensity([1, 2, 3], 2, 2)).toBe(0);
  });
});

class FakeAnalyser implements AnalyserLike {
  fftSize = BASS_FFT_SIZE;
  frequencyBinCount = BASS_FFT_SIZE / 2;
  context = { sampleRate: 48000 };
  data = new Uint8Array(this.frequencyBinCount);
  getByteFrequencyData(array: Uint8Array): void {
    array.set(this.data);
  }
}

describe("BassFluxMeter", () => {
  it("high-passes bass intensity and reports its normalized actual onset value", () => {
    const analyser = new FakeAnalyser();
    const meter = new BassFluxMeter(analyser);
    analyser.data.fill(60);
    meter.readFrame(0);
    for (let t = 16; t <= 1000; t += 16) meter.readFrame(t);
    analyser.data.fill(140);
    const hit = meter.readFrame(1016);
    expect(hit.impulse).toBeGreaterThan(0.35);
    expect(hit.level).toBeGreaterThan(0.1);

    // Held loud spectrum: the high-pass settles, so the onset value decays.
    let last = hit;
    for (let t = 1032; t <= 6000; t += 16) last = meter.readFrame(t);
    expect(last.impulse).toBeLessThan(1e-6);
    expect(last.level).toBeLessThan(0.1);
  });

  it("ignores changes outside the bass region and downward moves", () => {
    const analyser = new FakeAnalyser();
    const meter = new BassFluxMeter(analyser);
    analyser.data.fill(50);
    meter.readFrame(0);
    let level = 0;
    let impulse = 0;
    for (let i = 1; i <= 20; i++) {
      // Only treble bins (well above 180 Hz) jump.
      analyser.data.fill(50);
      for (let b = 80; b < 120; b++) analyser.data[b] = 220;
      const frame = meter.readFrame(i * 16);
      level = frame.level;
      impulse = Math.max(impulse, frame.impulse);
    }
    expect(level).toBe(0);
    expect(impulse).toBe(0);
  });

  it("fades detection in from the silence-to-playback cut and after reset", () => {
    const analyser = new FakeAnalyser();
    const meter = new BassFluxMeter(analyser);
    analyser.data.fill(0);
    expect(meter.readFrame(0).impulse).toBe(0);
    analyser.data.fill(150);
    const early = meter.readFrame(20);
    expect(early.level).toBeLessThan(0.02);
    expect(early.impulse).toBeLessThan(0.02);

    // A seek/resume reset re-primes and fades in again.
    meter.reset();
    analyser.data.fill(150);
    expect(meter.readFrame(2000).impulse).toBe(0);
    analyser.data.fill(20);
    meter.readFrame(2020);
    analyser.data.fill(150);
    const afterReset = meter.readFrame(2030);
    expect(afterReset.level).toBeLessThan(0.05);
    expect(afterReset.impulse).toBeLessThan(0.05);
  });

  it("normalizes gain by the rolling 4 s p80, so scaled inputs look alike", () => {
    const run = (low: number, high: number): number => {
      const analyser = new FakeAnalyser();
      const meter = new BassFluxMeter(analyser);
      analyser.data.fill(60);
      meter.readFrame(0);
      let peak = 0;
      for (let t = 16; t <= 3000; t += 16) {
        // Repeat a low/high pattern so the 4 s p80 reflects the swing scale.
        analyser.data.fill(Math.floor(t / 16) % 2 === 0 ? low : high);
        peak = Math.max(peak, meter.readFrame(t).level);
      }
      return peak;
    };
    const small = run(45, 75);
    const large = run(30, 90);
    expect(small).toBeGreaterThan(0.5);
    expect(large).toBeGreaterThan(0.5);
    expect(Math.abs(small - large)).toBeLessThan(0.15);
  });
});
