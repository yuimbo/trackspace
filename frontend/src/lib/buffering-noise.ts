// ─── Buffering noise ─────────────────────────────────────────
//
// A very quiet, looped brown-noise bed played while the preview is loading, so
// buffering has an audible "tuning into the radio" cue instead of silence.
// Generated in memory (no asset), low-passed, and faded in/out so start/stop
// never clicks. The single context and looping source are reused across
// buffering episodes and torn down shortly after the fade-out.

const NOISE_SECONDS = 2.5;
const CROSSFADE_SECONDS = 0.08;
const NOISE_LEVEL = 0.06;

function brownNoiseBuffer(ctx: AudioContext): AudioBuffer {
  const rate = ctx.sampleRate;
  const base = Math.floor(rate * NOISE_SECONDS);
  const fade = Math.floor(rate * CROSSFADE_SECONDS);
  const raw = new Float32Array(base + fade);
  let last = 0;
  let peak = 0;
  // Leaky integration of white noise → brown (1/f²-ish) rumble.
  for (let i = 0; i < raw.length; i++) {
    const white = Math.random() * 2 - 1;
    last = (last + 0.02 * white) / 1.02;
    raw[i] = last;
    peak = Math.max(peak, Math.abs(last));
  }
  const scale = peak > 0 ? 1 / peak : 0;
  const data = new Float32Array(base);
  for (let i = 0; i < base; i++) {
    let value = raw[i];
    if (i < fade) {
      // Crossfade the tail into the head so the loop seam is inaudible.
      const t = i / fade;
      value = raw[i] * t + raw[base + i] * (1 - t);
    }
    data[i] = value * scale;
  }
  const buffer = ctx.createBuffer(1, base, rate);
  buffer.getChannelData(0).set(data);
  return buffer;
}

interface NoiseNodes {
  source: AudioBufferSourceNode;
  filter: BiquadFilterNode;
  gain: GainNode;
}

export class BufferingNoise {
  private _ctx: AudioContext | null = null;
  private _nodes: NoiseNodes | null = null;
  private _volume = 1;
  private _active = false;
  private _stopTimer: ReturnType<typeof setTimeout> | null = null;

  private _ensureContext(): AudioContext | null {
    if (this._ctx) return this._ctx;
    if (typeof AudioContext === "undefined") return null;
    try {
      this._ctx = new AudioContext();
    } catch {
      return null;
    }
    return this._ctx;
  }

  private _ensureNodes(): NoiseNodes | null {
    const ctx = this._ensureContext();
    if (!ctx) return null;
    if (this._nodes) return this._nodes;
    const source = ctx.createBufferSource();
    source.buffer = brownNoiseBuffer(ctx);
    source.loop = true;
    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.value = 900;
    const gain = ctx.createGain();
    gain.gain.value = 0;
    source.connect(filter);
    filter.connect(gain);
    gain.connect(ctx.destination);
    source.start();
    this._nodes = { source, filter, gain };
    return this._nodes;
  }

  /** Scale the noise with the preview volume (same gain as the track). */
  setVolume(volume: number): void {
    const v = Number.isFinite(volume) ? Math.min(1, Math.max(0, volume)) : 0;
    if (v === this._volume) return;
    this._volume = v;
    if (!this._active || !this._nodes || !this._ctx) return;
    const now = this._ctx.currentTime;
    const param = this._nodes.gain.gain;
    param.cancelScheduledValues(now);
    param.setValueAtTime(param.value, now);
    param.linearRampToValueAtTime(NOISE_LEVEL * this._volume, now + 0.08);
  }

  /** Fade the noise in while *active*, out when loading finishes. Idempotent. */
  setActive(active: boolean): void {
    if (active === this._active) return;
    this._active = active;
    if (active) this._start();
    else this._stop();
  }

  private _start(): void {
    if (this._stopTimer !== null) {
      clearTimeout(this._stopTimer);
      this._stopTimer = null;
    }
    const ctx = this._ensureContext();
    const nodes = this._ensureNodes();
    if (!ctx || !nodes) return;
    if (ctx.state === "suspended") void ctx.resume().catch(() => {});
    const now = ctx.currentTime;
    const param = nodes.gain.gain;
    param.cancelScheduledValues(now);
    param.setValueAtTime(param.value, now);
    param.linearRampToValueAtTime(NOISE_LEVEL * this._volume, now + 0.14);
  }

  private _stop(): void {
    const ctx = this._ctx;
    const nodes = this._nodes;
    if (!ctx || !nodes) return;
    const now = ctx.currentTime;
    const param = nodes.gain.gain;
    param.cancelScheduledValues(now);
    param.setValueAtTime(param.value, now);
    param.linearRampToValueAtTime(0, now + 0.18);
    if (this._stopTimer !== null) clearTimeout(this._stopTimer);
    this._stopTimer = setTimeout(() => {
      this._stopTimer = null;
      if (this._active || this._nodes !== nodes) return;
      try {
        nodes.source.stop();
      } catch {
        /* already stopped */
      }
      nodes.source.disconnect();
      nodes.filter.disconnect();
      nodes.gain.disconnect();
      this._nodes = null;
    }, 240);
  }
}
