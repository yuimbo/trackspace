import type { Request, Reply } from "./preview-worker";
import type { AudioElementLike } from "../coordinators/audio-preview-context";
import { BASS_FFT_SIZE } from "./bass-flux";

/** One transport for hover, selection and playlist playback. Playback ownership stays in AudioPreviewContext. */
export class PreviewStream extends EventTarget implements AudioElementLike {
  private worker: Worker;
  private gain: GainNode;
  /** Analysis-branch high-pass: removes sub-bass rumble below 60 Hz. */
  private highpass: BiquadFilterNode;
  /** Realtime tap on the stream's output for the pulse's bass-flux meter. */
  readonly analyser: AnalyserNode;
  private id = 0;
  private offset = 0;
  private origin = Infinity;
  private scheduled = 0;
  private nextUpdate = 0;
  private exhausted = false;
  private sources = new Set<AudioBufferSourceNode>();
  private url = "";
  private idleTimer?: ReturnType<typeof setTimeout>;
  paused = true;
  duration = 0;

  constructor(private context: AudioContext, private fallback: (fatal: boolean) => void) {
    super();
    this.worker = new Worker(new URL("./preview-worker.ts", import.meta.url), {
      type: "module",
    });
    this.gain = context.createGain();
    this.highpass = context.createBiquadFilter();
    this.highpass.type = "highpass";
    this.highpass.frequency.value = 60;
    this.highpass.Q.value = 0.707;
    this.analyser = context.createAnalyser();
    this.analyser.fftSize = BASS_FFT_SIZE;
    // Flux is a frame-to-frame difference; analyser smoothing would hide it.
    this.analyser.smoothingTimeConstant = 0;
    // Wide enough dB window that loud, mastered bass never clips at 255 (which
    // would flatten consecutive spectra to zero flux), yet sensitive in the bass.
    this.analyser.minDecibels = -80;
    this.analyser.maxDecibels = 0;
    // The audible path (gain → destination) is untouched. A parallel analysis
    // branch runs source → 60 Hz high-pass → analyser → silent sink, so sub-bass
    // rumble is filtered out of detection but never out of playback, and the
    // pulse reacts at any preview volume.
    const sink = context.createGain();
    sink.gain.value = 0;
    this.gain.connect(context.destination);
    this.highpass.connect(this.analyser);
    this.analyser.connect(sink);
    sink.connect(context.destination);
    this.worker.onmessage = ({ data }: MessageEvent<Reply & { id: number }>) => {
      if (data.id !== this.id) return;
      try {
        this.receive(data);
      } catch {
        this.fallback(true);
      }
    };
    this.worker.onerror = () => this.fallback(true);
    this.idle();
  }

  get ready() { return this.context.state === "running"; }

  wake() {
    clearTimeout(this.idleTimer);
    if (!this.ready) void this.context.resume().catch(() => this.fallback(true));
    if (this.paused) this.idle();
  }

  private idle() {
    clearTimeout(this.idleTimer);
    this.idleTimer = setTimeout(() => {
      if (this.paused && this.ready) void this.context.suspend();
    }, 5000);
  }

  private send(request: Request) {
    this.worker.postMessage({ ...request, id: this.id });
  }

  get src() { return this.url; }
  set src(url: string) {
    this.clear();
    this.url = url;
    this.send({ kind: "open", url: new URL(url, location.href).href });
  }
  get volume() { return this.gain.gain.value; }
  set volume(value: number) { this.gain.gain.value = value; }
  get currentTime() {
    return Math.min(this.duration, this.offset +
      Math.max(0, Math.min(this.context.currentTime, this.scheduled) - this.origin));
  }
  set currentTime(seconds: number) {
    this.offset = Math.max(0, Math.min(seconds, this.duration));
    if (this.duration) this.restart();
  }

  play() {
    if (!this.paused) return;
    this.paused = false;
    this.wake();
    if (this.duration) this.restart();
  }

  pause() {
    this.offset = this.currentTime;
    this.paused = true;
    this.idle();
    if (this.duration) this.restart();
  }

  private restart() {
    this.id++;
    for (const source of this.sources) {
      source.onended = null;
      source.stop();
    }
    this.sources.clear();
    this.exhausted = false;
    this.origin = Infinity;
    this.scheduled = this.nextUpdate = 0;
    if (!this.paused) {
      this.dispatchEvent(new Event("waiting"));
      this.send({ kind: "seek", start: this.offset });
    }
  }

  private receive(data: Reply) {
    if (data.kind === "error") return this.fallback(false);
    if (data.kind === "metadata") {
      this.duration = data.duration;
      // The owner sets currentTime synchronously to the requested section.
      this.dispatchEvent(new Event("loadedmetadata"));
    } else if (data.kind === "end") {
      this.exhausted = true;
      if (!this.sources.size) this.finish();
    } else if (data.kind === "pcm" && !this.paused) {
      const { channels, rate } = data;
      const buffer = this.context.createBuffer(channels.length, channels[0].length, rate);
      channels.forEach((samples, i) => buffer.getChannelData(i).set(samples));
      const source = this.context.createBufferSource();
      source.buffer = buffer;
      source.connect(this.gain);
      source.connect(this.highpass);
      const now = this.context.currentTime;
      if (!this.scheduled || now > this.scheduled) {
        this.offset = this.currentTime;
        this.origin = this.scheduled = now + 0.035;
      }
      const wasEmpty = this.sources.size === 0;
      source.start(this.scheduled);
      this.sources.add(source);
      this.scheduled += buffer.duration;
      if (wasEmpty) this.dispatchEvent(new Event("playing"));
      source.onended = () => {
        this.sources.delete(source);
        if (!this.sources.size && this.exhausted) return this.finish();
        if (!this.sources.size) this.dispatchEvent(new Event("waiting"));
        if (this.context.currentTime >= this.nextUpdate) {
          this.nextUpdate = this.context.currentTime + 0.2;
          this.send({ kind: "more", until: this.currentTime + 1 });
          this.dispatchEvent(new Event("timeupdate"));
        }
      };
    }
  }

  private finish() {
    this.paused = true;
    this.idle();
    this.offset = this.duration;
    this.dispatchEvent(new Event("ended"));
  }

  private clear() {
    this.paused = true;
    this.restart();
    this.duration = this.offset = 0;
    this.url = "";
  }
  removeAttribute(name: string) {
    if (name !== "src") return;
    this.clear();
    this.send({ kind: "stop" });
    this.idle();
  }
  load() { /* src assignments start the worker immediately. */ }
  dispose() {
    this.clear();
    clearTimeout(this.idleTimer);
    this.worker.terminate();
    this.gain.disconnect();
    void this.context.close();
  }
}
