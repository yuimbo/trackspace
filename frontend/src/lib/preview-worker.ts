// MP3 packet scanning and WebCodecs decoding stay off the rendering thread.
// The player grants more decode time as scheduled buffers finish playing.
import { AudioSampleSink, BufferSource, Input, MP3, UrlSource } from "mediabunny";

export type Request =
  | { kind: "open"; url: string }
  | { kind: "seek"; start: number }
  | { kind: "more"; until: number }
  | { kind: "stop" };
export type Reply =
  | { kind: "metadata"; duration: number }
  | { kind: "pcm"; rate: number; channels: Float32Array[] }
  | { kind: "end" | "error" };

let input: Input | undefined;
let loading: AbortController | undefined;
let sink: AudioSampleSink | undefined;
let version = 0;
let until = 0;
let wake: (() => void) | undefined;

function send(id: number, reply: Reply, transfer: Transferable[] = []) {
  if (id === version) self.postMessage({ ...reply, id }, { transfer });
}

async function open(url: string, id: number) {
  loading?.abort();
  input?.dispose();
  sink = undefined;
  // The local server can deliver an ordinary MP3 faster in one request
  // than several range round trips for tags, duration and the drop.
  loading = new AbortController();
  const response = await fetch(url, { signal: loading.signal });
  if (!response.ok) throw Error("Preview unavailable");
  const size = Number(response.headers.get("content-length"));
  const limit = 16 << 20;
  const source = size > 0 && size <= limit
    ? new BufferSource(await response.arrayBuffer())
    : new UrlSource(url, { maxCacheSize: limit, getRetryDelay: () => null });
  if (!response.bodyUsed) void response.body?.cancel();
  if (id !== version) return;
  input = new Input({ formats: [MP3], source });
  const track = await input.getPrimaryAudioTrack();
  if (!track || !await track.canDecode()) throw Error("MP3 decoder unavailable");
  const duration = await track.getDurationFromMetadata() ?? await track.computeDuration();
  if (id !== version) return;
  if (!Number.isFinite(duration) || duration <= 0) throw Error("Unknown duration");
  sink = new AudioSampleSink(track);
  send(id, { kind: "metadata", duration });
}

async function decode(start: number, id: number) {
  if (!sink) throw Error("No track");
  until = start + 1;
  // MP3 frames can reference preceding frames through the bit reservoir.
  for await (const sample of sink.samples(Math.max(0, start - 0.25))) {
    const timestamp = sample.timestamp;
    try {
      if (id !== version) return;
      const rate = sample.sampleRate;
      const skip = Math.max(0, Math.round((start - sample.timestamp) * rate));
      if (skip >= sample.numberOfFrames) continue;
      const channels = Array.from({ length: sample.numberOfChannels }, (_, planeIndex) => {
        const data = new Float32Array(sample.numberOfFrames - skip);
        sample.copyTo(data, { planeIndex, format: "f32-planar", frameOffset: skip });
        return data;
      });
      send(id, { kind: "pcm", channels, rate }, channels.map(c => c.buffer));
    } finally {
      sample.close();
    }
    if (timestamp >= until) await new Promise<void>(resolve => { wake = resolve; });
    if (id !== version) return;
  }
  send(id, { kind: "end" });
}

self.onmessage = ({ data }: MessageEvent<Request & { id: number }>) => {
  if (data.kind === "more") {
    if (data.id !== version) return;
    until = data.until;
  } else {
    version = data.id;
  }
  wake?.();
  wake = undefined;
  const fail = () => send(data.id, { kind: "error" });
  if (data.kind === "open") void open(data.url, data.id).catch(fail);
  if (data.kind === "seek") void decode(data.start, data.id).catch(fail);
  if (data.kind === "stop") {
    loading?.abort();
    input?.dispose();
    input = sink = undefined;
  }
};
