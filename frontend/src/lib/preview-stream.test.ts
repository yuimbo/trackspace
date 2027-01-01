import { afterEach, describe, expect, it, vi } from "vitest";
import { PreviewStream } from "./preview-stream";

function harness() {
  vi.useFakeTimers();
  const worker = {
    terminate: vi.fn(),
    postMessage: vi.fn(),
    onmessage: (_e: { data: unknown }) => {},
  };
  vi.stubGlobal("Worker", class { constructor() { return worker; } });
  const nodes: { start: ReturnType<typeof vi.fn>; stop: ReturnType<typeof vi.fn>; onended: (() => void) | null }[] = [];
  const ctx = {
    state: "running",
    currentTime: 10,
    createGain: () => ({ connect() {}, disconnect() {}, gain: { value: 1 } }),
    createBufferSource: () => {
      const node = { start: vi.fn(), stop: vi.fn(), connect() {}, onended: null };
      nodes.push(node);
      return node;
    },
    createBuffer: (_channels: number, length: number, rate: number) => ({
      duration: length / rate, getChannelData: () => new Float32Array(length),
    }),
    suspend: vi.fn(),
    close: vi.fn(),
  };
  const error = vi.fn();
  const stream = new PreviewStream(ctx as unknown as AudioContext, error);
  const last = () => worker.postMessage.mock.lastCall![0];
  const emit = (kind: string, id = last().id) => worker.onmessage({
    data: { id, kind, duration: 90, rate: 100, channels: [new Float32Array(10)] },
  });
  stream.addEventListener("loadedmetadata", () => { stream.currentTime = 30; });
  stream.src = "/api/audio/one.mp3";
  stream.play();
  emit("metadata");
  return { stream, ctx, nodes, worker, emit, last, error };
}

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("streaming hover audio", () => {
  it("schedules continuous buffers, freezes the clock on pause and resumes at that position", () => {
    const { ctx, stream, emit, last, nodes } = harness();
    expect(last()).toMatchObject({ kind: "seek", start: 30 });
    emit("pcm");
    emit("pcm");
    expect(nodes[0].start).toHaveBeenCalledWith(10.035);
    expect(nodes[1].start.mock.calls[0][0]).toBeCloseTo(10.135);
    ctx.currentTime = 10.1;
    stream.pause();
    expect(nodes[0].stop).toHaveBeenCalled();
    ctx.currentTime = 11;
    expect(stream.currentTime).toBeCloseTo(30.065);
    stream.play();
    expect(last().start).toBeCloseTo(30.065);
  });

  it("signals waiting on load/rebuffer and playing when a buffer starts", () => {
    const { stream, emit, nodes, ctx } = harness();
    const events: string[] = [];
    stream.addEventListener("waiting", () => events.push("waiting"));
    stream.addEventListener("playing", () => events.push("playing"));
    emit("pcm");
    expect(events).toEqual(["playing"]);
    ctx.currentTime = 10.5;
    nodes[0].onended!();
    expect(events).toEqual(["playing", "waiting"]);
    emit("pcm");
    expect(events).toEqual(["playing", "waiting", "playing"]);
  });

  it("drops stale PCM and errors after a seek or track switch", () => {
    const { stream, emit, last, nodes, error } = harness();
    const before = last().id;
    stream.currentTime = 45;
    emit("pcm", before);
    expect(nodes).toHaveLength(0);
    emit("pcm");
    const prior = last().id;
    stream.src = "/api/audio/two.mp3";
    emit("error", prior);
    expect(error).not.toHaveBeenCalled();
    expect(nodes[0].stop).toHaveBeenCalled();
    emit("error");
    expect(error).toHaveBeenCalledOnce();
  });

  it("requests more audio as playback advances and ends only after the last buffer", () => {
    const { stream, emit, last, nodes, ctx, worker } = harness();
    const ended = vi.fn();
    stream.addEventListener("ended", ended);
    emit("pcm");
    emit("pcm");
    ctx.currentTime = 10.14;
    nodes[0].onended!();
    expect(last().kind).toBe("more");
    emit("end");
    expect(ended).not.toHaveBeenCalled();
    nodes[1].onended!();
    expect(ended).toHaveBeenCalledOnce();
    vi.advanceTimersByTime(5100);
    expect(ctx.suspend).toHaveBeenCalledOnce();
    stream.dispose();
    expect(worker.terminate).toHaveBeenCalledOnce();
  });
});
