import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { TrackStructure } from "../model";
import { BASS_FFT_SIZE } from "../lib/bass-flux";
import {
  AudioPreviewContext,
  HOVER_PREVIEW_DEBOUNCE_MS,
  NEIGHBOR_PRELOAD_LIMIT,
  type AudioElementLike,
  type AudioPreviewState,
} from "./audio-preview-context";

class FakeAudio implements AudioElementLike {
  src = "";
  currentTime = 0;
  duration = 0;
  volume = 1;
  paused = true;
  private listeners = new Map<string, (() => void)[]>();
  play = vi.fn(() => {
    this.paused = false;
    return Promise.resolve();
  });
  pause = vi.fn(() => {
    this.paused = true;
  });
  load = vi.fn(() => {});
  removeAttribute = vi.fn((name: string) => {
    if (name === "src") this.src = "";
  });
  addEventListener(type: string, listener: () => void): void {
    const arr = this.listeners.get(type) ?? [];
    arr.push(listener);
    this.listeners.set(type, arr);
  }
  emit(type: string): void {
    for (const l of this.listeners.get(type) ?? []) l();
  }
  loadMetadata(duration: number): void {
    this.duration = duration;
    this.emit("loadedmetadata");
  }
}

interface PrefetchCall {
  path: string;
  signal: AbortSignal;
  resolve: () => void;
  reject: (err?: unknown) => void;
}

function makeContext(opts: {
  structures?: Map<string, TrackStructure>;
  searchSections?: Map<string, number>;
  getNeighbors?: (path: string, limit: number) => string[];
  onPlaybackBlocked?: () => void;
  onPlaybackUnblocked?: () => void;
} = {}) {
  const audio = new FakeAudio();
  const states: AudioPreviewState[] = [];
  const ended: AudioPreviewState[] = [];
  const prefetches: PrefetchCall[] = [];
  const structures = opts.structures ?? new Map<string, TrackStructure>();
  const searchSections = opts.searchSections ?? new Map<string, number>();
  const ctx = new AudioPreviewContext({
    audio,
    getStructure: (path) => structures.get(path),
    getSearchSection: (path) => searchSections.get(path),
    getNeighbors: opts.getNeighbors,
    onPlaybackBlocked: opts.onPlaybackBlocked,
    onPlaybackUnblocked: opts.onPlaybackUnblocked,
    prefetchAudio: (path, signal) =>
      new Promise<void>((resolve, reject) => {
        prefetches.push({ path, signal, resolve, reject });
        signal.addEventListener("abort", () =>
          reject(Object.assign(new Error("aborted"), { name: "AbortError" })),
        );
      }),
  });
  ctx.subscribe((s) => states.push(s));
  ctx.onEnded((s) => ended.push(s));
  return { audio, ctx, states, ended, structures, searchSections, prefetches };
}

async function flushPromises(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
}

/** Hover *path* and let the dwell debounce elapse. */
function hover(ctx: AudioPreviewContext, path: string): void {
  ctx.preview(path);
  vi.advanceTimersByTime(HOVER_PREVIEW_DEBOUNCE_MS);
}

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  vi.unstubAllGlobals();
});

/** Minimal WebAudio context recording the native `<audio>` tap graph. */
function stubNoise(ctx: AudioPreviewContext): void {
  (ctx as unknown as { _noise: unknown })._noise = {
    setActive: vi.fn(),
    setVolume: vi.fn(),
  };
}

function installFakeAudioContext(opts: { failSource?: boolean } = {}) {
  const analyser = {
    fftSize: 0,
    frequencyBinCount: 512,
    smoothingTimeConstant: 1,
    minDecibels: 0,
    maxDecibels: 0,
    context: { sampleRate: 48000 },
    data: new Uint8Array(512),
    connected: [] as unknown[],
    connect(node: unknown) {
      this.connected.push(node);
    },
    getByteFrequencyData(array: Uint8Array) {
      array.set(this.data);
    },
  };
  const source = {
    connected: [] as unknown[],
    connect(node: unknown) {
      this.connected.push(node);
    },
  };
  const highpass = {
    type: "",
    frequency: { value: 0 },
    Q: { value: 0 },
    connected: [] as unknown[],
    connect(node: unknown) {
      this.connected.push(node);
    },
  };
  const sink = {
    gain: { value: 1 },
    connected: [] as unknown[],
    connect(node: unknown) {
      this.connected.push(node);
    },
  };
  const destination = { kind: "destination" };
  const resume = vi.fn(() => Promise.resolve());
  const close = vi.fn(() => Promise.resolve());
  const createMediaElementSource = vi.fn(() => {
    if (opts.failSource) throw new Error("tainted");
    return source;
  });
  class FakeAudioContext {
    state: AudioContextState = "suspended";
    destination = destination;
    resume = resume;
    close = close;
    createMediaElementSource = createMediaElementSource;
    createAnalyser = vi.fn(() => analyser);
    createBiquadFilter = vi.fn(() => highpass);
    createGain = vi.fn(() => sink);
  }
  vi.stubGlobal("AudioContext", FakeAudioContext);
  return {
    analyser,
    source,
    highpass,
    sink,
    destination,
    resume,
    close,
    createMediaElementSource,
  };
}

describe("AudioPreviewContext", () => {
  it("shares the worker across fresh selection and playlist starts", () => {
    const { audio, ctx } = makeContext();
    const stream = Object.assign(new FakeAudio(), { ready: true, wake: vi.fn() });
    Object.assign(ctx, { _stream: stream });
    ctx.playSelection("a.mp3");
    stream.loadMetadata(100);
    expect(stream.src).toBe("/api/audio/a.mp3");
    ctx.playPlaylist("b.mp3");
    stream.loadMetadata(200);
    expect(stream.src).toBe("/api/audio/b.mp3");
    expect(stream.currentTime).toBe(0);
    expect(ctx.state.owner).toBe("playlist");
    expect(stream.play).toHaveBeenCalledTimes(2);
    expect(audio.play).not.toHaveBeenCalled();
  });

  it("reads realtime bass flux from the streaming analyser only while playing", () => {
    const { ctx } = makeContext();
    const analyser = {
      fftSize: 4096,
      frequencyBinCount: 2048,
      smoothingTimeConstant: 0,
      context: { sampleRate: 48000 },
      data: new Uint8Array(2048),
      getByteFrequencyData(array: Uint8Array) {
        array.set(this.data);
      },
    };
    const stream = Object.assign(new FakeAudio(), {
      ready: true,
      wake: vi.fn(),
      analyser,
    });
    Object.assign(ctx, { _stream: stream });
    ctx.playSelection("a.mp3");
    stream.loadMetadata(100);
    expect(ctx.bassFlux(0)).toBe(0); // first frame primes the meter
    analyser.data.fill(140);
    expect(ctx.bassFlux(20)).toBeLessThan(0.02); // still fading in after start
    // Both readers share one meter read in the frame.
    expect(ctx.bassImpulse(20)).toBeGreaterThan(0);
    analyser.data.fill(20);
    ctx.bassFlux(800);
    analyser.data.fill(160);
    const hit = ctx.bassFlux(1400);
    expect(hit).toBeGreaterThan(0.3);
    ctx.pause();
    expect(ctx.bassFlux(1500)).toBe(0);
    ctx.resume();
    analyser.data.fill(150);
    expect(ctx.bassFlux(1600)).toBe(0); // re-primed after pause/resume
  });

  it("taps the native audio fallback with a persistent MediaElementSource analyser", () => {
    const tap = installFakeAudioContext();
    const { audio, ctx } = makeContext();
    stubNoise(ctx);
    ctx.playSelection("a.mp3");
    audio.loadMetadata(100);

    // One tap per element, audible path at unity, analysis branch silent.
    expect(tap.createMediaElementSource).toHaveBeenCalledTimes(1);
    expect(tap.createMediaElementSource).toHaveBeenCalledWith(audio);
    expect(tap.source.connected).toEqual([tap.destination, tap.highpass]);
    expect(tap.highpass.type).toBe("highpass");
    expect(tap.highpass.frequency.value).toBe(60);
    expect(tap.highpass.connected).toEqual([tap.analyser]);
    expect(tap.analyser.fftSize).toBe(BASS_FFT_SIZE);
    expect(tap.analyser.connected).toEqual([tap.sink]);
    expect(tap.sink.gain.value).toBe(0);
    expect(tap.sink.connected).toEqual([tap.destination]);
    // Element volume remains the single volume control.
    ctx.setVolume(0.4);
    expect(audio.volume).toBe(0.4);

    expect(ctx.bassFlux(0)).toBe(0); // first frame primes the meter
    tap.analyser.data.fill(140);
    expect(ctx.bassFlux(20)).toBeLessThan(0.02); // fading in after start
    expect(ctx.bassImpulse(20)).toBeGreaterThan(0);
    tap.analyser.data.fill(20);
    ctx.bassFlux(800);
    tap.analyser.data.fill(160);
    expect(ctx.bassFlux(1400)).toBeGreaterThan(0.3);
    ctx.pause();
    expect(ctx.bassFlux(1500)).toBe(0);

    // Starting another track reuses the same tap rather than re-binding.
    ctx.playSelection("b.mp3");
    audio.loadMetadata(120);
    expect(tap.createMediaElementSource).toHaveBeenCalledTimes(1);
    expect(ctx.bassFlux(1600)).toBe(0);
    tap.analyser.data.fill(150);
    ctx.bassFlux(1800);
    tap.analyser.data.fill(170);
    expect(ctx.bassFlux(2000)).toBeGreaterThan(0);
  });

  it("fails gracefully to zero bass flux when the native tap cannot be built", () => {
    installFakeAudioContext({ failSource: true });
    const { audio, ctx } = makeContext();
    stubNoise(ctx);
    ctx.playSelection("a.mp3");
    expect(audio.src).toBe("/api/audio/a.mp3");
    expect(audio.play).toHaveBeenCalledOnce();
    audio.loadMetadata(100);
    expect(ctx.bassFlux(0)).toBe(0);
    expect(ctx.bassFlux(500)).toBe(0);
    // Playback is unaffected by the failed tap.
    expect(ctx.state).toMatchObject({ path: "a.mp3", playing: true });
  });

  it("reports buffering until playback starts and during a mid-track wait", () => {
    const { audio, ctx } = makeContext();
    ctx.playSelection("a.mp3");
    expect(ctx.state).toMatchObject({ path: "a.mp3", playing: true, buffering: true });
    audio.loadMetadata(100);
    expect(ctx.state.buffering).toBe(true);
    audio.emit("playing");
    expect(ctx.state.buffering).toBe(false);
    audio.emit("waiting");
    expect(ctx.state.buffering).toBe(true);
    audio.emit("playing");
    expect(ctx.state.buffering).toBe(false);
    ctx.pause();
    expect(ctx.state.buffering).toBe(false);
  });

  it("plays the buffering noise bed until playback starts", () => {
    const { audio, ctx } = makeContext();
    const noise = { setActive: vi.fn(), setVolume: vi.fn() };
    (ctx as unknown as { _noise: typeof noise })._noise = noise;
    ctx.setVolume(0.3);
    expect(noise.setVolume).toHaveBeenCalledWith(0.3);

    ctx.playSelection("a.mp3");
    expect(noise.setActive).toHaveBeenLastCalledWith(true);
    audio.emit("playing");
    expect(noise.setActive).toHaveBeenLastCalledWith(false);
    audio.emit("waiting");
    expect(noise.setActive).toHaveBeenLastCalledWith(true);
    ctx.pause();
    expect(noise.setActive).toHaveBeenLastCalledWith(false);
  });

  it("cancels a pending retarget when the pointer returns to the playing track", () => {
    const { audio, ctx } = makeContext();
    hover(ctx, "a.mp3");
    audio.loadMetadata(100);
    ctx.preview("b.mp3");
    ctx.preview("a.mp3");
    vi.advanceTimersByTime(HOVER_PREVIEW_DEBOUNCE_MS);
    expect(ctx.state.path).toBe("a.mp3");
    expect(audio.play).toHaveBeenCalledOnce();
  });

  it("falls back for a failed decode and retries the worker on the next track", () => {
    const { audio, ctx } = makeContext();
    const stream = Object.assign(new FakeAudio(), { ready: true, wake: vi.fn() });
    const internal = ctx as unknown as {
      _stream: typeof stream;
      _fallback(fatal: boolean): void;
    };
    internal._stream = stream;
    hover(ctx, "a.mp3");
    expect(stream.play).toHaveBeenCalledOnce();
    internal._fallback(false);
    expect(audio.src).toBe("/api/audio/a.mp3");
    expect(audio.play).toHaveBeenCalledOnce();
    audio.loadMetadata(120);
    hover(ctx, "b.mp3");
    expect(stream.src).toBe("/api/audio/b.mp3");
    expect(stream.play).toHaveBeenCalledTimes(2);
  });

  it("uses one audio element, suspends playlist playback for a hover and restores it", () => {
    const { audio, ctx, ended } = makeContext();
    ctx.playPlaylist("a.mp3");
    audio.loadMetadata(120);
    audio.currentTime = 30;
    audio.emit("timeupdate");
    expect(ctx.state).toMatchObject({
      path: "a.mp3",
      owner: "playlist",
      playing: true,
      time: 30,
    });

    hover(ctx, "b.mp3");
    expect(ctx.state).toMatchObject({
      path: "b.mp3",
      owner: "hover",
      playing: true,
    });
    expect(audio.src).toBe("/api/audio/b.mp3");

    ctx.endPreview();
    expect(ctx.state).toMatchObject({
      path: "a.mp3",
      owner: "playlist",
      playing: true,
      time: 30,
    });
    expect(audio.src).toBe("/api/audio/a.mp3");
    audio.loadMetadata(120);
    expect(audio.currentTime).toBe(30);
    expect(ended).toHaveLength(0);
  });

  it("promotes a hovered playlist row to playlist playback without restarting", () => {
    const { audio, ctx } = makeContext();
    hover(ctx, "b.mp3");
    audio.loadMetadata(120);
    audio.currentTime = 42;
    audio.emit("timeupdate");
    const playsBefore = audio.play.mock.calls.length;
    const srcBefore = audio.src;

    ctx.playPlaylist("b.mp3");
    expect(ctx.state).toMatchObject({
      path: "b.mp3",
      owner: "playlist",
      playing: true,
      time: 42,
    });
    expect(audio.src).toBe(srcBefore);
    expect(audio.play).toHaveBeenCalledTimes(playsBefore);

    // Leaving the row no longer stops the now-persistent playlist track.
    ctx.endPreview();
    expect(ctx.state).toMatchObject({ path: "b.mp3", owner: "playlist" });
  });

  it("restores the suspended primary when hovering it directly", () => {
    const { audio, ctx } = makeContext();
    ctx.playPlaylist("a.mp3");
    audio.loadMetadata(100);
    audio.currentTime = 15;
    audio.emit("timeupdate");
    hover(ctx, "b.mp3");
    hover(ctx, "a.mp3");
    expect(ctx.state).toMatchObject({
      path: "a.mp3",
      owner: "playlist",
      playing: true,
      time: 15,
    });
    expect(ctx.baseOwner).toBe("playlist");
  });

  it("promotes a hovered dot to selection playback without restarting when focused", () => {
    const { audio, ctx } = makeContext();
    ctx.playSelection("a.mp3");
    hover(ctx, "b.mp3");
    audio.loadMetadata(120);
    audio.currentTime = 37;
    audio.emit("timeupdate");
    const playsBefore = audio.play.mock.calls.length;
    const srcBefore = audio.src;

    ctx.playSelection("b.mp3");
    expect(ctx.state).toMatchObject({
      path: "b.mp3",
      owner: "selection",
      playing: true,
      time: 37,
    });
    expect(audio.src).toBe(srcBefore);
    expect(audio.play).toHaveBeenCalledTimes(playsBefore);

    // Leaving the dot no longer stops/restarts the now-persistent selected track.
    ctx.endPreview();
    expect(ctx.state).toMatchObject({
      path: "b.mp3",
      owner: "selection",
      playing: true,
      time: 37,
    });
  });

  it("never lets a hover preview overlap the selected-track preview and resumes its section", () => {
    const { audio, ctx } = makeContext();
    ctx.playSelection("a.mp3");
    audio.loadMetadata(100);
    audio.currentTime = 64;
    ctx.seekToSection("drop", 64);
    hover(ctx, "b.mp3");
    expect(ctx.state.path).toBe("b.mp3");
    expect(ctx.state.owner).toBe("hover");

    ctx.endPreview();
    expect(ctx.state).toMatchObject({
      path: "a.mp3",
      owner: "selection",
      playing: true,
      section: "drop",
    });
    audio.loadMetadata(100);
    expect(audio.currentTime).toBe(64);
  });

  it("pauses and resumes the current owner, and stops playlist without touching selection", () => {
    const { audio, ctx } = makeContext();
    ctx.playPlaylist("a.mp3");
    ctx.toggle();
    expect(ctx.state.playing).toBe(false);
    expect(audio.paused).toBe(true);
    ctx.toggle();
    expect(ctx.state.playing).toBe(true);

    ctx.stopPlaylist();
    expect(ctx.state.path).toBeNull();

    ctx.playSelection("a.mp3");
    ctx.stopPreview();
    expect(ctx.state.path).toBeNull();
    ctx.playPlaylist("c.mp3");
    ctx.stopPreview();
    expect(ctx.state).toMatchObject({ path: "c.mp3", owner: "playlist" });
  });

  it("starts previews at the detected drop and applies structure that arrives later", () => {
    const structures = new Map<string, TrackStructure>();
    const { audio, ctx } = makeContext({ structures });
    hover(ctx, "a.mp3");
    audio.loadMetadata(100);
    expect(ctx.state.section).toBeNull();
    expect(audio.currentTime).toBe(0);

    structures.set("a.mp3", {
      duration: 100,
      peak_start: 50,
      peak_end: 60,
      intro_start: 0,
      intro_end: 10,
      break_start: 70,
      break_end: 80,
    });
    ctx.applyStructure("a.mp3");
    expect(ctx.state.section).toBe("drop");
    expect(ctx.state.time).toBe(50);
    expect(audio.currentTime).toBe(50);
  });

  it("seeks a new or current track and emits ended", () => {
    const { audio, ctx, ended } = makeContext();
    ctx.seek("a.mp3", 0.25);
    expect(ctx.state).toMatchObject({
      path: "a.mp3",
      owner: "selection",
      playing: true,
    });
    audio.loadMetadata(100);
    expect(ctx.state.time).toBe(25);
    expect(audio.currentTime).toBe(25);

    ctx.seek("a.mp3", 0.5);
    expect(ctx.state.time).toBe(50);

    audio.emit("ended");
    expect(ctx.state.playing).toBe(false);
    expect(ended.at(-1)).toMatchObject({ path: "a.mp3", owner: "selection" });
  });

  it("prefetches a grazed track immediately but waits to interrupt playback", () => {
    const { audio, ctx, prefetches } = makeContext();
    ctx.playPlaylist("a.mp3");
    audio.loadMetadata(120);
    audio.currentTime = 30;
    audio.emit("timeupdate");
    const playsBefore = audio.play.mock.calls.length;

    ctx.preview("b.mp3");
    expect(prefetches).toHaveLength(1);
    expect(prefetches[0].path).toBe("b.mp3");
    expect(prefetches[0].signal.aborted).toBe(false);
    // Playback is still the playlist track: the graze did not interrupt it.
    expect(ctx.state).toMatchObject({
      path: "a.mp3",
      owner: "playlist",
      playing: true,
      time: 30,
    });
    expect(audio.play).toHaveBeenCalledTimes(playsBefore);

    vi.advanceTimersByTime(HOVER_PREVIEW_DEBOUNCE_MS - 1);
    expect(ctx.state.path).toBe("a.mp3");
    vi.advanceTimersByTime(1);
    expect(prefetches[0].signal.aborted).toBe(true);
    expect(ctx.state).toMatchObject({
      path: "b.mp3",
      owner: "hover",
      playing: true,
    });
  });

  it("prefetches every crossed track but only plays the one the cursor settles on", () => {
    const { audio, ctx, prefetches } = makeContext();
    ctx.playPlaylist("a.mp3");
    audio.loadMetadata(120);

    ctx.preview("b.mp3");
    vi.advanceTimersByTime(20);
    ctx.preview("c.mp3");
    vi.advanceTimersByTime(20);
    ctx.preview("d.mp3");
    expect(prefetches.map((p) => p.path)).toEqual([
      "b.mp3",
      "c.mp3",
      "d.mp3",
    ]);
    expect(prefetches[0].signal.aborted).toBe(true);
    expect(prefetches[1].signal.aborted).toBe(true);
    expect(prefetches[2].signal.aborted).toBe(false);
    expect(ctx.state).toMatchObject({ path: "a.mp3", owner: "playlist" });

    vi.advanceTimersByTime(HOVER_PREVIEW_DEBOUNCE_MS);
    expect(prefetches[2].signal.aborted).toBe(true);
    expect(ctx.state).toMatchObject({
      path: "d.mp3",
      owner: "hover",
      playing: true,
    });
  });

  it("cancels a pending hover preview when the pointer leaves or a click takes over", () => {
    const { audio, ctx, prefetches } = makeContext();
    ctx.playPlaylist("a.mp3");
    audio.loadMetadata(120);

    ctx.preview("b.mp3");
    ctx.endPreview();
    expect(prefetches[0].signal.aborted).toBe(true);
    vi.advanceTimersByTime(HOVER_PREVIEW_DEBOUNCE_MS);
    expect(ctx.state).toMatchObject({ path: "a.mp3", owner: "playlist" });

    ctx.preview("b.mp3");
    ctx.playPlaylist("c.mp3");
    expect(prefetches[1].signal.aborted).toBe(true);
    vi.advanceTimersByTime(HOVER_PREVIEW_DEBOUNCE_MS);
    expect(ctx.state).toMatchObject({
      path: "c.mp3",
      owner: "playlist",
      playing: true,
    });
  });

  it("does not restart the graze prefetch for the same track but aborts it on change", () => {
    const { audio, ctx, prefetches } = makeContext();
    ctx.playPlaylist("a.mp3");
    audio.loadMetadata(120);

    ctx.preview("b.mp3");
    ctx.preview("b.mp3");
    expect(prefetches).toHaveLength(1);
    expect(prefetches[0].path).toBe("b.mp3");

    ctx.preview("c.mp3");
    expect(prefetches.map((p) => p.path)).toEqual(["b.mp3", "c.mp3"]);
    expect(prefetches[0].signal.aborted).toBe(true);
  });

  it("warms the previewed track's map neighbours one at a time after it plays", async () => {
    const getNeighbors = vi.fn(() => ["b.mp3", "c.mp3"]);
    const { audio, ctx, prefetches } = makeContext({ getNeighbors });
    ctx.playSelection("a.mp3");
    // Foreground load has priority: no neighbour fetches while it buffers.
    expect(getNeighbors).not.toHaveBeenCalled();
    expect(prefetches).toHaveLength(0);

    audio.loadMetadata(120);
    expect(getNeighbors).not.toHaveBeenCalled();
    audio.emit("playing");

    expect(getNeighbors).toHaveBeenCalledWith("a.mp3", NEIGHBOR_PRELOAD_LIMIT);
    expect(prefetches.map((p) => p.path)).toEqual(["b.mp3"]);

    prefetches[0].resolve();
    await flushPromises();
    expect(prefetches.map((p) => p.path)).toEqual(["b.mp3", "c.mp3"]);

    prefetches[1].resolve();
    await flushPromises();
    expect(prefetches).toHaveLength(2);
  });

  it("aborts the neighbour prefetch while buffering and resumes nearest-first", async () => {
    const { audio, ctx, prefetches } = makeContext({
      getNeighbors: () => ["b.mp3", "c.mp3"],
    });
    ctx.playSelection("a.mp3");
    audio.loadMetadata(120);
    audio.emit("playing");
    expect(prefetches.map((p) => p.path)).toEqual(["b.mp3"]);

    audio.emit("waiting");
    expect(prefetches[0].signal.aborted).toBe(true);
    expect(prefetches).toHaveLength(1);

    audio.emit("playing");
    expect(prefetches.map((p) => p.path)).toEqual(["b.mp3", "b.mp3"]);
    expect(prefetches[1].signal.aborted).toBe(false);

    prefetches[1].resolve();
    await flushPromises();
    expect(prefetches.map((p) => p.path)).toEqual([
      "b.mp3",
      "b.mp3",
      "c.mp3",
    ]);
  });

  it("retargets and cancels the neighbour prefetch as the preview moves", async () => {
    const neighbors: Record<string, string[]> = {
      "a.mp3": ["b.mp3", "c.mp3"],
      "b.mp3": ["a.mp3", "d.mp3"],
    };
    const { audio, ctx, prefetches } = makeContext({
      getNeighbors: (path) => neighbors[path] ?? [],
    });
    ctx.playSelection("a.mp3");
    audio.loadMetadata(120);
    audio.emit("playing");
    prefetches[0].resolve();
    await flushPromises();
    expect(prefetches.map((p) => p.path)).toEqual(["b.mp3", "c.mp3"]);

    ctx.playSelection("b.mp3");
    expect(prefetches[1].signal.aborted).toBe(true);

    audio.loadMetadata(120);
    audio.emit("playing");
    expect(prefetches.map((p) => p.path)).toEqual([
      "b.mp3",
      "c.mp3",
      "a.mp3",
    ]);
    prefetches[2].resolve();
    await flushPromises();
    expect(prefetches.map((p) => p.path)).toEqual([
      "b.mp3",
      "c.mp3",
      "a.mp3",
      "d.mp3",
    ]);
  });

  it("cancels neighbour warming when preview stops and never warms playlist playback", async () => {
    const getNeighbors = vi.fn(() => ["b.mp3"]);
    const { audio, ctx, prefetches } = makeContext({ getNeighbors });
    ctx.playSelection("a.mp3");
    audio.loadMetadata(120);
    audio.emit("playing");
    expect(prefetches.map((p) => p.path)).toEqual(["b.mp3"]);

    ctx.stopPreview();
    expect(prefetches[0].signal.aborted).toBe(true);

    ctx.playPlaylist("a.mp3");
    audio.loadMetadata(120);
    audio.emit("playing");
    await flushPromises();
    expect(prefetches).toHaveLength(1);
    expect(getNeighbors).toHaveBeenCalledTimes(1);
  });

  it("retries a play blocked by the autoplay policy on the next user gesture", async () => {
    const onPlaybackBlocked = vi.fn();
    const onPlaybackUnblocked = vi.fn();
    const { audio, ctx } = makeContext({
      onPlaybackBlocked,
      onPlaybackUnblocked,
    });
    audio.play = vi
      .fn()
      .mockRejectedValueOnce(
        Object.assign(new Error("blocked"), { name: "NotAllowedError" }),
      )
      .mockResolvedValueOnce(undefined);

    ctx.playSelection("a.mp3");
    await Promise.resolve();
    await Promise.resolve();
    expect(ctx.state).toMatchObject({ path: "a.mp3", playing: false });
    expect(onPlaybackBlocked).toHaveBeenCalledOnce();
    expect(onPlaybackUnblocked).not.toHaveBeenCalled();

    window.dispatchEvent(new MouseEvent("click"));
    expect(audio.play).toHaveBeenCalledTimes(2);
    await Promise.resolve();
    expect(ctx.state).toMatchObject({ path: "a.mp3", playing: true });
    expect(onPlaybackBlocked).toHaveBeenCalledOnce();
    expect(onPlaybackUnblocked).toHaveBeenCalledOnce();
  });

  it("also retries blocked playback on a pointerdown or touchstart gesture", async () => {
    for (const event of ["pointerdown", "touchstart"] as const) {
      const onPlaybackBlocked = vi.fn();
      const { audio, ctx } = makeContext({ onPlaybackBlocked });
      audio.play = vi
        .fn()
        .mockRejectedValueOnce(
          Object.assign(new Error("blocked"), { name: "NotAllowedError" }),
        )
        .mockResolvedValue(undefined);
      ctx.playSelection("a.mp3");
      await Promise.resolve();
      await Promise.resolve();
      expect(onPlaybackBlocked).toHaveBeenCalledOnce();
      window.dispatchEvent(new Event(event));
      expect(audio.play).toHaveBeenCalledTimes(2);
      await Promise.resolve();
      expect(ctx.state.playing).toBe(true);
    }
  });

  it("retries blocked playback when the window regains focus", async () => {
    const onPlaybackUnblocked = vi.fn();
    const { audio, ctx } = makeContext({ onPlaybackUnblocked });
    audio.play = vi
      .fn()
      .mockRejectedValueOnce(
        Object.assign(new Error("blocked"), { name: "NotAllowedError" }),
      )
      .mockResolvedValueOnce(undefined);
    ctx.playSelection("a.mp3");
    await flushPromises();
    window.dispatchEvent(new Event("focus"));
    expect(audio.play).toHaveBeenCalledTimes(2);
    await flushPromises();
    expect(ctx.state.playing).toBe(true);
    expect(onPlaybackUnblocked).toHaveBeenCalledOnce();
  });

  it("notifies unblocked when a new preview plays after a blocked one", async () => {
    const onPlaybackUnblocked = vi.fn();
    const { audio, ctx } = makeContext({ onPlaybackUnblocked });
    audio.play = vi
      .fn()
      .mockRejectedValueOnce(
        Object.assign(new Error("blocked"), { name: "NotAllowedError" }),
      )
      .mockResolvedValueOnce(undefined);
    ctx.playSelection("a.mp3");
    await flushPromises();
    expect(ctx.state).toMatchObject({ playing: false });
    ctx.playSelection("b.mp3");
    await flushPromises();
    expect(onPlaybackUnblocked).toHaveBeenCalledOnce();
  });

  it("caps neighbour prefetches to the configured limit in proximity order", async () => {
    const ordered = Array.from(
      { length: 24 },
      (_, i) => `n${String(i).padStart(2, "0")}.mp3`,
    );
    const getNeighbors = vi.fn(() => ["a.mp3", ...ordered]);
    const { audio, ctx, prefetches } = makeContext({ getNeighbors });
    ctx.playSelection("a.mp3");
    audio.loadMetadata(120);
    audio.emit("playing");
    for (let i = 0; i < NEIGHBOR_PRELOAD_LIMIT; i++) {
      expect(prefetches).toHaveLength(i + 1);
      expect(prefetches[i].path).toBe(ordered[i]);
      prefetches[i].resolve();
      await flushPromises();
    }
    expect(prefetches).toHaveLength(NEIGHBOR_PRELOAD_LIMIT);
  });
});
