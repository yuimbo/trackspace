import { beforeEach, describe, expect, it, vi } from "vitest";
import type { TrackStructure } from "../model";
import {
  AudioPreviewContext,
  HOVER_PREVIEW_DEBOUNCE_MS,
  type AudioElementLike,
  type AudioPreloadElement,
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

class FakePreload implements AudioPreloadElement {
  preload = "";
  src = "";
  load = vi.fn(() => {});
  pause = vi.fn(() => {});
  removeAttribute = vi.fn((name: string) => {
    if (name === "src") this.src = "";
  });
}

function makeContext(opts: {
  structures?: Map<string, TrackStructure>;
  searchSections?: Map<string, number>;
} = {}) {
  const audio = new FakeAudio();
  const states: AudioPreviewState[] = [];
  const ended: AudioPreviewState[] = [];
  const preloads: FakePreload[] = [];
  const structures = opts.structures ?? new Map<string, TrackStructure>();
  const searchSections = opts.searchSections ?? new Map<string, number>();
  const ctx = new AudioPreviewContext({
    audio,
    getStructure: (path) => structures.get(path),
    getSearchSection: (path) => searchSections.get(path),
    createPreload: () => {
      const p = new FakePreload();
      preloads.push(p);
      return p;
    },
  });
  ctx.subscribe((s) => states.push(s));
  ctx.onEnded((s) => ended.push(s));
  return { audio, ctx, states, ended, structures, searchSections, preloads };
}

/** Hover *path* and let the dwell debounce elapse. */
function hover(ctx: AudioPreviewContext, path: string): void {
  ctx.preview(path);
  vi.advanceTimersByTime(HOVER_PREVIEW_DEBOUNCE_MS);
}

beforeEach(() => {
  vi.useFakeTimers();
});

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

  it("preloads a grazed track immediately but waits to interrupt playback", () => {
    const { audio, ctx, preloads } = makeContext();
    ctx.playPlaylist("a.mp3");
    audio.loadMetadata(120);
    audio.currentTime = 30;
    audio.emit("timeupdate");
    const playsBefore = audio.play.mock.calls.length;

    ctx.preview("b.mp3");
    expect(preloads).toHaveLength(1);
    expect(preloads[0].preload).toBe("auto");
    expect(preloads[0].src).toBe("/api/audio/b.mp3");
    expect(preloads[0].load).toHaveBeenCalled();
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
    expect(ctx.state).toMatchObject({
      path: "b.mp3",
      owner: "hover",
      playing: true,
    });
  });

  it("preloads every crossed track but only plays the one the cursor settles on", () => {
    const { audio, ctx, preloads } = makeContext();
    ctx.playPlaylist("a.mp3");
    audio.loadMetadata(120);

    ctx.preview("b.mp3");
    vi.advanceTimersByTime(20);
    ctx.preview("c.mp3");
    vi.advanceTimersByTime(20);
    ctx.preview("d.mp3");
    expect(preloads).toHaveLength(1);
    expect(preloads[0].src).toBe("/api/audio/d.mp3");
    expect(preloads[0].load).toHaveBeenCalledTimes(3);
    expect(ctx.state).toMatchObject({ path: "a.mp3", owner: "playlist" });

    vi.advanceTimersByTime(HOVER_PREVIEW_DEBOUNCE_MS);
    expect(ctx.state).toMatchObject({
      path: "d.mp3",
      owner: "hover",
      playing: true,
    });
  });

  it("cancels a pending hover preview when the pointer leaves or a click takes over", () => {
    const { audio, ctx } = makeContext();
    ctx.playPlaylist("a.mp3");
    audio.loadMetadata(120);

    ctx.preview("b.mp3");
    ctx.endPreview();
    vi.advanceTimersByTime(HOVER_PREVIEW_DEBOUNCE_MS);
    expect(ctx.state).toMatchObject({ path: "a.mp3", owner: "playlist" });

    ctx.preview("b.mp3");
    ctx.playPlaylist("c.mp3");
    vi.advanceTimersByTime(HOVER_PREVIEW_DEBOUNCE_MS);
    expect(ctx.state).toMatchObject({
      path: "c.mp3",
      owner: "playlist",
      playing: true,
    });
  });

  it("reuses one preload element and retargets it when the hovered track changes", () => {
    const { audio, ctx, preloads } = makeContext();
    ctx.playPlaylist("a.mp3");
    audio.loadMetadata(120);

    ctx.preview("b.mp3");
    ctx.preview("b.mp3");
    expect(preloads).toHaveLength(1);
    expect(preloads[0].src).toBe("/api/audio/b.mp3");

    ctx.preview("c.mp3");
    expect(preloads).toHaveLength(1);
    expect(preloads[0].src).toBe("/api/audio/c.mp3");
    expect(preloads[0].load).toHaveBeenCalledTimes(2);
  });
});
