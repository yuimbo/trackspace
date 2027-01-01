// ─── AudioPreviewContext ─────────────────────────────────────
//
// The single owner of every audio preview in the app. All playback —
// hover auditions, the selected-track preview, playlist playback and the
// inspector's seekbar — goes through one active transport and one state machine,
// so two tracks can never play at once.
//
// Ownership layers:
//   • a *primary* track (playlist or selected-track preview), and
//   • a transient *hover* audition, which suspends the primary and restores it
//     (at the same position, preserving play/pause) when the hover ends.
//
// Promoting a hover audition into playlist playback keeps the same audio
// position, so hovering a playlist row and clicking it continues seamlessly.

import { BASS_FFT_SIZE, BassFluxMeter, type AnalyserLike } from "../lib/bass-flux";
import { BufferingNoise } from "../lib/buffering-noise";
import { PreviewStream } from "../lib/preview-stream";
import type { PreviewSection, TrackStructure } from "../model";
import { previewStartSeconds } from "../lib/structure";
import { withLibraryParam } from "../lib/library";

export type PlaybackOwner = "playlist" | "selection";
export type PlaybackSource = PlaybackOwner | "hover";

/** Immutable snapshot of what the single audio element is doing. */
export interface AudioPreviewState {
  path: string | null;
  owner: PlaybackSource | null;
  playing: boolean;
  /** True while the current preview is still fetching/decoding audio. */
  buffering: boolean;
  time: number;
  duration: number;
  section: PreviewSection | null;
}

/** Where a suspended primary track resumes from. */
interface SuspendedPrimary {
  path: string;
  owner: PlaybackOwner;
  time: number;
  section: PreviewSection | null;
  playing: boolean;
}

/** The audio-element surface the context needs; keeps unit tests audio-free. */
export interface AudioElementLike {
  src: string;
  currentTime: number;
  duration: number;
  volume: number;
  paused: boolean;
  play(): Promise<void> | void;
  pause(): void;
  load(): void;
  removeAttribute(name: string): void;
  addEventListener(type: string, listener: () => void): void;
}

export interface AudioPreviewDeps {
  audio: AudioElementLike;
  getStructure(path: string): TrackStructure | undefined;
  /** Best-matching search segment centre as a fraction of the duration. */
  getSearchSection(path: string): number | undefined;
  /**
   * Closest tracks to *path* in the current map, nearest first. Called when a
   * preview starts so adjacent tracks are warmed in the background.
   */
  getNeighbors?(path: string, limit: number): string[];
  /** Warm one track's bytes into the browser HTTP cache (injectable in tests). */
  prefetchAudio?(path: string, signal: AbortSignal): Promise<void>;
  /** Called once when the browser blocks playback until a user gesture. */
  onPlaybackBlocked?(): void;
  /** Called when playback succeeds again after being blocked. */
  onPlaybackUnblocked?(): void;
}

/** Quiet time before a hovered track takes over playback. */
export const HOVER_PREVIEW_DEBOUNCE_MS = 50;

/** Neighbouring tracks warmed behind the previewed track for instant traversal. */
export const NEIGHBOR_PRELOAD_LIMIT = 20;

/** Remember this many completed prefetches so revisits do not refetch. */
const PREFETCH_MEMORY_LIMIT = 256;

function audioSrc(path: string): string {
  return withLibraryParam(`/api/audio/${encodeURIComponent(path)}`);
}

/** True for the browser's autoplay-policy rejection from `play()`. */
function _isAutoplayBlock(err: unknown): boolean {
  return (
    typeof err === "object" &&
    err !== null &&
    (err as { name?: unknown }).name === "NotAllowedError"
  );
}

/** Pull one audio file into the browser HTTP cache without touching playback. */
function fetchAudio(path: string, signal: AbortSignal): Promise<void> {
  return fetch(audioSrc(path), { signal }).then(async (response) => {
    if (!response.ok) throw new Error(`Audio prefetch failed (${response.status})`);
    await response.arrayBuffer();
  });
}

interface StartOptions {
  autoDrop: boolean;
  play: boolean;
  resume?: { time: number; section: PreviewSection | null };
  seekFraction?: number;
  /** Keep an already suspended primary (used when replacing a hover audition). */
  preserveSuspended?: boolean;
}

interface PendingLoad {
  resume?: { time: number; section: PreviewSection | null };
  seekFraction?: number;
}

export class AudioPreviewContext {
  private _audio: AudioElementLike;
  private _stream?: PreviewStream;
  private _streamFailed = false;
  private _path: string | null = null;
  private _owner: PlaybackSource | null = null;
  private _playing = false;
  private _buffering = false;
  private _noise = new BufferingNoise();
  private _time = 0;
  private _duration = 0;
  private _section: PreviewSection | null = null;
  /** Auto-seek previews to the detected drop once metadata (and structure) lands. */
  private _autoDrop = false;
  private _suspended: SuspendedPrimary | null = null;
  private _pending: PendingLoad | null = null;
  /** Incremented on every load so stale play-load promise rejections are ignored. */
  private _generation = 0;
  private _listeners = new Set<(state: AudioPreviewState) => void>();
  private _endedListeners = new Set<(state: AudioPreviewState) => void>();
  /** In-flight warm-up of the track being grazed. */
  private _pathPrefetch: { path: string; controller: AbortController } | null = null;
  /** Sequential background warm-up of map neighbours. */
  private _neighborQueue: string[] = [];
  private _neighborAbort: AbortController | null = null;
  private _neighborTarget: string | null = null;
  /** Tracks already downloaded into the HTTP cache this session (bounded LRU). */
  private _prefetched = new Set<string>();
  private _hoverTimer: ReturnType<typeof setTimeout> | null = null;
  /** Playback was rejected by autoplay policy; retry on the next gesture. */
  private _playBlocked = false;
  private _gestureRetry: (() => void) | null = null;
  /** The blocked hint was reported and not yet cleared by a working play. */
  private _blockedHint = false;
  /** Bass-flux meter over the active transport's analyser (lazy, one per tap). */
  private _flux: BassFluxMeter | null = null;
  private _fluxSource: AnalyserLike | null = null;
  /**
   * Persistent WebAudio tap for the native `<audio>` fallback. A media element
   * can only be bound to one MediaElementAudioSourceNode for its lifetime, so
   * the graph is built once and reused; `source → destination` carries the
   * audible signal at unity (the element's own `volume` stays the only volume
   * control, no double attenuation) and a parallel 60 Hz high-pass → analyser →
   * silent sink feeds bass flux at any preview volume.
   */
  private _nativeTap?: {
    context: AudioContext;
    analyser: AnalyserNode;
  };
  private _nativeTapFailed = false;
  /** Same-frame cache so flux + impulse callers share one meter read. */
  private _fluxFrame: { at: number; level: number; impulse: number } | null = null;

  constructor(private deps: AudioPreviewDeps) {
    this._audio = deps.audio;
    this._listen(this._audio);
  }

  private _listen(audio: AudioElementLike): void {
    audio.addEventListener("loadedmetadata", () => {
      if (audio === this._audio) this._onLoadedMetadata();
    });
    audio.addEventListener("timeupdate", () => {
      if (audio === this._audio) this._onTimeUpdate();
    });
    audio.addEventListener("ended", () => {
      if (audio === this._audio) this._onEnded();
    });
    audio.addEventListener("waiting", () => {
      if (audio === this._audio && this._playing) {
        this._setBuffering(true);
        // Foreground playback needs the bandwidth: abort background warming.
        this._cancelNeighborPrefetch();
      }
    });
    audio.addEventListener("playing", () => {
      if (audio !== this._audio) return;
      this._setBuffering(false);
      if (this._path && this._owner && this._owner !== "playlist") {
        this._warmNeighbors(this._path);
      }
    });
  }

  private _updateBuffering(buffering: boolean): void {
    this._buffering = buffering;
    this._noise.setActive(buffering);
  }

  private _setBuffering(buffering: boolean): void {
    const changed = this._buffering !== buffering;
    this._updateBuffering(buffering);
    if (changed) this._emit();
  }

  /** Opening the system audio device can block the UI for hundreds of ms.
   * Prepare once during library loading and reuse for every playback owner. */
  preparePlayback(): void {
    const canStream =
      typeof HTMLAudioElement !== "undefined" &&
      this.deps.audio instanceof HTMLAudioElement &&
      typeof AudioContext !== "undefined" &&
      typeof Worker !== "undefined" &&
      typeof AudioDecoder !== "undefined";
    if (!this._stream && !this._streamFailed && canStream) {
      let context: AudioContext | undefined;
      try {
        context = new AudioContext();
        this._stream = new PreviewStream(context, fatal => this._fallback(fatal));
        this._listen(this._stream);
      } catch {
        this._streamFailed = true;
        void context?.close();
      }
      return;
    }
    if (!this._stream) this._ensureNativeTap();
  }

  /**
   * Build the analyser tap for the native `<audio>` element, once. Failure
   * (no WebAudio, CORS/tainting rejection, engine quirk) leaves playback
   * untouched and just reports zero bass flux.
   */
  private _ensureNativeTap(): void {
    if (this._nativeTap || this._nativeTapFailed) return;
    if (typeof AudioContext === "undefined") return;
    let context: AudioContext | undefined;
    try {
      context = new AudioContext();
      const source = context.createMediaElementSource(
        this.deps.audio as unknown as HTMLMediaElement,
      );
      const highpass = context.createBiquadFilter();
      highpass.type = "highpass";
      highpass.frequency.value = 60;
      highpass.Q.value = 0.707;
      const analyser = context.createAnalyser();
      analyser.fftSize = BASS_FFT_SIZE;
      // Flux is a frame-to-frame difference; analyser smoothing would hide it.
      analyser.smoothingTimeConstant = 0;
      analyser.minDecibels = -80;
      analyser.maxDecibels = 0;
      const sink = context.createGain();
      sink.gain.value = 0;
      // Audible path at unity: the element's own volume remains authoritative.
      source.connect(context.destination);
      source.connect(highpass);
      highpass.connect(analyser);
      analyser.connect(sink);
      sink.connect(context.destination);
      this._nativeTap = { context, analyser };
      this._resumeNativeTap();
    } catch {
      this._nativeTapFailed = true;
      void context?.close().catch(() => {});
    }
  }

  private _resumeNativeTap(): void {
    const context = this._nativeTap?.context;
    if (!context || context.state !== "suspended") return;
    void context.resume().catch(() => {});
  }

  private _fallback(fatal: boolean): void {
    const stream = this._stream;
    if (!stream) return;
    const time = stream.currentTime;
    if (fatal) {
      this._streamFailed = true;
      this._stream = undefined;
      stream.dispose();
    } else {
      // A damaged or unsupported file must not disable later auditions.
      stream.removeAttribute("src");
    }
    if (this._audio !== stream) return;
    this._audio = this.deps.audio;
    this._ensureNativeTap();
    this._resetBassFlux();
    if (!this._path) return;
    this._pending ??= { resume: { time, section: this._section } };
    this._audio.src = audioSrc(this._path);
    if (this._playing) this._playAudio(this._generation);
    else this._audio.load();
  }

  get state(): AudioPreviewState {
    return {
      path: this._path,
      owner: this._owner,
      playing: this._playing,
      buffering: this._buffering,
      time: this._time,
      duration: this._duration,
      section: this._section,
    };
  }

  /**
   * Live playback position in seconds, read straight from the audio element so
   * per-frame consumers (the focus BPM pulse) follow the music instead of
   * wall-clock time or the coarse `timeupdate` events.
   */
  get currentTime(): number {
    const raw = this._audio.currentTime;
    return Number.isFinite(raw) ? raw : this._time;
  }

  /**
   * Real-time bass spectral-flux level (0..1) of the audio actually playing.
   * Read once per animation frame by the pulse loop; returns 0 while paused or
   * when no analyser tap is available.
   */
  bassFlux(nowMs?: number): number {
    return this._sampleBass(nowMs).level;
  }

  /**
   * Actual normalized bass onset value (0..1) for the frame at *nowMs*.
   * Shared with bassFlux so both read the analyser once.
   */
  bassImpulse(nowMs?: number): number {
    return this._sampleBass(nowMs).impulse;
  }

  private _sampleBass(nowMs?: number): { level: number; impulse: number } {
    const zero = { level: 0, impulse: 0 };
    if (!this._playing) return zero;
    const stream = this._stream;
    const analyser =
      stream && this._audio === stream
        ? stream.analyser
        : this._audio === this.deps.audio
          ? this._nativeTap?.analyser ?? null
          : null;
    if (!analyser) return zero;
    if (this._fluxSource !== analyser || !this._flux) {
      this._fluxSource = analyser;
      this._flux = new BassFluxMeter(analyser);
      this._fluxFrame = null;
    }
    const at = nowMs ?? performance.now();
    if (this._fluxFrame?.at === at) return this._fluxFrame;
    const frame = this._flux.readFrame(at);
    this._fluxFrame = { at, level: frame.level, impulse: frame.impulse };
    return this._fluxFrame;
  }

  /** Forget past flux so playback transport cuts fade in instead of pulsing. */
  private _resetBassFlux(): void {
    this._flux?.reset();
    this._fluxFrame = null;
  }

  /**
   * The persistent (non-hover) owner, even while a hover audition is suspending
   * it. Lets the controller yield the selection fallback to an active playlist.
   */
  get baseOwner(): PlaybackOwner | null {
    if (this._suspended) return this._suspended.owner;
    return this._owner === "playlist" || this._owner === "selection"
      ? this._owner
      : null;
  }

  subscribe(listener: (state: AudioPreviewState) => void): () => void {
    this._listeners.add(listener);
    return () => this._listeners.delete(listener);
  }

  onEnded(listener: (state: AudioPreviewState) => void): () => void {
    this._endedListeners.add(listener);
    return () => this._endedListeners.delete(listener);
  }

  setVolume(gain: number): void {
    this.deps.audio.volume = gain;
    if (this._stream) this._stream.volume = gain;
    this._noise.setVolume(gain);
  }

  /* ── Transient hover audition ───────────────────────────── */

  /**
   * Warm the worker (or native preload element) immediately. Only open a
   * decoder after the dwell so grazing dots never interrupts playback.
   */
  preview(path: string): void {
    if (!path) return;
    if (this._path === path && this._owner) {
      this._cancelHoverTimer();
      this._cancelPathPrefetch();
      return;
    }
    // The hovered track takes priority over any background neighbour fetches.
    this._cancelNeighborPrefetch();
    this.preparePlayback();
    if (this._stream) {
      this._cancelPathPrefetch();
      this._stream.wake();
    } else if (this._pathPrefetch?.path !== path) {
      this._cancelPathPrefetch();
      this._preload(path);
    }
    this._cancelHoverTimer();
    this._hoverTimer = setTimeout(() => {
      this._hoverTimer = null;
      this._previewNow(path);
    }, HOVER_PREVIEW_DEBOUNCE_MS);
  }

  private _previewNow(path: string): void {
    if (!path) return;
    if (this._path === path) return;
    if (this._suspended?.path === path) {
      this._restoreSuspended({ playing: this._suspended.playing });
      return;
    }
    if (!this._owner || this._owner === "hover") {
      this._start(path, "hover", {
        autoDrop: true,
        play: true,
        preserveSuspended: true,
      });
      return;
    }
    const snapshot = this._snapshot();
    if (snapshot) this._suspended = snapshot;
    this._start(path, "hover", {
      autoDrop: true,
      play: true,
      preserveSuspended: true,
    });
  }

  /** Pointer left the hovered track: restore the suspended primary, if any. */
  endPreview(): void {
    this._cancelHoverTimer();
    this._cancelPathPrefetch();
    if (this._owner !== "hover") return;
    if (this._suspended) this._restoreSuspended();
    else this._stopCurrent();
  }

  /**
   * Stop preview playback (hover toggle off, inspector close): stops the
   * transient and a selection preview, but leaves playlist playback untouched.
   * A hover that only suspended the playlist restores it.
   */
  stopPreview(): void {
    this._cancelHoverTimer();
    this._cancelPathPrefetch();
    this._cancelNeighborPrefetch();
    if (this._owner === "hover") {
      const base = this._suspended;
      this._suspended = null;
      if (base && base.owner === "playlist") {
        this._start(base.path, "playlist", {
          autoDrop: false,
          play: base.playing,
          resume: { time: base.time, section: base.section },
        });
      } else {
        this._stopCurrent();
      }
      return;
    }
    if (this._owner === "selection") this._stopCurrent();
  }

  /** Forget a suspended resume token (selection changed while a hover ran). */
  discardSuspended(owner: PlaybackOwner): void {
    if (this._suspended?.owner === owner) this._suspended = null;
  }

  /* ── Primary playback: selected track ───────────────────── */

  /** Default preview of the selected/primary track. */
  playSelection(path: string): void {
    this._cancelHoverTimer();
    if (!path) return;
    if (this._path === path) {
      if (this._owner === "selection" || this._owner === "playlist") return;
      if (this._owner === "hover") {
        // Focusing/clicking the track already being hover-auditioned promotes
        // it to the persistent selection preview without restarting playback.
        this._suspended = null;
        this._owner = "selection";
        this._resume();
        return;
      }
    }
    if (this._suspended?.path === path && this._suspended.owner === "selection") {
      this._restoreSuspended({ playing: true });
      return;
    }
    this._start(path, "selection", { autoDrop: true, play: true });
  }

  /* ── Primary playback: playlist ─────────────────────────── */

  /**
   * Start, resume or adopt *path* as playlist playback.
   *
   * If the same track is currently the hover audition (or the selected-track
   * preview), ownership is promoted without reloading the audio, so clicking a
   * hovered playlist row continues from where it was instead of restarting.
   */
  playPlaylist(
    path: string,
    opts: { resume?: { time: number; section: PreviewSection | null } } = {},
  ): void {
    this._cancelHoverTimer();
    if (!path) return;
    if (this._path === path) {
      if (this._owner === "playlist") {
        this._suspended = null;
        this._resume();
        return;
      }
      if (this._owner === "hover" || this._owner === "selection") {
        this._suspended = null;
        this._owner = "playlist";
        this._autoDrop = false;
        this._cancelNeighborPrefetch();
        this._resume();
        return;
      }
    }
    if (
      this._suspended &&
      this._suspended.path === path &&
      this._suspended.owner === "playlist"
    ) {
      this._restoreSuspended({ playing: true });
      return;
    }
    const resume = opts.resume
      ? { time: opts.resume.time, section: opts.resume.section }
      : undefined;
    this._start(path, "playlist", { autoDrop: false, play: true, resume });
  }

  /** Pause the current playback, preserving its position and owner. */
  pause(): void {
    this._cancelHoverTimer();
    if (!this._path || !this._playing) return;
    this._audio.pause();
    this._playing = false;
    this._resetBassFlux();
    this._updateBuffering(false);
    this._emit();
  }

  /** Resume the current (or suspended primary) playback from its position. */
  resume(): void {
    this._cancelHoverTimer();
    if (this._suspended && (!this._path || this._owner === "hover")) {
      this._restoreSuspended({ playing: true });
      return;
    }
    this._resume();
  }

  toggle(): void {
    if (this._playing) this.pause();
    else this.resume();
  }

  /** Stop playlist playback (track removed from selection, or list ended). */
  stopPlaylist(): void {
    if (this._owner === "playlist") {
      this._stopCurrent();
      return;
    }
    if (this._suspended?.owner === "playlist") this._suspended = null;
  }

  /* ── Inspector transport ────────────────────────────────── */

  /** Play/pause a specific track from the inspector's play button. */
  toggleTrack(path: string): void {
    this._cancelHoverTimer();
    if (!path) return;
    if (this._path === path) {
      this.toggle();
      return;
    }
    if (this._suspended?.path === path) {
      this._restoreSuspended({ playing: true });
      return;
    }
    this._start(path, "selection", { autoDrop: true, play: true });
  }

  /** Seek the inspector/hover timeline to *fraction* of *path* and play. */
  seek(path: string, fraction: number): void {
    this._cancelHoverTimer();
    if (!path) return;
    const f = Math.max(0, Math.min(1, fraction));
    if (this._path === path) {
      if (!(this._duration > 0)) return;
      const t = Math.max(0, Math.min(this._duration - 0.05, f * this._duration));
      this._audio.currentTime = t;
      this._time = t;
      this._section = null;
      this._resetBassFlux();
      if (!this._playing) this._resume();
      else this._emit();
      return;
    }
    if (this._suspended?.path === path) {
      this._restoreSuspended({ playing: true, seekFraction: f });
      return;
    }
    this._start(path, "selection", {
      autoDrop: true,
      play: true,
      seekFraction: f,
    });
  }

  /** Jump to a named section of the current track (W / Shift+W). */
  seekToSection(section: PreviewSection, seconds: number): void {
    if (!this._path) return;
    this._section = section;
    if (this._duration > 0) {
      this._audio.currentTime = seconds;
      this._time = seconds;
    }
    this._resetBassFlux();
    this._emit();
  }

  /**
   * Structure arrived for *path*: if it is still the auto-drop preview, jump
   * from the provisional start to the detected drop.
   */
  applyStructure(path: string): void {
    if (this._path !== path || !this._autoDrop || !(this._duration > 0)) return;
    if (this.deps.getSearchSection(path) != null) return;
    if (this._section != null && this._section !== "drop") return;
    const structure = this.deps.getStructure(path);
    if (structure?.peak_start == null) return;
    const start = previewStartSeconds(structure, this._duration);
    this._section = "drop";
    this._time = start;
    this._audio.currentTime = start;
    this._emit();
  }

  /* ── Internals ──────────────────────────────────────────── */

  private _cancelHoverTimer(): void {
    if (this._hoverTimer !== null) {
      clearTimeout(this._hoverTimer);
      this._hoverTimer = null;
    }
  }

  private _prefetch(path: string, signal: AbortSignal): Promise<void> {
    try {
      return (this.deps.prefetchAudio ?? fetchAudio)(path, signal);
    } catch (err) {
      return Promise.reject(err);
    }
  }

  private _rememberPrefetch(path: string): void {
    this._prefetched.delete(path);
    this._prefetched.add(path);
    if (this._prefetched.size <= PREFETCH_MEMORY_LIMIT) return;
    const oldest = this._prefetched.values().next().value;
    if (oldest !== undefined) this._prefetched.delete(oldest);
  }

  /**
   * Warm *path* while the pointer grazes it (native playback fallback only;
   * the streaming path fetches for playback itself). Never touches playback,
   * and retargeting aborts the previous fetch so grazing many dots never
   * stacks connections.
   */
  private _preload(path: string): void {
    if (this._path === path && this._owner) return;
    if (this._pathPrefetch?.path === path) return;
    this._cancelPathPrefetch();
    const controller = new AbortController();
    this._pathPrefetch = { path, controller };
    void this._prefetch(path, controller.signal).then(
      () => {
        if (this._pathPrefetch?.controller !== controller) return;
        this._pathPrefetch = null;
        this._rememberPrefetch(path);
      },
      () => {
        if (this._pathPrefetch?.controller === controller) {
          this._pathPrefetch = null;
        }
      },
    );
  }

  private _cancelPathPrefetch(): void {
    const prefetch = this._pathPrefetch;
    if (!prefetch) return;
    this._pathPrefetch = null;
    prefetch.controller.abort();
  }

  /**
   * Warm the audio of the closest tracks around *path* into the HTTP cache:
   * one background fetch at a time in proximity order, abortable whenever the
   * foreground track needs the connection. Completed tracks are skipped.
   */
  private _warmNeighbors(path: string): void {
    if (
      this._neighborTarget === path &&
      (this._neighborAbort || this._neighborQueue.length)
    ) {
      return;
    }
    this._cancelNeighborPrefetch();
    this._neighborTarget = path;
    const wanted: string[] = [];
    const seen = new Set<string>([path]);
    try {
      for (const p of this.deps.getNeighbors?.(path, NEIGHBOR_PRELOAD_LIMIT) ?? []) {
        if (seen.size > NEIGHBOR_PRELOAD_LIMIT) break;
        if (!p || seen.has(p)) continue;
        seen.add(p);
        if (!this._prefetched.has(p)) wanted.push(p);
      }
    } catch {
      /* neighbour lookup is best-effort */
    }
    this._neighborQueue = wanted;
    this._pumpNeighborPrefetch();
  }

  private _pumpNeighborPrefetch(): void {
    if (this._neighborAbort) return;
    let path = this._neighborQueue.shift();
    while (path && (path === this._path || this._prefetched.has(path))) {
      path = this._neighborQueue.shift();
    }
    if (!path) return;
    const controller = new AbortController();
    this._neighborAbort = controller;
    const done = (ok: boolean) => {
      if (this._neighborAbort !== controller) return;
      this._neighborAbort = null;
      if (ok) this._rememberPrefetch(path);
      this._pumpNeighborPrefetch();
    };
    void this._prefetch(path, controller.signal).then(
      () => done(true),
      () => done(false),
    );
  }

  private _cancelNeighborPrefetch(): void {
    this._neighborQueue = [];
    this._neighborTarget = null;
    const controller = this._neighborAbort;
    this._neighborAbort = null;
    controller?.abort();
  }

  private _start(
    path: string,
    owner: PlaybackSource,
    opts: StartOptions,
  ): void {
    this._clearPlayBlocked();
    // Foreground load wins: abort every background prefetch. Playback itself
    // uses its own transport and must never share a request with warming.
    this._cancelPathPrefetch();
    this._cancelNeighborPrefetch();
    if (!opts.preserveSuspended) this._suspended = null;
    this._generation++;
    const gen = this._generation;
    this._path = path;
    this._owner = owner;
    this._autoDrop = opts.autoDrop;
    this._playing = opts.play;
    this._resetBassFlux();
    this._updateBuffering(opts.play);
    this._time = opts.resume?.time ?? 0;
    this._duration = 0;
    this._section = opts.resume?.section ?? null;
    this._pending = {
      resume: opts.resume,
      seekFraction: opts.seekFraction,
    };

    const previous = this._audio;
    try {
      previous.pause();
    } catch {
      /* an unloaded element can throw on pause in some engines */
    }
    previous.removeAttribute("src");
    this.preparePlayback();
    const audio = this._stream && (this._stream.ready || navigator.userActivation?.hasBeenActive)
      ? this._stream : this.deps.audio;
    this._audio = audio;
    if (audio === this.deps.audio) this._ensureNativeTap();
    audio.volume = this.deps.audio.volume;
    audio.src = audioSrc(path);
    try {
      audio.currentTime = 0;
    } catch {
      /* no media loaded yet */
    }
    this._emit();
    if (opts.play) this._playAudio(gen);
  }

  private _resume(): void {
    if (!this._path) return;
    if (this._playing) {
      this._emit();
      return;
    }
    this._playing = true;
    this._resetBassFlux();
    this._updateBuffering(true);
    this._emit();
    this._playAudio(this._generation);
  }

  private _playAudio(gen: number): void {
    if (this._audio === this.deps.audio) this._resumeNativeTap();
    const fail = (err?: unknown) => {
      if (gen !== this._generation || !this._playing) return;
      this._playing = false;
      this._updateBuffering(false);
      this._emit();
      if (_isAutoplayBlock(err)) {
        this._playBlocked = true;
        this._armGestureRetry();
        if (!this._blockedHint) {
          this._blockedHint = true;
          this.deps.onPlaybackBlocked?.();
        }
      }
    };
    const succeeded = () => {
      if (gen !== this._generation) return;
      this._clearPlayBlocked();
      this._notifyUnblocked();
    };
    try {
      const played = this._audio.play();
      if (played && typeof played.then === "function") {
        void played.then(succeeded, fail);
      } else {
        succeeded();
      }
    } catch (err) {
      fail(err);
    }
  }

  /** Gestures that count as user activation for the blocked-playback retry. */
  private static readonly _GESTURE_EVENTS = [
    "click",
    "keydown",
    "pointerdown",
    "touchstart",
  ] as const;

  /**
   * Arm a retry for blocked playback: the next user gesture, or the window
   * regaining focus/visibility (e.g. after allowing Auto-Play in Settings).
   */
  private _armGestureRetry(): void {
    if (this._gestureRetry || typeof window === "undefined") return;
    const retry = () => {
      if (
        !this._playBlocked ||
        !this._path ||
        !this._owner ||
        this._playing ||
        (typeof document !== "undefined" &&
          document.visibilityState === "hidden")
      ) {
        return;
      }
      this._resume();
    };
    this._gestureRetry = retry;
    for (const type of AudioPreviewContext._GESTURE_EVENTS) {
      window.addEventListener(type, retry);
    }
    window.addEventListener("focus", retry);
    document.addEventListener("visibilitychange", retry);
  }

  private _disarmGestureRetry(): void {
    const retry = this._gestureRetry;
    if (!retry) return;
    this._gestureRetry = null;
    for (const type of AudioPreviewContext._GESTURE_EVENTS) {
      window.removeEventListener(type, retry);
    }
    window.removeEventListener("focus", retry);
    document.removeEventListener("visibilitychange", retry);
  }

  private _clearPlayBlocked(): void {
    this._playBlocked = false;
    this._disarmGestureRetry();
  }

  /** Hide the blocked hint once any playback succeeds. */
  private _notifyUnblocked(): void {
    if (!this._blockedHint) return;
    this._blockedHint = false;
    this.deps.onPlaybackUnblocked?.();
  }

  private _stopCurrent(): void {
    this._cancelHoverTimer();
    this._clearPlayBlocked();
    this._cancelPathPrefetch();
    this._cancelNeighborPrefetch();
    this._generation++;
    this._pending = null;
    this._path = null;
    this._owner = null;
    this._playing = false;
    this._resetBassFlux();
    this._updateBuffering(false);
    this._time = 0;
    this._duration = 0;
    this._section = null;
    this._autoDrop = false;
    const audio = this._audio;
    audio.pause();
    audio.removeAttribute("src");
    try {
      audio.currentTime = 0;
    } catch {
      /* no media loaded */
    }
    audio.load();
    this._emit();
  }

  private _snapshot(): SuspendedPrimary | null {
    if (
      !this._path ||
      (this._owner !== "playlist" && this._owner !== "selection")
    ) {
      return null;
    }
    const raw = this._audio.currentTime;
    const time =
      Number.isFinite(raw) && raw > 0 ? raw : this._time;
    return {
      path: this._path,
      owner: this._owner,
      time,
      section: this._section,
      playing: this._playing,
    };
  }

  private _restoreSuspended(
    opts: {
      playing?: boolean;
      seekFraction?: number;
    } = {},
  ): void {
    const snap = this._suspended;
    if (!snap) return;
    this._suspended = null;
    this._start(snap.path, snap.owner, {
      autoDrop: snap.owner !== "playlist",
      play: opts.playing ?? snap.playing,
      resume: { time: snap.time, section: snap.section },
      seekFraction: opts.seekFraction,
    });
  }

  private _onLoadedMetadata(): void {
    const pending = this._pending;
    if (!pending || !this._path) return;
    this._pending = null;
    const duration = Number.isFinite(this._audio.duration)
      ? this._audio.duration
      : 0;
    this._duration = duration;
    const resume = pending.resume;
    if (pending.seekFraction != null) {
      this._section = null;
      this._time = pending.seekFraction * duration;
      this._audio.currentTime = this._time;
    } else if (resume && duration > 0 && resume.time < duration - 0.15) {
      this._section = resume.section;
      this._time = resume.time;
      this._audio.currentTime = resume.time;
    } else if (this._autoDrop) {
      const structure = this.deps.getStructure(this._path);
      const matchSection = this.deps.getSearchSection(this._path);
      this._section = structure?.peak_start != null ? "drop" : null;
      this._time = previewStartSeconds(structure, duration, matchSection);
      this._audio.currentTime = this._time;
    } else {
      this._section = null;
      this._time = 0;
      this._audio.currentTime = 0;
    }
    this._emit();
  }

  private _onTimeUpdate(): void {
    if (!this._path) return;
    const t = this._audio.currentTime;
    if (!Number.isFinite(t)) return;
    this._time = t;
    this._emit();
  }

  private _onEnded(): void {
    if (!this._path) return;
    this._pending = null;
    this._playing = false;
    this._resetBassFlux();
    this._updateBuffering(false);
    if (this._duration > 0) this._time = this._duration;
    const state = this.state;
    this._emit();
    for (const listener of [...this._endedListeners]) listener(state);
  }

  private _emit(): void {
    const state = this.state;
    for (const listener of [...this._listeners]) listener(state);
  }
}
