import { afterEach, describe, expect, it, vi } from "vitest";
import { BufferingNoise } from "./buffering-noise";

interface FakeGain {
  gain: {
    value: number;
    cancelScheduledValues: ReturnType<typeof vi.fn>;
    setValueAtTime: ReturnType<typeof vi.fn>;
    linearRampToValueAtTime: ReturnType<typeof vi.fn>;
  };
  connect: ReturnType<typeof vi.fn>;
  disconnect: ReturnType<typeof vi.fn>;
}

function installFakeAudioContext() {
  const created: {
    sources: {
      loop: boolean;
      start: ReturnType<typeof vi.fn>;
      stop: ReturnType<typeof vi.fn>;
      disconnect: ReturnType<typeof vi.fn>;
      connect: ReturnType<typeof vi.fn>;
    }[];
    gains: FakeGain[];
    filters: { frequency: { value: number } }[];
    resume: ReturnType<typeof vi.fn>;
  } = { sources: [], gains: [], filters: [], resume: vi.fn(() => Promise.resolve()) };

  class FakeAudioContext {
    state = "suspended";
    currentTime = 0;
    sampleRate = 1000;
    destination = {};
    resume = created.resume;
    createBuffer(_channels: number, length: number, _rate: number) {
      return { getChannelData: () => new Float32Array(length) };
    }
    createBufferSource() {
      const node = {
        buffer: null as unknown,
        loop: false,
        start: vi.fn(),
        stop: vi.fn(),
        disconnect: vi.fn(),
        connect: vi.fn(),
      };
      created.sources.push(node);
      return node;
    }
    createBiquadFilter() {
      const node = {
        type: "",
        frequency: { value: 0 },
        connect: vi.fn(),
        disconnect: vi.fn(),
      };
      created.filters.push(node);
      return node;
    }
    createGain(): FakeGain {
      const node: FakeGain = {
        gain: {
          value: 0,
          cancelScheduledValues: vi.fn(),
          setValueAtTime: vi.fn(),
          linearRampToValueAtTime: vi.fn(),
        },
        connect: vi.fn(),
        disconnect: vi.fn(),
      };
      created.gains.push(node);
      return node;
    }
  }
  vi.stubGlobal("AudioContext", FakeAudioContext);
  return created;
}

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("BufferingNoise", () => {
  it("loops one brown-noise source with a faded gain while buffering", () => {
    const fake = installFakeAudioContext();
    const noise = new BufferingNoise();
    noise.setVolume(0.5);
    noise.setActive(true);
    expect(fake.sources).toHaveLength(1);
    expect(fake.sources[0].loop).toBe(true);
    expect(fake.sources[0].start).toHaveBeenCalledOnce();
    expect(fake.filters[0].frequency.value).toBe(900);
    expect(fake.resume).toHaveBeenCalledOnce();
    const gain = fake.gains[0].gain;
    expect(gain.linearRampToValueAtTime).toHaveBeenCalledWith(0.03, 0.14);

    noise.setActive(true);
    expect(fake.sources).toHaveLength(1);
  });

  it("fades out, stops its source, and restarts cleanly", () => {
    vi.useFakeTimers();
    const fake = installFakeAudioContext();
    const noise = new BufferingNoise();
    noise.setActive(true);
    noise.setActive(false);
    const source = fake.sources[0];
    expect(fake.gains[0].gain.linearRampToValueAtTime).toHaveBeenLastCalledWith(
      0,
      0.18,
    );
    vi.advanceTimersByTime(250);
    expect(source.stop).toHaveBeenCalledOnce();
    expect(source.disconnect).toHaveBeenCalledOnce();

    noise.setActive(true);
    expect(fake.sources).toHaveLength(2);
  });

  it("tracks preview volume changes while active", () => {
    const fake = installFakeAudioContext();
    const noise = new BufferingNoise();
    noise.setVolume(0.5);
    noise.setActive(true);
    noise.setVolume(1);
    expect(fake.gains[0].gain.linearRampToValueAtTime).toHaveBeenLastCalledWith(
      0.06,
      0.08,
    );
  });
});
