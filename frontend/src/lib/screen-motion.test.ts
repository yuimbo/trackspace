import { describe, expect, it } from "vitest";
import {
  MOTION_CONFIG,
  MOTION_EXPOSURE_MS,
  MOTION_MAX_LIMIT_PX,
  MOTION_MAX_PX,
  createMotionTracker,
  motionConfigFromQuery,
  sanitizeMotionExposureMs,
  sanitizeMotionMaxPx,
} from "./screen-motion";

const FRAME_60 = 1 / 60;
const FRAME_30 = 1 / 30;

function sample(id: string, x: number, y = 0, radius = 4) {
  return { id, x, y, radius };
}

describe("motion config", () => {
  it("defaults to a 12 ms exposure capped at 128 px", () => {
    expect(MOTION_CONFIG).toEqual({
      exposureMs: MOTION_EXPOSURE_MS,
      maxPx: MOTION_MAX_PX,
    });
    expect(MOTION_EXPOSURE_MS).toBe(12);
    expect(MOTION_MAX_PX).toBe(128);
    expect(motionConfigFromQuery("")).toEqual(MOTION_CONFIG);
  });

  it("reads and clamps the developer query knobs", () => {
    expect(motionConfigFromQuery("?motionExposure=0")).toEqual({
      exposureMs: 0,
      maxPx: MOTION_MAX_PX,
    });
    expect(motionConfigFromQuery("?motionMax=20")).toEqual({
      exposureMs: 12,
      maxPx: 20,
    });
    expect(motionConfigFromQuery("?motionExposure=999&motionMax=999")).toEqual({
      exposureMs: 100,
      maxPx: MOTION_MAX_LIMIT_PX,
    });
    expect(MOTION_MAX_LIMIT_PX).toBeGreaterThanOrEqual(MOTION_MAX_PX);
    expect(motionConfigFromQuery("?motionExposure=abc&motionMax=")).toEqual(
      MOTION_CONFIG,
    );
    expect(
      motionConfigFromQuery("", { exposureMs: 24, maxPx: 64 }),
    ).toEqual({ exposureMs: 24, maxPx: 64 });
    expect(
      motionConfigFromQuery("?motionExposure=5", {
        exposureMs: 24,
        maxPx: 64,
      }),
    ).toEqual({ exposureMs: 5, maxPx: 64 });
  });

  it("keeps sanitizers non-negative", () => {
    expect(sanitizeMotionExposureMs(-4)).toBe(0);
    expect(sanitizeMotionMaxPx(-4)).toBe(0);
    expect(sanitizeMotionExposureMs(Number.NaN)).toBe(MOTION_EXPOSURE_MS);
    expect(sanitizeMotionMaxPx(Number.NaN)).toBe(MOTION_MAX_PX);
  });
});

describe("createMotionTracker", () => {
  it("streams vectors directly and forgets filtered tracks even when population size is stable", () => {
    const tracker = createMotionTracker();
    tracker.begin(0);
    tracker.project("a", 0, 0, 4);
    tracker.project("b", 3, 0, 4);
    expect(tracker.end()).toBe(false);
    tracker.begin(FRAME_60);
    expect(tracker.project("a", 10, 0, 4)?.linear[0]).toBeCloseTo(7.2);
    tracker.project("c", 1, 0, 4);
    expect(tracker.end()).toBe(true);
    tracker.begin(FRAME_60);
    expect(tracker.project("b", 9, 0, 4)).toBeUndefined();
    expect(tracker.end()).toBe(false);
  });

  it("converts a projected step to a fixed exposure independently of frame rate", () => {
    const fast = createMotionTracker({ exposureMs: 12, maxPx: 100 });
    fast.update([sample("a", 0)], FRAME_60);
    const sixty = fast.update([sample("a", 10)], FRAME_60);

    const slow = createMotionTracker({ exposureMs: 12, maxPx: 100 });
    slow.update([sample("a", 0)], FRAME_30);
    const thirty = slow.update([sample("a", 20)], FRAME_30);

    // 600 px/s over a 12 ms shutter is 7.2 px in both cases.
    expect(sixty.vectors.get("a")?.linear[0]).toBeCloseTo(7.2);
    expect(thirty.vectors.get("a")?.linear[0]).toBeCloseTo(7.2);
    expect(sixty.active).toBe(true);
  });

  it("tracks numeric keys as themselves, never coerced to strings", () => {
    const tracker = createMotionTracker<number>({ exposureMs: 12, maxPx: 100 });
    tracker.update([{ id: 0, x: 0, y: 0, radius: 4 }], FRAME_60);
    const update = tracker.update(
      [
        { id: 0, x: 10, y: 0, radius: 4 },
        { id: 1, x: 5, y: 0, radius: 4 },
      ],
      FRAME_60,
    );

    expect([...update.vectors.keys()]).toEqual([0]);
    expect(update.vectors.get(0)?.linear[0]).toBeCloseTo(7.2);
    expect(update.vectors.has(1)).toBe(false);
    expect(update.active).toBe(true);
  });

  it("keeps radial-only zoom on the radius track", () => {
    const tracker = createMotionTracker({ exposureMs: 12, maxPx: 100 });
    tracker.update([sample("a", 50, 50, 10)], FRAME_60);
    const update = tracker.update([sample("a", 50, 50, 14)], FRAME_60);

    const vector = update.vectors.get("a")!;
    expect(vector.linear[0]).toBeCloseTo(0);
    expect(vector.linear[1]).toBeCloseTo(0);
    expect(vector.linear[2]).toBeCloseTo(4 * (12 / (FRAME_60 * 1000)));
  });

  it("caps the swept extent at maxPx", () => {
    const tracker = createMotionTracker({ exposureMs: 100, maxPx: 20 });
    tracker.update([sample("a", 0)], FRAME_60);
    const update = tracker.update([sample("a", 1000)], FRAME_60);
    const [dx, dy, dr] = update.vectors.get("a")!.linear;
    expect(Math.hypot(dx, dy) + Math.abs(dr)).toBeCloseTo(20);
  });

  it("skips stationary points and prunes absent tracks", () => {
    const tracker = createMotionTracker({ exposureMs: 12, maxPx: 100 });
    tracker.update([sample("a", 0), sample("b", 0)], FRAME_60);
    const update = tracker.update([sample("a", 0)], FRAME_60);
    expect(update.vectors.has("a")).toBe(false);
    expect(update.vectors.has("b")).toBe(false);
    // b's history is gone: when it returns it starts crisp, not smeared.
    const back = tracker.update([sample("a", 0), sample("b", 5)], FRAME_60);
    expect(back.vectors.has("b")).toBe(false);
  });

  it("resets history on an idle gap instead of smearing a stalled frame", () => {
    const tracker = createMotionTracker({ exposureMs: 12, maxPx: 100 });
    tracker.update([sample("a", 0)], FRAME_60);
    const stale = tracker.update([sample("a", 100)], 0.5);
    expect(stale.active).toBe(false);
    const next = tracker.update([sample("a", 102)], FRAME_60);
    expect(next.vectors.get("a")?.linear[0]).toBeCloseTo(
      2 * (12 / (FRAME_60 * 1000)),
    );
  });

  it("disables cleanly for reduced motion or zero exposure", () => {
    const tracker = createMotionTracker({ exposureMs: 12, maxPx: 100 });
    tracker.update([sample("a", 0)], FRAME_60);
    expect(tracker.update([sample("a", 10)], FRAME_60, false).active).toBe(false);
    const off = createMotionTracker({ exposureMs: 0, maxPx: 100 });
    off.update([sample("a", 0)], FRAME_60);
    expect(off.update([sample("a", 10)], FRAME_60).active).toBe(false);
  });

  it("applies live config changes and resets history", () => {
    const tracker = createMotionTracker({ exposureMs: 12, maxPx: 100 });
    tracker.update([sample("a", 0)], FRAME_60);
    tracker.setConfig({ exposureMs: 24, maxPx: 40 });
    expect(tracker.config).toEqual({ exposureMs: 24, maxPx: 40 });
    // The first frame after a config change starts crisp.
    expect(tracker.update([sample("a", 10)], FRAME_60).active).toBe(false);
    const next = tracker.update([sample("a", 20)], FRAME_60);
    expect(next.vectors.get("a")?.linear[0]).toBeCloseTo(
      10 * (24 / (FRAME_60 * 1000)),
    );
  });
});
