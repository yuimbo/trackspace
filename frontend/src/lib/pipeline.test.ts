import { describe, expect, it } from "vitest";
import { activityRows, pipelineProgress, stageDetail } from "./pipeline";
import type { QueueKindStatus, QueueStatus } from "../model";

function kind(overrides: Partial<QueueKindStatus> = {}): QueueKindStatus {
  return {
    label: "Label",
    pending: 0,
    running: 0,
    done: 0,
    failed: 0,
    total: 0,
    finished: 0,
    outstanding: 0,
    ...overrides,
  };
}

function queue(overrides: Partial<QueueStatus> = {}): QueueStatus {
  return {
    kinds: {},
    order: [],
    outstanding: 0,
    total: 0,
    finished: 0,
    active: false,
    epoch: 0,
    ...overrides,
  };
}

describe("pipelineProgress", () => {
  it("is null when idle", () => {
    expect(pipelineProgress(null)).toBeNull();
    expect(pipelineProgress(queue({ active: false, outstanding: 0 }))).toBeNull();
  });

  it("picks the first running stage in pipeline order", () => {
    const prog = pipelineProgress(
      queue({
        active: true,
        outstanding: 2,
        total: 10,
        finished: 4,
        order: ["features", "maest"],
        kinds: {
          features: kind({ label: "Audio features", outstanding: 1, total: 5, finished: 3 }),
          maest: kind({ label: "MAEST analysis", outstanding: 1, total: 5, finished: 1 }),
        },
      }),
    );
    expect(prog).not.toBeNull();
    expect(prog!.label).toBe("Audio features");
    expect(prog!.detail).toBe("3 / 5");
    expect(prog!.fraction).toBeCloseTo(0.4);
    expect(prog!.generating).toBe(true);
    expect(prog!.tail).toBe(false);
  });

  it("reports the singleton phase with its step count", () => {
    const prog = pipelineProgress(
      queue({
        active: true,
        outstanding: 1,
        total: 1,
        finished: 0,
        order: ["cluster"],
        kinds: {
          cluster: kind({
            label: "Clustering",
            running: 1,
            outstanding: 1,
            total: 1,
            stage: { phase: "leiden", done: 2, total: 6, at: 1 },
          }),
        },
      }),
    );
    expect(prog!.label).toBe("Clustering");
    expect(prog!.detail).toBe("Leiden 2 / 6");
    expect(prog!.generating).toBe(false);
    expect(prog!.tail).toBe(true);
    // A singleton is 1 job among thousands, so the queue-wide fraction is
    // pinned near 100 %; the tail stage's own steps must drive the bar.
    expect(prog!.fraction).toBeCloseTo(2 / 6);
    expect(prog!.indeterminate).toBe(false);
  });

  it("marks an opaque tail phase indeterminate instead of near-complete", () => {
    const prog = pipelineProgress(
      queue({
        active: true,
        outstanding: 1,
        total: 9501,
        finished: 9500,
        order: ["supervise"],
        kinds: {
          supervise: kind({
            label: "Folder supervision",
            running: 1,
            outstanding: 1,
            total: 1,
            stage: { phase: "mining", done: 0, total: 0, at: 1 },
          }),
        },
      }),
    );
    expect(prog!.indeterminate).toBe(true);
    expect(prog!.detail).toBe("hard negatives");
  });

  it("shows a one-shot phase without counts", () => {
    expect(
      stageDetail(
        "supervise",
        kind({ stage: { phase: "mining", done: 0, total: 0, at: 1 } }),
      ),
    ).toBe("hard negatives");
  });

  it("drives the bar from the layout prefetch and names each lens", () => {
    const prog = pipelineProgress(
      queue({
        active: true,
        outstanding: 5,
        total: 9501,
        finished: 9499,
        order: ["layout"],
        kinds: {
          layout: kind({
            label: "View layouts",
            running: 1,
            outstanding: 5,
            total: 5,
            stage: { phase: "layout clap", done: 3, total: 5, at: 1 },
          }),
        },
      }),
    );
    expect(prog!.label).toBe("Preparing views");
    expect(prog!.detail).toBe("laying out clap 3 / 5");
    expect(prog!.tail).toBe(true);
    expect(prog!.fraction).toBeCloseTo(3 / 5);
    // Background work the user did not ask for: the canvas hides it.
    expect(prog!.background).toBe(true);
  });

  it("marks per-track generation as foreground", () => {
    const prog = pipelineProgress(
      queue({
        active: true,
        outstanding: 1,
        total: 10,
        finished: 9,
        order: ["maest"],
        kinds: { maest: kind({ outstanding: 1, total: 10, finished: 9 }) },
      }),
    );
    expect(prog!.background).toBe(false);
  });

  it("treats MERT as a foreground generating stage", () => {
    const prog = pipelineProgress(
      queue({
        active: true,
        outstanding: 2,
        total: 10,
        finished: 8,
        order: ["mert"],
        kinds: { mert: kind({ outstanding: 2, total: 10, finished: 8 }) },
      }),
    );
    expect(prog!.label).toBe("MERT embeddings");
    expect(prog!.detail).toBe("8 / 10");
    expect(prog!.generating).toBe(true);
    expect(prog!.tail).toBe(false);
    expect(prog!.background).toBe(false);
  });

  it("leaves an opaque layout phase indeterminate instead of pinned at 100 %", () => {
    const prog = pipelineProgress(
      queue({
        active: true,
        outstanding: 1,
        total: 100,
        finished: 99,
        order: ["layout"],
        kinds: {
          layout: kind({
            label: "View layouts",
            running: 1,
            outstanding: 1,
            total: 1,
            stage: { phase: "layout clap", done: 0, total: 0, at: 1 },
          }),
        },
      }),
    );
    expect(prog!.detail).toBe("laying out clap");
    expect(prog!.indeterminate).toBe(true);
    expect(prog!.background).toBe(true);
  });

  it("falls back to finished/total for per-track stages", () => {
    expect(stageDetail("maest", kind({ finished: 7, total: 12 }))).toBe("7 / 12");
  });
});

describe("activityRows unified progress", () => {
  it("prioritises an active upload ahead of the analysis queue", () => {
    const summary = activityRows({
      upload: {
        libraryId: "lib",
        libraryName: "Jazz",
        state: "uploading",
        filesTotal: 4,
        importedCount: 1,
        skippedCount: 0,
        failedCount: 0,
        rejectedCount: 0,
        settledCount: 1,
        bytesUploaded: 40,
        bytesTotal: 100,
        fraction: 0.4,
      },
      queueStatus: queue({
        active: true,
        outstanding: 1,
        total: 10,
        finished: 5,
        order: ["ingest"],
        kinds: {
          ingest: kind({ label: "Import / transcode", outstanding: 1, total: 10, finished: 5 }),
        },
      }),
    });
    expect(summary.primary?.id).toBe("upload");
    expect(summary.primary?.text).toContain("Uploading to Jazz · 1/4 files · 40%");
    expect(summary.extraCount).toBe(1);
    expect(summary.rows.map((r) => r.id)).toEqual(["upload", "queue"]);
    const queueRow = summary.rows.find((r) => r.id === "queue")!;
    expect(queueRow.label).toBe("Importing audio");
  });

  it("marks a failed or paused upload as needing attention and names the state", () => {
    const failed = activityRows({
      upload: {
        libraryId: "lib",
        state: "failed",
        filesTotal: 2,
        importedCount: 1,
        skippedCount: 0,
        failedCount: 1,
        rejectedCount: 0,
        settledCount: 1,
        bytesUploaded: 50,
        bytesTotal: 100,
        fraction: 0.5,
        authRequired: true,
      },
    });
    expect(failed.primary?.state).toBe("error");
    expect(failed.primary?.label).toBe("Upload needs login");
    expect(failed.primary?.failed).toBe(1);

    const paused = activityRows({
      upload: {
        libraryId: "lib",
        state: "paused",
        filesTotal: 2,
        importedCount: 0,
        skippedCount: 0,
        failedCount: 0,
        rejectedCount: 0,
        settledCount: 0,
        bytesUploaded: 0,
        bytesTotal: 100,
        fraction: 0,
      },
    });
    expect(paused.primary?.state).toBe("paused");
    expect(paused.primary?.text).toContain("Upload paused");
  });

  it("shows a completed upload only when nothing more important is running", () => {
    const upload = {
      libraryId: "lib",
      state: "completed" as const,
      filesTotal: 1,
      importedCount: 1,
      skippedCount: 0,
      failedCount: 0,
      rejectedCount: 0,
      settledCount: 1,
      bytesUploaded: 10,
      bytesTotal: 10,
      fraction: 1,
    };
    const withQueue = activityRows({
      upload,
      queueStatus: queue({
        active: true,
        outstanding: 1,
        total: 2,
        finished: 1,
        order: ["features"],
        kinds: { features: kind({ outstanding: 1, total: 2, finished: 1 }) },
      }),
    });
    expect(withQueue.primary?.id).toBe("queue");
    expect(withQueue.extraCount).toBe(0);

    const alone = activityRows({ upload });
    expect(alone.primary?.id).toBe("upload");
    expect(alone.primary?.state).toBe("done");
  });
});
