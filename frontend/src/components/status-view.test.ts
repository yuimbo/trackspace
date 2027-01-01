import { beforeEach, describe, expect, it } from "vitest";
import { Model, type QueueKindStatus, type QueueStatus } from "../model";
import { StatusView } from "./status-view";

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

function statusText(): string {
  return document.getElementById("status-text")!.textContent ?? "";
}

beforeEach(() => {
  document.body.innerHTML = '<span id="status-text"></span>';
});

describe("StatusView analysis progress", () => {
  it("shows the running stage with its progress and overall percent", () => {
    const view = new StatusView();
    const model = new Model();
    model.queueStatus = queue({
      active: true,
      outstanding: 2,
      total: 10,
      finished: 4,
      order: ["features", "maest"],
      kinds: {
        features: kind({ outstanding: 1, total: 5, finished: 3 }),
        maest: kind({ outstanding: 1, total: 5, finished: 1 }),
      },
    });
    view.update(model);
    expect(statusText()).toContain("Audio features 3 / 5 · 40%");
  });

  it("shows a singleton stage's named phase instead of a bare count", () => {
    const view = new StatusView();
    const model = new Model();
    model.queueStatus = queue({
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
    });
    view.update(model);
    expect(statusText()).toContain("Clustering Leiden 2 / 6 · 33%");
  });

  it("omits the percent while a tail stage reports no steps", () => {
    const view = new StatusView();
    const model = new Model();
    model.queueStatus = queue({
      active: true,
      outstanding: 1,
      total: 1,
      finished: 0,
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
    });
    view.update(model);
    expect(statusText()).toContain("Folder supervision hard negatives");
    expect(statusText()).not.toContain("%");
  });

  it("shows the layout phase while a projection is in flight", () => {
    const view = new StatusView();
    const model = new Model();
    model.projectionPending = true;
    model.layoutProgress = { phase: "jacobian", done: 2, total: 5 };
    view.update(model);
    expect(statusText()).toContain("Layout (Genre): Jacobian 2 / 5");
  });

  it("shows no analysis segment when the queue is idle", () => {
    const view = new StatusView();
    const model = new Model();
    model.queueStatus = queue({ active: false, outstanding: 0 });
    view.update(model);
    expect(statusText()).not.toContain("Clustering");
  });

  it("updates status segments in place without replacing status-bar nodes", () => {
    const view = new StatusView();
    const model = new Model();
    model.libraryLoadProgress = { done: 1, total: 10 };
    view.update(model);
    const root = document.getElementById("status-text")!;
    const nodes = [...root.children];
    expect(statusText()).toContain("loading 1/10");

    model.libraryLoadProgress = { done: 2, total: 10 };
    view.update(model);
    expect([...root.children]).toEqual(nodes);
    expect(statusText()).toContain("loading 2/10");
    expect(statusText()).not.toContain("loading 1/10");
  });

  it("shows the read-only badge only on the read-only user port", () => {
    document.body.innerHTML = `
      <span id="status-text"></span>
      <span id="readonly-indicator" class="hidden">Read-only</span>
    `;
    const view = new StatusView();
    const model = new Model();
    const badge = document.getElementById("readonly-indicator")!;
    view.update(model);
    expect(badge.classList.contains("hidden")).toBe(true);

    model.readOnly = true;
    view.update(model);
    expect(badge.classList.contains("hidden")).toBe(false);
  });

  it("folds upload progress into the single status activity", () => {
    document.body.innerHTML =
      '<span id="status-text"></span><div id="progress-overview"></div>';
    const view = new StatusView();
    const model = new Model();
    model.uploadProgress = {
      libraryId: "lib",
      libraryName: "Jazz",
      state: "uploading",
      filesTotal: 4,
      importedCount: 1,
      settledCount: 1,
      skippedCount: 0,
      failedCount: 0,
      rejectedCount: 0,
      bytesUploaded: 40,
      bytesTotal: 100,
      fraction: 0.4,
    };
    view.update(model);
    expect(statusText()).toContain("Uploading to Jazz · 1/4 files · 40%");
    const overview = document.getElementById("progress-overview")!.textContent ?? "";
    expect(overview).toContain("Uploading to Jazz");
    expect(overview).toContain("1/4 files");

    model.uploadProgress = { ...model.uploadProgress!, state: "paused" };
    view.update(model);
    expect(statusText()).toContain("Upload paused");
    expect(document.getElementById("progress-overview")!.textContent).toContain("paused");
  });

  it("summarises multiple active activities with a +N more suffix", () => {
    const view = new StatusView();
    const model = new Model();
    model.uploadProgress = {
      libraryId: "lib",
      state: "uploading",
      filesTotal: 2,
      importedCount: 0,
      settledCount: 0,
      skippedCount: 0,
      failedCount: 0,
      rejectedCount: 0,
      bytesUploaded: 0,
      bytesTotal: 10,
      fraction: 0,
    };
    model.queueStatus = queue({
      active: true,
      outstanding: 1,
      total: 2,
      finished: 1,
      order: ["features"],
      kinds: { features: kind({ outstanding: 1, total: 2, finished: 1 }) },
    });
    view.update(model);
    expect(statusText()).toContain("Uploading");
    expect(statusText()).toContain("+1 more");
  });

  it("shows a note while the head's predictions are being fetched", () => {
    const view = new StatusView();
    const model = new Model();
    model.folderPredictionsLoading = true;
    view.update(model);
    expect(statusText()).toContain("Predicting folders");
    model.folderPredictionsLoading = false;
    view.update(model);
    expect(statusText()).not.toContain("Predicting folders");
  });
});
