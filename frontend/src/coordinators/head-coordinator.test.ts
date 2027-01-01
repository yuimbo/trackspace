import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Model } from "../model";
import { HeadCoordinator } from "./head-coordinator";
import { toast } from "../lib/toast";
import { makeFakeApiClient } from "../lib/test-api-client";

vi.mock("../lib/toast", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../lib/toast")>();
  return { ...actual, toast: vi.fn() };
});

function jsonResponse(body: unknown, ok = true): Response {
  return {
    ok,
    status: ok ? 200 : 400,
    statusText: ok ? "OK" : "Bad Request",
    json: () => Promise.resolve(body),
  } as Response;
}

const PANEL_HTML = `
  <div id="toast-container"></div>
  <div id="head-info"></div>
  <button id="btn-train-supervised"></button>
  <details id="head-archive-details"></details>
  <button id="btn-sort-folder"></button>
  <div id="head-train-folders"></div>
  <details id="head-train-folders-details"></details>
  <button id="btn-head-folders-all"></button>
  <div id="head-modal" class="hidden" role="dialog" aria-modal="true" tabindex="-1">
    <button id="head-modal-close"></button>
    <p id="head-modal-target"></p>
    <input id="head-imprint-path" />
    <input id="imprint-generic-toggle" type="checkbox" checked />
    <input id="imprint-match-percentile" type="range" min="0" max="50" step="1" value="5" />
    <output id="imprint-match-percentile-value">5th pct</output>
  </div>
  <input id="head-import-file" type="file" hidden />
  <input id="head-compare-file" type="file" hidden />
  <button id="btn-export-head"></button>
  <button id="btn-import-head"></button>
  <button id="btn-compare-head"></button>
  <button id="btn-imprint-analyze"></button>
  <button id="btn-imprint-plan"></button>
  <button id="btn-imprint-apply"></button>
  <button id="btn-imprint-undo"></button>
  <button id="btn-imprint-discard" hidden></button>
  <p id="imprint-note"></p>
  <p id="head-note"></p>
`;

const flush = () => new Promise((r) => setTimeout(r, 0));

interface Harness {
  model: Model;
  coord: HeadCoordinator;
  fetchSpy: ReturnType<typeof vi.fn>;
  refreshProjection: ReturnType<typeof vi.fn>;
  refreshClusters: ReturnType<typeof vi.fn>;
  onRootsChanged: ReturnType<typeof vi.fn>;
}

function makeHarness(
  routes: (url: string) => unknown = () => ({}),
  model = new Model(),
): Harness {
  const refreshProjection = vi.fn();
  const refreshClusters = vi.fn();
  const onRootsChanged = vi.fn();
  const api = makeFakeApiClient(routes);
  const coord = new HeadCoordinator({
    model,
    refreshProjection,
    refreshClusters,
    onRootsChanged,
    api,
  });
  const fetchSpy = api.fetchSpy;
  return { model, coord, fetchSpy, refreshProjection, refreshClusters, onRootsChanged };
}

function postBody(fetchSpy: ReturnType<typeof vi.fn>, url: string): unknown {
  const call = fetchSpy.mock.calls
    .filter(
      ([u, init]) =>
        String(u) === url && (init as RequestInit | undefined)?.method === "POST",
    )
    .at(-1);
  expect(call).toBeDefined();
  return JSON.parse((call![1] as RequestInit).body as string);
}

beforeEach(() => {
  document.body.innerHTML = PANEL_HTML;
  localStorage.clear();
});

afterEach(() => {
  // Close any modal left open so its document-capture Esc listener stays inert
  // for later tests (listeners outlive the reset #head-modal node).
  document.getElementById("head-modal")?.classList.add("hidden");
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("HeadCoordinator training", () => {
  function openTrainFolders(coord: HeadCoordinator): void {
    coord.bindPanel();
    const $details = document.getElementById(
      "head-train-folders-details",
    ) as HTMLDetailsElement;
    $details.open = true;
    $details.dispatchEvent(new Event("toggle"));
  }

  it("queues a supervised training run from the Train button", async () => {
    const { coord, fetchSpy } = makeHarness();
    coord.bindPanel();
    document.getElementById("btn-train-supervised")!.click();
    await flush();

    const post = fetchSpy.mock.calls.find(
      ([u, init]) =>
        String(u) === "/api/supervised/train" &&
        (init as RequestInit | undefined)?.method === "POST",
    );
    expect(post).toBeDefined();
  });

  it("trains on the checked folders only and persists the selection", async () => {
    const { coord, fetchSpy, model } = makeHarness((url) =>
      url === "/api/folders"
        ? {
            roots: [
              {
                name: "Music",
                path: "abc",
                children: [{ name: "Techno", path: "abc/Techno" }],
              },
            ],
          }
        : {},
    );
    const save = vi.spyOn(model, "saveLS");
    openTrainFolders(coord);
    await flush();

    const techno = document.querySelector<HTMLInputElement>(
      '#head-train-folders input[data-folder="abc/Techno"]',
    )!;
    expect(techno).toBeTruthy();
    techno.checked = true;
    techno.dispatchEvent(new Event("change"));

    document.getElementById("btn-train-supervised")!.click();
    await flush();

    expect(postBody(fetchSpy, "/api/supervised/train")).toEqual({
      folders: ["abc/Techno"],
    });
    // The checked folders survive a reload via the model + localStorage.
    expect(model.trainFolders).toEqual(["abc/Techno"]);
    expect(save).toHaveBeenCalled();
  });

  it("initialises the checked folders from the persisted model", async () => {
    const model = new Model();
    model.trainFolders = ["abc/Techno"];
    const { coord } = makeHarness(
      (url) =>
        url === "/api/folders"
          ? {
              roots: [
                {
                  name: "Music",
                  path: "abc",
                  children: [{ name: "Techno", path: "abc/Techno" }],
                },
              ],
            }
          : {},
      model,
    );
    openTrainFolders(coord);
    await flush();
    const techno = document.querySelector<HTMLInputElement>(
      '#head-train-folders input[data-folder="abc/Techno"]',
    )!;
    expect(techno.checked).toBe(true);
  });

  it("clears the selection on All roots", async () => {
    const { coord, model } = makeHarness((url) =>
      url === "/api/folders"
        ? { roots: [{ name: "Music", path: "abc" }] }
        : {},
    );
    openTrainFolders(coord);
    await flush();
    const box = document.querySelector<HTMLInputElement>(
      '#head-train-folders input[data-folder="abc"]',
    )!;
    box.checked = true;
    box.dispatchEvent(new Event("change"));
    expect(model.trainFolders).toEqual(["abc"]);

    document.getElementById("btn-head-folders-all")!.click();
    expect(model.trainFolders).toEqual([]);
  });
});

describe("HeadCoordinator imprint", () => {
  it("analyzes, plans and applies an imprint, enabling undo", async () => {
    vi.stubGlobal("confirm", vi.fn(() => true));
    const { coord, fetchSpy } = makeHarness((url) => {
      if (url.startsWith("/api/supervised/imprint/analyze")) {
        return {
          ok: true,
          root_id: "tmp",
          folder: "tmp/Downloads",
          tracks: 3,
          analyzed: 3,
          pending: 0,
        };
      }
      if (url.startsWith("/api/supervised/fanout")) {
        return {
          ok: true,
          tracks: 3,
          moved: 3,
          unmatched: 0,
          plan: [{ target: "tmp/Downloads/Techno/a.mp3", folder: "abc/Techno" }],
        };
      }
      return {};
    });
    coord.bindPanel();
    const $path = document.getElementById(
      "head-imprint-path",
    ) as HTMLInputElement;
    $path.value = "/tmp/Downloads";

    document.getElementById("btn-imprint-analyze")!.click();
    await flush();
    expect(document.getElementById("imprint-note")!.textContent).toContain("ready");

    document.getElementById("btn-imprint-plan")!.click();
    await flush();
    expect(document.getElementById("imprint-note")!.textContent).toContain(
      "Planned 3 tracks",
    );

    document.getElementById("btn-imprint-apply")!.click();
    await flush();
    expect(document.getElementById("imprint-note")!.textContent).toContain(
      "Moved 3",
    );
    expect(postBody(fetchSpy, "/api/supervised/fanout")).toEqual({
      folder: "tmp/Downloads",
      recursive: true,
      apply: true,
      generic: true,
      match_percentile: 5,
    });
    // The ephemeral imprint root is dropped once the moves are done.
    expect(
      fetchSpy.mock.calls.some(
        ([u]) => String(u) === "/api/supervised/imprint/finish",
      ),
    ).toBe(true);
    // Undo is now available for the moves that just landed.
    const $undo = document.getElementById(
      "btn-imprint-undo",
    ) as HTMLButtonElement;
    expect($undo.disabled).toBe(false);
  });

  it("settles the progress note when a track fails analysis", async () => {
    vi.useFakeTimers();
    try {
      const { coord, fetchSpy } = makeHarness((url) => {
        if (url.startsWith("/api/supervised/imprint/analyze")) {
          return {
            ok: true,
            root_id: "tmp",
            folder: "tmp/Downloads",
            tracks: 2,
            analyzed: 1,
            pending: 1,
            failed: 0,
          };
        }
        if (url.startsWith("/api/supervised/imprint/status")) {
          return {
            ok: true,
            tracks: 2,
            analyzed: 1,
            pending: 0,
            failed: 1,
          };
        }
        return {};
      });
      coord.bindPanel();
      (
        document.getElementById("head-imprint-path") as HTMLInputElement
      ).value = "/tmp/Downloads";
      document.getElementById("btn-imprint-analyze")!.click();
      await vi.advanceTimersByTimeAsync(0);
      expect(document.getElementById("imprint-note")!.textContent).toContain(
        "1 left",
      );

      await vi.advanceTimersByTimeAsync(2100);
      const note = document.getElementById("imprint-note")!.textContent ?? "";
      expect(note).toContain("1 / 2 tracks ready");
      expect(note).toContain("1 failed");
      expect(note).not.toContain("left");

      const statusCalls = () =>
        fetchSpy.mock.calls.filter(([u]) =>
          String(u).startsWith("/api/supervised/imprint/status"),
        ).length;
      const settled = statusCalls();
      await vi.advanceTimersByTimeAsync(4100);
      expect(statusCalls()).toBe(settled);
    } finally {
      vi.useRealTimers();
    }
  });

  it("reports unmatched tracks in the plan", async () => {
    const { coord } = makeHarness((url) => {
      if (url.startsWith("/api/supervised/imprint/analyze")) {
        return {
          ok: true,
          root_id: "tmp",
          folder: "tmp/Downloads",
          tracks: 3,
          analyzed: 3,
          pending: 0,
        };
      }
      if (url.startsWith("/api/supervised/fanout")) {
        return {
          ok: true,
          tracks: 3,
          moved: 2,
          unmatched: 1,
          plan: [
            { target: "tmp/Downloads/Techno/a.mp3", folder: "abc/Techno" },
            { target: "tmp/Downloads/c.mp3", folder: "abc/Techno" },
          ],
        };
      }
      return {};
    });
    coord.bindPanel();
    (
      document.getElementById("head-imprint-path") as HTMLInputElement
    ).value = "/tmp/Downloads";
    document.getElementById("btn-imprint-analyze")!.click();
    await flush();
    document.getElementById("btn-imprint-plan")!.click();
    await flush();
    expect(document.getElementById("imprint-note")!.textContent).toContain(
      "1 left unmatched",
    );
  });

  it("re-plans against the chosen match floor and reports matched/unmatched", async () => {
    const { coord, fetchSpy } = makeHarness((url) => {
      if (url.startsWith("/api/supervised/imprint/analyze")) {
        return {
          ok: true,
          root_id: "tmp",
          folder: "tmp/Downloads",
          tracks: 4,
          analyzed: 4,
          pending: 0,
        };
      }
      if (url.startsWith("/api/supervised/fanout")) {
        return {
          ok: true,
          tracks: 4,
          moved: 0,
          unmatched: 3,
          plan: [],
        };
      }
      return {};
    });
    coord.bindPanel();
    (
      document.getElementById("head-imprint-path") as HTMLInputElement
    ).value = "/tmp/Downloads";
    document.getElementById("btn-imprint-analyze")!.click();
    await flush();

    const $slider = document.getElementById(
      "imprint-match-percentile",
    ) as HTMLInputElement;
    $slider.value = "20";
    $slider.dispatchEvent(new Event("input"));
    expect(
      document.getElementById("imprint-match-percentile-value")!.textContent,
    ).toBe("20th pct");

    $slider.dispatchEvent(new Event("change"));
    await flush();

    expect(postBody(fetchSpy, "/api/supervised/fanout")).toMatchObject({
      folder: "tmp/Downloads",
      apply: false,
      match_percentile: 20,
    });
    const note = document.getElementById("imprint-note")!.textContent ?? "";
    expect(note).toContain("1 matched");
    expect(note).toContain("3 left unmatched");
  });

  it("syncs the match-floor slider to the installed head percentile", async () => {
    const { coord } = makeHarness((url) =>
      url === "/api/supervised/head"
        ? {
            available: true,
            match_percentile: 8,
            has_centroids: true,
            has_match_thresholds: true,
          }
        : {},
    );
    coord.bindPanel();
    await coord.refreshHeadInfo();
    const $slider = document.getElementById(
      "imprint-match-percentile",
    ) as HTMLInputElement;
    expect($slider.value).toBe("8");
    expect(
      document.getElementById("imprint-match-percentile-value")!.textContent,
    ).toBe("8th pct");
  });

  it("sends generic: false when the generic toggle is off", async () => {
    vi.stubGlobal("confirm", vi.fn(() => true));
    const { coord, fetchSpy } = makeHarness((url) => {
      if (url.startsWith("/api/supervised/imprint/analyze")) {
        return {
          ok: true,
          root_id: "tmp",
          folder: "tmp/Downloads",
          tracks: 1,
          analyzed: 1,
          pending: 0,
        };
      }
      if (url.startsWith("/api/supervised/fanout")) {
        return { ok: true, tracks: 1, moved: 1, generic: 0, unmatched: 0, plan: [] };
      }
      return {};
    });
    coord.bindPanel();
    (
      document.getElementById("imprint-generic-toggle") as HTMLInputElement
    ).checked = false;
    (
      document.getElementById("head-imprint-path") as HTMLInputElement
    ).value = "/tmp/Downloads";
    document.getElementById("btn-imprint-analyze")!.click();
    await flush();
    document.getElementById("btn-imprint-apply")!.click();
    await flush();

    expect(postBody(fetchSpy, "/api/supervised/fanout")).toMatchObject({
      recursive: true,
      generic: false,
    });
  });

  it("reports generic buckets in the plan note", async () => {
    const { coord } = makeHarness((url) => {
      if (url.startsWith("/api/supervised/imprint/analyze")) {
        return {
          ok: true,
          root_id: "tmp",
          folder: "tmp/Downloads",
          tracks: 3,
          analyzed: 3,
          pending: 0,
        };
      }
      if (url.startsWith("/api/supervised/fanout")) {
        return {
          ok: true,
          tracks: 3,
          moved: 0,
          generic: 2,
          unmatched: 1,
          plan: [
            { target: "tmp/Downloads/Generic/Techno/a.mp3", folder: "Generic/Techno" },
          ],
        };
      }
      return {};
    });
    coord.bindPanel();
    (
      document.getElementById("head-imprint-path") as HTMLInputElement
    ).value = "/tmp/Downloads";
    document.getElementById("btn-imprint-analyze")!.click();
    await flush();
    document.getElementById("btn-imprint-plan")!.click();
    await flush();
    const note = document.getElementById("imprint-note")!.textContent ?? "";
    expect(note).toContain("2 into Generic/");
    expect(note).toContain("1 left unmatched");
  });

  it("opens the head modal and prefills the projection target", () => {
    const { coord } = makeHarness();
    coord.bindPanel();
    coord.prefillImprint("/tmp/Downloads");

    const $path = document.getElementById(
      "head-imprint-path",
    ) as HTMLInputElement;
    const $modal = document.getElementById("head-modal")!;
    expect($path.value).toBe("/tmp/Downloads");
    expect($modal.classList.contains("hidden")).toBe(false);
    expect(document.getElementById("head-modal-target")?.textContent).toContain(
      "/tmp/Downloads",
    );
  });

  it("opens the head modal from Sort folder", () => {
    const { coord } = makeHarness();
    coord.bindPanel();
    document.getElementById("btn-sort-folder")!.click();
    expect(
      document.getElementById("head-modal")!.classList.contains("hidden"),
    ).toBe(false);
  });

  it("closes the head modal from its close button", () => {
    const { coord } = makeHarness();
    coord.bindPanel();
    coord.prefillImprint("/tmp/Downloads");
    const $modal = document.getElementById("head-modal")!;
    document
      .getElementById("head-modal-close")!
      .dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect($modal.classList.contains("hidden")).toBe(true);
  });

  it("traps Tab inside the head modal", () => {
    const { coord } = makeHarness();
    coord.bindPanel();
    coord.prefillImprint("/tmp/Downloads");
    const $close = document.getElementById("head-modal-close") as HTMLButtonElement;
    const $range = document.getElementById(
      "imprint-match-percentile",
    ) as HTMLInputElement;
    expect(document.activeElement).toBe(
      document.getElementById("head-imprint-path"),
    );
    $range.focus();
    $range.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Tab", bubbles: true, cancelable: true }),
    );
    expect(document.activeElement).toBe($close);
    $close.focus();
    $close.dispatchEvent(
      new KeyboardEvent("keydown", {
        key: "Tab",
        shiftKey: true,
        bubbles: true,
        cancelable: true,
      }),
    );
    expect(document.activeElement).toBe($range);
  });

  it("returns focus to the opener after closing the head modal with Esc", () => {
    const { coord } = makeHarness();
    coord.bindPanel();
    const $opener = document.getElementById("btn-sort-folder") as HTMLButtonElement;
    $opener.focus();
    $opener.click();
    const $modal = document.getElementById("head-modal")!;
    expect($modal.classList.contains("hidden")).toBe(false);
    document.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
    );
    expect($modal.classList.contains("hidden")).toBe(true);
    expect(document.activeElement).toBe($opener);
  });

  it("undoes the last fan-out from the Undo button", async () => {
    const { coord, fetchSpy, refreshProjection } = makeHarness((url) => {
      if (url === "/api/supervised/fanout/undo") {
        return { ok: true, batch_id: 1, total: 2, restored: 2, skipped: 0 };
      }
      return {};
    });
    coord.bindPanel();
    const $undo = document.getElementById(
      "btn-imprint-undo",
    ) as HTMLButtonElement;
    $undo.disabled = false;
    $undo.click();
    await flush();

    expect(postBody(fetchSpy, "/api/supervised/fanout/undo")).toEqual({});
    expect(document.getElementById("imprint-note")!.textContent).toContain(
      "Restored 2",
    );
    expect($undo.disabled).toBe(true);
    expect(refreshProjection).toHaveBeenCalled();
  });

  it("reveals Discard for an unfinished imprint on start", async () => {
    const { coord, fetchSpy } = makeHarness((url) => {
      if (url.startsWith("/api/supervised/imprint/temp_roots")) {
        return { ok: true, roots: [{ root_id: "tmp", path: "/tmp/Downloads" }] };
      }
      return {};
    });
    coord.bindPanel();
    coord.start();
    await flush();

    const $discard = document.getElementById(
      "btn-imprint-discard",
    ) as HTMLButtonElement;
    expect($discard.hidden).toBe(false);
    expect(document.getElementById("imprint-note")!.textContent).toContain(
      "1 unfinished",
    );

    $discard.click();
    await flush();
    expect(postBody(fetchSpy, "/api/supervised/imprint/discard")).toEqual({});
    expect($discard.hidden).toBe(true);
  });
});

describe("HeadCoordinator head info", () => {
  it("renders the installed head's metadata", async () => {
    const { coord } = makeHarness((url) => {
      if (url === "/api/supervised/head") {
        return {
          available: true,
          run_id: 7,
          trained_at: 1_700_000_000,
          n_classes: 12,
          in_dim: 128,
          input_sources: ["maest", "clap"],
          match_percentile: 5,
          has_centroids: true,
          has_match_thresholds: true,
        };
      }
      return {};
    });
    coord.bindPanel();
    await coord.refreshHeadInfo();

    const text = document.getElementById("head-info")!.textContent ?? "";
    expect(text).toContain("12");
    expect(text).toContain("maest, clap");
    expect(text).toContain("128-D");
    expect(text).toContain("5th pct");
  });

  it("shows a train hint when no head is installed", async () => {
    const { coord } = makeHarness((url) =>
      url === "/api/supervised/head" ? { available: false } : {},
    );
    coord.bindPanel();
    await coord.refreshHeadInfo();
    expect(document.getElementById("head-info")!.textContent).toContain(
      "No folder head",
    );
  });

  it("warns and points at Train when centroids or match floors are missing", async () => {
    const { coord } = makeHarness((url) =>
      url === "/api/supervised/head"
        ? {
            available: true,
            has_centroids: false,
            has_match_thresholds: true,
          }
        : {},
    );
    coord.bindPanel();
    await coord.refreshHeadInfo();
    const warn = document.querySelector(".head-info-warn");
    expect(warn?.textContent).toContain("centroids");
    expect(warn?.textContent).toContain("Train");
  });

  it("does not warn for a complete head", async () => {
    const { coord } = makeHarness((url) =>
      url === "/api/supervised/head"
        ? {
            available: true,
            has_centroids: true,
            has_match_thresholds: true,
          }
        : {},
    );
    coord.bindPanel();
    await coord.refreshHeadInfo();
    expect(document.querySelector(".head-info-warn")).toBeNull();
  });
});

describe("HeadCoordinator library switch", () => {
  it("drops the previous library's training selection, tree and imprint state", async () => {
    const model = new Model();
    model.trainFolders = ["abc/Techno"];
    const { coord } = makeHarness((url) => {
      if (url === "/api/folders") {
        return {
          roots: [
            {
              name: "Music",
              path: "abc",
              children: [{ name: "Techno", path: "abc/Techno" }],
            },
          ],
        };
      }
      if (url.startsWith("/api/supervised/imprint/temp_roots")) {
        return { ok: true, roots: [{ root_id: "tmp" }] };
      }
      if (url === "/api/supervised/head") {
        return { available: false };
      }
      return {};
    }, model);
    coord.bindPanel();
    const $details = document.getElementById(
      "head-train-folders-details",
    ) as HTMLDetailsElement;
    $details.open = true;
    $details.dispatchEvent(new Event("toggle"));
    await flush();
    coord.prefillImprint("/tmp/Downloads");
    document.getElementById("imprint-note")!.textContent = "old note";
    document.getElementById("head-note")!.textContent = "old head note";
    document.getElementById(
      "btn-imprint-discard",
    )!.hidden = false;

    expect(
      document.getElementById("head-train-folders")!.children.length,
    ).toBeGreaterThan(0);

    coord.resetForLibrary();

    expect(model.trainFolders).toEqual([]);
    expect(document.getElementById("head-train-folders")!.children.length).toBe(0);
    expect(
      document.getElementById("head-modal")!.classList.contains("hidden"),
    ).toBe(true);
    expect(
      (document.getElementById("head-imprint-path") as HTMLInputElement).value,
    ).toBe("");
    expect(document.getElementById("imprint-note")!.textContent).toBe("");
    expect(document.getElementById("head-note")!.textContent).toBe("");
    expect(
      document.getElementById("btn-imprint-discard")!.hidden,
    ).toBe(true);
  });
});

describe("HeadCoordinator import", () => {
  it("retries with force after a version-mismatch refusal", async () => {
    vi.stubGlobal("confirm", vi.fn(() => true));
    let sawForce = false;
    const refreshProjection = vi.fn();
    const refreshPredictions = vi.fn();
    const model = new Model();
    const api = makeFakeApiClient((input, init) => {
      if (input === "/api/supervised/head") {
        return { available: true };
      }
      const form = init?.body as FormData;
      if (form.get("force") === "1") {
        sawForce = true;
        return { ok: true, head: { run_id: 2, n_classes: 4 } };
      }
      return jsonResponse(
        {
          ok: false,
          error:
            "head was trained on different encoder versions: maest (trained 1, now 2)",
        },
        false,
      );
    });
    const coord = new HeadCoordinator({
      model,
      refreshProjection,
      refreshPredictions,
      api,
    });
    coord.bindPanel();

    const $file = document.getElementById("head-import-file") as HTMLInputElement;
    const file = new File([new Uint8Array([1])], "head.pt");
    Object.defineProperty($file, "files", { value: [file] });
    $file.dispatchEvent(new Event("change"));
    await flush();

    expect(sawForce).toBe(true);
    expect(document.getElementById("head-note")!.textContent).toContain(
      "run 2",
    );
    expect(refreshProjection).toHaveBeenCalled();
    expect(refreshPredictions).toHaveBeenCalled();
    expect(toast).toHaveBeenCalled();
  });
});


describe("HeadCoordinator read-only user port", () => {
  const ADMIN_IDS = [
    "btn-train-supervised",
    "btn-sort-folder",
    "head-archive-details",
    "head-train-folders-details",
    "btn-export-head",
    "btn-import-head",
    "btn-compare-head",
    "btn-imprint-analyze",
    "btn-imprint-plan",
    "btn-imprint-apply",
    "btn-imprint-undo",
    "btn-imprint-discard",
  ];

  it("hides admin-only head controls when read-only but keeps head info", async () => {
    const model = new Model();
    model.readOnly = true;
    const { coord } = makeHarness(
      (url) =>
        url === "/api/supervised/head"
          ? {
              available: true,
              run_id: 3,
              n_classes: 5,
              has_centroids: true,
              has_match_thresholds: true,
            }
          : {},
      model,
    );
    coord.bindPanel();
    await coord.refreshHeadInfo();

    for (const id of ADMIN_IDS) {
      expect(document.getElementById(id)!.classList.contains("hidden")).toBe(
        true,
      );
    }
    expect(document.getElementById("head-info")!.textContent).toContain("3");
    expect(
      document.getElementById("btn-train-supervised")!.classList.contains(
        "hidden",
      ),
    ).toBe(true);
    expect(
      (document.getElementById("btn-train-supervised") as HTMLButtonElement)
        .disabled,
    ).toBe(true);
  });

  it("syncs visibility when read-only changes after bind", () => {
    const { model, coord } = makeHarness();
    coord.bindPanel();
    expect(
      document.getElementById("btn-train-supervised")!.classList.contains(
        "hidden",
      ),
    ).toBe(false);

    model.readOnly = true;
    coord.syncWritability();
    for (const id of ADMIN_IDS) {
      expect(document.getElementById(id)!.classList.contains("hidden")).toBe(
        true,
      );
    }

    model.readOnly = false;
    coord.syncWritability();
    expect(
      document.getElementById("btn-train-supervised")!.classList.contains(
        "hidden",
      ),
    ).toBe(false);
    expect(
      (document.getElementById("btn-train-supervised") as HTMLButtonElement)
        .disabled,
    ).toBe(false);
  });

  it("ignores admin head actions when read-only", async () => {
    const model = new Model();
    model.readOnly = true;
    const { coord, fetchSpy } = makeHarness(() => ({ ok: true }), model);
    coord.bindPanel();
    coord.prefillImprint("/tmp/Downloads");

    document.getElementById("btn-train-supervised")!.click();
    document.getElementById("btn-sort-folder")!.click();
    document.getElementById("btn-export-head")!.click();
    document.getElementById("btn-imprint-analyze")!.click();
    document.getElementById("btn-imprint-plan")!.click();
    document.getElementById("btn-imprint-apply")!.click();
    document.getElementById("btn-imprint-undo")!.click();
    document.getElementById("btn-imprint-discard")!.click();
    await flush();

    expect(
      document.getElementById("head-modal")!.classList.contains("hidden"),
    ).toBe(true);
    expect(fetchSpy).not.toHaveBeenCalled();
  });
});
