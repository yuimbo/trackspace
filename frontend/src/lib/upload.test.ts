import { describe, expect, it, vi } from "vitest";
import {
  CHUNK_SIZE,
  UploadError,
  UploadJob,
  backoffDelay,
  ingestFailuresForRelpaths,
  isAudioPath,
  matchLatestOpenSession,
  normalizeRelpath,
  planChunks,
  prepareSelection,
  stripSingleTopFolder,
  type UploadChunkResponse,
  type UploadSessionInfo,
  type UploadTransport,
} from "./upload";

function makeFile(name: string, size: number): File {
  return new File([new Uint8Array(size)], name);
}

describe("upload ingest failure correlation", () => {
  it("matches failed ingest virtual paths against committed relpaths", () => {
    const failures = ingestFailuresForRelpaths(
      ["Album/song.flac", "Album/ok.mp3", "Other/failed.wav"],
      [
        {
          path: "r1/Album/song.flac",
          kinds: ["ingest"],
          errors: ["Transcode failed"],
        },
        {
          path: "r1/Album/ok.mp3",
          kinds: ["maest"],
          errors: ["not ingest"],
        },
        {
          path: "r1/Other/failed.wav",
          kinds: ["ingest"],
          errors: ["Transcoding unavailable: ffmpeg is not installed"],
        },
        {
          path: "r1/Unrelated/track.flac",
          kinds: ["ingest"],
          errors: ["not in upload"],
        },
      ],
    );
    expect(failures).toEqual([
      { relpath: "Album/song.flac", error: "Transcode failed" },
      {
        relpath: "Other/failed.wav",
        error: "Transcoding unavailable: ffmpeg is not installed",
      },
    ]);
  });

  it("returns nothing when no ingest failure matches", () => {
    expect(
      ingestFailuresForRelpaths(["Album/song.flac"], [
        { path: "r1/Album/song.flac", kinds: ["features"], errors: ["decode"] },
      ]),
    ).toEqual([]);
    expect(ingestFailuresForRelpaths([], [])).toEqual([]);
  });
});

function makeEntry(relpath: string, size: number) {
  const file = makeFile(relpath.split("/").pop() || relpath, size);
  return { file, relpath, size };
}

interface TransportHarness {
  transport: UploadTransport;
  sizes: Map<string, number>;
  starts: Array<{ libraryId: string; files: Array<{ relpath: string; size: number }> }>;
  puts: Array<{ uploadId: string; libraryId: string; relpath: string; offset: number; size: number }>;
  finishes: Array<{ uploadId: string; libraryId: string }>;
  aborts: Array<{ uploadId: string; libraryId: string }>;
}

function makeTransport(opts: {
  sessions?: UploadSessionInfo[] | (() => UploadSessionInfo[]);
  start?: (files: Array<{ relpath: string; size: number }>) => unknown;
  putChunk?: (args: {
    uploadId: string;
    libraryId: string;
    relpath: string;
    offset: number;
    data: Blob;
  }) => UploadChunkResponse | Promise<UploadChunkResponse>;
  sessionId?: string;
} = {}): TransportHarness {
  const sizes = new Map<string, number>();
  const starts: TransportHarness["starts"] = [];
  const puts: TransportHarness["puts"] = [];
  const finishes: TransportHarness["finishes"] = [];
  const aborts: TransportHarness["aborts"] = [];
  let sessionCounter = 0;

  const transport: UploadTransport = {
    async listOpenSessions() {
      const sessions =
        typeof opts.sessions === "function" ? opts.sessions() : opts.sessions ?? [];
      return { ok: true, sessions };
    },
    async start(libraryId, files) {
      starts.push({ libraryId, files });
      for (const file of files) sizes.set(file.relpath, file.size);
      if (opts.start) {
        return opts.start(files) as ReturnType<UploadTransport["start"]> extends Promise<infer R>
          ? R
          : never;
      }
      const upload_id = opts.sessionId ?? `s${++sessionCounter}`;
      return {
        ok: true,
        library_id: libraryId,
        upload_id,
        accepted: files.map((file) => ({ relpath: file.relpath, size: file.size })),
        skipped: [],
        rejected: [],
      };
    },
    async putChunk(args) {
      puts.push({
        uploadId: args.uploadId,
        libraryId: args.libraryId,
        relpath: args.relpath,
        offset: args.offset,
        size: args.data.size,
      });
      if (opts.putChunk) return opts.putChunk(args);
      const size = sizes.get(args.relpath) ?? args.data.size;
      const received = Math.min(size, args.offset + args.data.size);
      const complete = received >= size;
      return {
        status: 200,
        body: {
          ok: true,
          received,
          complete,
          status: complete ? "committed" : "uploading",
        },
      };
    },
    async finish(uploadId, libraryId) {
      finishes.push({ uploadId, libraryId });
      return { ok: true };
    },
    async abort(uploadId, libraryId) {
      aborts.push({ uploadId, libraryId });
      return { ok: true };
    },
  };
  return { transport, sizes, starts, puts, finishes, aborts };
}

describe("relpath normalisation and selection", () => {
  it("normalises backslashes, leading slashes and dot segments", () => {
    expect(normalizeRelpath("\\MyMusic\\\\Album\\./a.mp3")).toBe(
      "MyMusic/Album/a.mp3",
    );
    expect(normalizeRelpath("/Album//b.flac")).toBe("Album/b.flac");
  });

  it("strips the single top-level folder wrapper", () => {
    expect(
      stripSingleTopFolder(["MyMusic/Album/a.mp3", "MyMusic/b.flac"]),
    ).toEqual(["Album/a.mp3", "b.flac"]);
  });

  it("keeps root names for multiple dropped folders or loose files", () => {
    expect(
      stripSingleTopFolder(["FolderA/a.mp3", "FolderB/b.mp3"]),
    ).toEqual(["FolderA/a.mp3", "FolderB/b.mp3"]);
    expect(stripSingleTopFolder(["song.mp3"])).toEqual(["song.mp3"]);
  });

  it("filters to accepted audio extensions and reports ignored files", () => {
    expect(isAudioPath("Album/a.MP3")).toBe(true);
    expect(isAudioPath("Album/a.flac")).toBe(true);
    expect(isAudioPath("Album/a.wma")).toBe(false);
    expect(isAudioPath("Album/cover.jpg")).toBe(false);
    expect(isAudioPath("Album/noext")).toBe(false);
    const selection = prepareSelection([
      { file: makeFile("a.mp3", 3), relpath: "MyMusic/Album/a.mp3" },
      { file: makeFile("notes.txt", 2), relpath: "MyMusic/notes.txt" },
      { file: makeFile("b.wav", 4), relpath: "MyMusic/b.wav" },
      { file: makeFile("old.wma", 5), relpath: "MyMusic/old.wma" },
    ]);
    expect(selection.accepted.map((f) => f.relpath)).toEqual([
      "Album/a.mp3",
      "b.wav",
    ]);
    expect(selection.ignored).toEqual([
      { relpath: "notes.txt", size: 2 },
      { relpath: "old.wma", size: 5 },
    ]);
  });
});

describe("chunk planning and backoff", () => {
  it("plans sequential chunks from zero", () => {
    expect(planChunks(20, 0, 8)).toEqual([
      { offset: 0, length: 8 },
      { offset: 8, length: 8 },
      { offset: 16, length: 4 },
    ]);
  });

  it("plans from a mid-file resume offset", () => {
    expect(planChunks(20, 10, 8)).toEqual([
      { offset: 10, length: 8 },
      { offset: 18, length: 2 },
    ]);
    expect(planChunks(20, 20, 8)).toEqual([]);
  });

  it("plans one empty chunk for a zero-byte file", () => {
    expect(planChunks(0, 0, 8)).toEqual([{ offset: 0, length: 0 }]);
    expect(CHUNK_SIZE).toBe(8 * 1024 * 1024);
  });

  it("doubles the retry delay exponentially", () => {
    expect(backoffDelay(0, 100)).toBe(100);
    expect(backoffDelay(1, 100)).toBe(200);
    expect(backoffDelay(2, 100)).toBe(400);
  });
});

describe("matchLatestOpenSession", () => {
  const base = { library_id: "lib", status: "open" };
  it("matches relpaths against the latest open session only", () => {
    const sessions: UploadSessionInfo[] = [
      {
        ...base,
        upload_id: "older",
        last_activity: 10,
        files: [
          { relpath: "a.mp3", size: 10, received: 4, status: "uploading" },
        ],
      },
      {
        ...base,
        upload_id: "newer",
        last_activity: 20,
        files: [
          { relpath: "a.mp3", size: 10, received: 6, status: "uploading" },
          { relpath: "b.mp3", size: 5, received: 5, status: "committed" },
          { relpath: "wrong.mp3", size: 99, received: 2, status: "uploading" },
        ],
      },
    ];
    const match = matchLatestOpenSession(
      [
        { relpath: "a.mp3", size: 10 },
        { relpath: "b.mp3", size: 5 },
        { relpath: "wrong.mp3", size: 10 },
        { relpath: "new.mp3", size: 3 },
      ],
      sessions,
    )!;
    expect(match.uploadId).toBe("newer");
    expect(match.files.get("a.mp3")).toEqual({ received: 6, status: "uploading" });
    expect(match.files.get("b.mp3")).toEqual({ received: 5, status: "committed" });
    expect(match.files.has("wrong.mp3")).toBe(false);
    expect(match.files.has("new.mp3")).toBe(false);
  });

  it("returns null without a matching open session", () => {
    expect(matchLatestOpenSession([{ relpath: "x.mp3", size: 1 }], [])).toBeNull();
  });
});

describe("UploadJob", () => {
  it("uploads files, marks skipped/rejected and finishes the session", async () => {
    const h = makeTransport({
      start: (files) => ({
        ok: true,
        upload_id: "s1",
        library_id: "lib",
        accepted: files.filter((f) => f.relpath.startsWith("Album/")),
        skipped: [{ relpath: "skip.mp3", size: 4 }],
        rejected: [{ relpath: "bad.mp3", reason: "Unsupported file type" }],
      }),
    });
    const files = [
      makeEntry("Album/a.mp3", 12),
      makeEntry("Album/b.flac", 5),
      makeEntry("skip.mp3", 4),
      makeEntry("bad.mp3", 2),
    ];
    const updates: string[] = [];
    const job = new UploadJob({
      libraryId: "lib",
      files,
      transport: h.transport,
      chunkSize: 8,
      sleep: vi.fn(async () => {}),
      onUpdate: (snap) => updates.push(snap.state),
    });
    const snap = await job.start();
    expect(snap.state).toBe("completed");
    expect(snap.importedCount).toBe(2);
    expect(snap.skippedCount).toBe(1);
    expect(snap.rejectedCount).toBe(1);
    expect(snap.overallFraction).toBe(1);
    expect(h.puts.map((p) => `${p.relpath}@${p.offset}:${p.size}`)).toEqual([
      "Album/a.mp3@0:8",
      "Album/b.flac@0:5",
      "Album/a.mp3@8:4",
    ]);
    expect(h.finishes).toEqual([{ uploadId: "s1", libraryId: "lib" }]);
    expect(updates.at(-1)).toBe("completed");
  });

  it("retries 5xx/429 and resyncs from a 409 received offset", async () => {
    const responses: UploadChunkResponse[] = [
      { status: 500, body: { ok: false, error: "boom" } },
      { status: 429, body: { ok: false, error: "slow down" } },
      { status: 409, body: { ok: false, error: "offset", received: 4 } },
      { status: 200, body: { ok: true, received: 8, complete: false, status: "uploading" } },
      { status: 200, body: { ok: true, received: 12, complete: true, status: "committed" } },
    ];
    const h = makeTransport({ putChunk: () => responses.shift()! });
    const sleep = vi.fn(async (_ms: number) => {});
    const job = new UploadJob({
      libraryId: "lib",
      files: [makeEntry("a.mp3", 12)],
      transport: h.transport,
      chunkSize: 4,
      maxRetries: 2,
      retryBaseDelayMs: 10,
      sleep,
    });
    const snap = await job.start();
    expect(snap.state).toBe("completed");
    expect(snap.importedCount).toBe(1);
    expect(h.puts.map((p) => p.offset)).toEqual([0, 0, 0, 4, 8]);
    expect(sleep.mock.calls.map(([ms]) => ms)).toEqual([10, 20]);
  });

  it("honours Retry-After on 429 instead of the short backoff", async () => {
    const responses: UploadChunkResponse[] = [
      { status: 429, body: { ok: false, error: "slow down" }, retryAfterMs: 5000 },
      { status: 200, body: { ok: true, received: 5, complete: true, status: "committed" } },
    ];
    const h = makeTransport({ putChunk: () => responses.shift()! });
    const sleep = vi.fn(async (_ms: number) => {});
    const job = new UploadJob({
      libraryId: "lib",
      files: [makeEntry("a.mp3", 5)],
      transport: h.transport,
      retryBaseDelayMs: 10,
      sleep,
    });
    const snap = await job.start();
    expect(snap.state).toBe("completed");
    expect(sleep.mock.calls.map(([ms]) => ms)).toEqual([5000]);
  });

  it("marks a file failed after exhausting retries and supports retryFailed", async () => {
    let fail = true;
    const h = makeTransport({
      putChunk: (args) => {
        if (fail) return { status: 503, body: { ok: false, error: "unavailable" } };
        const received = args.offset + args.data.size;
        return {
          status: 200,
          body: { ok: true, received, complete: received >= 5, status: "committed" },
        };
      },
    });
    const sleep = vi.fn(async () => {});
    const job = new UploadJob({
      libraryId: "lib",
      files: [makeEntry("a.mp3", 5)],
      transport: h.transport,
      maxRetries: 1,
      retryBaseDelayMs: 1,
      sleep,
    });
    const failed = await job.start();
    expect(failed.state).toBe("failed");
    expect(failed.failedCount).toBe(1);
    expect(h.finishes).toEqual([]);
    expect(h.starts).toHaveLength(1);
    fail = false;
    const retried = await job.retryFailed();
    expect(retried.state).toBe("completed");
    expect(h.starts).toHaveLength(1);
    expect(h.finishes).toHaveLength(1);
  });

  it("limits concurrent files to 3", async () => {
    const pending: Array<() => void> = [];
    let active = 0;
    let maxActive = 0;
    const h = makeTransport({
      putChunk: (args) =>
        new Promise<UploadChunkResponse>((resolve) => {
          active++;
          maxActive = Math.max(maxActive, active);
          pending.push(() => {
            active--;
            resolve({
              status: 200,
              body: {
                ok: true,
                received: args.data.size,
                complete: true,
                status: "committed",
              },
            });
          });
        }),
    });
    const files = Array.from({ length: 6 }, (_, i) =>
      makeEntry(`f${i}.mp3`, 1),
    );
    const job = new UploadJob({
      libraryId: "lib",
      files,
      transport: h.transport,
      concurrency: 3,
    });
    const promise = job.start();
    await vi.waitFor(() => expect(h.puts).toHaveLength(3));
    expect(maxActive).toBe(3);
    pending.shift()!();
    await vi.waitFor(() => expect(h.puts).toHaveLength(4));
    while (pending.length || h.puts.length < 6) {
      if (pending.length) pending.shift()!();
      await new Promise((r) => setTimeout(r, 0));
    }
    const snap = await promise;
    expect(snap.importedCount).toBe(6);
    expect(maxActive).toBe(3);
  });

  it("pauses between chunks and resumes", async () => {
    let releaseFirst!: () => void;
    let calls = 0;
    const h = makeTransport({
      putChunk: async (args) => {
        calls++;
        if (calls === 1) {
          await new Promise<void>((resolve) => {
            releaseFirst = resolve;
          });
        }
        const received = args.offset + args.data.size;
        return {
          status: 200,
          body: {
            ok: true,
            received,
            complete: received >= 20,
            status: received >= 20 ? "committed" : "uploading",
          },
        };
      },
    });
    const job = new UploadJob({
      libraryId: "lib",
      files: [makeEntry("a.mp3", 20)],
      transport: h.transport,
      chunkSize: 8,
    });
    const promise = job.start();
    await vi.waitFor(() => expect(h.puts).toHaveLength(1));
    job.pause();
    expect(job.snapshot.state).toBe("paused");
    releaseFirst();
    await new Promise((r) => setTimeout(r, 0));
    expect(h.puts).toHaveLength(1);
    const resumed = job.resume();
    await promise;
    const snap = await resumed;
    expect(snap.state).toBe("completed");
    expect(h.puts.map((p) => p.offset)).toEqual([0, 8, 16]);
  });

  it("cancel aborts the open upload session", async () => {
    let release!: () => void;
    const h = makeTransport({
      putChunk: (args) =>
        new Promise<UploadChunkResponse>((resolve) => {
          release = () =>
            resolve({
              status: 200,
              body: {
                ok: true,
                received: args.offset + args.data.size,
                complete: false,
                status: "uploading",
              },
            });
        }),
    });
    const job = new UploadJob({
      libraryId: "lib",
      files: [makeEntry("a.mp3", 20)],
      transport: h.transport,
      chunkSize: 8,
    });
    void job.start();
    await vi.waitFor(() => expect(h.puts).toHaveLength(1));
    const cancelling = job.cancel();
    release();
    const snap = await cancelling;
    expect(snap.state).toBe("cancelled");
    expect(h.aborts).toEqual([{ uploadId: "s1", libraryId: "lib" }]);
    expect(h.finishes).toEqual([]);
  });

  it("resumes matched files from an open session and starts a new session for the rest", async () => {
    const sessions: UploadSessionInfo[] = [
      {
        upload_id: "old",
        library_id: "lib",
        status: "open",
        last_activity: 100,
        files: [
          { relpath: "Album/a.mp3", size: 12, received: 4, status: "uploading" },
          { relpath: "Album/b.mp3", size: 5, received: 5, status: "committed" },
        ],
      },
    ];
    const h = makeTransport({
      sessions,
      start: (files) => ({
        ok: true,
        upload_id: "new",
        library_id: "lib",
        accepted: files,
        skipped: [],
        rejected: [],
      }),
    });
    for (const [path, size] of [
      ["Album/a.mp3", 12],
      ["Album/b.mp3", 5],
      ["Album/c.mp3", 3],
    ] as const) {
      h.sizes.set(path, size);
    }
    const job = new UploadJob({
      libraryId: "lib",
      files: [
        makeEntry("Album/a.mp3", 12),
        makeEntry("Album/b.mp3", 5),
        makeEntry("Album/c.mp3", 3),
      ],
      transport: h.transport,
      chunkSize: 8,
    });
    const snap = await job.start();
    expect(snap.state).toBe("completed");
    expect(snap.resumedCount).toBe(1);
    expect(h.starts).toHaveLength(1);
    expect(h.starts[0].files).toEqual([{ relpath: "Album/c.mp3", size: 3 }]);
    expect(
      h.puts.map((p) => `${p.uploadId}:${p.relpath}@${p.offset}:${p.size}`).sort(),
    ).toEqual([
      "new:Album/c.mp3@0:3",
      "old:Album/a.mp3@4:8",
    ]);
    expect(h.finishes.map((f) => f.uploadId).sort()).toEqual(["new", "old"]);
  });
});

describe("UploadJob recovery paths", () => {
  it("starts a fresh session when retrying after a 404 (expired session)", async () => {
    let first = true;
    const h = makeTransport({
      putChunk: (args) => {
        if (first) {
          first = false;
          return { status: 404, body: { ok: false, error: "Upload session not found" } };
        }
        return {
          status: 200,
          body: { ok: true, received: args.offset + args.data.size, complete: true, status: "committed" },
        };
      },
      sessions: [],
    });
    const sleep = vi.fn(async () => {});
    const job = new UploadJob({
      libraryId: "lib",
      files: [makeEntry("a.mp3", 5)],
      transport: h.transport,
      maxRetries: 0,
      retryBaseDelayMs: 1,
      sleep,
    });
    const failed = await job.start();
    expect(failed.state).toBe("failed");
    expect(failed.failedCount).toBe(1);
    expect(h.starts).toHaveLength(1);
    const retried = await job.retryFailed();
    expect(retried.state).toBe("completed");
    expect(h.starts).toHaveLength(2);
  });

  it("gives up on repeated 409 conflicts without spinning", async () => {
    const h = makeTransport({
      putChunk: () => ({ status: 409, body: { ok: false, received: 0 } }),
    });
    const sleep = vi.fn(async () => {});
    const job = new UploadJob({
      libraryId: "lib",
      files: [makeEntry("a.mp3", 5)],
      transport: h.transport,
      maxRetries: 2,
      retryBaseDelayMs: 10,
      sleep,
    });
    const snap = await job.start();
    expect(snap.state).toBe("failed");
    expect(snap.failedCount).toBe(1);
    expect(h.puts.length).toBeLessThanOrEqual(4);
    expect(snap.files[0].error).toContain("conflicting");
    expect(sleep).toHaveBeenCalled();
  });

  it("detects login_required error codes independent of the prose message", async () => {
    const h = makeTransport({
      start: () => {
        throw new UploadError("Session expired", {
          status: 401,
          code: "login_required",
        });
      },
    });
    const onAuthRequired = vi.fn();
    const job = new UploadJob({
      libraryId: "lib",
      files: [makeEntry("a.mp3", 5)],
      transport: h.transport,
      onAuthRequired,
    });
    const snap = await job.start();
    expect(snap.state).toBe("failed");
    expect(snap.authRequired).toBe(true);
    expect(snap.files[0].error).toBe("Session expired");
    expect(onAuthRequired).toHaveBeenCalledTimes(1);
  });

  it("pauses for login on 401 and resumes after retryFailed", async () => {
    let unauthorized = true;
    const h = makeTransport({
      putChunk: (args) => {
        if (unauthorized) {
          return { status: 401, body: { ok: false, error: "Login required" } };
        }
        return {
          status: 200,
          body: { ok: true, received: args.offset + args.data.size, complete: true, status: "committed" },
        };
      },
    });
    const onAuthRequired = vi.fn();
    const job = new UploadJob({
      libraryId: "lib",
      files: [makeEntry("a.mp3", 5)],
      transport: h.transport,
      maxRetries: 0,
      onAuthRequired,
    });
    const failed = await job.start();
    expect(failed.state).toBe("failed");
    expect(failed.authRequired).toBe(true);
    expect(onAuthRequired).toHaveBeenCalledTimes(1);
    unauthorized = false;
    const retried = await job.retryFailed();
    expect(retried.state).toBe("completed");
    expect(retried.authRequired).toBe(false);
  });

});
