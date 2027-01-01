// ─── Resumable folder upload ──────────────────────────────────
//
// Pure upload planning + a dependency-injected upload job. The job owns the
// chunk protocol, retry/409 recovery, concurrency, pause/resume/cancel and
// open-session matching; the DOM consumer only renders snapshots. Keeping the
// transport behind an interface makes the whole state machine unit-testable.

import { withLibraryParam } from "./library";
import type { UploadProgressView } from "../model";

export const AUDIO_EXTENSIONS = new Set([
  "mp3",
  "flac",
  "wav",
  "wave",
  "aiff",
  "aif",
  "alac",
  "ape",
  "wv",
  "dsf",
  "dff",
  "tta",
  "m4a",
  "aac",
  "ogg",
  "oga",
  "opus",
  // WMA stays in the backend scanner for existing files, but is rejected for
  // uploads: browsers cannot preview it in the <audio> element.
]);

export const CHUNK_SIZE = 8 * 1024 * 1024;
export const MAX_CONCURRENT_FILES = 3;
export const MAX_UPLOAD_RETRIES = 5;
export const RETRY_BASE_DELAY_MS = 250;

export interface RawFileEntry {
  file: File;
  relpath: string;
}

export interface UploadFileEntry {
  file: File;
  relpath: string;
  size: number;
}

export interface IgnoredFile {
  relpath: string;
  size: number;
}

export interface PreparedSelection {
  accepted: UploadFileEntry[];
  ignored: IgnoredFile[];
}

export interface ChunkRange {
  offset: number;
  length: number;
}

export interface UploadChunkBody {
  ok?: boolean;
  error?: string;
  code?: string;
  received?: number;
  complete?: boolean;
  status?: string;
  sha256?: string;
}

/** Structured failure from the upload API (prose message + machine code). */
export class UploadError extends Error {
  readonly status: number;
  readonly code: string | null;

  constructor(
    message: string,
    opts: { status?: number; code?: string | null } = {},
  ) {
    super(message);
    this.name = "UploadError";
    this.status = opts.status ?? 0;
    this.code = opts.code ?? null;
  }
}

export interface UploadQuota {
  library_id?: string;
  used_bytes: number;
  quota_bytes: number;
  remaining_bytes: number;
  max_file_bytes?: number;
}

export interface UploadStartBody {
  ok: boolean;
  library_id?: string;
  upload_id: string;
  accepted: Array<{ relpath: string; size: number }>;
  skipped: Array<{ relpath: string; size: number; reason?: string }>;
  rejected: Array<{ relpath: string; reason: string }>;
}

export interface UploadSessionFile {
  relpath: string;
  size: number;
  received: number;
  status: string;
  error?: string | null;
}

export interface UploadSessionInfo {
  upload_id: string;
  library_id?: string;
  status?: string;
  last_activity?: number;
  files: UploadSessionFile[];
}

export interface UploadChunkResponse {
  status: number;
  body: UploadChunkBody;
  /** Error text for a network failure (status 0) or missing body.error. */
  error?: string;
  /** Server-requested wait for 429 responses, in milliseconds. */
  retryAfterMs?: number;
}

export interface UploadTransport {
  listOpenSessions(libraryId: string): Promise<{ ok: boolean; sessions: UploadSessionInfo[] }>;
  start(libraryId: string, files: Array<{ relpath: string; size: number }>): Promise<UploadStartBody>;
  putChunk(args: {
    uploadId: string;
    libraryId: string;
    relpath: string;
    offset: number;
    data: Blob;
  }): Promise<UploadChunkResponse>;
  finish(uploadId: string, libraryId: string): Promise<{ ok: boolean; error?: string }>;
  abort(uploadId: string, libraryId: string): Promise<{ ok: boolean; error?: string }>;
  /** Optional pre-start quota snapshot for the upload chooser warning. */
  quota?(libraryId: string): Promise<UploadQuota>;
}

/** Collapse backslashes, leading/trailing slashes and `.` segments. */
export function normalizeRelpath(raw: string): string {
  const parts = String(raw ?? "")
    .replace(/\\/g, "/")
    .split("/")
    .filter((part) => part !== "" && part !== ".");
  return parts.join("/");
}

/**
 * Strip the single top-level folder wrapper from a picked/dropped folder's
 * relative paths. Multiple roots (or a loose file with no wrapper) keep their
 * own names.
 */
export function stripSingleTopFolder(relpaths: string[]): string[] {
  const norm = relpaths.map(normalizeRelpath);
  if (!norm.length) return norm;
  const firstSegments = norm.map((path) => path.split("/")[0]);
  const sameRoot = firstSegments.every((seg) => seg === firstSegments[0]);
  const allNested = norm.every((path) => path.includes("/"));
  if (!sameRoot || !allNested) return norm;
  return norm.map((path) => path.slice(path.indexOf("/") + 1));
}

export function isAudioPath(relpath: string): boolean {
  const base = normalizeRelpath(relpath).split("/").pop() ?? "";
  const dot = base.lastIndexOf(".");
  if (dot < 0) return false;
  return AUDIO_EXTENSIONS.has(base.slice(dot + 1).toLowerCase());
}

export function prepareSelection(entries: RawFileEntry[]): PreparedSelection {
  const prepared = entries.map((entry) => ({
    file: entry.file,
    relpath: normalizeRelpath(entry.relpath || entry.file.name),
  }));
  const stripped = stripSingleTopFolder(prepared.map((entry) => entry.relpath));
  const accepted: UploadFileEntry[] = [];
  const ignored: IgnoredFile[] = [];
  for (let i = 0; i < prepared.length; i++) {
    const relpath = stripped[i];
    const entry = prepared[i];
    if (isAudioPath(relpath)) {
      accepted.push({ file: entry.file, relpath, size: entry.file.size });
    } else {
      ignored.push({ relpath, size: entry.file.size });
    }
  }
  return { accepted, ignored };
}

export function entriesFromFileList(files: File[]): RawFileEntry[] {
  return files.map((file) => ({
    file,
    relpath:
      (file as File & { webkitRelativePath?: string }).webkitRelativePath ||
      file.name,
  }));
}

/* ── Drag-and-drop folder walker ──────────────────────────── */

interface WalkEntry {
  name: string;
  isFile: boolean;
  isDirectory: boolean;
  file?: (cb: (file: File) => void, err: (err: unknown) => void) => void;
  createReader?: () => {
    readEntries: (cb: (entries: WalkEntry[]) => void, err: (err: unknown) => void) => void;
  };
}

async function walkEntry(
  entry: WalkEntry,
  prefix: string,
  out: RawFileEntry[],
): Promise<void> {
  const relpath = normalizeRelpath(prefix ? `${prefix}/${entry.name}` : entry.name);
  if (entry.isFile && entry.file) {
    const file = await new Promise<File>((resolve, reject) =>
      entry.file!(resolve, reject),
    );
    out.push({ file, relpath });
    return;
  }
  if (entry.isDirectory && entry.createReader) {
    const reader = entry.createReader();
    // readEntries returns one batch per call (Chrome caps it at 100); loop
    // until it yields an empty batch.
    while (true) {
      const batch = await new Promise<WalkEntry[]>((resolve, reject) =>
        reader.readEntries(resolve, reject),
      );
      if (!batch || batch.length === 0) break;
      for (const child of batch) await walkEntry(child, relpath, out);
    }
  }
}

/** Recursively collect files from dropped folders/files (webkit entries). */
export async function collectDroppedFiles(dt: DataTransfer): Promise<RawFileEntry[]> {
  const out: RawFileEntry[] = [];
  const items = Array.from(dt.items ?? []);
  for (const item of items) {
    if (item.kind && item.kind !== "file") continue;
    const getEntry = (item as DataTransferItem & {
      webkitGetAsEntry?: () => WalkEntry | null;
    }).webkitGetAsEntry;
    const entry = typeof getEntry === "function" ? getEntry.call(item) : null;
    if (entry) {
      await walkEntry(entry, "", out);
      continue;
    }
    const file = typeof item.getAsFile === "function" ? item.getAsFile() : null;
    if (file) out.push({ file, relpath: file.name });
  }
  if (!out.length && dt.files?.length) {
    for (const file of Array.from(dt.files)) {
      out.push({ file, relpath: file.webkitRelativePath || file.name });
    }
  }
  return out;
}

/* ── Chunk planning / backoff / matching ──────────────────── */

export function planChunks(
  size: number,
  offset = 0,
  chunkSize = CHUNK_SIZE,
): ChunkRange[] {
  const start = Math.max(0, Math.min(offset, size));
  if (size === 0) return offset === 0 ? [{ offset: 0, length: 0 }] : [];
  if (start >= size) return [];
  const ranges: ChunkRange[] = [];
  for (let pos = start; pos < size; pos += chunkSize) {
    ranges.push({ offset: pos, length: Math.min(chunkSize, size - pos) });
  }
  return ranges;
}

export function backoffDelay(
  attempt: number,
  baseMs = RETRY_BASE_DELAY_MS,
): number {
  return baseMs * 2 ** Math.max(0, attempt);
}

export interface ResumableMatch {
  uploadId: string;
  session: UploadSessionInfo;
  files: Map<string, { received: number; status: string }>;
}

/**
 * Match the selected files against the latest open upload session. Only files
 * present in that session with the same size are resumable; the rest start a
 * new session.
 */
export function matchLatestOpenSession(
  files: Array<{ relpath: string; size: number }>,
  sessions: UploadSessionInfo[],
): ResumableMatch | null {
  const open = (sessions ?? []).filter(
    (session) => !session.status || session.status === "open",
  );
  if (!open.length) return null;
  const latest = [...open].sort(
    (a, b) => (b.last_activity ?? 0) - (a.last_activity ?? 0),
  )[0];
  const byPath = new Map(latest.files.map((file) => [file.relpath, file]));
  const matched = new Map<string, { received: number; status: string }>();
  for (const file of files) {
    const entry = byPath.get(file.relpath);
    if (!entry || entry.size !== file.size) continue;
    if (entry.status !== "uploading" && entry.status !== "committed") continue;
    matched.set(file.relpath, {
      received: entry.status === "committed" ? entry.size : entry.received,
      status: entry.status,
    });
  }
  if (!matched.size) return null;
  return { uploadId: latest.upload_id, session: latest, files: matched };
}

/* ── Upload job ───────────────────────────────────────────── */

export type UploadFileStatus =
  | "queued"
  | "uploading"
  | "done"
  | "skipped"
  | "rejected"
  | "failed"
  | "cancelled";

export type UploadJobState =
  | "idle"
  | "uploading"
  | "paused"
  | "completed"
  | "failed"
  | "cancelled";

export interface UploadFileSnapshot {
  relpath: string;
  size: number;
  received: number;
  status: UploadFileStatus;
  error?: string;
}

/** One failed-track row from ``GET /api/analysis/problems``. */
export interface IngestProblemRow {
  path: string;
  kinds: string[];
  errors: string[];
}

export interface UploadIngestFailure {
  relpath: string;
  error: string;
}

/**
 * Correlate committed upload relpaths with failed ingest/transcode jobs.
 * Job keys are virtual paths (root id + relpath), so match either the exact
 * path or the path with its leading root-id segment stripped.
 */
export function ingestFailuresForRelpaths(
  relpaths: Iterable<string>,
  problems: IngestProblemRow[],
): UploadIngestFailure[] {
  const wanted = new Set(relpaths);
  if (!wanted.size) return [];
  const failed = new Map<string, string>();
  for (const problem of problems) {
    if (!problem.kinds?.includes("ingest")) continue;
    const path = problem.path ?? "";
    const slash = path.indexOf("/");
    const candidates = slash > 0 ? [path, path.slice(slash + 1)] : [path];
    const relpath = candidates.find((c) => wanted.has(c));
    if (!relpath || failed.has(relpath)) continue;
    failed.set(relpath, problem.errors?.[0] || "Import failed");
  }
  return [...wanted]
    .filter((relpath) => failed.has(relpath))
    .map((relpath) => ({ relpath, error: failed.get(relpath)! }));
}

export interface UploadSnapshot {
  libraryId: string;
  state: UploadJobState;
  files: UploadFileSnapshot[];
  totalBytes: number;
  uploadedBytes: number;
  overallFraction: number;
  importedCount: number;
  skippedCount: number;
  failedCount: number;
  rejectedCount: number;
  sessionsFinished: number;
  resumedCount: number;
  /** A 401/403 paused the run; the coordinator should open the login dialog. */
  authRequired: boolean;
}

export interface UploadJobOptions {
  libraryId: string;
  files: UploadFileEntry[];
  transport: UploadTransport;
  chunkSize?: number;
  concurrency?: number;
  maxRetries?: number;
  retryBaseDelayMs?: number;
  sleep?: (ms: number) => Promise<void>;
  onUpdate?: (snapshot: UploadSnapshot) => void;
  onAuthRequired?: () => void;
}

interface UploadTask {
  file: File;
  relpath: string;
  size: number;
  received: number;
  status: UploadFileStatus;
  uploadId: string | null;
  error?: string;
}

const defaultSleep = (ms: number): Promise<void> =>
  new Promise((resolve) => setTimeout(resolve, ms));

export class UploadJob {
  private readonly _libraryId: string;
  private readonly _transport: UploadTransport;
  private readonly _chunkSize: number;
  private readonly _concurrency: number;
  private readonly _maxRetries: number;
  private readonly _retryBaseDelayMs: number;
  private readonly _sleep: (ms: number) => Promise<void>;
  private readonly _onUpdate?: (snapshot: UploadSnapshot) => void;
  private readonly _onAuthRequired?: () => void;

  private readonly _tasks: UploadTask[];
  private readonly _touchedSessions = new Set<string>();
  private readonly _finishedSessions = new Set<string>();
  private readonly _abortedSessions = new Set<string>();
  /** Session id → relpaths still 'uploading' server-side. */
  private readonly _sessionPending = new Map<string, Set<string>>();

  private _state: UploadJobState = "idle";
  private _paused = false;
  private _cancelled = false;
  private _sessionsMatched = false;
  private _resumedCount = 0;
  private _runPromise: Promise<UploadSnapshot> | null = null;
  private _pauseWaiters: Array<() => void> = [];
  private _authRequired = false;
  private _authNotified = false;
  private _cancelSleep: (() => void) | null = null;

  constructor(opts: UploadJobOptions) {
    this._libraryId = opts.libraryId;
    this._transport = opts.transport;
    this._chunkSize = opts.chunkSize ?? CHUNK_SIZE;
    this._concurrency = opts.concurrency ?? MAX_CONCURRENT_FILES;
    this._maxRetries = opts.maxRetries ?? MAX_UPLOAD_RETRIES;
    this._retryBaseDelayMs = opts.retryBaseDelayMs ?? RETRY_BASE_DELAY_MS;
    this._sleep = opts.sleep ?? defaultSleep;
    this._onUpdate = opts.onUpdate;
    this._onAuthRequired = opts.onAuthRequired;
    this._tasks = opts.files.map((entry) => ({
      file: entry.file,
      relpath: entry.relpath,
      size: entry.size,
      received: 0,
      status: "queued",
      uploadId: null,
    }));
  }

  get snapshot(): UploadSnapshot {
    const files: UploadFileSnapshot[] = this._tasks.map((task) => ({
      relpath: task.relpath,
      size: task.size,
      received: task.received,
      status: task.status,
      ...(task.error ? { error: task.error } : {}),
    }));
    let totalBytes = 0;
    let uploadedBytes = 0;
    let importedCount = 0;
    let skippedCount = 0;
    let failedCount = 0;
    let rejectedCount = 0;
    for (const task of this._tasks) {
      totalBytes += task.size;
      if (task.status === "done") {
        importedCount++;
        uploadedBytes += task.size;
      } else if (task.status === "skipped") {
        skippedCount++;
        uploadedBytes += task.size;
      } else if (task.status === "rejected") {
        rejectedCount++;
        uploadedBytes += task.size;
      } else if (task.status === "failed") {
        failedCount++;
        uploadedBytes += Math.min(task.received, task.size);
      } else {
        uploadedBytes += Math.min(task.received, task.size);
      }
    }
    const settled = this._tasks.length > 0 && this._tasks.every((task) =>
      ["done", "skipped", "rejected"].includes(task.status),
    );
    const overallFraction =
      totalBytes > 0
        ? Math.max(0, Math.min(1, uploadedBytes / totalBytes))
        : settled || this._state === "completed"
          ? 1
          : 0;
    return {
      libraryId: this._libraryId,
      state: this._state,
      files,
      totalBytes,
      uploadedBytes,
      overallFraction,
      importedCount,
      skippedCount,
      failedCount,
      rejectedCount,
      sessionsFinished: this._finishedSessions.size,
      resumedCount: this._resumedCount,
      authRequired: this._authRequired,
    };
  }

  private _emit(): void {
    this._onUpdate?.(this.snapshot);
  }

  start(): Promise<UploadSnapshot> {
    if (this._runPromise) return this._runPromise;
    if (this._state === "completed" || this._state === "cancelled") {
      return Promise.resolve(this.snapshot);
    }
    this._runPromise = this._doRun().finally(() => {
      this._runPromise = null;
    });
    return this._runPromise;
  }

  pause(): void {
    if (this._state !== "uploading" && this._state !== "paused") return;
    this._paused = true;
    this._state = "paused";
    this._emit();
  }

  resume(): Promise<UploadSnapshot> {
    if (!this._paused && this._state !== "paused") {
      return this._runPromise ?? Promise.resolve(this.snapshot);
    }
    this._paused = false;
    this._state = "uploading";
    this._emit();
    this._wakePaused();
    return this._runPromise ?? this.start();
  }

  async cancel(): Promise<UploadSnapshot> {
    if (this._state === "cancelled") return this.snapshot;
    this._cancelled = true;
    this._paused = false;
    this._wakePaused();
    this._cancelSleep?.();
    if (this._runPromise) {
      try {
        await this._runPromise;
      } catch {
        /* the run settles as cancelled */
      }
    }
    await this._abortTouchedSessions();
    this._state = "cancelled";
    this._emit();
    return this.snapshot;
  }

  /** Reset failed tasks and run them again (optionally only one relpath). */
  retryFailed(relpath?: string): Promise<UploadSnapshot> {
    if (this._runPromise) {
      // Let the current pass settle first (e.g. a mid-run 401), then retry.
      const run = this._runPromise;
      return run.then(
        () => this.retryFailed(relpath),
        () => this.retryFailed(relpath),
      );
    }
    let changed = false;
    let needsSession = false;
    for (const task of this._tasks) {
      if (relpath && task.relpath !== relpath) continue;
      if (task.status !== "failed") continue;
      task.error = undefined;
      if (!task.uploadId) needsSession = true;
      task.status = task.uploadId ? "uploading" : "queued";
      changed = true;
    }
    if (!changed) return Promise.resolve(this.snapshot);
    // Retrying while paused is an explicit "keep going" action, not a phantom
    // upload: clear the pause flag so the workers actually run.
    this._paused = false;
    this._cancelled = false;
    this._authRequired = false;
    this._authNotified = false;
    this._state = "uploading";
    if (needsSession) this._sessionsMatched = false;
    this._wakePaused();
    this._emit();
    return this.start();
  }

  private _wakePaused(): void {
    const waiters = this._pauseWaiters;
    this._pauseWaiters = [];
    for (const resolve of waiters) resolve();
  }

  private _waitIfPaused(): Promise<void> {
    if (!this._paused || this._cancelled) return Promise.resolve();
    return new Promise((resolve) => this._pauseWaiters.push(resolve));
  }

  private async _doRun(): Promise<UploadSnapshot> {
    if (this._cancelled) return this.snapshot;
    this._state = "uploading";
    this._emit();

    await this._prepare();
    if (this._cancelled) {
      return this._finishCancelled();
    }

    await this._runWorkers();
    if (this._cancelled) return this._finishCancelled();

    await this._finishEligibleSessions();
    const hasFailed = this._tasks.some((task) => task.status === "failed");
    const hasCancelled = this._tasks.some((task) => task.status === "cancelled");
    if (hasCancelled) this._state = "cancelled";
    else this._state = hasFailed ? "failed" : "completed";
    this._emit();
    return this.snapshot;
  }

  private async _finishCancelled(): Promise<UploadSnapshot> {
    for (const task of this._tasks) {
      if (task.status === "queued" || task.status === "uploading") {
        task.status = "cancelled";
      }
    }
    await this._abortTouchedSessions();
    this._state = "cancelled";
    this._emit();
    return this.snapshot;
  }

  private async _prepare(): Promise<void> {
    // 1. Match queued files against the latest open session (once per job).
    if (!this._sessionsMatched) {
      this._sessionsMatched = true;
      let sessions: UploadSessionInfo[] = [];
      try {
        const res = await this._transport.listOpenSessions(this._libraryId);
        sessions = res?.sessions ?? [];
      } catch {
        sessions = [];
      }
      const match = matchLatestOpenSession(
        this._tasks
          .filter((task) => task.status === "queued")
          .map((task) => ({ relpath: task.relpath, size: task.size })),
        sessions,
      );
      if (match) {
        this._touchedSessions.add(match.uploadId);
        // Only files matched by this selection count towards finishing the
        // session; unmatched pending files belong to a later resume.
        const pending = new Set<string>();
        for (const [relpath, entry] of match.files) {
          if (entry.status === "uploading") pending.add(relpath);
        }
        this._sessionPending.set(match.uploadId, pending);
        for (const task of this._tasks) {
          if (task.status !== "queued") continue;
          const entry = match.files.get(task.relpath);
          if (!entry) continue;
          task.uploadId = match.uploadId;
          if (entry.status === "committed") {
            task.received = task.size;
            task.status = "done";
            pending.delete(task.relpath);
          } else {
            task.received = Math.max(0, Math.min(entry.received, task.size));
            task.status = "uploading";
            this._resumedCount++;
          }
        }
        this._emit();
      }
    }

    // 2. Start a new session for anything still queued.
    const queued = this._tasks.filter((task) => task.status === "queued");
    if (!queued.length) return;
    let response: UploadStartBody;
    try {
      response = await this._transport.start(
        this._libraryId,
        queued.map((task) => ({ relpath: task.relpath, size: task.size })),
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const code = err instanceof UploadError ? err.code : null;
      for (const task of queued) {
        task.status = "failed";
        task.error = message || "Upload could not start";
      }
      if (code === "login_required" || /login required/i.test(message)) {
        this._authRequired = true;
        if (!this._authNotified) {
          this._authNotified = true;
          this._onAuthRequired?.();
        }
      }
      this._state = "failed";
      this._emit();
      return;
    }
    const uploadId = response.upload_id;
    this._touchedSessions.add(uploadId);
    const pending = new Set<string>();
    for (const accepted of response.accepted ?? []) pending.add(accepted.relpath);
    this._sessionPending.set(uploadId, pending);

    const byPath = new Map(queued.map((task) => [task.relpath, task]));
    for (const accepted of response.accepted ?? []) {
      const task = byPath.get(accepted.relpath);
      if (!task) continue;
      task.uploadId = uploadId;
      task.received = 0;
      task.status = "uploading";
    }
    for (const skipped of response.skipped ?? []) {
      const task = byPath.get(skipped.relpath);
      if (!task) continue;
      task.uploadId = uploadId;
      task.received = task.size;
      task.status = "skipped";
      task.error = skipped.reason || "Identical file already present";
      pending.delete(skipped.relpath);
    }
    for (const rejected of response.rejected ?? []) {
      const task = byPath.get(rejected.relpath);
      if (!task) continue;
      task.status = "rejected";
      task.error = rejected.reason || "Rejected";
      pending.delete(task.relpath);
    }
    // Any queued task the server did not mention must not hang the job.
    for (const task of queued) {
      if (task.status === "queued") {
        task.status = "rejected";
        task.error = "No upload slot accepted for this file";
      }
    }
    this._emit();
  }

  private async _runWorkers(): Promise<void> {
    const queue = this._tasks.filter((task) => task.status === "uploading");
    const workers = Math.max(1, Math.min(this._concurrency, queue.length));
    const worker = async (): Promise<void> => {
      while (true) {
        if (this._cancelled) return;
        await this._waitIfPaused();
        if (this._cancelled) return;
        const task = queue.shift();
        if (!task) return;
        await this._uploadTask(task);
      }
    };
    await Promise.all(Array.from({ length: workers }, () => worker()));
  }

  private _taskDone(task: UploadTask, status: "done" | "skipped"): void {
    task.status = status;
    task.received = task.size;
    task.error = undefined;
    if (task.uploadId) {
      const pending = this._sessionPending.get(task.uploadId);
      if (pending) pending.delete(task.relpath);
    }
    this._emit();
  }

  private async _uploadTask(task: UploadTask): Promise<void> {
    if (!task.uploadId) {
      task.status = "failed";
      task.error = "Missing upload session";
      this._emit();
      return;
    }
    const uploadId = task.uploadId;
    let offset = task.received;
    let conflicts = 0;

    outer: while (!this._cancelled) {
      await this._waitIfPaused();
      if (this._cancelled) break;
      const chunks = planChunks(task.size, offset, this._chunkSize);
      if (!chunks.length) {
        this._taskDone(task, "done");
        return;
      }
      const range = chunks[0];
      const chunk = task.file.slice(range.offset, range.offset + range.length);

      let retries = 0;
      while (true) {
        if (this._cancelled) break outer;
        await this._waitIfPaused();
        if (this._cancelled) break outer;

        let res: UploadChunkResponse;
        try {
          res = await this._transport.putChunk({
            uploadId,
            libraryId: this._libraryId,
            relpath: task.relpath,
            offset: range.offset,
            data: chunk,
          });
        } catch (err) {
          res = {
            status: 0,
            body: {},
            error: err instanceof Error ? err.message : String(err),
          };
        }

        if (res.status === 409) {
          const received = Number(res.body?.received);
          if (!Number.isFinite(received)) {
            task.status = "failed";
            task.error = res.body?.error || "Upload conflict — could not resume";
            this._emit();
            return;
          }
          const next = Math.max(0, Math.min(received, task.size));
          if (next === offset) {
            // No forward progress: bound the retry loop instead of spinning.
            conflicts++;
            if (conflicts > this._maxRetries) {
              task.status = "failed";
              task.error = "Upload kept conflicting — try again";
              this._emit();
              return;
            }
            await this._sleepOrCancel(
              backoffDelay(conflicts - 1, this._retryBaseDelayMs),
            );
          } else {
            conflicts = 0;
            offset = next;
            task.received = offset;
            task.error = undefined;
            this._emit();
          }
          continue outer;
        }

        if (res.status === 401 || res.status === 403) {
          task.status = "failed";
          task.error =
            res.body?.error ||
            (res.status === 401 ? "Login required" : "Not allowed");
          this._authRequired = true;
          if (!this._authNotified) {
            this._authNotified = true;
            this._onAuthRequired?.();
          }
          this._emit();
          return;
        }

        if (res.status === 404) {
          // Session expired or was aborted server-side. Drop the dead id so a
          // later retry starts a fresh session instead of hammering a 404.
          task.uploadId = null;
          this._sessionsMatched = false;
          task.status = "failed";
          task.error =
            res.body?.error || "Upload session expired — retry to resume";
          this._emit();
          return;
        }

        if (res.status >= 200 && res.status < 300 && res.body?.ok !== false) {
          const body = res.body ?? {};
          const newOffset =
            typeof body.received === "number"
              ? Math.max(range.offset, Math.min(body.received, task.size))
              : Math.min(task.size, range.offset + range.length);
          task.received = Math.min(task.size, newOffset);
          offset = task.received;
          task.error = undefined;
          if (
            body.complete ||
            body.status === "committed" ||
            (task.size > 0 && offset >= task.size)
          ) {
            this._taskDone(task, "done");
            return;
          }
          if (range.length > 0 && offset <= range.offset) {
            task.status = "failed";
            task.error = "Upload made no progress";
            this._emit();
            return;
          }
          this._emit();
          continue outer;
        }

        const retryable = res.status === 0 || res.status === 429 || res.status >= 500;
        if (retryable && retries < this._maxRetries) {
          const retryAfter = res.status === 429 ? res.retryAfterMs : undefined;
          const delay =
            retryAfter != null && Number.isFinite(retryAfter)
              ? Math.min(60_000, Math.max(0, retryAfter))
              : backoffDelay(retries, this._retryBaseDelayMs);
          retries++;
          await this._sleepOrCancel(delay);
          continue;
        }
        task.status = "failed";
        task.error =
          res.body?.error ||
          res.error ||
          `Upload failed (${res.status || "network"})`;
        this._emit();
        return;
      }
    }
    if (this._cancelled) {
      if (task.status === "uploading") task.status = "cancelled";
      this._emit();
    }
  }

  /** Sleep that cancels promptly instead of freezing the Cancel action. */
  private _sleepOrCancel(ms: number): Promise<void> {
    if (this._cancelled) return Promise.resolve();
    return new Promise((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        this._cancelSleep = null;
        resolve();
      };
      this._cancelSleep = finish;
      void this._sleep(ms).then(finish, finish);
    });
  }

  private async _finishEligibleSessions(): Promise<void> {
    for (const [sessionId, pending] of this._sessionPending) {
      if (pending.size > 0) continue;
      if (this._finishedSessions.has(sessionId)) continue;
      try {
        const res = await this._transport.finish(sessionId, this._libraryId);
        if (res?.ok !== false) this._finishedSessions.add(sessionId);
      } catch {
        /* leave open so a later resume can finish it */
      }
    }
  }

  private async _abortTouchedSessions(): Promise<void> {
    for (const sessionId of this._touchedSessions) {
      if (this._finishedSessions.has(sessionId)) continue;
      if (this._abortedSessions.has(sessionId)) continue;
      this._abortedSessions.add(sessionId);
      try {
        await this._transport.abort(sessionId, this._libraryId);
      } catch {
        /* abort is best-effort; the server GCs stale sessions */
      }
    }
  }
}

/* ── Default HTTP transport ───────────────────────────────── */

async function parseJsonSafe(res: Response): Promise<Record<string, unknown>> {
  try {
    return (await res.json()) as Record<string, unknown>;
  } catch {
    return {};
  }
}

function uploadFailure(
  res: Response,
  body: Record<string, unknown>,
  fallback: string,
): UploadError {
  return new UploadError(
    typeof body.error === "string" && body.error ? body.error : fallback,
    {
      status: res.status,
      code: typeof body.code === "string" ? body.code : null,
    },
  );
}

export function createFetchUploadTransport(): UploadTransport {
  const uploadUrl = (
    uploadId: string,
    suffix: string,
    libraryId: string,
    relpath?: string,
  ): string => {
    const params = new URLSearchParams();
    if (relpath != null) params.set("relpath", relpath);
    params.set("library", libraryId);
    return withLibraryParam(
      `/api/library/upload/${encodeURIComponent(uploadId)}${suffix}?${params.toString()}`,
    );
  };

  return {
    async listOpenSessions(libraryId: string) {
      const params = new URLSearchParams({ library: libraryId });
      const res = await fetch(withLibraryParam(`/api/library/uploads?${params}`));
      const body = await parseJsonSafe(res);
      if (!res.ok || body.ok === false) {
        throw uploadFailure(res, body, "Could not list uploads");
      }
      return body as unknown as { ok: boolean; sessions: UploadSessionInfo[] };
    },
    async start(libraryId, files) {
      const res = await fetch(withLibraryParam("/api/library/upload/start"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ library: libraryId, files }),
      });
      const body = await parseJsonSafe(res);
      if (!res.ok || body.ok === false) {
        throw uploadFailure(res, body, `Upload could not start (${res.status})`);
      }
      return body as unknown as UploadStartBody;
    },
    async quota(libraryId) {
      const params = new URLSearchParams({ library: libraryId });
      const res = await fetch(
        withLibraryParam(
          `/api/library/${encodeURIComponent(libraryId)}/quota?${params}`,
        ),
      );
      const body = await parseJsonSafe(res);
      if (!res.ok || body.ok === false) {
        throw uploadFailure(res, body, `Could not load quota (${res.status})`);
      }
      return body as unknown as UploadQuota;
    },
    async putChunk({ uploadId, libraryId, relpath, offset, data }) {
      const res = await fetch(uploadUrl(uploadId, "/file", libraryId, relpath), {
        method: "PUT",
        headers: { "X-Upload-Offset": String(offset) },
        body: data,
      });
      const body = await parseJsonSafe(res);
      const retryAfter = Number(res.headers.get("Retry-After"));
      return {
        status: res.status,
        body: body as UploadChunkBody,
        ...(typeof body.error === "string" ? { error: body.error } : {}),
        ...(Number.isFinite(retryAfter) && retryAfter > 0
          ? { retryAfterMs: retryAfter * 1000 }
          : {}),
      };
    },
    async finish(uploadId, libraryId) {
      const res = await fetch(uploadUrl(uploadId, "/finish", libraryId), {
        method: "POST",
      });
      const body = await parseJsonSafe(res);
      if (!res.ok || body.ok === false) {
        throw uploadFailure(res, body, `Upload finish failed (${res.status})`);
      }
      return body as unknown as { ok: boolean };
    },
    async abort(uploadId, libraryId) {
      const res = await fetch(uploadUrl(uploadId, "/abort", libraryId), {
        method: "POST",
      });
      const body = await parseJsonSafe(res);
      if (!res.ok || body.ok === false) {
        throw uploadFailure(res, body, `Upload abort failed (${res.status})`);
      }
      return body as unknown as { ok: boolean };
    },
  };
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const exp = Math.min(
    units.length - 1,
    Math.floor(Math.log(bytes) / Math.log(1024)),
  );
  const value = bytes / 1024 ** exp;
  const digits = exp === 0 ? 0 : value >= 10 ? 0 : 1;
  return `${value.toFixed(digits)} ${units[exp]}`;
}

/** Project a full upload snapshot to the slim status-bar/status-panel view. */
export function toUploadProgressView(
  snapshot: UploadSnapshot,
  libraryName?: string,
): UploadProgressView {
  const failed = snapshot.files.filter((f) => f.status === "failed");
  const active = snapshot.files.find((f) => f.status === "uploading");
  const settledCount = snapshot.files.filter((f) =>
    ["done", "skipped", "rejected"].includes(f.status),
  ).length;
  const lastError =
    snapshot.authRequired
      ? "Log in to continue uploading"
      : failed.find((f) => f.error)?.error ?? failed[0]?.error;
  return {
    libraryId: snapshot.libraryId,
    ...(libraryName ? { libraryName } : {}),
    state: snapshot.state,
    filesTotal: snapshot.files.length,
    importedCount: snapshot.importedCount,
    skippedCount: snapshot.skippedCount,
    failedCount: snapshot.failedCount,
    rejectedCount: snapshot.rejectedCount,
    settledCount,
    bytesUploaded: snapshot.uploadedBytes,
    bytesTotal: snapshot.totalBytes,
    fraction: snapshot.overallFraction,
    ...(active?.relpath ? { lastRelpath: active.relpath } : {}),
    ...(lastError ? { lastError } : {}),
    ...(snapshot.authRequired ? { authRequired: true } : {}),
  };
}
