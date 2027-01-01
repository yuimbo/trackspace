// ─── Analysis pipeline summary ─────────────────────────────────
//
// The queue is the single source of truth for "what is the server doing", but its
// raw shape is per-kind counts plus, for library-wide singleton stages
// (supervise/cluster), an in-flight ``stage`` phase. Both the status bar and the
// on-canvas indicator want the same derived answer — "which stage, how far along,
// overall percent" — so the reduction lives here, pure and unit-testable.

import type {
  QueueKindStatus,
  QueueStatus,
  QueueStageStatus,
  UploadProgressView,
} from "../model";

export type { QueueStageStatus };

export interface PipelineProgress {
  active: boolean;
  /** Overall completion across every queued stage, 0..1. */
  fraction: number;
  /** Friendly name of the stage currently running, e.g. "MAEST embeddings". */
  label: string;
  /** The running stage's progress, e.g. "12 / 64" or "Leiden 3 / 6". */
  detail: string;
  /** Per-track embedding stages are still outstanding. */
  generating: boolean;
  /** Only the library-wide tail (supervision/clustering) remains. */
  tail: boolean;
  /** The running tail stage reported no step count, so the bar cannot be determinate. */
  indeterminate: boolean;
  /**
   * The only outstanding work is the speculative per-lens layout prefetch, which the
   * user did not ask for. The canvas hides it; the status bar still reports it.
   */
  background: boolean;
}

/** Friendly names for job kinds — action-oriented, unlike the server's nouns. */
const STAGE_LABELS: Record<string, string> = {
  ingest: "Importing audio",
  scan: "Scanning library",
  features: "Audio features",
  structure: "Track structure",
  maest: "MAEST embeddings",
  mert: "MERT embeddings",
  clap: "AllMusicCaps embeddings",
  supervise: "Folder supervision",
  cluster: "Clustering",
  layout: "Preparing views",
};

/** Friendly names for the phase strings the singleton handlers emit. */
const PHASE_LABELS: Record<string, string> = {
  vectors: "gathering vectors",
  gather: "gathering vectors",
  pca: "PCA",
  graph: "kNN graph",
  leiden: "Leiden",
  mining: "hard negatives",
  training: "training",
  projecting: "projecting rows",
  done: "done",
  // Layout phases (streamed as `layout_progress`, not a queued job).
  layout: "laying out",
  chart: "landmarks",
  jacobian: "Jacobian",
  // Folder colour anchor phases (streamed as `colors_progress`).
  scanning: "scanning files",
  reading: "gathering vectors",
  matrix: "weighting vectors",
};

/** Kinds that produce the per-track embeddings the map is built from. */
const GENERATING_KINDS = new Set(["features", "maest", "mert", "clap"]);

/** Library-wide singleton kinds, each one job among thousands of per-track rows. */
const TAIL_KINDS = new Set(["supervise", "cluster", "layout"]);

/** Speculative kinds the user did not request; the canvas hides their progress. */
const BACKGROUND_KINDS = new Set(["layout"]);

export function phaseLabel(phase: string): string {
  // The layout prefetch names each lens: "layout clap".
  if (phase.startsWith("layout ")) return `laying out ${phase.slice(7)}`;
  return PHASE_LABELS[phase] ?? phase;
}

/** Human text for a running stage: phase name plus counts when it has steps. */
export function stageDetail(kind: string, k: QueueKindStatus): string {
  const stage = k.stage;
  if (stage) {
    const phase = phaseLabel(stage.phase);
    return stage.total > 1 ? `${phase} ${stage.done} / ${stage.total}` : phase;
  }
  return `${k.finished} / ${k.total}`;
}

/**
 * Reduce a queue snapshot to one progress summary, or ``null`` when idle.
 *
 * The running stage is the first (pipeline order) kind with outstanding work; the
 * overall fraction is finished/total across the whole queue, so it moves steadily
 * through features → MAEST → AllMusicCaps → supervision → clustering.
 */
export function pipelineProgress(q: QueueStatus | null): PipelineProgress | null {
  if (!q || !q.active) return null;

  let label = "";
  let detail = "";
  let generating = false;
  let firstKind = "";
  for (const kind of q.order) {
    const k = q.kinds[kind];
    if (!k || k.outstanding <= 0) continue;
    if (GENERATING_KINDS.has(kind)) generating = true;
    if (!label) {
      label = STAGE_LABELS[kind] ?? k.label;
      detail = stageDetail(kind, k);
      firstKind = kind;
    }
  }
  if (!label) return null;

  // The overall fraction is finished/total across the whole queue, which a
  // library-wide singleton can never move: it is one job among thousands, so the
  // bar sits pinned near 100 % for its entire run. When the only work left is a
  // tail stage, drive the bar from that stage's own step count instead — and mark
  // it indeterminate while the stage reports no steps (gather/mining).
  const first = q.kinds[firstKind];
  const stage = first?.stage;
  let indeterminate = false;
  let fraction = q.total > 0 ? Math.min(1, q.finished / q.total) : 0;
  if (TAIL_KINDS.has(firstKind)) {
    if (stage && stage.total > 0) fraction = Math.min(1, stage.done / stage.total);
    else indeterminate = true;
  }

  return {
    active: true,
    fraction,
    label,
    detail,
    generating,
    tail: !generating,
    indeterminate,
    background: BACKGROUND_KINDS.has(firstKind) && !generating,
  };
}

/* ── Unified activity rows ─────────────────────────────────────
 *
 * One progress vocabulary for every background activity (upload, library scan,
 * analysis queue, layout, folder colours). `StatusView` renders the primary row
 * in the status bar and the whole list in the hover panel / Status popout.
 */

export type ActivityId = "upload" | "library" | "predicting" | "queue" | "layout" | "colors";
export type ActivityState = "active" | "paused" | "error" | "done" | "info";

export interface ActivityRow {
  id: ActivityId;
  label: string;
  detail: string;
  /** One-line text for the status bar (already omits empty details). */
  text: string;
  /** 0..1, or null when the stage has no measurable progress. */
  fraction: number | null;
  indeterminate: boolean;
  failed: number;
  state: ActivityState;
  background: boolean;
}

export interface ActivityInput {
  upload?: UploadProgressView | null;
  libraryLoadProgress?: { done: number; total: number } | null;
  folderPredictionsLoading?: boolean;
  queueStatus?: QueueStatus | null;
  projectionPending?: boolean;
  layoutProgress?: { phase: string; done: number; total: number } | null;
  projectionStartedAt?: number | null;
  lensLabel?: string;
  colorsProgress?: { phase: string; done: number; total: number } | null;
  now?: number;
}

export interface ActivitySummary {
  rows: ActivityRow[];
  primary: ActivityRow | null;
  /** Count of active/paused/error rows beyond the primary. */
  extraCount: number;
}

const UPLOAD_STATE_LABELS: Record<string, string> = {
  uploading: "Uploading",
  paused: "Upload paused",
  completed: "Upload complete",
  failed: "Upload failed",
  cancelled: "Upload cancelled",
};

function uploadActivity(u: UploadProgressView): ActivityRow {
  const state: ActivityState =
    u.state === "uploading"
      ? "active"
      : u.state === "paused"
        ? "paused"
        : u.state === "failed" || u.authRequired
          ? "error"
          : u.state === "completed"
            ? "done"
            : "info";
  const label = u.authRequired
    ? "Upload needs login"
    : UPLOAD_STATE_LABELS[u.state] ?? "Upload";
  const pct = Math.round((u.fraction ?? 0) * 100);
  const files = `${u.settledCount}/${u.filesTotal} file${u.filesTotal === 1 ? "" : "s"}`;
  const extras: string[] = [];
  if (u.failedCount > 0) extras.push(`${u.failedCount} failed`);
  if (u.rejectedCount > 0) extras.push(`${u.rejectedCount} rejected`);
  const detail = `${files} · ${pct}%${extras.length ? ` · ${extras.join(" · ")}` : ""}`;
  const target = u.libraryName ? ` to ${u.libraryName}` : "";
  return {
    id: "upload",
    label: `${label}${target}`,
    detail,
    text: `${label}${target} · ${detail}`,
    fraction: u.fraction,
    indeterminate: u.state === "uploading" && u.bytesTotal <= 0,
    failed: u.failedCount + u.rejectedCount,
    state,
    background: false,
  };
}

/** Reduce every background activity to an ordered, prioritised list. */
export function activityRows(input: ActivityInput): ActivitySummary {
  const rows: ActivityRow[] = [];
  const u = input.upload;
  if (u && u.state !== "idle") rows.push(uploadActivity(u));

  const lp = input.libraryLoadProgress;
  if (lp) {
    const pct = lp.total > 0 ? Math.round((100 * lp.done) / lp.total) : 0;
    const detail = `loading ${lp.done}/${lp.total}`;
    rows.push({
      id: "library",
      label: "Library scan",
      detail,
      text: `${detail} · ${pct}%`,
      fraction: lp.total > 0 ? lp.done / lp.total : null,
      indeterminate: lp.total <= 0,
      failed: 0,
      state: "active",
      background: false,
    });
  }

  if (input.folderPredictionsLoading) {
    rows.push({
      id: "predicting",
      label: "Predicting folders",
      detail: "",
      text: "Predicting folders…",
      fraction: null,
      indeterminate: true,
      failed: 0,
      state: "active",
      background: false,
    });
  }

  const prog = pipelineProgress(input.queueStatus ?? null);
  if (prog) {
    const text = prog.indeterminate
      ? `${prog.label} ${prog.detail}`
      : `${prog.label} ${prog.detail} · ${Math.round(prog.fraction * 100)}%`;
    let failed = 0;
    for (const kind of input.queueStatus?.order ?? []) {
      failed += input.queueStatus?.kinds[kind]?.failed ?? 0;
    }
    rows.push({
      id: "queue",
      label: prog.label,
      detail: prog.detail,
      text,
      fraction: prog.indeterminate ? null : prog.fraction,
      indeterminate: prog.indeterminate,
      failed,
      state: "active",
      background: prog.background,
    });
  }

  if (input.projectionPending) {
    const p = input.layoutProgress;
    const phase = p ? phaseLabel(p.phase) : "computing";
    const counts = p && p.total > 1 ? ` ${p.done} / ${p.total}` : "";
    const elapsed =
      input.projectionStartedAt != null
        ? ` · ${Math.max(0, Math.round(((input.now ?? Date.now()) - input.projectionStartedAt) / 1000))}s`
        : "";
    const lens = input.lensLabel ? ` (${input.lensLabel})` : "";
    const label = `Layout${lens}`;
    const detail = `${phase}${counts}${elapsed}`;
    rows.push({
      id: "layout",
      label,
      detail,
      text: `${label}: ${detail}`,
      fraction: p && p.total > 1 ? p.done / p.total : null,
      indeterminate: !p || p.total <= 1,
      failed: 0,
      state: "active",
      background: true,
    });
  }

  const c = input.colorsProgress;
  if (c) {
    const phase = phaseLabel(c.phase);
    const detail = `colours: ${phase}${c.total > 0 ? ` ${c.done}/${c.total}` : ""}`;
    rows.push({
      id: "colors",
      label: "Folder colours",
      detail,
      text: detail,
      fraction: c.total > 0 ? c.done / c.total : null,
      indeterminate: c.total <= 0,
      failed: 0,
      state: "active",
      background: true,
    });
  }

  const prominent = rows.filter((r) => r.state !== "done" && r.state !== "info");
  const primary =
    prominent.find((r) => !r.background) ??
    prominent[0] ??
    rows.find((r) => r.state === "error") ??
    rows[0] ??
    null;
  const activeLike = rows.filter(
    (r) => r.state === "active" || r.state === "paused" || r.state === "error",
  );
  const extraCount = Math.max(
    0,
    activeLike.filter((r) => r !== primary).length,
  );
  return { rows, primary, extraCount };
}
