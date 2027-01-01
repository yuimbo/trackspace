import type { Model } from "../model";
import { activityRows, type ActivityRow } from "../lib/pipeline";
import { escapeHtml as esc } from "../lib/util";

function activityBarHtml(row: ActivityRow): string {
  if (row.indeterminate) {
    return `<div class="progress-mini-bar indeterminate"><span></span></div>`;
  }
  if (row.fraction == null) return "";
  const pct = Math.round(Math.max(0, Math.min(1, row.fraction)) * 100);
  return `<div class="progress-mini-bar"><span style="width:${pct}%"></span></div>`;
}

function rowDetail(row: ActivityRow): string {
  let detail = row.detail;
  if ((row.id === "queue" || row.id === "library") && row.fraction != null) {
    const pct = Math.round(Math.max(0, Math.min(1, row.fraction)) * 100);
    detail += ` · ${pct}%`;
  }
  return detail;
}

function rowHtml(row: ActivityRow): string {
  const failed =
    row.failed > 0
      ? ` · <span class="status-detail-bad">${row.failed} failed</span>`
      : "";
  const stateTag =
    row.state === "paused"
      ? `<span class="progress-state paused">paused</span>`
      : row.state === "error"
        ? `<span class="progress-state error">attention</span>`
        : row.state === "done"
          ? `<span class="progress-state done">done</span>`
          : "";
  return `<div class="progress-row ${row.state}">
  <div class="progress-row-head">
    <span class="progress-row-label">${esc(row.label)}</span>
    <span class="progress-row-detail">${esc(rowDetail(row))}${failed}${stateTag}</span>
  </div>
  ${activityBarHtml(row)}
</div>`;
}

export class StatusView {
  $el: HTMLElement;
  /** Stable status node: updated in place so SSE ticks never replace the DOM. */
  private _base: HTMLElement;
  private _overviewHtml = "";
  private _readOnlyBadge: HTMLElement | null = null;

  constructor() {
    this.$el = document.getElementById("status-text")!;
    this._readOnlyBadge = document.getElementById("readonly-indicator");
    this._base = document.createElement("span");
    this._base.className = "status-base";
    this.$el.replaceChildren(this._base);
  }

  private _summary(model: Model) {
    return activityRows({
      upload: model.uploadProgress,
      libraryLoadProgress: model.libraryLoadProgress,
      folderPredictionsLoading: model.folderPredictionsLoading,
      queueStatus: model.queueStatus,
      projectionPending: model.projectionPending,
      layoutProgress: model.layoutProgress,
      projectionStartedAt: model.projectionStartedAt,
      lensLabel: model.lens?.().label,
      colorsProgress: model.colorsProgress,
    });
  }

  private _detailHtml(model: Model): string {
    const upload = model.uploadProgress;
    const uploadDetail = upload?.lastError
      ? `<div class="status-detail-kv"><span>Upload issue</span><span class="status-detail-bad">${esc(upload.lastError)}</span></div>`
      : upload?.lastRelpath
        ? `<div class="status-detail-kv"><span>Last file</span><span class="status-detail-mono">${esc(upload.lastRelpath)}</span></div>`
        : "";
    const lp = model.libraryLoadProgress;
    const lastLibrary =
      lp && (lp.lastPath || lp.lastTitle)
        ? `<div class="status-detail-kv"><span>Last scanned</span><span class="status-detail-mono">${esc(lp.lastPath || lp.lastTitle || "")}</span></div>`
        : "";
    return uploadDetail + lastLibrary;
  }

  /** Render the unified activity list inside the Status popout. */
  private _renderProgressOverview(model: Model): void {
    const host = document.getElementById("progress-overview");
    if (!host) return;
    const summary = this._summary(model);
    let html: string;
    if (!summary.rows.length) {
      html = `<div class="progress-empty">Nothing running — the library is up to date.</div>`;
    } else {
      html = summary.rows.map(rowHtml).join("\n");
    }
    const details = this._detailHtml(model);
    if (details) html += `\n<div class="progress-details">${details}</div>`;
    if (html !== this._overviewHtml) {
      this._overviewHtml = html;
      host.innerHTML = html;
    }
  }

  update(model: Model): void {
    if (this._readOnlyBadge) {
      this._readOnlyBadge.classList.toggle("hidden", !model.readOnly);
    }

    const baseText = model.selected.size
      ? `${model.selected.size} selected  ·  ${model.tracks.length} tracks`
      : `${model.tracks.length} tracks`;
    if (this._base.textContent !== baseText) this._base.textContent = baseText;

    this._renderProgressOverview(model);
  }
}
