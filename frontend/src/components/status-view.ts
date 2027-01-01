import type { Model } from "../model";
import { activityRows, type ActivityRow } from "../lib/pipeline";
import { escapeHtml as esc } from "../lib/util";
import { clearOnNewTimer } from "../lib/async";
import { placeAt } from "../lib/dom";

const PANEL_HIDE_MS = 140;

function activityBarHtml(row: ActivityRow): string {
  if (row.indeterminate) {
    return `<div class="progress-mini-bar indeterminate"><span></span></div>`;
  }
  if (row.fraction == null) return "";
  const pct = Math.round(Math.max(0, Math.min(1, row.fraction)) * 100);
  return `<div class="progress-mini-bar"><span style="width:${pct}%"></span></div>`;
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
    <span class="progress-row-detail">${esc(row.detail)}${failed}${stateTag}</span>
  </div>
  ${activityBarHtml(row)}
</div>`;
}

export class StatusView {
  $el: HTMLElement;
  private _panel: HTMLElement;
  private _hide = clearOnNewTimer();
  private _boundPosition: () => void;
  private _model!: Model;
  private _hoverAnchor: HTMLElement | null = null;
  /** Stable status nodes: updated in place so SSE ticks never replace the DOM. */
  private _base!: HTMLElement;
  private _activity!: { sep: HTMLElement; content: HTMLElement };
  private _panelHtml = "";
  private _overviewHtml = "";
  private _readOnlyBadge: HTMLElement | null = null;

  constructor() {
    this.$el = document.getElementById("status-text")!;
    this._readOnlyBadge = document.getElementById("readonly-indicator");
    this._panel = document.createElement("div");
    this._panel.id = "status-detail-panel";
    this._panel.className = "status-detail-panel";
    this._panel.setAttribute("role", "tooltip");
    this._panel.hidden = true;
    document.body.appendChild(this._panel);

    this._boundPosition = () => this._repositionPanel();

    this._buildSegments();

    window.addEventListener("resize", this._boundPosition);

    const anchorFrom = (e: Event): HTMLElement | null => {
      const el = (e.target as HTMLElement).closest<HTMLElement>(
        ".status-hoverable",
      );
      if (!el || !this.$el.contains(el)) return null;
      return el;
    };

    this.$el.addEventListener("mouseover", (e) => {
      const el = anchorFrom(e);
      if (!el || this._hoverAnchor === el) return;
      this._hoverAnchor = el;
      this._clearHideTimer();
      this._showPanel(el, this._panelHtmlFor(), "activity");
    });

    this.$el.addEventListener("mouseout", (e) => {
      const from = e.target as Node;
      const rel = e.relatedTarget as Node | null;
      const anchor = (from as HTMLElement).closest?.(".status-hoverable");
      if (!anchor || !this.$el.contains(anchor)) return;
      if (rel && (anchor === rel || anchor.contains(rel))) return;
      if (rel && this._panel.contains(rel)) return;
      this._hoverAnchor = null;
      this._scheduleHide();
    });

    this.$el.addEventListener("focusin", (e) => {
      const el = anchorFrom(e);
      if (!el) return;
      this._clearHideTimer();
      this._hoverAnchor = el;
      this._showPanel(el, this._panelHtmlFor(), "activity");
    });

    this.$el.addEventListener("focusout", (e) => {
      const el = (e.target as HTMLElement).closest<HTMLElement>(
        ".status-hoverable",
      );
      const rel = e.relatedTarget as Node | null;
      if (!el) return;
      if (rel && (el === rel || el.contains(rel))) return;
      if (rel && this._panel.contains(rel)) return;
      this._hoverAnchor = null;
      this._scheduleHide();
    });

    this._panel.addEventListener("mouseenter", () => this._clearHideTimer());
    this._panel.addEventListener("mouseleave", () => this._scheduleHide());

    document.addEventListener(
      "keydown",
      (e) => {
        if (e.key === "Escape" && !this._panel.hidden) {
          this._clearHideTimer();
          this._hoverAnchor = null;
          this._panel.hidden = true;
          delete this._panel.dataset.openKind;
        }
      },
      true,
    );
  }

  /** Build the status line once: every later update only edits text/visibility. */
  private _buildSegments(): void {
    this.$el.replaceChildren();
    const make = (className: string): HTMLElement => {
      const el = document.createElement("span");
      if (className) el.className = className;
      return el;
    };

    this._base = make("status-base");
    this.$el.appendChild(this._base);

    const sep = make("status-sep hidden");
    const content = make("status-content status-hoverable");
    content.dataset.detailKind = "activity";
    content.tabIndex = 0;
    content.setAttribute("aria-describedby", "status-detail-panel");
    content.classList.add("hidden");
    this.$el.appendChild(sep);
    this.$el.appendChild(content);
    this._activity = { sep, content };
  }

  private _setActivity(text: string | null): void {
    const seg = this._activity;
    const show = text !== null;
    if (seg.content.classList.contains("hidden") === show) {
      seg.content.classList.toggle("hidden", !show);
      seg.sep.classList.toggle("hidden", !show);
      seg.sep.textContent = show ? "  ·  " : "";
    }
    if (show && seg.content.textContent !== text) {
      seg.content.textContent = text;
    } else if (!show && seg.content.textContent !== "") {
      seg.content.textContent = "";
    }
  }

  private _clearHideTimer(): void {
    this._hide.cancel();
  }

  private _scheduleHide(): void {
    this._hide.set(() => {
      this._hoverAnchor = null;
      this._panel.hidden = true;
      delete this._panel.dataset.openKind;
      window.removeEventListener("scroll", this._boundPosition, true);
    }, PANEL_HIDE_MS);
  }

  private _repositionPanel(): void {
    const anchor = this._panel.dataset.anchorId
      ? document.getElementById(this._panel.dataset.anchorId)
      : null;
    if (!anchor || this._panel.hidden) return;
    placeAt(this._panel, anchor.getBoundingClientRect(), {
      side: "above",
      gap: 8,
      margin: 8,
    });
  }

  private _showPanel(anchor: HTMLElement, html: string, kind: string): void {
    this._clearHideTimer();
    const id = anchor.id || `status-hover-${kind}`;
    if (!anchor.id) anchor.id = id;
    const wasHidden = this._panel.hidden;
    const anchorChanged =
      this._panel.dataset.anchorId !== id ||
      this._panel.dataset.openKind !== kind;
    this._panel.dataset.anchorId = id;
    this._panel.dataset.openKind = kind;
    const htmlChanged = this._panelHtml !== html;
    if (htmlChanged) {
      this._panelHtml = html;
      this._panel.innerHTML = html;
    }
    this._panel.hidden = false;
    window.addEventListener("scroll", this._boundPosition, true);
    if (wasHidden || anchorChanged || htmlChanged) {
      requestAnimationFrame(() => this._repositionPanel());
    }
  }

  /** Update an open detail panel in place without rebuilding the status line. */
  private _refreshOpenPanel(): void {
    if (this._panel.hidden) return;
    const anchor = this._activity.content;
    if (anchor.classList.contains("hidden")) {
      this._clearHideTimer();
      this._hoverAnchor = null;
      this._panel.hidden = true;
      delete this._panel.dataset.openKind;
      window.removeEventListener("scroll", this._boundPosition, true);
      return;
    }
    const html = this._panelHtmlFor();
    if (html !== this._panelHtml) {
      this._panelHtml = html;
      this._panel.innerHTML = html;
      requestAnimationFrame(() => this._repositionPanel());
    }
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

  private _panelHtmlFor(): string {
    const summary = this._summary(this._model);
    if (!summary.rows.length) {
      return `
<div class="status-detail-title">Progress</div>
<div class="status-detail-note">Nothing running — the library is up to date.</div>`;
    }
    const rows = summary.rows.map(rowHtml).join("\n");
    const upload = this._model.uploadProgress;
    const uploadDetail = upload?.lastError
      ? `<div class="status-detail-kv"><span>Upload issue</span><span class="status-detail-bad">${esc(upload.lastError)}</span></div>`
      : upload?.lastRelpath
        ? `<div class="status-detail-kv"><span>Last file</span><span class="status-detail-mono">${esc(upload.lastRelpath)}</span></div>`
        : "";
    const lp = this._model.libraryLoadProgress;
    const lastLibrary =
      lp && (lp.lastPath || lp.lastTitle)
        ? `<div class="status-detail-kv"><span>Last scanned</span><span class="status-detail-mono">${esc(lp.lastPath || lp.lastTitle || "")}</span></div>`
        : "";
    return `
<div class="status-detail-title">Progress</div>
${rows}
${uploadDetail}
${lastLibrary}
<div class="status-detail-note">Uploads, library scans, analysis stages, layouts and folder colours run in the background. Open Status in the status bar for controls and details.</div>`;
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
    if (html !== this._overviewHtml) {
      this._overviewHtml = html;
      host.innerHTML = html;
    }
  }

  update(model: Model): void {
    this._model = model;

    if (this._readOnlyBadge) {
      this._readOnlyBadge.classList.toggle("hidden", !model.readOnly);
    }

    const baseText = model.selected.size
      ? `${model.selected.size} selected  ·  ${model.tracks.length} tracks`
      : `${model.tracks.length} tracks`;
    if (this._base.textContent !== baseText) this._base.textContent = baseText;

    const summary = this._summary(model);
    const primary = summary.primary;
    this._setActivity(
      primary
        ? `${primary.text}${summary.extraCount > 0 ? ` · +${summary.extraCount} more` : ""}`
        : null,
    );

    this._renderProgressOverview(model);
    this._refreshOpenPanel();
  }
}
