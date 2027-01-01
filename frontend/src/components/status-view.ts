import type { Model, QueueStatus } from "../model";
import { pipelineProgress, phaseLabel, stageDetail } from "../lib/pipeline";
import { escapeHtml as esc } from "../lib/util";
import { clearOnNewTimer } from "../lib/async";
import { placeAt } from "../lib/dom";

const PANEL_HIDE_MS = 140;

export class StatusView {
  $el: HTMLElement;
  private _panel: HTMLElement;
  private _hide = clearOnNewTimer();
  private _boundPosition: () => void;
  private _model!: Model;
  private _hoverAnchor: HTMLElement | null = null;
  /** Stable status segments: updated in place so SSE ticks never replace DOM. */
  private _base!: HTMLElement;
  private _segs!: Record<
    "library" | "predicting" | "queue" | "layout" | "colors",
    { sep: HTMLElement; content: HTMLElement }
  >;
  private _panelHtml = "";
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

    this.$el.addEventListener("mouseover", (e) => {
      const el = (e.target as HTMLElement).closest<HTMLElement>(
        ".status-hoverable",
      );
      if (!el || !this.$el.contains(el)) return;
      if (this._hoverAnchor === el) return;
      this._hoverAnchor = el;
      this._clearHideTimer();
      const kind = el.dataset.detailKind;
      if (kind !== "library" && kind !== "queue" && kind !== "colors") return;
      this._showPanel(el, this._panelHtmlFor(kind), kind);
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
      const el = (e.target as HTMLElement).closest<HTMLElement>(
        ".status-hoverable",
      );
      if (!el || !this.$el.contains(el)) return;
      this._clearHideTimer();
      const kind = el.dataset.detailKind;
      if (kind !== "library" && kind !== "queue" && kind !== "colors") return;
      this._hoverAnchor = el;
      this._showPanel(el, this._panelHtmlFor(kind), kind);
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
    const sep = (): HTMLElement => make("status-sep");
    const content = (
      kind: "library" | "predicting" | "queue" | "layout" | "colors",
    ): HTMLElement => {
      const el = make("status-content");
      if (kind === "library" || kind === "queue" || kind === "colors") {
        el.className = "status-hoverable";
        el.dataset.detailKind = kind;
        el.tabIndex = 0;
        el.setAttribute("aria-describedby", "status-detail-panel");
      }
      return el;
    };

    this._base = make("status-base");
    this.$el.appendChild(this._base);
    const kinds = ["library", "predicting", "queue", "layout", "colors"] as const;
    this._segs = {} as StatusView["_segs"];
    for (const kind of kinds) {
      const s = sep();
      const c = content(kind);
      s.classList.add("hidden");
      c.classList.add("hidden");
      this.$el.appendChild(s);
      this.$el.appendChild(c);
      this._segs[kind] = { sep: s, content: c };
    }
  }

  private _setSegment(
    kind: "library" | "predicting" | "queue" | "layout" | "colors",
    text: string | null,
  ): HTMLElement {
    const seg = this._segs[kind];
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
    return seg.content;
  }

  private _panelHtmlFor(kind: "library" | "queue" | "colors"): string {
    if (kind === "library") return this._libraryPanelHtml(this._model);
    if (kind === "colors") return this._colorsPanelHtml(this._model);
    return this._queuePanelHtml(this._model);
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
    const r = anchor.getBoundingClientRect();
    placeAt(this._panel, r, { side: "above", gap: 8, margin: 8 });
  }

  private _showPanel(
    anchor: HTMLElement,
    html: string,
    kind: string,
  ): void {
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
    const kind = this._panel.dataset.openKind;
    if (kind !== "library" && kind !== "queue" && kind !== "colors") return;
    const anchor = this._segs[kind]?.content ?? null;
    if (!anchor || anchor.classList.contains("hidden")) {
      this._clearHideTimer();
      this._hoverAnchor = null;
      this._panel.hidden = true;
      delete this._panel.dataset.openKind;
      window.removeEventListener("scroll", this._boundPosition, true);
      return;
    }
    // Touch only the panel body: updating while the pointer has already left
    // must not cancel the pending hide timer or re-show a closing panel.
    const html = this._panelHtmlFor(kind);
    if (html !== this._panelHtml) {
      this._panelHtml = html;
      this._panel.innerHTML = html;
      requestAnimationFrame(() => this._repositionPanel());
    }
  }

  private _libraryPanelHtml(model: Model): string {
    const p = model.libraryLoadProgress!;
    const pct =
      p.total > 0 ? Math.round((100 * p.done) / p.total) : 0;
    const last =
      p.lastPath || p.lastTitle
        ? `<div class="status-detail-kv"><span>Last file</span><span class="status-detail-mono">${esc(p.lastPath || p.lastTitle || "")}</span></div>${
            p.lastPath && p.lastTitle
              ? `<div class="status-detail-kv"><span>Title</span><span>${esc(p.lastTitle)}</span></div>`
              : ""
          }`
        : "";
    return `
<div class="status-detail-title">Library scan</div>
<div class="status-detail-kv"><span>Progress</span><span>${p.done} / ${p.total} (${pct}%)</span></div>
${last}
<div class="status-detail-note">Each track loads ID3 metadata and a Chromaprint fingerprint. SQLite caches results by path and file modification time; cache hits avoid opening the MP3.</div>`;
  }

  private _colorsPanelHtml(model: Model): string {
    const c = model.colorsProgress!;
    const detail =
      c.total > 0
        ? `${c.done} / ${c.total} (${Math.round((100 * c.done) / c.total)}%)`
        : `${c.done} found`;
    return `
<div class="status-detail-title">Folder colours</div>
<div class="status-detail-kv"><span>${esc(phaseLabel(c.phase))}</span><span>${detail}</span></div>
<div class="status-detail-note">The semantic colour anchors are gathered from the cached embeddings on a background thread, so the library load never waits on them. The folder tree is refetched when the scan and each analysis run finish.</div>`;
  }

  private _queuePanelHtml(model: Model): string {
    const q: QueueStatus | null = model.queueStatus;
    if (!q) {
      return `
<div class="status-detail-title">Analysis queue</div>
<div class="status-detail-note">No analysis queued.</div>`;
    }
    const rows: string[] = [];
    for (const kind of q.order) {
      const k = q.kinds[kind];
      if (!k || k.total === 0) continue;
      const pct = Math.round((100 * k.done) / k.total);
      const failed =
        k.failed > 0
          ? ` · <span class="status-detail-bad">${k.failed} failed</span>`
          : "";
      // Singleton stages report a named phase instead of a track count.
      const progressText = k.stage
        ? esc(stageDetail(kind, k))
        : `${k.done} / ${k.total} (${pct}%)`;
      rows.push(
        `<div class="status-detail-kv"><span>${esc(k.label)}</span><span>${progressText}${failed}</span></div>`,
      );
    }
    let newest: { path: string; at: number } | null = null;
    for (const kind of q.order) {
      const last = q.kinds[kind]?.last;
      if (!last || !last.path) continue;
      if (!newest || last.at > newest.at) {
        newest = { path: last.path, at: last.at };
      }
    }
    const lastRow = newest
      ? `<div class="status-detail-kv"><span>Last</span><span class="status-detail-mono">${esc(newest.path)}</span></div>`
      : "";
    const maestError = q.models?.maest_error
      ? `<div class="status-detail-kv"><span>MAEST</span><span class="status-detail-bad">${esc(q.models.maest_error)}</span></div>`
      : "";
    return `
<div class="status-detail-title">Analysis queue</div>
${rows.join("\n")}
${lastRow}
${maestError}
<div class="status-detail-note">Analysis work is persisted in a SQLite queue, so progress survives a restart and interrupted jobs resume automatically. Failed jobs are retried a few times before being listed.</div>`;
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

    const lp = model.libraryLoadProgress;
    this._setSegment(
      "library",
      lp ? `loading ${lp.done}/${lp.total}` : null,
    );

    this._setSegment(
      "predicting",
      model.folderPredictionsLoading ? "Predicting folders…" : null,
    );

    const prog = pipelineProgress(model.queueStatus);
    this._setSegment(
      "queue",
      prog
        ? prog.indeterminate
          ? `${prog.label} ${prog.detail}`
          : `${prog.label} ${prog.detail} · ${Math.round(prog.fraction * 100)}%`
        : null,
    );

    let layoutText: string | null = null;
    if (model.projectionPending) {
      const p = model.layoutProgress;
      const phase = p ? phaseLabel(p.phase) : "computing";
      const counts = p && p.total > 1 ? ` ${p.done} / ${p.total}` : "";
      const elapsed =
        model.projectionStartedAt != null
          ? ` · ${Math.max(0, Math.round((Date.now() - model.projectionStartedAt) / 1000))}s`
          : "";
      layoutText = `Layout (${model.lens().label}): ${phase}${counts}${elapsed}`;
    }
    this._setSegment("layout", layoutText);

    const c = model.colorsProgress;
    this._setSegment(
      "colors",
      c
        ? `colours: ${phaseLabel(c.phase)}${
            c.total > 0 ? ` ${c.done}/${c.total}` : ""
          }`
        : null,
    );

    this._refreshOpenPanel();
  }
}
