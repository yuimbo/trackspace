// ─── Toasts ──────────────────────────────────────────────────
import { clamp01 } from "./util";

export interface ToastOptions {
  /** Auto-dismiss delay in ms; `0` keeps the toast until its handle is dismissed. */
  durationMs?: number;
  /** Add a close button (implies pointer-interactive notice). */
  dismissible?: boolean;
}

export interface ToastHandle {
  el: HTMLElement;
  dismiss(): void;
}

let _$toasts: HTMLElement | null = null;
export function toast(
  msg: string,
  type: "info" | "ok" | "error" | "warn" = "info",
  /** Optional viewport point to anchor the toast near (e.g. a failed drop). */
  at?: { x: number; y: number },
  opts: ToastOptions = {},
): ToastHandle {
  if (!_$toasts || !_$toasts.isConnected) {
    _$toasts = document.getElementById("toast-container");
  }
  const el = document.createElement("div");
  const sticky = opts.durationMs === 0;
  el.className = `toast toast-${type}${sticky ? " toast-sticky" : ""}`;
  const text = document.createElement("span");
  text.className = "toast-text";
  text.textContent = msg;
  el.appendChild(text);
  el.setAttribute("role", type === "error" ? "alert" : "status");
  let dismissed = false;
  const dismiss = () => {
    if (dismissed) return;
    dismissed = true;
    el.classList.add("out");
    setTimeout(() => el.remove(), 400);
  };
  if (opts.dismissible) {
    const close = document.createElement("button");
    close.type = "button";
    close.className = "toast-close";
    close.setAttribute("aria-label", "Dismiss");
    close.textContent = "×";
    close.addEventListener("pointerdown", (e) => e.stopPropagation());
    close.addEventListener("touchstart", (e) => e.stopPropagation());
    close.addEventListener("click", (e) => {
      e.stopPropagation();
      dismiss();
    });
    el.appendChild(close);
  }
  if (at) {
    // Anchor it at the point the user acted, rather than the global stack.
    el.classList.add("toast-anchored");
    document.body.appendChild(el);
    // Measure first: the anchored toast translates (-50%, -100%) around its
    // anchor point, so clamp the rendered box inside the viewport.
    const w = el.offsetWidth;
    const h = el.offsetHeight;
    const margin = 8;
    const left = Math.max(
      margin,
      Math.min(at.x - w / 2, window.innerWidth - w - margin),
    );
    const top = Math.max(
      margin,
      Math.min(at.y - h, window.innerHeight - h - margin),
    );
    el.style.left = `${left + w / 2}px`;
    el.style.top = `${top + h}px`;
  } else {
    _$toasts!.appendChild(el);
  }
  if (!sticky) setTimeout(dismiss, opts.durationMs ?? 3200);
  return { el, dismiss };
}

// ─── Loading overlay ─────────────────────────────────────────
let _lc = 0;
let _$loading: HTMLElement | null = null;

export function showLoad(): void {
  _$loading ??= document.getElementById("loading-overlay");
  _lc++;
  _$loading!.classList.remove("hidden");
}

export function hideLoad(): void {
  _$loading ??= document.getElementById("loading-overlay");
  if (--_lc <= 0) {
    _lc = 0;
    _$loading!.classList.add("hidden");
  }
}

// ─── Loading progress bar ─────────────────────────────────────
// The overlay is used by long, opaque loads (library scan, layout). The text
// alone looked stalled; a bar makes "still moving" visible even when the count is
// not yet known (indeterminate).
let _$loadBar: HTMLElement | null = null;
let _$loadBarFill: HTMLElement | null = null;

/** Show the overlay bar at *fraction* (0..1); ``null`` = indeterminate. */
export function setLoadBar(fraction: number | null): void {
  _$loadBar ??= document.getElementById("loading-bar");
  _$loadBarFill ??= document.getElementById("loading-bar-fill");
  if (!_$loadBar || !_$loadBarFill) return;
  _$loadBar.classList.remove("hidden");
  if (fraction == null || !Number.isFinite(fraction)) {
    _$loadBar.classList.add("indeterminate");
    _$loadBarFill.style.width = "";
  } else {
    _$loadBar.classList.remove("indeterminate");
    const pct = Math.round(clamp01(fraction) * 100);
    _$loadBarFill.style.width = `${pct}%`;
  }
}

/** Hide the overlay bar (a determinate load finished, or none is in flight). */
export function clearLoadBar(): void {
  _$loadBar ??= document.getElementById("loading-bar");
  if (_$loadBar) _$loadBar.classList.add("hidden");
}
