// ─── Shared DOM seams ──────────────────────────────────────
//
// The recurring DOM shapes: an element builder, a keyboard badge, a centered
// overlay dialog with one dismissal wiring, a fixed-positioned popover, and a tab
// strip. Keeping them here means "Esc closes a modal" and "the popover stays in
// the viewport" have one implementation instead of one per surface.

/** Build an element with an optional class and text. */
export function el(tag: string, className?: string, text?: string): HTMLElement {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

/**
 * Render a row count pill. With selected tracks it shows the numerator by
 * default and reveals `/total` on row hover; with none selected it shows the
 * total alone. The slash is kept out of the numerator span so only the number
 * is emphasized.
 */
export function renderSelectedTotalCount(
  node: HTMLElement,
  selected: number,
  total?: number,
): void {
  node.replaceChildren();
  // A zero total means nothing is in view for this row: render no number.
  if (total === 0) return;
  if (selected > 0) {
    node.append(el("span", "count-selected", String(selected)));
    if (total != null) {
      const den = el("span", "count-denominator");
      den.append(el("span", "count-sep", "/"), el("span", "count-total", String(total)));
      node.append(den);
    }
  } else if (total != null) {
    node.append(el("span", "count-total", String(total)));
  }
}

/**
 * Render a cluster name, splitting at the first ``" / "`` so a contrastive
 * secondary term can take a weaker font weight without changing textContent.
 */
export function renderClusterName(node: HTMLElement, name: string): void {
  node.replaceChildren();
  const idx = name.indexOf(" / ");
  if (idx < 0) {
    node.append(el("span", "cluster-name-primary", name));
    return;
  }
  node.append(
    el("span", "cluster-name-primary", name.slice(0, idx)),
    el("span", "cluster-name-secondary", name.slice(idx)),
  );
}

/** A `<kbd>` hotkey badge. */
export function createKbd(label: string, className = "hotkey"): HTMLElement {
  return el("kbd", className, label);
}

export interface ButtonOptions {
  className?: string;
  /** The single forward action (`.btn-primary`) or a destructive one (`.btn-danger`). */
  variant?: "primary" | "danger";
  title?: string;
  ariaLabel?: string;
  onClick?: (event: MouseEvent) => void;
}

/** A button using the shared design-system base + semantic variant. */
export function actionButton(
  label: string,
  opts: ButtonOptions = {},
): HTMLButtonElement {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = opts.variant ? `btn-${opts.variant}` : "";
  if (opts.className) btn.className = `${btn.className} ${opts.className}`.trim();
  btn.textContent = label;
  if (opts.title) btn.title = opts.title;
  if (opts.ariaLabel) btn.setAttribute("aria-label", opts.ariaLabel);
  if (opts.onClick) btn.addEventListener("click", opts.onClick);
  return btn;
}

/** A viewport-relative rectangle to anchor a popover against. */
export interface AnchorRect {
  left: number;
  right: number;
  top: number;
  bottom: number;
}

/**
 * Place a fixed-position element against *anchor*, clamped inside the viewport.
 *
 * ``side: "right"`` puts it to the anchor's right (folder-row actions);
 * ``side: "above"`` centres it over the anchor (the status detail panel);
 * ``side: "below"`` drops it under the anchor's left edge.
 */
export function placeAt(
  node: HTMLElement,
  anchor: AnchorRect,
  opts: {
    side?: "right" | "above" | "below";
    gap?: number;
    margin?: number;
  } = {},
): void {
  const margin = opts.margin ?? 6;
  const gap = opts.gap ?? 6;
  const w = node.offsetWidth;
  const h = node.offsetHeight;
  let left: number;
  let top: number;
  if (opts.side === "above") {
    left = anchor.left + (anchor.right - anchor.left) / 2 - w / 2;
    top = anchor.top - h - gap;
  } else if (opts.side === "below") {
    left = anchor.left;
    top = anchor.bottom + gap;
  } else {
    left = anchor.right + gap;
    top = anchor.top;
  }
  left = Math.max(margin, Math.min(left, window.innerWidth - w - margin));
  top = Math.max(margin, Math.min(top, window.innerHeight - h - margin));
  node.style.left = `${left}px`;
  node.style.top = `${top}px`;
}

/**
 * A centered overlay dialog. ``bind`` wires the backdrop click-self and a
 * document-capture Esc that stops propagation, so a modal always closes on Esc
 * and never leaks the key to the global handler (which would clear selection).
 * Dialogs marked ``aria-modal="true"`` also trap Tab inside and restore focus
 * to the element that opened them when closed.
 */
export class Modal {
  private _opener: HTMLElement | null = null;

  constructor(private readonly _id: string) {}

  get el(): HTMLElement | null {
    return document.getElementById(this._id);
  }

  isOpen(): boolean {
    const node = this.el;
    return !!node && !node.classList.contains("hidden");
  }

  private _focusable(node: HTMLElement): HTMLElement[] {
    return Array.from(
      node.querySelectorAll<HTMLElement>(
        'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), summary, [tabindex]:not([tabindex="-1"])',
      ),
    ).filter((el) => !el.hidden && el.getAttribute("aria-hidden") !== "true");
  }

  open(): void {
    const node = this.el;
    if (!node || !node.classList.contains("hidden")) return;
    const active = document.activeElement;
    this._opener =
      active instanceof HTMLElement && active !== document.body ? active : null;
    node.classList.remove("hidden");
    if (node.getAttribute("aria-modal") === "true") {
      const first = this._focusable(node)[0];
      (first ?? node).focus();
    }
  }

  close(): void {
    const node = this.el;
    if (!node || node.classList.contains("hidden")) return;
    node.classList.add("hidden");
    const opener = this._opener;
    this._opener = null;
    if (opener?.isConnected) opener.focus();
  }

  /** Wire backdrop + Esc once; *onClose* runs for either. */
  bind(onClose: () => void): void {
    const node = this.el;
    if (!node) return;
    node.addEventListener("click", (e) => {
      if (e.target === node) onClose();
    });
    document.addEventListener(
      "keydown",
      (e) => {
        if (node.classList.contains("hidden")) return;
        if (e.key === "Escape") {
          e.stopImmediatePropagation();
          onClose();
          return;
        }
        if (e.key !== "Tab" || node.getAttribute("aria-modal") !== "true") return;
        const items = this._focusable(node);
        if (!items.length) {
          e.preventDefault();
          node.focus();
          return;
        }
        const first = items[0];
        const last = items[items.length - 1];
        const active = document.activeElement;
        if (!node.contains(active)) {
          e.preventDefault();
          (e.shiftKey ? last : first).focus();
          return;
        }
        if (e.shiftKey && active === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && active === last) {
          e.preventDefault();
          first.focus();
        }
      },
      true,
    );
  }
}

export interface TabItem {
  id: string;
  label: string;
  /** Value for the dataset key (defaults to ``id``). */
  data?: string;
}

export interface TabStrip {
  el: HTMLElement;
  /** Highlight *id* and sync ``aria-selected`` across the tabs. */
  sync(id: string): void;
}

export interface TabStripOptions {
  /** Dataset key each button carries its value in (e.g. ``overlayTab``). */
  dataKey?: string;
  /** Extra class on each button, on top of the base ``tab``. */
  buttonClass?: string;
  onSelect?: (id: string) => void;
}

/**
 * Build a ``role=tablist`` strip of buttons. The base ``.tab`` class carries the
 * look; the container class scopes it (``.tt-tabs``, ``.overlay-tabs``).
 */
export function buildTabStrip(
  containerClass: string,
  items: readonly TabItem[],
  activeId: string,
  opts: TabStripOptions = {},
): TabStrip {
  const strip = el("div", containerClass);
  strip.setAttribute("role", "tablist");
  const buttons = new Map<string, HTMLButtonElement>();
  for (const item of items) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = opts.buttonClass ? `tab ${opts.buttonClass}` : "tab";
    if (opts.dataKey) btn.dataset[opts.dataKey] = item.data ?? item.id;
    btn.textContent = item.label;
    btn.setAttribute("role", "tab");
    if (opts.onSelect) btn.addEventListener("click", () => opts.onSelect!(item.id));
    strip.appendChild(btn);
    buttons.set(item.id, btn);
  }
  const sync = (id: string): void => {
    for (const [tabId, btn] of buttons) {
      const active = tabId === id;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    }
  };
  sync(activeId);
  return { el: strip, sync };
}
