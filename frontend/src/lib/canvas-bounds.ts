/**
 * Screen-space rectangle of the canvas that is actually visible: the #viewport
 * box minus the fixed side panels that overlay it (library rail, sidebar, right
 * inspector, and the selection dock while it holds a panel). Floating canvas
 * chrome (tabbers, status pills, tooltips, shortcut cards) anchors to this rect
 * so panels never cover it. Returns null before layout has a positive canvas
 * size.
 */
export interface VisibleCanvasRect {
  left: number;
  top: number;
  right: number;
  bottom: number;
  width: number;
  height: number;
}

function rectOf(id: string): DOMRect | null {
  const el = document.getElementById(id);
  if (!el || el.classList.contains("hidden")) return null;
  const rect = el.getBoundingClientRect();
  return rect.width > 0 && rect.height > 0 ? rect : null;
}

export function visibleCanvasRect(
  canvas: HTMLElement | null = document.getElementById("viewport"),
): VisibleCanvasRect | null {
  if (!canvas) return null;
  const box = canvas.getBoundingClientRect();
  let left: number;
  let top: number;
  let right: number;
  let bottom: number;
  if (box.width > 0 && box.height > 0) {
    left = box.left;
    top = box.top;
    right = box.right;
    bottom = box.bottom;
  } else {
    // jsdom / pre-layout: fall back to the element's layout box.
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w <= 0 || h <= 0) return null;
    left = 0;
    top = 0;
    right = w;
    bottom = h;
  }

  for (const id of ["library-rail", "sidebar"]) {
    const r = rectOf(id);
    if (r) left = Math.max(left, Math.min(right, r.right));
  }
  const rightPanel = rectOf("right-panel");
  if (rightPanel) right = Math.min(right, Math.max(left, rightPanel.left));
  const dock = document.getElementById("selection-dock");
  if (
    dock?.querySelector(
      ".selected-folders-overlay:not(.hidden), .selection-playlist:not(.hidden)",
    )
  ) {
    const r = rectOf("selection-dock");
    if (r) right = Math.min(right, Math.max(left, r.left));
  }

  return {
    left,
    top,
    right,
    bottom,
    width: Math.max(0, right - left),
    height: Math.max(0, bottom - top),
  };
}
