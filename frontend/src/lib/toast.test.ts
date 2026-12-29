import { afterEach, describe, expect, it, vi } from "vitest";
import { toast } from "./toast";

describe("anchored toast clamping", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    document.body.innerHTML = "";
  });

  function sizeToasts(w: number, h: number) {
    vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(w);
    vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(h);
  }

  it("clamps the translated box inside the top-left viewport margin", () => {
    vi.useFakeTimers();
    sizeToasts(100, 40);
    toast("x", "info", { x: 2, y: 2 });
    const el = document.querySelector<HTMLElement>(".toast-anchored")!;
    // translate(-50%, -100%): anchor is the bottom-centre of the box.
    expect(el.style.left).toBe(`${8 + 50}px`);
    expect(el.style.top).toBe(`${8 + 40}px`);
  });

  it("clamps the translated box inside the bottom-right viewport margin", () => {
    vi.useFakeTimers();
    sizeToasts(100, 40);
    toast("x", "error", { x: window.innerWidth - 2, y: window.innerHeight - 2 });
    const el = document.querySelector<HTMLElement>(".toast-anchored")!;
    expect(el.style.left).toBe(`${window.innerWidth - 8 - 50}px`);
    expect(el.style.top).toBe(`${window.innerHeight - 8}px`);
    expect(el.getAttribute("role")).toBe("alert");
  });
});
