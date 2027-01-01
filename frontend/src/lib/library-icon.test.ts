import { describe, expect, it } from "vitest";
import { createLibraryIcon, libraryColor, libraryShapeIndex } from "./library-icon";

describe("library-icon", () => {
  it("derives a stable colour and shape from the library id", () => {
    expect(libraryColor("lib-alice")).toBe(libraryColor("lib-alice"));
    expect(libraryShapeIndex("lib-alice")).toBe(libraryShapeIndex("lib-alice"));
    expect(libraryColor("lib-alice")).not.toBe(libraryColor("lib-bob"));
    expect(libraryColor("lib-alice")).toMatch(/^#[0-9a-f]{6}$/);
    expect(libraryShapeIndex("lib-alice")).toBeGreaterThanOrEqual(0);
    expect(libraryShapeIndex("lib-alice")).toBeLessThan(6);
  });

  it("builds a round badge svg with a background circle and a glyph", () => {
    const icon = createLibraryIcon("lib-alice");
    expect(icon.tagName.toLowerCase()).toBe("svg");
    expect(icon.getAttribute("class")).toBe("library-icon");
    const children = Array.from(icon.children);
    expect(children).toHaveLength(2);
    expect(children[0].getAttribute("fill")).toBe(libraryColor("lib-alice"));
    expect(children[1].getAttribute("fill-opacity")).toBe("0.88");
  });

  it("adds a crown and glow for the admin library", () => {
    const icon = createLibraryIcon("legacy", { crown: true, glow: true });
    expect(icon.getAttribute("class")).toContain("library-icon--glow");
    expect(icon.querySelector(".library-icon-crown")).not.toBeNull();
  });
});
