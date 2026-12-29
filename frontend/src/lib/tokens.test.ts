import { describe, expect, it } from "vitest";
import { clearTokenCache, cssToken, tokenAlpha } from "./tokens";

describe("design tokens at runtime", () => {
  it("resolves canvas tokens from theme.css even without a stylesheet", () => {
    clearTokenCache();
    expect(cssToken("--canvas-map-bg")).toMatch(/^#[0-9a-f]{6}$/i);
    expect(cssToken("--canvas-tab-bg-active")).toMatch(/^#[0-9a-f]{6}$/i);
  });

  it("applies explicit alpha to a token colour", () => {
    expect(tokenAlpha("--canvas-dot-ring", 0.5)).toMatch(
      /^rgba\(\d+, \d+, \d+, 0\.5\)$/,
    );
  });
});
