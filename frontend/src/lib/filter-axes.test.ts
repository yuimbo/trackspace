import { describe, expect, it } from "vitest";
import {
  bpmAt,
  defaultFilterRange,
  filterAxisDef,
  filterAxisOptions,
  formatFilterRange,
  formatFilterValue,
  isFullFilterRange,
  keyIndicesInRange,
  keyNameAt,
  passesFilterRange,
} from "./filter-axes";

describe("filter axes", () => {
  it("offers every filterable audio-feature axis in the picker", () => {
    expect(filterAxisOptions().map((a) => a.id)).toEqual([
      "tempo",
      "key",
      "energy",
      "danceability",
    ]);
    expect(filterAxisOptions().map((a) => a.label)).toEqual([
      "Tempo",
      "Key",
      "Energy",
      "Dance",
    ]);
  });

  it("uses axis-appropriate controls and defaults", () => {
    expect(filterAxisDef("tempo")?.kind).toBe("range");
    expect(filterAxisDef("key")?.kind).toBe("circular");
    expect(filterAxisDef("mode")?.kind).toBe("categorical");
    expect(filterAxisDef("energy")?.kind).toBe("range");
    expect(filterAxisDef("danceability")?.kind).toBe("range");

    expect(defaultFilterRange("tempo")).toEqual([0.2, 0.8]);
    expect(defaultFilterRange("key")).toEqual([0.5, 0.75]);
    expect(defaultFilterRange("mode")).toEqual([1, 1]);
    expect(defaultFilterRange("energy")).toEqual([0.2, 0.8]);
  });

  it("renders effective values instead of percentages for scaled axes", () => {
    expect(bpmAt(0.2)).toBe(98);
    expect(bpmAt(0.8)).toBe(212);
    expect(formatFilterRange("tempo", [0.2, 0.8])).toBe("98–212 BPM");
    expect(formatFilterValue("tempo", 0.5)).toBe("155 BPM");
    expect(formatFilterRange("energy", [0.2, 0.8])).toBe("0.20–0.80");
    expect(formatFilterValue("danceability", 0.75)).toBe("0.75");
    expect(formatFilterRange("mode", [1, 1])).toBe("Major");
    expect(formatFilterRange("mode", [0, 0])).toBe("Minor");
    expect(formatFilterRange("mode", [0, 1])).toBe("Major + Minor");
  });

  it("maps the key circle clockwise in fifths, wrapping through 0", () => {
    expect(keyNameAt(0.5)).toBe("C");
    expect(keyNameAt(7 / 12)).toBe("G");
    expect(formatFilterRange("key", [0.5, 0.75])).toBe("C–A");
    expect(formatFilterRange("key", [11 / 12, 0])).toBe("B–F#");
    expect(keyIndicesInRange([11 / 12, 0])).toEqual([11, 0]);
    expect(formatFilterValue("key", 0)).toBe("F#");

    expect(passesFilterRange("key", [0.5, 0.75], 0.5)).toBe(true);
    expect(passesFilterRange("key", [0.5, 0.75], 7 / 12)).toBe(true);
    expect(passesFilterRange("key", [0.5, 0.75], 0)).toBe(false);
    // Wrapping arc B → F# keeps the two keys, not the C..A side.
    expect(passesFilterRange("key", [11 / 12, 0], 11 / 12)).toBe(true);
    expect(passesFilterRange("key", [11 / 12, 0], 0)).toBe(true);
    expect(passesFilterRange("key", [11 / 12, 0], 0.5)).toBe(false);
  });

  it("treats a key arc covering all 12 keys as full", () => {
    expect(isFullFilterRange([0, 1], "key")).toBe(true);
    expect(isFullFilterRange([0, 11 / 12], "key")).toBe(true);
    expect(isFullFilterRange([11 / 12, 0], "key")).toBe(false);
    expect(isFullFilterRange([1, 1], "mode")).toBe(false);
    expect(isFullFilterRange([0, 1], "mode")).toBe(true);
  });
});
