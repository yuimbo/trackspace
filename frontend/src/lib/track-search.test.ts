import { describe, expect, it } from "vitest";
import type { Track } from "../model";
import {
  findMatchSpans,
  normalizeSearchText,
  queryTokens,
  searchTracksByMetadata,
} from "./track-search";

function track(over: Partial<Track> = {}): Track {
  return {
    path: "Artist - Title.mp3",
    filename: "Artist - Title.mp3",
    folder: "GENRES/Deep House",
    tags: {},
    artist: "Artist",
    title: "Title",
    ...over,
  };
}

describe("normalizeSearchText", () => {
  it("folds case, diacritics, punctuation and separators", () => {
    expect(normalizeSearchText("  Beyoncé — DÉJÀ_vu.mp3 ")).toBe(
      "beyonce deja vu mp3",
    );
  });

  it("transliterates lookalike characters and ligatures", () => {
    expect(normalizeSearchText("Ørsted Æther Œuvre Straße Łódź")).toBe(
      "orsted aether oeuvre strasse lodz",
    );
    expect(normalizeSearchText("ﬁre")).toBe("fire");
  });

  it("treats & as and and drops apostrophes", () => {
    expect(normalizeSearchText("Rock & Roll")).toBe("rock and roll");
    expect(normalizeSearchText("Don't Stop")).toBe("dont stop");
  });
});

describe("queryTokens", () => {
  it("splits, normalises and dedupes query substrings", () => {
    expect(queryTokens("  Daft—Punk  DAFT ")).toEqual(["daft", "punk"]);
  });
});

describe("findMatchSpans", () => {
  it("maps normalised matches back to the original text", () => {
    const text = "Beyoncé — DÉJÀ vu";
    expect(findMatchSpans(text, "beyonce")).toEqual([[0, 7]]);
    const spans = findMatchSpans(text, "deja vu");
    expect(spans.map(([s, e]) => text.slice(s, e))).toEqual([
      "DÉJÀ",
      "vu",
    ]);
  });

  it("handles ligature expansion and apostrophes", () => {
    const text = "Don't Straße";
    expect(
      findMatchSpans(text, "dont strasse").map(([s, e]) => text.slice(s, e)),
    ).toEqual(["Don't", "Straße"]);
    expect(
      findMatchSpans(text, "dont").map(([s, e]) => text.slice(s, e)),
    ).toEqual(["Don't"]);
  });

  it("returns no spans for blank queries or missing tokens", () => {
    expect(findMatchSpans("Ambient", "  ")).toEqual([]);
    expect(findMatchSpans("Ambient", "zzz")).toEqual([]);
  });
});

describe("searchTracksByMetadata", () => {
  it("matches title and artist substrings across tokens", () => {
    const tracks = [
      track({
        path: "x.mp3",
        filename: "01 - Cornflake Boy.mp3",
        title: "Cornflake Boy",
        artist: "Marbert Rocel",
      }),
      track({ path: "other.mp3", title: "Other", artist: "Nobody" }),
    ];
    const hits = searchTracksByMetadata(tracks, "rocel cornflake", 10);
    expect(hits).toHaveLength(1);
    expect(hits[0].path).toBe("x.mp3");
    expect(hits[0].score).toBeGreaterThan(0.8);
  });

  it("matches diacritic- and punctuation-insensitive queries", () => {
    const tracks = [
      track({ path: "a.mp3", title: "Beyoncé", artist: "Daft Punk" }),
      track({ path: "b.mp3", title: "Dont Stop", artist: "Ørsted" }),
    ];
    expect(searchTracksByMetadata(tracks, "beyonce", 10)[0].path).toBe("a.mp3");
    expect(searchTracksByMetadata(tracks, "dont", 10)[0].path).toBe("b.mp3");
    expect(searchTracksByMetadata(tracks, "daft", 10)[0].path).toBe("a.mp3");
  });

  it("matches folder, filename stem and tag names", () => {
    const tracks = [
      track({
        path: "p.mp3",
        title: "Untitled",
        artist: "",
        filename: "track_07_final.mp3",
        folder: "GENRES/Deep House",
        tags: { moody: 0.5 },
      }),
    ];
    expect(searchTracksByMetadata(tracks, "deep house", 10)[0].field).toBe(
      "folder",
    );
    expect(searchTracksByMetadata(tracks, "track 7", 10)).toHaveLength(1);
    expect(searchTracksByMetadata(tracks, "moody", 10)[0].field).toBe("tag");
  });

  it("requires every token, but allows them across fields", () => {
    const tracks = [
      track({ path: "a.mp3", title: "Ambient Light", artist: "Solomun" }),
      track({ path: "b.mp3", title: "Ambient Light", artist: "Other" }),
    ];
    const hits = searchTracksByMetadata(tracks, "ambient solomun", 10);
    expect(hits.map((h) => h.path)).toEqual(["a.mp3"]);
    expect(searchTracksByMetadata(tracks, "ambient missing", 10)).toEqual([]);
  });

  it("ranks whole-word title matches above folder substrings", () => {
    const tracks = [
      track({
        path: "folder.mp3",
        title: "Untitled",
        artist: "",
        folder: "GENRES/Ambient",
      }),
      track({ path: "title.mp3", title: "Ambient", artist: "" }),
    ];
    const hits = searchTracksByMetadata(tracks, "ambient", 10);
    expect(hits.map((h) => h.path)).toEqual(["title.mp3", "folder.mp3"]);
  });

  it("returns nothing for a blank query and respects the limit", () => {
    const tracks = [track({ path: "a.mp3" }), track({ path: "b.mp3" })];
    expect(searchTracksByMetadata(tracks, "   ", 10)).toEqual([]);
    expect(searchTracksByMetadata(tracks, "title", 1)).toHaveLength(1);
  });
});
