import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  ACTIVE_LIBRARY_KEY,
  getActiveLibraryId,
  loadLibrarySelection,
  pickActiveLibraryId,
  setActiveLibraryId,
  withLibraryParam,
  type LibrariesPayload,
} from "./library";
import { postJSON } from "./api";
import { SseSubscription } from "./async";

function makePayload(over: Partial<LibrariesPayload> = {}): LibrariesPayload {
  return {
    ok: true,
    libraries: [
      {
        id: "legacy",
        owner: "admin",
        name: "Legacy",
        visibility: "public",
        is_legacy: true,
        is_own: false,
        can_manage: true,
      },
      {
        id: "lib-alice",
        owner: "alice",
        name: "Alice",
        visibility: "private",
        is_legacy: false,
        is_own: true,
        can_manage: true,
      },
    ],
    default_library_id: "legacy",
    principal: { is_admin: false, user_id: 2, username: "alice" },
    ...over,
  };
}

function jsonResponse(body: unknown, ok = true): Response {
  return {
    ok,
    status: ok ? 200 : 500,
    statusText: ok ? "OK" : "Internal Server Error",
    json: () => Promise.resolve(body),
  } as Response;
}

beforeEach(() => {
  localStorage.clear();
  setActiveLibraryId(null);
});

afterEach(() => {
  setActiveLibraryId(null);
  localStorage.clear();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("withLibraryParam", () => {
  it("leaves the URL untouched when no library is active", () => {
    expect(withLibraryParam("/api/tracks?folder=House")).toBe(
      "/api/tracks?folder=House",
    );
  });

  it("appends the library query parameter to a bare path", () => {
    setActiveLibraryId("lib-alice");
    expect(withLibraryParam("/api/tracks")).toBe(
      "/api/tracks?library=lib-alice",
    );
  });

  it("preserves existing query parameters and hash fragments", () => {
    setActiveLibraryId("legacy");
    expect(withLibraryParam("/partials/folder-tree?active=House#frag")).toBe(
      "/partials/folder-tree?active=House&library=legacy#frag",
    );
  });

  it("is idempotent when a library parameter is already present", () => {
    setActiveLibraryId("lib-alice");
    const url = "/api/library/uploads?library=other";
    expect(withLibraryParam(url)).toBe(url);
    const once = withLibraryParam("/api/tracks?folder=House");
    expect(withLibraryParam(once)).toBe(once);
  });
});

describe("setActiveLibraryId", () => {
  it("stores the selection in memory and localStorage", () => {
    setActiveLibraryId("lib-alice");
    expect(getActiveLibraryId()).toBe("lib-alice");
    expect(localStorage.getItem(ACTIVE_LIBRARY_KEY)).toBe("lib-alice");
    setActiveLibraryId(null);
    expect(getActiveLibraryId()).toBeNull();
    expect(localStorage.getItem(ACTIVE_LIBRARY_KEY)).toBeNull();
  });
});

describe("pickActiveLibraryId", () => {
  it("keeps the saved selection when it is still visible", () => {
    const payload = makePayload();
    expect(pickActiveLibraryId(payload, "lib-alice")).toBe("lib-alice");
  });

  it("falls back to the server default when the saved library is gone", () => {
    const payload = makePayload({ default_library_id: "legacy" });
    expect(pickActiveLibraryId(payload, "deleted-lib")).toBe("legacy");
  });
});

describe("loadLibrarySelection", () => {
  it("fetches /api/libraries and applies the saved selection", async () => {
    localStorage.setItem(ACTIVE_LIBRARY_KEY, "lib-alice");
    const fetchSpy = vi.fn(() => Promise.resolve(jsonResponse(makePayload())));
    vi.stubGlobal("fetch", fetchSpy);
    const payload = await loadLibrarySelection();
    expect(fetchSpy).toHaveBeenCalledWith("/api/libraries");
    expect(payload.default_library_id).toBe("legacy");
    expect(getActiveLibraryId()).toBe("lib-alice");
  });

  it("uses default_library_id when the saved selection is not visible", async () => {
    localStorage.setItem(ACTIVE_LIBRARY_KEY, "nope");
    vi.stubGlobal(
      "fetch",
      vi.fn(() => Promise.resolve(jsonResponse(makePayload()))),
    );
    await loadLibrarySelection();
    expect(getActiveLibraryId()).toBe("legacy");
    expect(localStorage.getItem(ACTIVE_LIBRARY_KEY)).toBe("legacy");
  });
});

describe("central HTTP/SSE scoping", () => {
  it("postJSON passes the active library on every request", async () => {
    setActiveLibraryId("lib-alice");
    const fetchSpy = vi.fn((_input: RequestInfo | URL, _init?: RequestInit) =>
      Promise.resolve(jsonResponse({ ok: true })),
    );
    vi.stubGlobal("fetch", fetchSpy);
    await postJSON("/api/folders/create?parent=House", { name: "New" });
    expect(String(fetchSpy.mock.calls[0][0])).toBe(
      "/api/folders/create?parent=House&library=lib-alice",
    );
  });

  it("SseSubscription scopes the EventSource URL", () => {
    setActiveLibraryId("lib-alice");
    class FakeEventSource {
      closed = false;
      constructor(readonly url: string) {}
      close(): void {
        this.closed = true;
      }
    }
    vi.stubGlobal("EventSource", FakeEventSource);
    const sub = new SseSubscription();
    const es = sub.open("/api/jobs/stream");
    expect(es.url).toBe("/api/jobs/stream?library=lib-alice");
    sub.close();
  });
});
