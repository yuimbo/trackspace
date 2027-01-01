import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LibraryCoordinator } from "./library-coordinator";
import { getActiveLibraryId, setActiveLibraryId, ACTIVE_LIBRARY_KEY, type LibrariesPayload } from "../lib/library";
import type { UploadTransport } from "../lib/upload";

const SHELL_HTML = `
  <div id="toast-container"></div>
  <aside id="library-rail">
    <div id="library-rail-head">
      <span class="library-rail-title">Libraries</span>
    </div>
    <div id="library-account"></div>
    <div id="library-list" role="list"></div>
    <input id="upload-folder-input" type="file" webkitdirectory multiple hidden />
  </aside>
  <div id="library-settings-popout" class="library-settings hidden" role="dialog" aria-label="Library settings"></div>
  <div id="library-account-popout" class="library-settings library-account-popout hidden" role="dialog" aria-label="Profile"></div>
  <button id="btn-add-root" type="button">+</button>
  <div id="auth-modal" class="hidden" role="dialog" aria-modal="true" aria-labelledby="auth-modal-title">
    <div id="auth-modal-content">
      <div class="modal-head">
        <div class="auth-heading">
          <h2 id="auth-modal-title">Log in</h2>
          <p id="auth-modal-subtitle"></p>
        </div>
        <button id="auth-modal-close" data-auth-close>×</button>
      </div>
      <div class="auth-tabs">
        <button class="auth-tab active" id="auth-tab-login" data-auth-tab="login" role="tab" aria-selected="true">Log in</button>
        <button class="auth-tab" id="auth-tab-register" data-auth-tab="register" role="tab" aria-selected="false">Sign up</button>
      </div>
      <form id="auth-form">
        <div class="auth-field">
          <input id="auth-username" />
          <p id="auth-username-hint" class="auth-hint"></p>
        </div>
        <div class="auth-field">
          <div class="auth-password-wrap">
            <input id="auth-password" type="password" />
            <button id="auth-password-toggle" type="button">Show</button>
          </div>
          <p id="auth-password-hint" class="auth-hint"></p>
        </div>
        <div id="auth-confirm-row" class="auth-field hidden">
          <div class="auth-password-wrap">
            <input id="auth-confirm" type="password" />
            <button id="auth-confirm-toggle" type="button">Show</button>
          </div>
        </div>
        <p id="auth-error" class="hidden"></p>
        <button id="auth-cancel" type="button" data-auth-close>Cancel</button>
        <button id="auth-submit" type="submit" class="btn-primary">Log in</button>
      </form>
    </div>
  </div>
  <div id="admin-users-modal" class="library-modal hidden" role="dialog" aria-modal="true" aria-labelledby="admin-users-title">
    <div id="admin-users-content" class="library-modal-content">
      <div class="modal-head">
        <div>
          <h2 id="admin-users-title">Manage users</h2>
          <p id="admin-users-meta" class="modal-hint">All registered accounts</p>
        </div>
        <button id="admin-users-close" class="modal-close" type="button">×</button>
      </div>
      <div id="admin-users-error" class="auth-error hidden" role="alert"></div>
      <div id="admin-users-list"></div>
    </div>
  </div>
  <div id="upload-modal" class="hidden" role="dialog" aria-labelledby="upload-modal-title">
    <div id="upload-modal-content">
      <div class="modal-head">
        <h2 id="upload-modal-title">Upload music</h2>
        <button id="upload-modal-close" data-upload-close>×</button>
      </div>
      <div id="upload-setup">
        <p id="upload-target"></p>
        <label><input type="checkbox" id="upload-private-checkbox" /> Make private</label>
        <button id="upload-choose-btn" type="button">Choose folder…</button>
        <p id="upload-staged-summary"></p>
        <ul id="upload-staged-preview" class="hidden"></ul>
        <p id="upload-ignored" class="hidden"></p>
        <p id="upload-quota-warning" class="hidden"></p>
        <div id="upload-open-sessions" class="hidden"></div>
        <p id="upload-resume-hint" class="hidden"></p>
        <button id="upload-start-btn" type="button" disabled>Start upload</button>
        <button id="upload-setup-cancel" type="button" data-upload-close>Close</button>
      </div>
    </div>
  </div>
  <div id="analysis-popout" class="hidden">
    <div id="progress-overview"></div>
    <section id="upload-section" class="hidden">
      <div id="upload-progress">
        <p id="upload-progress-summary"></p>
        <div id="upload-overall-track" role="progressbar" aria-valuenow="0"><div id="upload-overall-bar"></div></div>
        <div id="upload-file-list"></div>
        <p id="upload-result" class="hidden"></p>
        <div>
          <button id="upload-keep-btn" type="button" class="hidden">Keep uploading</button>
          <button id="upload-pause-btn" type="button">Pause</button>
          <button id="upload-retry-btn" type="button" class="hidden">Retry failed</button>
          <button id="upload-login-btn" type="button" class="hidden">Log in to continue</button>
          <button id="upload-cancel-btn" type="button">Cancel</button>
          <button id="upload-close-btn" type="button" class="hidden">Dismiss</button>
        </div>
      </div>
    </section>
  </div>
`;

function jsonResponse(body: unknown, ok = true, status = ok ? 200 : 400): Response {
  return {
    ok,
    status,
    statusText: ok ? "OK" : "Bad Request",
    json: () => Promise.resolve(body),
  } as Response;
}

function anonymousPayload(over: Partial<LibrariesPayload> = {}): LibrariesPayload {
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
        can_manage: false,
      },
    ],
    default_library_id: "legacy",
    principal: { is_admin: false, user_id: null, username: null },
    ...over,
  };
}

function alicePayload(over: Partial<LibrariesPayload> = {}): LibrariesPayload {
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
        can_manage: false,
      },
      {
        id: "lib-alice",
        owner: "alice",
        name: "Alice's library",
        visibility: "private",
        is_legacy: false,
        is_own: true,
        can_manage: true,
      },
      {
        id: "lib-bob",
        owner: "bob",
        name: "Bob's library",
        visibility: "public",
        is_legacy: false,
        is_own: false,
        can_manage: false,
      },
    ],
    default_library_id: "lib-alice",
    principal: { is_admin: false, user_id: 2, username: "alice" },
    ...over,
  };
}

function makeTransport(over: Partial<UploadTransport> = {}) {
  const transport: UploadTransport = {
    listOpenSessions: vi.fn(async () => ({ ok: true, sessions: [] })),
    start: vi.fn(async (libraryId: string, files: Array<{ relpath: string; size: number }>) => ({
      ok: true,
      library_id: libraryId,
      upload_id: "up-1",
      accepted: files,
      skipped: [],
      rejected: [],
    })),
    putChunk: vi.fn(async (args: { offset: number; data: Blob }) => ({
      status: 200,
      body: {
        ok: true,
        received: args.offset + args.data.size,
        complete: true,
        status: "committed",
      },
    })),
    finish: vi.fn(async () => ({ ok: true })),
    abort: vi.fn(async () => ({ ok: true })),
    ...over,
  };
  return transport;
}

interface Harness {
  coord: LibraryCoordinator;
  reload: ReturnType<typeof vi.fn>;
  transport: ReturnType<typeof makeTransport>;
  fetchSpy: ReturnType<typeof vi.fn>;
  payload: LibrariesPayload;
}

function makeHarness(
  payload: LibrariesPayload,
  routes: (url: string, init?: RequestInit) => unknown = () => ({ ok: true }),
  opts: {
    active?: string;
    transport?: UploadTransport;
    onSelectLibrary?: (id: string) => Promise<void> | void;
    onUploadProgress?: (progress: unknown) => void;
    onShowProgress?: () => void;
    onRefreshTracks?: (opts?: { final?: boolean }) => Promise<void> | void;
    loadSelection?: () => Promise<LibrariesPayload>;
  } = {},
): Harness {
  document.body.innerHTML = SHELL_HTML;
  localStorage.clear();
  setActiveLibraryId(null);
  if (opts.active) localStorage.setItem(ACTIVE_LIBRARY_KEY, opts.active);
  const fetchSpy = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.startsWith("/api/libraries") && (!init || (init.method ?? "GET") === "GET")) {
      return Promise.resolve(jsonResponse(payload));
    }
    const result = routes(url, init);
    if (
      result &&
      typeof result === "object" &&
      "json" in result &&
      "status" in result
    ) {
      return Promise.resolve(result as Response);
    }
    return Promise.resolve(jsonResponse(result));
  });
  vi.stubGlobal("fetch", fetchSpy);
  const reload = vi.fn();
  const transport = (opts.transport ?? makeTransport()) as ReturnType<typeof makeTransport>;
  const coord = new LibraryCoordinator({
    reload,
    transport,
    onSelectLibrary: opts.onSelectLibrary,
    onUploadProgress: opts.onUploadProgress as never,
    onShowProgress: opts.onShowProgress,
    onRefreshTracks: opts.onRefreshTracks,
    ...(opts.loadSelection ? { loadSelection: opts.loadSelection } : {}),
  });
  coord.bind();
  return { coord, reload, transport, fetchSpy, payload };
}

const $ = <T extends HTMLElement = HTMLElement>(selector: string): T =>
  document.querySelector(selector) as T;

beforeEach(() => {
  document.body.innerHTML = SHELL_HTML;
});

afterEach(() => {
  document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
  setActiveLibraryId(null);
  localStorage.clear();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("LibraryCoordinator rail rendering", () => {
  it("shows a single login button for anonymous visitors and hides row actions", async () => {
    const { coord } = makeHarness(anonymousPayload());
    await coord.init();
    expect($("[data-rail-action='login']").textContent).toBe("Log in");
    expect(document.querySelectorAll("#library-account button")).toHaveLength(1);
    expect(document.querySelector("[data-rail-action='signup']")).toBeNull();
    expect(document.querySelector(".library-settings-btn")).toBeNull();
    expect(document.querySelector(".library-upload-btn")).toBeNull();
    expect(document.querySelector(".library-visibility-btn")).toBeNull();
  });

  it("groups by owner, highlights the active library and locks private ones", async () => {
    const { coord } = makeHarness(alicePayload(), () => ({}), { active: "lib-alice" });
    await coord.init();
    const groups = Array.from(document.querySelectorAll<HTMLElement>(".library-group-label")).map(
      (el) => el.textContent,
    );
    expect(groups).toEqual(["alice", "bob"]);
    const legacyRow = $<HTMLElement>(".library-row[data-library-id='legacy']");
    expect(legacyRow.querySelector(".library-icon--glow")).not.toBeNull();
    expect(legacyRow.querySelector(".library-icon-crown")).not.toBeNull();
    const aliceRow = $<HTMLElement>(".library-row[data-library-id='lib-alice']");
    expect(aliceRow.classList.contains("active")).toBe(true);
    expect(aliceRow.classList.contains("private")).toBe(true);
    expect(aliceRow.querySelector(".library-lock")).not.toBeNull();
    expect(aliceRow.querySelector(".library-icon")).not.toBeNull();
    expect(aliceRow.querySelector(".library-row-name")?.textContent).toBe("Alice's library");
    expect(aliceRow.querySelector(".library-settings-btn")).not.toBeNull();
    expect(aliceRow.querySelector(".library-upload-btn")).toBeNull();
    expect(
      $<HTMLElement>(".library-row[data-library-id='legacy']").querySelector(".library-settings-btn"),
    ).toBeNull();
    expect(
      $<HTMLElement>(".library-row[data-library-id='lib-bob']").querySelector(".library-settings-btn"),
    ).toBeNull();
    // Settings live in the popout opened from the gear button.
    $<HTMLElement>(".library-row[data-library-id='lib-alice'] .library-settings-btn").click();
    expect($("#library-settings-popout").classList.contains("hidden")).toBe(false);
    expect($("#library-settings-popout .library-upload-btn")?.textContent).toBe("Upload music…");
    expect(
      $<HTMLInputElement>("#library-settings-popout .library-visibility-btn")?.checked,
    ).toBe(true);
    expect($("#library-account").textContent).toContain("alice");
    expect($("[data-rail-action='logout']")).toBeNull();
    $("[data-rail-action='profile']").click();
    expect($("#library-account-popout").classList.contains("hidden")).toBe(false);
    expect($("#library-account-popout [data-rail-action='logout']").textContent).toBe("Log out");
  });

  it("opens the settings popout and renames a library", async () => {
    const { coord, fetchSpy } = makeHarness(alicePayload(), (url, init) => {
      if (url.includes("/rename") && init?.method === "POST") {
        return { ok: true, library_id: "lib-alice", name: "Party mixes" };
      }
      return { ok: true };
    }, { active: "lib-alice" });
    await coord.init();
    $<HTMLElement>(".library-row[data-library-id='lib-alice'] .library-settings-btn").click();
    const input = $<HTMLInputElement>("#library-settings-name-input");
    expect(input.value).toBe("Alice's library");
    input.value = "  Party mixes  ";
    $("#library-settings-popout .library-settings-form").dispatchEvent(
      new Event("submit", { bubbles: true, cancelable: true }),
    );
    await vi.waitFor(() =>
      expect(
        $(".library-row[data-library-id='lib-alice'] .library-row-name")?.textContent,
      ).toBe("Party mixes"),
    );
    const call = fetchSpy.mock.calls.find(([u]) => String(u).includes("/rename"))!;
    expect(String(call[0])).toBe("/api/libraries/lib-alice/rename?library=lib-alice");
    expect(JSON.parse(String((call[1] as RequestInit).body))).toEqual({
      name: "Party mixes",
    });
    // Popout stays open with the fresh name.
    expect($("#library-settings-popout").classList.contains("hidden")).toBe(false);
    expect($<HTMLInputElement>("#library-settings-name-input").value).toBe("Party mixes");
  });

  it("closes the settings popout on Escape and outside clicks", async () => {
    const { coord } = makeHarness(alicePayload(), () => ({}), { active: "lib-alice" });
    await coord.init();
    $<HTMLElement>(".library-row[data-library-id='lib-alice'] .library-settings-btn").click();
    expect($("#library-settings-popout").classList.contains("hidden")).toBe(false);
    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    expect($("#library-settings-popout").classList.contains("hidden")).toBe(true);
    $<HTMLElement>(".library-row[data-library-id='lib-alice'] .library-settings-btn").click();
    document.body.click();
    expect($("#library-settings-popout").classList.contains("hidden")).toBe(true);
  });

  it("shows an admin profile icon instead of a badge when the principal is an admin", async () => {
    const payload = alicePayload({
      principal: { is_admin: true, user_id: 2, username: "alice" },
    });
    const { coord } = makeHarness(payload, () => ({}), { active: "lib-alice" });
    await coord.init();
    expect(document.querySelector(".library-admin-badge")).toBeNull();
    const profile = $<HTMLElement>("[data-rail-action='profile']");
    expect(profile.classList.contains("admin")).toBe(true);
    expect(profile.querySelector(".library-profile-crown")).not.toBeNull();
    profile.click();
    expect($("#library-account-popout .library-profile-avatar.admin")).not.toBeNull();
  });

  it("shows the admin profile instead of a login button on the admin port", async () => {
    const payload = anonymousPayload({
      principal: { is_admin: true, user_id: null, username: null },
    });
    const { coord } = makeHarness(payload);
    await coord.init();
    expect(document.querySelector("[data-rail-action='login']")).toBeNull();
    const profile = $<HTMLElement>("[data-rail-action='profile']");
    expect(profile.classList.contains("admin")).toBe(true);
    expect(profile.querySelector(".library-profile-crown")).not.toBeNull();
    const name = $<HTMLElement>("#library-account .library-account-name");
    expect(name.textContent).toBe("admin");
    expect(name.classList.contains("admin")).toBe(true);
    profile.click();
    expect($("#library-account-popout").classList.contains("hidden")).toBe(false);
    expect($("#library-account-popout").textContent).toContain("admin");
    expect($("#library-account-popout .library-settings-name.admin")).not.toBeNull();
    expect($("#library-account-popout [data-rail-action='logout']")).toBeNull();
  });

  it("always renders the narrow icon rail without a collapse toggle", async () => {
    const { coord } = makeHarness(alicePayload(), () => ({}), {
      active: "lib-alice",
    });
    await coord.init();
    expect(document.getElementById("library-rail-toggle")).toBeNull();
    expect($("#library-rail").classList.contains("collapsed")).toBe(false);
    expect($("#library-rail #library-list .library-row")).not.toBeNull();
    expect($("#library-rail #library-account")).not.toBeNull();
  });
});

describe("LibraryCoordinator admin user management", () => {
  const adminPayload = () =>
    alicePayload({ principal: { is_admin: true, user_id: null, username: null } });

  const adminUsers = () => [
    {
      id: 2,
      username: "alice",
      created_at: 1000,
      library: { id: "lib-alice", name: "Alice's library", visibility: "private" },
      disk_usage: { used_bytes: 1024, quota_bytes: 2048, remaining_bytes: 1024 },
    },
    {
      id: 3,
      username: "bob",
      created_at: 1001,
      library: { id: "lib-bob", name: "Bob's library", visibility: "public" },
      disk_usage: { used_bytes: 0, quota_bytes: 2048, remaining_bytes: 2048 },
    },
  ];

  it("opens the admin modal, lists users and renames a library", async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    const { coord } = makeHarness(adminPayload(), (url, init) => {
      calls.push({ url, init });
      if (url.startsWith("/api/admin/users") && (!init || (init.method ?? "GET") === "GET")) {
        return { ok: true, users: adminUsers() };
      }
      if (url.includes("/api/libraries/lib-alice/rename")) {
        return { ok: true, library_id: "lib-alice", name: "Party mixes" };
      }
      return { ok: true };
    }, { active: "lib-alice" });
    await coord.init();
    $<HTMLElement>("[data-rail-action='profile']").click();
    $<HTMLElement>("[data-rail-action='open-admin']").click();
    await vi.waitFor(() => expect(document.querySelector(".admin-user-row")).not.toBeNull());
    expect($("#admin-users-modal").classList.contains("hidden")).toBe(false);
    expect($("#admin-users-list").textContent).toContain("alice");
    expect($("#admin-users-list").textContent).toContain("1.0 KB of 2.0 KB");
    const row = document.querySelector<HTMLElement>(".admin-user-row[data-user-id='2']")!;
    const nameInput = row.querySelector<HTMLInputElement>(".admin-user-name-input")!;
    expect(nameInput.value).toBe("Alice's library");
    nameInput.value = "Party mixes";
    row.querySelector<HTMLFormElement>(".admin-user-rename-form")!.dispatchEvent(
      new Event("submit", { bubbles: true, cancelable: true }),
    );
    await vi.waitFor(() =>
      expect(calls.some((c) => c.url.includes("/api/libraries/lib-alice/rename"))).toBe(true),
    );
    const renameCall = calls.find((c) => c.url.includes("/api/libraries/lib-alice/rename"))!;
    expect(JSON.parse(String((renameCall.init as RequestInit).body))).toEqual({
      name: "Party mixes",
    });
  });

  it("resets a password and deletes a user from the admin modal", async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    const confirmSpy = vi.fn(() => true);
    vi.stubGlobal("confirm", confirmSpy);
    const { coord } = makeHarness(adminPayload(), (url, init) => {
      calls.push({ url, init });
      if (url.startsWith("/api/admin/users") && (!init || (init.method ?? "GET") === "GET")) {
        return { ok: true, users: adminUsers() };
      }
      return { ok: true };
    }, { active: "lib-alice" });
    await coord.init();
    $<HTMLElement>("[data-rail-action='profile']").click();
    $<HTMLElement>("[data-rail-action='open-admin']").click();
    await vi.waitFor(() => expect(document.querySelector(".admin-user-row")).not.toBeNull());
    const row = document.querySelector<HTMLElement>(".admin-user-row[data-user-id='3']")!;
    const passwordInput = row.querySelector<HTMLInputElement>(".admin-user-password-input")!;
    passwordInput.value = "newsecret";
    row.querySelector<HTMLFormElement>(".admin-user-password-form")!.dispatchEvent(
      new Event("submit", { bubbles: true, cancelable: true }),
    );
    await vi.waitFor(() =>
      expect(calls.some((c) => c.url.includes("/api/admin/users/3/password"))).toBe(true),
    );
    const passwordCall = calls.find((c) => c.url.includes("/api/admin/users/3/password"))!;
    expect(passwordCall.init?.method).toBe("POST");
    expect(JSON.parse(String(passwordCall.init?.body))).toEqual({
      password: "newsecret",
    });

    await vi.waitFor(() => {
      expect(
        document.querySelector<HTMLInputElement>(
          ".admin-user-row[data-user-id='3'] .admin-user-password-input",
        )?.value,
      ).toBe("");
      const reset = document.querySelector<HTMLButtonElement>(
        ".admin-user-row[data-user-id='3'] .admin-user-password-form button",
      );
      expect(reset?.textContent).toBe("Reset password");
    });
    const freshRow = document.querySelector<HTMLElement>(".admin-user-row[data-user-id='3']")!;
    freshRow.querySelector<HTMLButtonElement>("[data-admin-action='delete']")!.click();
    await vi.waitFor(() =>
      expect(calls.some((c) => c.url.includes("/api/admin/users/3") && c.init?.method === "DELETE")).toBe(true),
    );
    expect(confirmSpy).toHaveBeenCalled();
  });
});

describe("LibraryCoordinator switching and visibility", () => {
  it("clicking a library sets the active library, persists it and reloads", async () => {
    const { coord, reload } = makeHarness(alicePayload(), () => ({}), {
      active: "legacy",
    });
    await coord.init();
    expect(getActiveLibraryId()).toBe("legacy");
    $<HTMLElement>(".library-row[data-library-id='lib-bob'] .library-row-main").click();
    expect(getActiveLibraryId()).toBe("lib-bob");
    expect(localStorage.getItem(ACTIVE_LIBRARY_KEY)).toBe("lib-bob");
    expect(reload).toHaveBeenCalledTimes(1);
  });

  it("switches libraries in place through onSelectLibrary without reloading", async () => {
    const onSelectLibrary = vi.fn(async () => {});
    const { coord, reload } = makeHarness(alicePayload(), () => ({}), {
      active: "legacy",
      onSelectLibrary,
    });
    await coord.init();
    $<HTMLElement>(".library-row[data-library-id='lib-bob'] .library-row-main").click();
    expect(getActiveLibraryId()).toBe("lib-bob");
    expect(onSelectLibrary).toHaveBeenCalledWith("lib-bob");
    expect(reload).not.toHaveBeenCalled();
    // The rail highlights the new library immediately, before data finishes.
    expect(
      $<HTMLElement>(".library-row[data-library-id='lib-bob']").classList.contains("active"),
    ).toBe(true);
  });

  it("clicking the already-active library is a no-op", async () => {
    const onSelectLibrary = vi.fn(async () => {});
    const { coord, reload } = makeHarness(alicePayload(), () => ({}), {
      active: "lib-alice",
      onSelectLibrary,
    });
    await coord.init();
    $<HTMLElement>(".library-row[data-library-id='lib-alice'] .library-row-main").click();
    expect(onSelectLibrary).not.toHaveBeenCalled();
    expect(reload).not.toHaveBeenCalled();
  });

  it("toggles visibility on the owner's row without reloading", async () => {
    const payload = alicePayload();
    payload.libraries[1].visibility = "public";
    const { coord, reload, fetchSpy } = makeHarness(payload, (url, init) => {
      if (url.includes("/visibility") && init?.method === "POST") {
        return { ok: true, library_id: "lib-alice", visibility: "private" };
      }
      return { ok: true };
    }, { active: "lib-alice" });
    await coord.init();
    $<HTMLElement>(".library-row[data-library-id='lib-alice'] .library-settings-btn").click();
    const btn = $<HTMLInputElement>(
      "#library-settings-popout .library-visibility-btn",
    );
    expect(btn.checked).toBe(false);
    btn.click();
    await vi.waitFor(() =>
      expect(
        $<HTMLElement>(".library-row[data-library-id='lib-alice']").classList.contains("private"),
      ).toBe(true),
    );
    const call = fetchSpy.mock.calls.find(([u]) => String(u).includes("/visibility"))!;
    expect(String(call[0])).toBe("/api/libraries/lib-alice/visibility?library=lib-alice");
    expect(JSON.parse(String((call[1] as RequestInit).body))).toEqual({
      visibility: "private",
    });
    expect(reload).not.toHaveBeenCalled();
  });
});

describe("LibraryCoordinator auth modal", () => {
  it("submits login credentials and refreshes the rail in place on success", async () => {
    const { coord, reload, fetchSpy } = makeHarness(anonymousPayload(), (url, init) => {
      if (url.startsWith("/api/auth/login") && init?.method === "POST") {
        return {
          ok: true,
          authenticated: true,
          user: { id: 2, username: "alice" },
          library_id: "lib-alice",
          is_admin: false,
        };
      }
      return { ok: true };
    });
    await coord.init();
    $("[data-rail-action='login']").click();
    expect($("#auth-modal").classList.contains("hidden")).toBe(false);
    $<HTMLInputElement>("#auth-username").value = "alice";
    $<HTMLInputElement>("#auth-password").value = "secret";
    $("#auth-form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    await vi.waitFor(() =>
      expect(
        fetchSpy.mock.calls.filter(([u]) => String(u).startsWith("/api/libraries")).length,
      ).toBeGreaterThan(1),
    );
    expect(reload).not.toHaveBeenCalled();
    expect($("#auth-modal").classList.contains("hidden")).toBe(true);
    const call = fetchSpy.mock.calls.find(([u]) => String(u).startsWith("/api/auth/login"))!;
    expect(JSON.parse(String((call[1] as RequestInit).body))).toEqual({
      username: "alice",
      password: "secret",
    });
  });

  it("shows the JSON error inline and does not reload on failure", async () => {
    const { coord, reload } = makeHarness(anonymousPayload(), (url) => {
      if (url.startsWith("/api/auth/login")) {
        return jsonResponse({ ok: false, error: "Invalid username or password" }, false, 401);
      }
      return { ok: true };
    });
    await coord.init();
    $("[data-rail-action='login']").click();
    $<HTMLInputElement>("#auth-username").value = "alice";
    $<HTMLInputElement>("#auth-password").value = "wrong";
    $("#auth-form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    await vi.waitFor(() =>
      expect($("#auth-error").textContent).toBe("Invalid username or password"),
    );
    expect($("#auth-error").classList.contains("hidden")).toBe(false);
    expect(reload).not.toHaveBeenCalled();
    expect($<HTMLButtonElement>("#auth-submit").disabled).toBe(false);
  });

  it("checks confirm password on register before submitting", async () => {
    const { coord, fetchSpy } = makeHarness(anonymousPayload());
    await coord.init();
    $("[data-rail-action='login']").click();
    $("[data-auth-tab='register']").click();
    expect($("#auth-confirm-row").classList.contains("hidden")).toBe(false);
    $<HTMLInputElement>("#auth-username").value = "alice";
    $<HTMLInputElement>("#auth-password").value = "secret";
    $<HTMLInputElement>("#auth-confirm").value = "different";
    $("#auth-form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    expect($("#auth-error").textContent).toBe("Passwords do not match");
    expect(fetchSpy.mock.calls.some(([u]) => String(u).includes("/api/auth/register"))).toBe(false);
  });
});

describe("LibraryCoordinator upload modal", () => {
  it("makes the library private before starting an upload", async () => {
    const payload = alicePayload();
    payload.libraries[1].visibility = "public";
    const transport = makeTransport();
    const { coord, fetchSpy } = makeHarness(
      payload,
      (url, init) => {
        if (url.includes("/visibility") && init?.method === "POST") {
          return { ok: true, library_id: "lib-alice", visibility: "private" };
        }
        return { ok: true };
      },
      { active: "lib-alice", transport },
    );
    await coord.init();
    $<HTMLElement>(".library-row[data-library-id='lib-alice'] .library-settings-btn").click();
    $<HTMLElement>("#library-settings-popout .library-upload-btn").click();
    expect($("#upload-modal").classList.contains("hidden")).toBe(false);

    const file = new File(["abc"], "a.mp3");
    Object.defineProperty(file, "webkitRelativePath", {
      value: "MyMusic/Album/a.mp3",
      configurable: true,
    });
    const input = $<HTMLInputElement>("#upload-folder-input");
    Object.defineProperty(input, "files", {
      value: [file],
      configurable: true,
    });
    input.dispatchEvent(new Event("change", { bubbles: true }));
    await vi.waitFor(() =>
      expect($("#upload-staged-summary").textContent).toContain("1 audio file"),
    );
    expect($<HTMLButtonElement>("#upload-start-btn").disabled).toBe(false);

    $<HTMLInputElement>("#upload-private-checkbox").checked = true;
    $("#upload-start-btn").click();
    await vi.waitFor(() => expect(transport.start).toHaveBeenCalledTimes(1));

    const visCall = fetchSpy.mock.calls.find(([u]) => String(u).includes("/visibility"));
    expect(visCall).toBeDefined();
    expect(JSON.parse(String((visCall![1] as RequestInit).body))).toEqual({
      visibility: "private",
    });
    expect(
      $<HTMLElement>(".library-row[data-library-id='lib-alice']").classList.contains("private"),
    ).toBe(true);
    expect(transport.start).toHaveBeenCalledWith("lib-alice", [
      { relpath: "Album/a.mp3", size: 3 },
    ]);
  });

  it("opens the folder picker from Choose folder before an upload is running", async () => {
    const { coord } = makeHarness(alicePayload(), () => ({}), {
      active: "lib-alice",
    });
    await coord.init();
    $<HTMLElement>(".library-row[data-library-id='lib-alice'] .library-settings-btn").click();
    $<HTMLElement>("#library-settings-popout .library-upload-btn").click();
    const input = $<HTMLInputElement>("#upload-folder-input");
    const openPicker = vi.spyOn(input, "click").mockImplementation(() => {});
    $("#upload-choose-btn").click();
    expect(openPicker).toHaveBeenCalledTimes(1);
  });

  it("uses the Folders + button to upload to the active user library", async () => {
    const { coord } = makeHarness(alicePayload(), () => ({}), {
      active: "lib-alice",
    });
    await coord.init();
    const btn = $<HTMLButtonElement>("#btn-add-root");
    expect(btn.classList.contains("hidden")).toBe(false);
    expect(btn.title).toBe("Upload music");
    btn.click();
    expect($("#upload-modal").classList.contains("hidden")).toBe(false);

    $("#upload-modal-close").click();
    // Browsing another owner's public library has no upload target: hide "+".
    $<HTMLElement>(".library-row[data-library-id='lib-bob'] .library-row-main").click();
    await vi.waitFor(() => expect(btn.classList.contains("hidden")).toBe(true));
  });

  it("keeps + as the admin root action on the admin port", async () => {
    const payload = anonymousPayload({
      principal: { is_admin: true, user_id: null, username: null },
    });
    const { coord } = makeHarness(payload);
    await coord.init();
    const btn = $<HTMLButtonElement>("#btn-add-root");
    expect(btn.classList.contains("hidden")).toBe(false);
    expect(btn.title).toBe("Add root folder by path");
    btn.click();
    expect($("#upload-modal").classList.contains("hidden")).toBe(true);
  });

  it("opens the auth modal when an anonymous user attempts to upload", async () => {
    const payload = anonymousPayload();
    payload.libraries[0].can_manage = true;
    const { coord } = makeHarness(payload);
    await coord.init();
    $<HTMLElement>(".library-row[data-library-id='legacy'] .library-settings-btn").click();
    $<HTMLElement>("#library-settings-popout .library-upload-btn").click();
    expect($("#auth-modal").classList.contains("hidden")).toBe(false);
    expect($("#upload-modal").classList.contains("hidden")).toBe(true);
  });
});

describe("Auth modal UX overhaul", () => {
  it("opens register with contextual validation rules from the server", async () => {
    const payload = anonymousPayload({
      auth_rules: {
        username_min: 3,
        username_max: 32,
        username_charset: "letters, digits, '.', '_' or '-'",
        password_min: 10,
        password_max: 256,
        reserved_username: "admin",
      },
    });
    const { coord, fetchSpy } = makeHarness(payload);
    await coord.init();
    $<HTMLElement>("[data-rail-action='login']").click();
    $<HTMLElement>("[data-auth-tab='register']").click();
    expect($("#auth-modal-title").textContent).toBe("Create account");
    expect($("#auth-confirm-row").classList.contains("hidden")).toBe(false);
    expect($("#auth-password-hint").textContent).toContain("10 characters");

    $<HTMLInputElement>("#auth-username").value = "ab";
    $<HTMLInputElement>("#auth-password").value = "longenough1";
    $<HTMLInputElement>("#auth-confirm").value = "longenough1";
    $("#auth-form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    expect($("#auth-error").textContent).toContain("3–32 characters");
    expect($("#auth-username").getAttribute("aria-invalid")).toBe("true");
    expect(fetchSpy.mock.calls.some(([u]) => String(u).includes("/api/auth/register"))).toBe(false);

    $<HTMLInputElement>("#auth-username").value = "alice";
    $<HTMLInputElement>("#auth-password").value = "short";
    $<HTMLInputElement>("#auth-confirm").value = "short";
    $("#auth-form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    expect($("#auth-error").textContent).toContain("at least 10 characters");
    expect(fetchSpy.mock.calls.some(([u]) => String(u).includes("/api/auth/register"))).toBe(false);
  });

  it("toggles password visibility and supports keyboard tab switching", async () => {
    const { coord } = makeHarness(anonymousPayload());
    await coord.init();
    $<HTMLElement>("[data-rail-action='login']").click();
    const password = $<HTMLInputElement>("#auth-password");
    expect(password.type).toBe("password");
    $<HTMLElement>("#auth-password-toggle").click();
    expect(password.type).toBe("text");
    expect($("#auth-password-toggle").textContent).toBe("Hide");
    $<HTMLElement>("#auth-password-toggle").click();
    expect(password.type).toBe("password");

    const loginTab = $<HTMLElement>("#auth-tab-login");
    loginTab.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
    expect($("#auth-modal-title").textContent).toBe("Create account");
    expect($("#auth-confirm-row").classList.contains("hidden")).toBe(false);
    expect($<HTMLElement>("#auth-tab-register").tabIndex).toBe(0);
    expect($<HTMLElement>("#auth-tab-login").tabIndex).toBe(-1);
  });

  it("verifies the session stuck and reports a cookie problem instead of reloading", async () => {
    const { coord, reload } = makeHarness(anonymousPayload(), (url) => {
      if (url.startsWith("/api/auth/login")) {
        return { ok: true, authenticated: false };
      }
      return { ok: true };
    });
    await coord.init();
    $<HTMLElement>("[data-rail-action='login']").click();
    $<HTMLInputElement>("#auth-username").value = "alice";
    $<HTMLInputElement>("#auth-password").value = "secret";
    $("#auth-form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    await vi.waitFor(() =>
      expect($("#auth-error").textContent).toContain("cookies"),
    );
    expect(reload).not.toHaveBeenCalled();
    expect($("#auth-modal").classList.contains("hidden")).toBe(false);
  });

  it("allows closing the modal while a login request is pending", async () => {
    let resolveLogin!: (value: unknown) => void;
    const { coord, reload } = makeHarness(anonymousPayload(), (url) => {
      if (url.startsWith("/api/auth/login")) {
        return new Promise((resolve) => {
          resolveLogin = resolve;
        });
      }
      return { ok: true };
    });
    await coord.init();
    $<HTMLElement>("[data-rail-action='login']").click();
    $<HTMLInputElement>("#auth-username").value = "alice";
    $<HTMLInputElement>("#auth-password").value = "secret";
    $("#auth-form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    await vi.waitFor(() => expect($<HTMLButtonElement>("#auth-submit").disabled).toBe(true));
    $<HTMLElement>("#auth-modal-close").click();
    expect($("#auth-modal").classList.contains("hidden")).toBe(true);
    expect($<HTMLButtonElement>("#auth-submit").disabled).toBe(false);
    resolveLogin(jsonResponse({ ok: true, authenticated: true }));
    await new Promise((r) => setTimeout(r, 0));
    expect(reload).not.toHaveBeenCalled();
  });

  it("shows a cooldown after a 429 throttle and keeps the modal usable", async () => {
    const { coord } = makeHarness(anonymousPayload(), (url) => {
      if (url.startsWith("/api/auth/login")) {
        return {
          ok: false,
          status: 429,
          statusText: "Too Many Requests",
          headers: { get: (name: string) => (name === "Retry-After" ? "3" : null) },
          json: () => Promise.resolve({ ok: false, error: "Too many failed attempts — try again shortly" }),
        } as unknown as Response;
      }
      return { ok: true };
    });
    await coord.init();
    $<HTMLElement>("[data-rail-action='login']").click();
    $<HTMLInputElement>("#auth-username").value = "alice";
    $<HTMLInputElement>("#auth-password").value = "wrong";
    $("#auth-form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    await vi.waitFor(() =>
      expect($("#auth-submit").textContent).toContain("Try again in"),
    );
    expect($<HTMLButtonElement>("#auth-submit").disabled).toBe(true);
    expect($("#auth-error").textContent).toContain("Too many");
    $<HTMLElement>("#auth-modal-close").click();
    expect($("#auth-modal").classList.contains("hidden")).toBe(true);
  });
});

describe("Rail states and recovery", () => {
  it("shows a load error with retry when libraries cannot be fetched", async () => {
    let fail = true;
    const { coord } = makeHarness(anonymousPayload(), () => ({}), {
      loadSelection: async () => {
        if (fail) throw new Error("Backend unreachable");
        return anonymousPayload();
      },
    });
    await coord.init();
    expect($(".library-load-error")).not.toBeNull();
    expect($(".library-load-error-text").textContent).toContain("Backend unreachable");
    fail = false;
    $<HTMLElement>("[data-rail-action='retry-libraries']").click();
    await vi.waitFor(() => expect($(".library-row")).not.toBeNull());
    expect($(".library-load-error")).toBeNull();
  });

  it("reverts the optimistic selection when switching fails", async () => {
    const onSelectLibrary = vi.fn(async () => {
      throw new Error("Library unavailable");
    });
    const { coord, reload } = makeHarness(alicePayload(), () => ({}), {
      active: "lib-alice",
      onSelectLibrary,
    });
    await coord.init();
    $<HTMLElement>(".library-row[data-library-id='lib-bob'] .library-row-main").click();
    await vi.waitFor(() =>
      expect(
        $<HTMLElement>(".library-row[data-library-id='lib-alice']").classList.contains("active"),
      ).toBe(true),
    );
    expect(getActiveLibraryId()).toBe("lib-alice");
    expect(reload).not.toHaveBeenCalled();
    expect(document.querySelector(".toast-error")?.textContent).toContain("Library unavailable");
  });

  it("validates duplicate rename names locally and shows inline server errors", async () => {
    const payload = alicePayload();
    payload.libraries[1].owner = "alice";
    payload.libraries[2].owner = "alice";
    payload.libraries[2].name = "Second library";
    payload.libraries[2].can_manage = true;
    let rejectRename = true;
    const { coord, fetchSpy } = makeHarness(payload, (url, init) => {
      if (url.includes("/rename") && init?.method === "POST") {
        if (rejectRename) {
          return jsonResponse({ ok: false, error: "You already have a library with that name", field: "name" }, false, 409);
        }
        return { ok: true, name: "Fresh name" };
      }
      return { ok: true };
    }, { active: "lib-alice" });
    await coord.init();
    $<HTMLElement>(".library-row[data-library-id='lib-alice'] .library-settings-btn").click();
    const input = $<HTMLInputElement>("#library-settings-name-input");
    input.value = "Second library";
    $("#library-settings-popout .library-settings-form").dispatchEvent(
      new Event("submit", { bubbles: true, cancelable: true }),
    );
    expect($("#library-settings-error").textContent).toContain("already have a library");
    expect(fetchSpy.mock.calls.some(([u]) => String(u).includes("/rename"))).toBe(false);

    $<HTMLInputElement>("#library-settings-name-input").value = "Server clash";
    $("#library-settings-popout .library-settings-form").dispatchEvent(
      new Event("submit", { bubbles: true, cancelable: true }),
    );
    await vi.waitFor(() =>
      expect($("#library-settings-error").textContent).toContain("already have a library"),
    );

    rejectRename = false;
    $<HTMLInputElement>("#library-settings-name-input").value = "Fresh name";
    $("#library-settings-popout .library-settings-form").dispatchEvent(
      new Event("submit", { bubbles: true, cancelable: true }),
    );
    await vi.waitFor(() =>
      expect($<HTMLElement>(".library-row[data-library-id='lib-alice'] .library-row-name").textContent).toBe("Fresh name"),
    );
  });
});

describe("Non-blocking upload flow", () => {
  it("closes the chooser, opens the Status panel and mirrors progress", async () => {
    const onShowProgress = vi.fn();
    const onUploadProgress = vi.fn();
    const transport = makeTransport();
    const { coord } = makeHarness(alicePayload(), () => ({}), {
      active: "lib-alice",
      transport,
      onShowProgress,
      onUploadProgress,
    });
    await coord.init();
    $<HTMLElement>(".library-row[data-library-id='lib-alice'] .library-settings-btn").click();
    $<HTMLElement>("#library-settings-popout .library-upload-btn").click();
    expect($("#upload-modal").classList.contains("hidden")).toBe(false);
    const file = new File(["abc"], "a.mp3");
    Object.defineProperty(file, "webkitRelativePath", { value: "Music/Album/a.mp3", configurable: true });
    const input = $<HTMLInputElement>("#upload-folder-input");
    Object.defineProperty(input, "files", { value: [file], configurable: true });
    input.dispatchEvent(new Event("change", { bubbles: true }));
    await vi.waitFor(() =>
      expect($("#upload-staged-summary").textContent).toContain("1 audio file"),
    );
    $("#upload-start-btn").click();
    await vi.waitFor(() => expect(transport.start).toHaveBeenCalled());
    expect(onShowProgress).toHaveBeenCalled();
    expect($("#upload-modal").classList.contains("hidden")).toBe(true);
    expect($("#upload-section").classList.contains("hidden")).toBe(false);
    await vi.waitFor(() => expect($("#upload-result").textContent).toContain("analysis continues"));
    const lastProgress = onUploadProgress.mock.calls.at(-1)?.[0] as { state?: string } | null;
    expect(lastProgress?.state).toBe("completed");
  });

  it("surfaces failed ingest/transcode jobs for committed files on the upload result", async () => {
    const transport = makeTransport();
    const onIngestRequests: string[] = [];
    const { coord } = makeHarness(
      alicePayload(),
      (url) => {
        if (url.startsWith("/api/analysis/problems")) {
          onIngestRequests.push(url);
          return {
            ok: true,
            unfingerprinted: [],
            failed: [
              {
                path: "r1/song.flac",
                kinds: ["ingest"],
                errors: ["Transcode failed"],
              },
            ],
          };
        }
        return { ok: true };
      },
      { active: "lib-alice", transport },
    );
    await coord.init();
    $<HTMLElement>(".library-row[data-library-id='lib-alice'] .library-settings-btn").click();
    $<HTMLElement>("#library-settings-popout .library-upload-btn").click();
    const file = new File(["abc"], "song.flac");
    Object.defineProperty(file, "webkitRelativePath", {
      value: "song.flac",
      configurable: true,
    });
    const input = $<HTMLInputElement>("#upload-folder-input");
    Object.defineProperty(input, "files", { value: [file], configurable: true });
    input.dispatchEvent(new Event("change", { bubbles: true }));
    await vi.waitFor(() =>
      expect($("#upload-staged-summary").textContent).toContain("1 audio file"),
    );
    $("#upload-start-btn").click();
    await vi.waitFor(() =>
      expect($("#upload-result").textContent).toContain("failed to import"),
    );
    const result = $("#upload-result");
    expect(result.textContent).toContain("song.flac (Transcode failed)");
    expect(result.textContent).toContain("Broken files");
    expect(result.dataset.tone).toBe("error");
    expect(onIngestRequests.some((url) => url.includes("library=lib-alice"))).toBe(
      true,
    );
  });

  it("debounces incremental track refresh while files commit and runs a final refresh at completion", async () => {
    let releaseSecond!: () => void;
    const transport = makeTransport({
      putChunk: vi.fn(async (args: { relpath: string; offset: number; data: Blob }) => {
        if (args.relpath === "b.mp3") {
          await new Promise<void>((resolve) => {
            releaseSecond = resolve;
          });
        }
        return {
          status: 200,
          body: { ok: true, received: args.offset + args.data.size, complete: true, status: "committed" },
        };
      }) as never,
    });
    const onRefreshTracks = vi.fn(async () => {});
    const onSelectLibrary = vi.fn(async () => {});
    const { coord, reload } = makeHarness(alicePayload(), () => ({}), {
      active: "lib-alice",
      transport,
      onRefreshTracks,
      onSelectLibrary,
    });
    await coord.init();
    $<HTMLElement>(".library-row[data-library-id='lib-alice'] .library-settings-btn").click();
    $<HTMLElement>("#library-settings-popout .library-upload-btn").click();
    const files = ["a.mp3", "b.mp3"].map((relpath) => {
      const file = new File(["abc"], relpath);
      Object.defineProperty(file, "webkitRelativePath", { value: relpath, configurable: true });
      return file;
    });
    const input = $<HTMLInputElement>("#upload-folder-input");
    Object.defineProperty(input, "files", { value: files, configurable: true });
    input.dispatchEvent(new Event("change", { bubbles: true }));
    await vi.waitFor(() =>
      expect($("#upload-staged-summary").textContent).toContain("2 audio files"),
    );
    $("#upload-start-btn").click();
    await vi.waitFor(() => expect(releaseSecond).toBeTypeOf("function"));
    // The first file committed, but the debounced refresh has not fired yet.
    expect(onRefreshTracks).not.toHaveBeenCalled();
    await vi.waitFor(
      () => expect(onRefreshTracks).toHaveBeenCalledWith({ final: false }),
      { timeout: 2500 },
    );
    expect(onSelectLibrary).not.toHaveBeenCalled();
    releaseSecond();
    await vi.waitFor(
      () => expect(onRefreshTracks).toHaveBeenLastCalledWith({ final: true }),
      { timeout: 2000 },
    );
    expect(onSelectLibrary).not.toHaveBeenCalled();
    expect(reload).not.toHaveBeenCalled();
  });

  it("requires confirmation before cancelling an active upload", async () => {
    let release!: () => void;
    const transport = makeTransport({
      putChunk: vi.fn(
        () =>
          new Promise((resolve) => {
            release = () =>
              resolve({
                status: 200,
                body: { ok: true, received: 3, complete: true, status: "committed" },
              });
          }),
      ) as never,
    });
    const { coord } = makeHarness(alicePayload(), () => ({}), {
      active: "lib-alice",
      transport,
    });
    await coord.init();
    $<HTMLElement>(".library-row[data-library-id='lib-alice'] .library-settings-btn").click();
    $<HTMLElement>("#library-settings-popout .library-upload-btn").click();
    const file = new File(["abc"], "a.mp3");
    Object.defineProperty(file, "webkitRelativePath", { value: "a.mp3", configurable: true });
    const input = $<HTMLInputElement>("#upload-folder-input");
    Object.defineProperty(input, "files", { value: [file], configurable: true });
    input.dispatchEvent(new Event("change", { bubbles: true }));
    await vi.waitFor(() =>
      expect($("#upload-staged-summary").textContent).toContain("1 audio file"),
    );
    $("#upload-start-btn").click();
    await vi.waitFor(() => expect(transport.putChunk).toHaveBeenCalled());
    $<HTMLElement>("#upload-cancel-btn").click();
    expect($("#upload-cancel-btn").textContent).toBe("Confirm cancel");
    expect(transport.abort).not.toHaveBeenCalled();
    $<HTMLElement>("#upload-keep-btn").click();
    expect($("#upload-cancel-btn").textContent).toBe("Cancel");
    $<HTMLElement>("#upload-cancel-btn").click();
    $<HTMLElement>("#upload-cancel-btn").click();
    release();
    await vi.waitFor(() => expect(transport.abort).toHaveBeenCalled());
    await vi.waitFor(() =>
      expect($("#upload-result").textContent).toContain("Upload cancelled"),
    );
  });

  it("warns before uploading when the selection exceeds the remaining quota", async () => {
    const transport = makeTransport({
      quota: vi.fn(async () => ({
        ok: true,
        library_id: "lib-alice",
        used_bytes: 95,
        quota_bytes: 100,
        remaining_bytes: 5,
      })),
    } as Partial<UploadTransport>);
    const { coord } = makeHarness(alicePayload(), () => ({}), {
      active: "lib-alice",
      transport,
    });
    await coord.init();
    $<HTMLElement>(".library-row[data-library-id='lib-alice'] .library-settings-btn").click();
    $<HTMLElement>("#library-settings-popout .library-upload-btn").click();
    expect(transport.quota).toHaveBeenCalledWith("lib-alice");
    const file = new File(["0123456789"], "big.mp3");
    Object.defineProperty(file, "webkitRelativePath", {
      value: "big.mp3",
      configurable: true,
    });
    const input = $<HTMLInputElement>("#upload-folder-input");
    Object.defineProperty(input, "files", { value: [file], configurable: true });
    input.dispatchEvent(new Event("change", { bubbles: true }));
    await vi.waitFor(() =>
      expect($("#upload-quota-warning").classList.contains("hidden")).toBe(false),
    );
    expect($("#upload-quota-warning").textContent).toContain("exceeds");
    expect($("#upload-quota-warning").textContent).toContain("10 B");
    expect($("#upload-quota-warning").textContent).toContain("5 B");
  });

  it("lists unfinished upload sessions and lets the user discard them", async () => {
    const transport = makeTransport({
      listOpenSessions: vi.fn(async () => ({
        ok: true,
        sessions: [
          {
            upload_id: "old-1",
            library_id: "lib-alice",
            status: "open",
            last_activity: Math.floor(Date.now() / 1000) - 120,
            files: [
              { relpath: "Album/a.mp3", size: 100, received: 40, status: "uploading" },
            ],
          },
        ],
      })),
    } as Partial<UploadTransport>);
    const { coord } = makeHarness(alicePayload(), () => ({}), {
      active: "lib-alice",
      transport,
    });
    await coord.init();
    $<HTMLElement>(".library-row[data-library-id='lib-alice'] .library-settings-btn").click();
    $<HTMLElement>("#library-settings-popout .library-upload-btn").click();
    await vi.waitFor(() => expect($(".upload-open-session-row")).not.toBeNull());
    expect($(".upload-open-session-title").textContent).toContain("1 file");
    $<HTMLElement>("[data-upload-discard='old-1']").click();
    await vi.waitFor(() => expect(transport.abort).toHaveBeenCalledWith("old-1", "lib-alice"));
    expect(document.querySelector(".upload-open-session-row")).toBeNull();
  });

  it("opens login when the session expires mid-upload and resumes after login", async () => {
    let unauthorized = true;
    const transport = makeTransport({
      putChunk: vi.fn(async (args: { offset: number; data: Blob }) => {
        if (unauthorized) {
          return { status: 401, body: { ok: false, error: "Login required" } };
        }
        return {
          status: 200,
          body: { ok: true, received: args.offset + args.data.size, complete: true, status: "committed" },
        };
      }) as never,
    });
    const { coord } = makeHarness(alicePayload(), (url, init) => {
      if (url.startsWith("/api/auth/login") && init?.method === "POST") {
        return { ok: true, authenticated: true, user: { id: 2, username: "alice" } };
      }
      return { ok: true };
    }, { active: "lib-alice", transport });
    await coord.init();
    $<HTMLElement>(".library-row[data-library-id='lib-alice'] .library-settings-btn").click();
    $<HTMLElement>("#library-settings-popout .library-upload-btn").click();
    const file = new File(["abc"], "a.mp3");
    Object.defineProperty(file, "webkitRelativePath", { value: "a.mp3", configurable: true });
    const input = $<HTMLInputElement>("#upload-folder-input");
    Object.defineProperty(input, "files", { value: [file], configurable: true });
    input.dispatchEvent(new Event("change", { bubbles: true }));
    await vi.waitFor(() =>
      expect($("#upload-staged-summary").textContent).toContain("1 audio file"),
    );
    $("#upload-start-btn").click();
    await vi.waitFor(() => expect($("#auth-modal").classList.contains("hidden")).toBe(false));
    expect($("#auth-modal-subtitle").textContent).toContain("Log in to continue");
    unauthorized = false;
    $<HTMLInputElement>("#auth-username").value = "alice";
    $<HTMLInputElement>("#auth-password").value = "secret";
    $("#auth-form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    await vi.waitFor(() =>
      expect($("#upload-result").textContent).toContain("analysis continues"),
    );
  });
});
