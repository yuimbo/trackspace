// ─── LibraryRailView ─────────────────────────────────────────
//
// Renders the outer library rail (account block + library rows), the
// per-library settings popout and the account popout. Pure DOM rendering — the
// coordinator owns every event and API call.

import type {
  AdminUserInfo,
  LibrariesPayload,
  LibraryInfo,
} from "../lib/library";
import { createLibraryIcon } from "../lib/library-icon";
import { el, placeAt } from "../lib/dom";
import { icon } from "../lib/icons";
import { formatBytes } from "../lib/upload";

export interface LibraryRailState {
  payload: LibrariesPayload | null;
  activeLibraryId: string | null;
  settingsLibraryId: string | null;
  accountOpen: boolean;
  loading: boolean;
  loadError: string | null;
  switchingLibraryId: string | null;
  renamingLibraryId: string | null;
  renameError: string | null;
  visibilityBusy: boolean;
  logoutBusy: boolean;
  accountError: string | null;
  adminOpen?: boolean;
  adminLoading?: boolean;
  adminUsers?: AdminUserInfo[] | null;
  adminError?: string | null;
  adminBusy?: string | null;
}


/** Visible owner label; the legacy library renders anonymously (crown icon). */
export function displayOwner(lib: LibraryInfo): string {
  if (lib.is_legacy) return "";
  return lib.owner || "unknown";
}

export function isAuthenticated(payload: LibrariesPayload | null): boolean {
  return !!payload?.principal?.username;
}

export function isAdminPrincipal(payload: LibrariesPayload | null): boolean {
  return !!payload?.principal?.is_admin;
}

/** Row actions follow the server's ownership decision (`can_manage`). */
export function canManageLibrary(
  _payload: LibrariesPayload | null,
  lib: LibraryInfo,
): boolean {
  return !!lib.can_manage;
}

export function groupLibrariesByOwner(
  libraries: LibraryInfo[],
): Array<{ owner: string; libraries: LibraryInfo[] }> {
  const groups: Array<{ owner: string; libraries: LibraryInfo[] }> = [];
  const byOwner = new Map<string, LibraryInfo[]>();
  for (const lib of libraries) {
    const owner = displayOwner(lib);
    let list = byOwner.get(owner);
    if (!list) {
      list = [];
      byOwner.set(owner, list);
      groups.push({ owner, libraries: list });
    }
    list.push(lib);
  }
  return groups;
}

function iconButton(
  glyph: string,
  className: string,
  title: string,
  ariaLabel: string,
): HTMLButtonElement {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = className;
  btn.title = title;
  btn.setAttribute("aria-label", ariaLabel);
  btn.append(icon(glyph, "rail-icon"));
  return btn;
}

export class LibraryRailView {
  private readonly $rail: HTMLElement;
  private readonly $account: HTMLElement;
  private readonly $list: HTMLElement;
  private readonly $settings: HTMLElement | null;
  private readonly $accountPopout: HTMLElement | null;
  private _openSettingsId: string | null = null;

  constructor(rail?: HTMLElement | null) {
    this.$rail = rail ?? document.getElementById("library-rail")!;
    this.$account =
      this.$rail.querySelector<HTMLElement>("#library-account") ??
      document.getElementById("library-account")!;
    this.$list =
      this.$rail.querySelector<HTMLElement>("#library-list") ??
      document.getElementById("library-list")!;
    this.$settings = document.getElementById("library-settings-popout");
    this.$accountPopout = document.getElementById("library-account-popout");
  }

  render(state: LibraryRailState): void {
    this._openSettingsId = state.settingsLibraryId;
    this._renderAccount(state);
    this._renderList(state);
    this._renderSettings(state);
    this._renderAccountPopout(state);
    this._renderAdminUsers(state);
  }

  private _renderAccount(state: LibraryRailState): void {
    this.$account.replaceChildren();
    const payload = state.payload;
    if (!payload) {
      const loading = el(
        "div",
        `library-account-loading${state.loadError ? " error" : ""}`,
        state.loadError ? "Libraries unavailable" : "Loading libraries…",
      );
      this.$account.append(loading);
      return;
    }
    const principal = payload.principal;
    const authenticated = isAuthenticated(payload);
    const admin = isAdminPrincipal(payload);
    if (!authenticated && !admin) {
      const row = el("div", "library-account-guest");
      const login = document.createElement("button");
      login.type = "button";
      login.className = "library-profile-btn anonymous";
      login.dataset.railAction = "login";
      login.title = "Log in or create an account";
      login.setAttribute("aria-label", "Log in");
      login.append(icon("user", "library-profile-glyph"));
      login.append(el("span", "library-profile-label", "Log in"));
      row.append(login);
      this.$account.append(row);
      return;
    }
    const row = el("div", "library-account-user");
    const button = document.createElement("button");
    button.type = "button";
    button.className = `library-profile-btn logged-in${admin ? " admin" : ""}`;
    button.dataset.railAction = "profile";
    if (authenticated) {
      button.title = `${principal.username ?? ""}${admin ? " (admin)" : ""}`;
      button.setAttribute(
        "aria-label",
        `${principal.username ?? "Profile"}${admin ? " admin profile" : " profile"}`,
      );
    } else {
      button.title = "Admin profile";
      button.setAttribute("aria-label", "Admin profile");
    }
    button.setAttribute("aria-haspopup", "dialog");
    button.setAttribute("aria-expanded", String(state.accountOpen));
    button.setAttribute("aria-controls", "library-account-popout");
    if (admin) {
      button.append(icon("crown", "library-profile-crown"));
    } else {
      const initial = (principal.username ?? "?").slice(0, 1).toUpperCase();
      button.append(el("span", "library-profile-initial", initial));
    }
    row.append(button);
    const displayName = principal.username || (admin ? "admin" : "");
    if (displayName) {
      const name = el(
        "span",
        `library-account-name${admin ? " admin" : ""}`,
        displayName,
      );
      name.title = displayName;
      row.append(name);
    }
    if (admin) {
      const badge = el("span", "library-account-role", "admin");
      badge.title = "Local admin port";
      row.append(badge);
    }
    this.$account.append(row);
  }

  private _renderAccountPopout(state: LibraryRailState): void {
    const panel = this.$accountPopout;
    if (!panel) return;
    const payload = state.payload;
    if (
      !state.accountOpen ||
      !payload ||
      (!isAuthenticated(payload) && !isAdminPrincipal(payload))
    ) {
      panel.classList.add("hidden");
      panel.replaceChildren();
      return;
    }
    const principal = payload.principal;
    const authenticated = isAuthenticated(payload);
    panel.replaceChildren();
    panel.classList.remove("hidden");
    panel.setAttribute("aria-label", "Account");

    const head = el("div", "library-settings-head");
    const titleWrap = el("div", "library-settings-title");
    const avatar = el("span", `library-profile-avatar${principal.is_admin ? " admin" : ""}`);
    if (principal.is_admin) avatar.append(icon("crown", "rail-icon"));
    else {
      avatar.append(
        el("span", "library-profile-initial", (principal.username ?? "?").slice(0, 1).toUpperCase()),
      );
    }
    titleWrap.append(avatar);
    const displayName =
      principal.username || (isAdminPrincipal(payload) ? "admin" : "Profile");
    titleWrap.append(
      el(
        "span",
        `library-settings-name${principal.is_admin ? " admin" : ""}`,
        displayName,
      ),
    );
    const close = iconButton(
      "close",
      "library-settings-close",
      "Close profile",
      "Close profile",
    );
    close.dataset.railAction = "close-account";
    head.append(titleWrap, close);
    panel.append(head);

    const meta = el(
      "div",
      "library-settings-meta",
      principal.is_admin
        ? "Local admin access · all libraries"
        : "Shared library account",
    );
    panel.append(meta);

    if (state.accountError) {
      const error = el("p", "library-settings-error", state.accountError);
      error.setAttribute("role", "alert");
      panel.append(error);
    }

    if (principal.is_admin) {
      const manage = document.createElement("button");
      manage.type = "button";
      manage.className = "library-account-btn";
      manage.dataset.railAction = "open-admin";
      manage.textContent = "Manage users…";
      manage.title = "List users, reset passwords, delete accounts";
      panel.append(manage);
    }

    if (authenticated) {
      const logout = document.createElement("button");
      logout.type = "button";
      logout.className = "library-account-btn library-logout-btn";
      logout.dataset.railAction = "logout";
      logout.textContent = state.logoutBusy ? "Logging out…" : "Log out";
      logout.title = "Log out";
      logout.disabled = state.logoutBusy;
      logout.setAttribute("aria-busy", String(state.logoutBusy));
      panel.append(logout);
    } else {
      panel.append(
        el("div", "library-settings-owner", "Admin-only edits are enabled on this port."),
      );
    }

    const anchor = this.$rail.querySelector<HTMLElement>(
      ".library-profile-btn.logged-in",
    );
    if (anchor) {
      placeAt(panel, anchor.getBoundingClientRect(), { side: "right" });
    }
  }

  private _renderList(state: LibraryRailState): void {
    this.$list.replaceChildren();
    if (state.loading && !state.payload) {
      const loading = el("div", "library-loading");
      for (let i = 0; i < 3; i++) {
        loading.append(el("span", "library-skeleton-row"));
      }
      loading.setAttribute("role", "status");
      loading.setAttribute("aria-label", "Loading libraries");
      this.$list.append(loading);
      return;
    }
    if (state.loadError && !state.payload) {
      const error = el("div", "library-load-error");
      const message = el("p", "library-load-error-text", state.loadError);
      message.setAttribute("role", "alert");
      const retry = document.createElement("button");
      retry.type = "button";
      retry.className = "library-retry-btn";
      retry.dataset.railAction = "retry-libraries";
      retry.append(icon("retry", "rail-icon"), el("span", "", "Retry"));
      retry.title = "Reload libraries";
      error.append(message, retry);
      this.$list.append(error);
      return;
    }
    const payload = state.payload;
    const libraries = payload?.libraries ?? [];
    if (!libraries.length) {
      this.$list.append(el("div", "ds-empty", "No libraries visible"));
      return;
    }
    for (const group of groupLibrariesByOwner(libraries)) {
      const section = el("div", "library-group");
      section.dataset.owner = group.owner;
      if (group.owner) {
        const heading = el("div", "library-group-label", group.owner);
        heading.title = group.owner;
        section.append(heading);
      }
      for (const lib of group.libraries) {
        section.append(this._renderRow(state, lib));
      }
      this.$list.append(section);
    }
  }

  private _renderRow(state: LibraryRailState, lib: LibraryInfo): HTMLElement {
    const active = lib.id === state.activeLibraryId;
    const switching = lib.id === state.switchingLibraryId;
    const row = el(
      "div",
      `library-row${active ? " active" : ""}${lib.visibility === "private" ? " private" : ""}${switching ? " switching" : ""}`,
    );
    row.dataset.libraryId = lib.id;
    row.dataset.visibility = lib.visibility;
    row.setAttribute("role", "listitem");

    const main = document.createElement("button");
    main.type = "button";
    main.className = "library-row-main";
    main.dataset.libraryId = lib.id;
    if (active) main.setAttribute("aria-current", "true");
    if (switching) main.setAttribute("aria-busy", "true");
    const ownerSuffix = lib.is_legacy ? "" : ` — ${displayOwner(lib)}`;
    const visibilityWord = lib.visibility === "private" ? "private" : "public";
    main.title = `${active ? `${lib.name} (current library)` : `Switch to ${lib.name}`}${ownerSuffix} · ${visibilityWord}`;
    main.setAttribute("aria-label", `${lib.name}${ownerSuffix} · ${visibilityWord}`);
    main.append(
      createLibraryIcon(lib.id, { crown: lib.is_legacy, glow: lib.is_legacy }),
    );
    main.append(el("span", "library-row-name", lib.name));
    if (lib.visibility === "private") {
      const lock = el("span", "library-lock");
      lock.append(icon("lock", "rail-icon"));
      lock.title = "Private — only visible to you";
      lock.setAttribute("aria-label", "Private library");
      main.append(lock);
    }
    row.append(main);

    if (canManageLibrary(state.payload, lib)) {
      const settings = iconButton(
        "gear",
        "library-settings-btn",
        `${lib.name} settings`,
        `Settings for ${lib.name}`,
      );
      settings.dataset.railAction = "settings";
      settings.dataset.libraryId = lib.id;
      settings.setAttribute("aria-haspopup", "dialog");
      settings.setAttribute("aria-expanded", String(this._openSettingsId === lib.id));
      settings.setAttribute("aria-controls", "library-settings-popout");
      row.append(settings);
    }
    return row;
  }

  private _renderSettings(state: LibraryRailState): void {
    this._openSettingsId = state.settingsLibraryId;
    const panel = this.$settings;
    if (!panel) return;
    const lib = state.settingsLibraryId
      ? state.payload?.libraries.find((l) => l.id === state.settingsLibraryId) ?? null
      : null;
    if (!lib || !canManageLibrary(state.payload, lib)) {
      panel.classList.add("hidden");
      panel.replaceChildren();
      return;
    }
    panel.replaceChildren();
    panel.dataset.libraryId = lib.id;
    panel.setAttribute("aria-label", `Settings for ${lib.name}`);
    panel.classList.remove("hidden");

    const head = el("div", "library-settings-head");
    const titleWrap = el("div", "library-settings-title");
    titleWrap.append(
      createLibraryIcon(lib.id, { crown: lib.is_legacy, glow: lib.is_legacy }),
    );
    const title = el("span", "library-settings-name", lib.name);
    title.id = "library-settings-title";
    title.setAttribute(
      "title",
      lib.is_legacy ? lib.name : `${lib.name} — ${displayOwner(lib)}`,
    );
    titleWrap.append(title);
    panel.setAttribute("aria-labelledby", "library-settings-title");
    const close = iconButton(
      "close",
      "library-settings-close",
      "Close settings",
      "Close library settings",
    );
    close.dataset.railAction = "close-settings";
    head.append(titleWrap, close);
    panel.append(head);

    const form = el("form", "library-settings-form") as HTMLFormElement;
    const label = el("label", "ds-label", "Library name");
    label.setAttribute("for", "library-settings-name-input");
    const input = document.createElement("input");
    input.type = "text";
    input.id = "library-settings-name-input";
    input.className = "library-settings-name-input";
    input.value = lib.name;
    input.maxLength = 60;
    input.autocomplete = "off";
    input.spellcheck = false;
    input.setAttribute("aria-describedby", "library-settings-error");
    const renaming = state.renamingLibraryId === lib.id;
    input.disabled = renaming;
    const save = document.createElement("button");
    save.type = "submit";
    save.className = "btn-primary library-settings-save";
    save.textContent = renaming ? "Saving…" : "Rename";
    save.disabled = renaming;
    save.title = "Rename library";
    form.append(label, input, save);
    const error = el("p", "library-settings-error", state.renameError ?? "");
    error.id = "library-settings-error";
    error.setAttribute("role", "alert");
    error.classList.toggle("hidden", !state.renameError);
    form.append(error);
    panel.append(form);

    const actions = el("div", "library-settings-actions");
    const visibility = document.createElement("label");
    visibility.className = "library-switch-row";
    visibility.title =
      lib.visibility === "private"
        ? "Currently private — only you can see this library"
        : "Currently public — anyone can browse this library";
    const visText = el("span", "library-switch-label", "Private library");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.className = "library-visibility-btn";
    checkbox.dataset.railAction = "toggle-visibility";
    checkbox.dataset.libraryId = lib.id;
    checkbox.dataset.visibility = lib.visibility;
    checkbox.checked = lib.visibility === "private";
    checkbox.disabled = state.visibilityBusy;
    checkbox.setAttribute("role", "switch");
    checkbox.setAttribute("aria-checked", String(checkbox.checked));
    checkbox.setAttribute("aria-label", "Private library");
    const track = el("span", "library-switch-track");
    track.setAttribute("aria-hidden", "true");
    visibility.append(visText, checkbox, track);
    actions.append(visibility);
    panel.append(actions);

    const upload = document.createElement("button");
    upload.type = "button";
    upload.className = "library-upload-btn";
    upload.dataset.railAction = "upload";
    upload.dataset.libraryId = lib.id;
    upload.append(icon("upload", "rail-icon"), el("span", "", "Upload music…"));
    upload.title = "Upload a folder of music to this library";
    panel.append(upload);

    if (!lib.is_legacy) {
      const owner = el(
        "div",
        "library-settings-owner",
        `Owned by ${displayOwner(lib)}`,
      );
      panel.append(owner);
    }

    const anchor = Array.from(
      this.$rail.querySelectorAll<HTMLElement>(".library-settings-btn"),
    ).find((btn) => btn.dataset.libraryId === lib.id);
    if (anchor) {
      placeAt(panel, anchor.getBoundingClientRect(), { side: "right" });
    }
  }

  private _renderAdminUsers(state: LibraryRailState): void {
    const list = document.getElementById("admin-users-list");
    const meta = document.getElementById("admin-users-meta");
    const error = document.getElementById("admin-users-error");
    if (!list || !meta || !error) return;
    if (!state.adminOpen) {
      list.replaceChildren();
      return;
    }
    const users = state.adminUsers ?? null;
    error.textContent = state.adminError ?? "";
    error.classList.toggle("hidden", !state.adminError);
    if (state.adminLoading && !users) {
      meta.textContent = "Loading users…";
      list.replaceChildren();
      return;
    }
    meta.textContent = users
      ? `${users.length} user${users.length === 1 ? "" : "s"}`
      : "All registered accounts";
    list.replaceChildren();
    if (!users) return;
    if (!users.length) {
      list.append(el("div", "ds-empty", "No users yet"));
      return;
    }
    for (const user of users) {
      list.append(this._renderAdminUserRow(state, user));
    }
  }

  private _renderAdminUserRow(
    state: LibraryRailState,
    user: AdminUserInfo,
  ): HTMLElement {
    const row = el("div", "admin-user-row");
    row.dataset.userId = String(user.id);
    row.style.padding = "9px 0";
    row.style.borderTop = "1px solid var(--line-soft)";
    row.style.display = "flex";
    row.style.flexDirection = "column";
    row.style.gap = "6px";

    const head = el("div", "library-settings-head");
    head.append(el("span", "library-settings-name", user.username));
    const used = formatBytes(user.disk_usage.used_bytes);
    const quota = formatBytes(user.disk_usage.quota_bytes);
    head.append(
      el("span", "library-settings-meta", `${used} of ${quota}`),
    );
    row.append(head);

    const renameForm = el("form", "library-settings-form admin-user-rename-form") as HTMLFormElement;
    renameForm.dataset.userId = String(user.id);
    const nameInput = document.createElement("input");
    nameInput.type = "text";
    nameInput.className = "library-settings-name-input admin-user-name-input";
    nameInput.value = user.library?.name ?? "";
    nameInput.maxLength = 60;
    nameInput.autocomplete = "off";
    nameInput.spellcheck = false;
    nameInput.setAttribute("aria-label", `Library name for ${user.username}`);
    const renaming = state.adminBusy === `rename:${user.id}`;
    const hasLibrary = !!user.library;
    nameInput.disabled = renaming || !hasLibrary;
    const renameBtn = document.createElement("button");
    renameBtn.type = "submit";
    renameBtn.className = "btn-primary library-settings-save";
    renameBtn.textContent = renaming ? "Saving…" : "Rename library";
    renameBtn.disabled = renaming || !hasLibrary;
    renameForm.append(nameInput, renameBtn);
    row.append(renameForm);

    const passwordForm = el(
      "form",
      "library-settings-form admin-user-password-form",
    ) as HTMLFormElement;
    passwordForm.dataset.userId = String(user.id);
    const passwordInput = document.createElement("input");
    passwordInput.type = "password";
    passwordInput.className = "library-settings-name-input admin-user-password-input";
    passwordInput.autocomplete = "new-password";
    passwordInput.placeholder = "New password";
    passwordInput.setAttribute("aria-label", `New password for ${user.username}`);
    const resetting = state.adminBusy === `password:${user.id}`;
    passwordInput.disabled = resetting;
    const resetBtn = document.createElement("button");
    resetBtn.type = "submit";
    resetBtn.className = "btn-primary library-settings-save";
    resetBtn.textContent = resetting ? "Resetting…" : "Reset password";
    resetBtn.disabled = resetting;
    passwordForm.append(passwordInput, resetBtn);
    row.append(passwordForm);

    const deleting = state.adminBusy === `delete:${user.id}`;
    const isSelf = state.payload?.principal?.user_id === user.id;
    const del = document.createElement("button");
    del.type = "button";
    del.className = "btn-danger library-account-btn admin-user-delete-btn";
    del.dataset.adminAction = "delete";
    del.dataset.userId = String(user.id);
    del.dataset.username = user.username;
    del.textContent = deleting ? "Deleting…" : "Delete user";
    del.disabled = deleting || isSelf;
    del.title = isSelf ? "Currently logged in" : "Archive library and delete account";
    row.append(del);
    return row;
  }
}
