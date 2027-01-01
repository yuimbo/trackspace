// ─── LibraryCoordinator ──────────────────────────────────────
//
// Owns the outer library rail (accounts + libraries), the auth modal and the
// resumable folder-upload flow. Every DOM event and API call lives here; pure
// upload planning/protocol logic lives in `lib/upload.ts` and rail rendering in
// `components/library-rail-view.ts`.
//
// The upload is deliberately non-blocking: the chooser is a small floating
// panel, and starting an upload closes it and opens the unified Status panel.
// Progress continues in the background and is mirrored into the model via
// `onUploadProgress` so the status bar shows it beside analysis.

import { ApiError, api, errorMessage, postJSON } from "../lib/api";
import {
  DEFAULT_AUTH_RULES,
  getActiveLibraryId,
  loadLibrarySelection,
  setActiveLibraryId,
  type AdminUserInfo,
  type AdminUsersPayload,
  type AuthRules,
  type LibrariesPayload,
  type LibraryInfo,
} from "../lib/library";
import { Modal } from "../lib/dom";
import { toast } from "../lib/toast";
import {
  UploadJob,
  collectDroppedFiles,
  createFetchUploadTransport,
  entriesFromFileList,
  formatBytes,
  ingestFailuresForRelpaths,
  matchLatestOpenSession,
  prepareSelection,
  toUploadProgressView,
  type IngestProblemRow,
  type PreparedSelection,
  type RawFileEntry,
  type UploadJobState,
  type UploadQuota,
  type UploadSessionInfo,
  type UploadSnapshot,
  type UploadTransport,
} from "../lib/upload";
import type { UploadProgressView } from "../model";
import {
  LibraryRailView,
  canManageLibrary,
  displayOwner,
  isAdminPrincipal,
  isAuthenticated,
} from "../components/library-rail-view";

const AUTH_TIMEOUT_MS = 15_000;
const SUBMIT_TIMEOUT_MS = 15_000;
/** Coalesce incremental track refreshes while an upload streams in. */
const UPLOAD_TRACK_REFRESH_DEBOUNCE_MS = 800;

export interface LibraryCoordinatorDeps {
  /** Test seam: reload the page (defaults to window.location.reload). */
  reload?: () => void;
  /**
   * Switch libraries in place without a page reload. Wired to
   * ``Controller.switchLibrary``; when omitted (older embedders/tests) clicking
   * a library falls back to a full reload.
   */
  onSelectLibrary?: (libraryId: string) => Promise<void> | void;
  /** Test seam: upload transport (defaults to the HTTP transport). */
  transport?: UploadTransport;
  /** Test seam: initial selection loader (defaults to loadLibrarySelection). */
  loadSelection?: () => Promise<LibrariesPayload>;
  /** Test seam: refetch /api/libraries. */
  fetchLibraries?: () => Promise<LibrariesPayload>;
  /** Mirror upload progress into the shared model/status view (null clears it). */
  onUploadProgress?: (progress: UploadProgressView | null) => void;
  /** Open the unified Status panel (wired to Controller.showStatusPanel). */
  onShowProgress?: () => void;
  /**
   * Merge newly committed tracks into the active library without a full
   * library reset. Wired to ``Controller.refreshTracks``; when omitted the
   * terminal refresh falls back to ``onSelectLibrary`` / reload.
   */
  onRefreshTracks?: (opts?: { final?: boolean }) => Promise<void> | void;
}

type AuthMode = "login" | "register";
type AuthField = "username" | "password" | "confirm" | null;
type PendingAuthAction =
  | { kind: "upload"; libraryId?: string; entries?: RawFileEntry[] }
  | { kind: "resume-upload" };

interface AuthResponse {
  ok?: boolean;
  authenticated?: boolean;
  user?: { id: number; username: string } | null;
  library_id?: string | null;
  is_admin?: boolean;
}

function byId<T extends HTMLElement>(id: string): T | null {
  return document.getElementById(id) as T | null;
}

function destinationLabel(lib: LibraryInfo): string {
  const owner = displayOwner(lib);
  return owner ? `Upload to ${lib.name} (${owner})` : `Upload to ${lib.name}`;
}

function relativeTime(seconds: number | undefined): string {
  if (!seconds) return "";
  const diff = Math.max(0, Math.round(Date.now() / 1000 - seconds));
  if (diff < 60) return "just now";
  if (diff < 3600) return `${Math.round(diff / 60)} min ago`;
  if (diff < 86400) return `${Math.round(diff / 3600)} h ago`;
  return `${Math.round(diff / 86400)} d ago`;
}

export class LibraryCoordinator {
  private _payload: LibrariesPayload | null = null;
  private readonly _view: LibraryRailView | null;
  private readonly _authModal = new Modal("auth-modal");
  private readonly _uploadModal = new Modal("upload-modal");
  private readonly _adminModal = new Modal("admin-users-modal");
  private readonly _transport: UploadTransport;
  private readonly _reload: () => void;
  private readonly _deps: LibraryCoordinatorDeps;
  private _bound = false;
  private _authRules: AuthRules = DEFAULT_AUTH_RULES;

  private _loading = true;
  private _loadError: string | null = null;
  private _switchingLibraryId: string | null = null;
  private _renamingLibraryId: string | null = null;
  private _renameError: string | null = null;
  private _visibilityBusy = false;
  private _logoutBusy = false;
  private _accountError: string | null = null;
  private _focusSettingsInput = false;

  private _authMode: AuthMode = "login";
  private _authBusy = false;
  private _authAbort: AbortController | null = null;
  private _authCooldown = 0;
  private _authCooldownTimer: ReturnType<typeof setTimeout> | null = null;
  private _authContext: string | null = null;
  private _pendingAuthAction: PendingAuthAction | null = null;

  private _settingsLibraryId: string | null = null;
  private _accountOpen = false;
  private _adminOpen = false;
  private _adminLoading = false;
  private _adminUsers: AdminUserInfo[] | null = null;
  private _adminError: string | null = null;
  private _adminBusy: string | null = null;
  private _docListenersBound = false;

  private readonly _onDocClick = (e: MouseEvent): void => {
    if (!this._settingsLibraryId && !this._accountOpen) return;
    const target = e.target as HTMLElement | null;
    if (!target) return;
    let changed = false;
    if (
      this._settingsLibraryId &&
      !target.closest("#library-settings-popout") &&
      !target.closest("[data-rail-action='settings']")
    ) {
      this._settingsLibraryId = null;
      changed = true;
    }
    if (
      this._accountOpen &&
      !target.closest("#library-account-popout") &&
      !target.closest("[data-rail-action='profile']")
    ) {
      this._accountOpen = false;
      changed = true;
    }
    if (changed) this._render();
  };

  private readonly _onDocKeydown = (e: KeyboardEvent): void => {
    if (e.key !== "Escape") return;
    if (!this._settingsLibraryId && !this._accountOpen) return;
    this._settingsLibraryId = null;
    this._accountOpen = false;
    this._render();
    this._restorePopoutFocus();
  };

  private readonly _onDocReposition = (): void => {
    if (!this._settingsLibraryId && !this._accountOpen) return;
    this._render();
  };

  private readonly _onUnauthorized = (): void => {
    void this._handleUnauthorized();
  };

  private _uploadLibraryId: string | null = null;
  private _staged: PreparedSelection | null = null;
  private _uploadQuota: UploadQuota | null = null;
  private _openSessions: UploadSessionInfo[] = [];
  private _uploadJob: UploadJob | null = null;
  private _uploadJobState: UploadJobState = "idle";
  private _uploadSnapshot: UploadSnapshot | null = null;
  private _uploadImportedAny = false;
  private _uploadStarting = false;
  private _uploadCancelPending = false;
  private _uploadAuthHandled = false;
  private _uploadRefreshed = false;
  private _uploadRefreshCount = 0;
  private _uploadRefreshTimer: ReturnType<typeof setTimeout> | null = null;
  private _uploadRefreshPending = false;
  private _uploadRefreshFinal = false;
  private _uploadRefreshInFlight = false;
  private _uploadRowEls = new Map<string, HTMLElement>();
  private _ingestProblems: IngestProblemRow[] = [];
  private _ingestProblemsInFlight = false;
  private _ingestProblemsPending = false;

  private readonly _beforeUnload = (e: BeforeUnloadEvent): void => {
    if (!this._uploadActive()) return;
    e.preventDefault();
    e.returnValue = "Upload in progress";
  };

  constructor(deps: LibraryCoordinatorDeps = {}) {
    this._deps = deps;
    this._transport = deps.transport ?? createFetchUploadTransport();
    this._reload = deps.reload ?? (() => window.location.reload());
    const rail = document.getElementById("library-rail");
    this._view = rail ? new LibraryRailView(rail) : null;
  }

  /* ── Lifecycle ─────────────────────────────────────────── */

  bind(): void {
    if (this._bound) return;
    this._bound = true;

    const rail = document.getElementById("library-rail");
    if (rail) {
      rail.addEventListener("click", (e) => this._onRailClick(e));
      rail.addEventListener("dragover", (e) => this._onRailDragOver(e));
      rail.addEventListener("dragleave", (e) => this._onRailDragLeave(e));
      rail.addEventListener("drop", (e) => void this._onRailDrop(e));
    }

    // On the shared user port the Folders "+" button is the upload entry point
    // (the admin-port root-add modal is bound separately by the folder tree).
    byId<HTMLElement>("btn-add-root")?.addEventListener("click", () => {
      if (!this._payload || isAdminPrincipal(this._payload)) return;
      const id = getActiveLibraryId();
      if (id) this._openUploadModal(id);
    });

    const settings = document.getElementById("library-settings-popout");
    if (settings) {
      settings.addEventListener("click", (e) => this._onSettingsClick(e));
      settings.addEventListener("submit", (e) => void this._onSettingsSubmit(e));
    }
    const accountPopout = document.getElementById("library-account-popout");
    if (accountPopout) {
      accountPopout.addEventListener("click", (e) => this._onAccountPopoutClick(e));
    }
    const adminModal = this._adminModal.el;
    if (adminModal) {
      this._adminModal.bind(() => this._closeAdmin());
      adminModal.addEventListener("click", (e) => this._onAdminModalClick(e));
      adminModal.addEventListener("submit", (e) => void this._onAdminModalSubmit(e));
    }

    const authModal = this._authModal.el;
    if (authModal) {
      this._authModal.bind(() => this._closeAuth());
      authModal.addEventListener("click", (e) => this._onAuthModalClick(e));
      authModal.addEventListener("keydown", (e) => this._onAuthKeydown(e));
    }
    const authForm = byId<HTMLFormElement>("auth-form");
    authForm?.addEventListener("submit", (e) => void this._onAuthSubmit(e));
    byId<HTMLElement>("auth-modal-close")?.addEventListener("click", () =>
      this._closeAuth(),
    );
    byId<HTMLElement>("auth-cancel")?.addEventListener("click", () =>
      this._closeAuth(),
    );
    for (const id of ["auth-username", "auth-password", "auth-confirm"]) {
      const input = byId<HTMLInputElement>(id);
      input?.addEventListener("input", () => {
        this._hideAuthError();
        input.removeAttribute("aria-invalid");
      });
    }

    const uploadModal = this._uploadModal.el;
    if (uploadModal) {
      this._uploadModal.bind(() => this._onUploadClose());
    }
    for (const id of ["upload-modal-close", "upload-setup-cancel"]) {
      byId<HTMLElement>(id)?.addEventListener("click", () => this._onUploadClose());
    }
    byId<HTMLElement>("upload-choose-btn")?.addEventListener("click", () => {
      if (this._uploadActive()) return;
      byId<HTMLInputElement>("upload-folder-input")?.click();
    });
    const fileInput = byId<HTMLInputElement>("upload-folder-input");
    fileInput?.addEventListener("change", () => {
      const files = Array.from(fileInput.files ?? []);
      fileInput.value = "";
      if (files.length) void this._stageEntries(entriesFromFileList(files));
    });
    byId<HTMLElement>("upload-start-btn")?.addEventListener("click", () =>
      void this._startUpload(),
    );
    byId<HTMLElement>("upload-pause-btn")?.addEventListener("click", () =>
      void this._togglePause(),
    );
    byId<HTMLElement>("upload-cancel-btn")?.addEventListener("click", () =>
      void this._requestCancelUpload(),
    );
    byId<HTMLElement>("upload-keep-btn")?.addEventListener("click", () => {
      this._uploadCancelPending = false;
      if (this._uploadSnapshot) this._renderUploadProgress(this._uploadSnapshot);
    });
    byId<HTMLElement>("upload-retry-btn")?.addEventListener("click", () =>
      void this._retryUpload(),
    );
    byId<HTMLElement>("upload-login-btn")?.addEventListener("click", () =>
      this._onUploadAuthRequired(),
    );
    byId<HTMLElement>("upload-close-btn")?.addEventListener("click", () =>
      this._dismissUploadStatus(),
    );
    byId<HTMLElement>("upload-file-list")?.addEventListener("click", (e) => {
      const btn = (e.target as HTMLElement).closest<HTMLElement>("[data-upload-retry]");
      if (!btn) return;
      void this._retryUpload(btn.dataset.uploadRetry || undefined);
    });
    byId<HTMLElement>("upload-open-sessions")?.addEventListener("click", (e) => {
      const btn = (e.target as HTMLElement).closest<HTMLElement>("[data-upload-discard]");
      if (!btn?.dataset.uploadDiscard) return;
      void this._discardSession(btn.dataset.uploadDiscard);
    });

    const dropTarget = byId<HTMLElement>("upload-setup");
    if (dropTarget) {
      dropTarget.addEventListener("dragover", (e) => {
        if (this._uploadActive()) return;
        if (e.dataTransfer) {
          e.preventDefault();
          e.dataTransfer.dropEffect = "copy";
        }
        dropTarget.classList.add("drop-active");
      });
      dropTarget.addEventListener("dragleave", (e) => {
        const rel = e.relatedTarget as Node | null;
        if (rel && dropTarget.contains(rel)) return;
        dropTarget.classList.remove("drop-active");
      });
      dropTarget.addEventListener("drop", (e) => {
        e.preventDefault();
        dropTarget.classList.remove("drop-active");
        if (this._uploadActive() || !e.dataTransfer) return;
        void collectDroppedFiles(e.dataTransfer).then((entries) => {
          if (entries.length) void this._stageEntries(entries);
        });
      });
    }

    window.addEventListener("beforeunload", this._beforeUnload);
    window.addEventListener("trackspace:unauthorized", this._onUnauthorized);
  }

  /**
   * Load the visible libraries and select the active one. Must resolve before
   * Controller.init() starts its own requests.
   */
  async init(): Promise<LibrariesPayload | null> {
    this._loading = true;
    this._loadError = null;
    this._render();
    try {
      const payload = await (this._deps.loadSelection ?? loadLibrarySelection)();
      this._payload = payload;
      this._authRules = payload.auth_rules ?? DEFAULT_AUTH_RULES;
      this._loadError = null;
      return payload;
    } catch (err) {
      this._payload = null;
      this._loadError = errorMessage(err, "Could not load libraries");
      console.warn("Could not load libraries", err);
      return null;
    } finally {
      this._loading = false;
      this._render();
    }
  }

  /** Refetch /api/libraries and repaint the rail (keeps the active selection). */
  async refreshLibraries(): Promise<boolean> {
    try {
      const loader =
        this._deps.fetchLibraries ??
        (() =>
          api<LibrariesPayload>("/api/libraries", undefined, true, {
            timeoutMs: SUBMIT_TIMEOUT_MS,
          }));
      const payload = await loader();
      this._payload = payload;
      this._authRules = payload.auth_rules ?? DEFAULT_AUTH_RULES;
      this._loadError = null;
      this._render();
      return true;
    } catch (err) {
      toast(errorMessage(err, "Could not refresh libraries"), "error");
      return false;
    }
  }

  /* ── Rendering ─────────────────────────────────────────── */

  private _render(): void {
    if (this._settingsLibraryId && !this._findLibrary(this._settingsLibraryId)) {
      this._settingsLibraryId = null;
    }
    if (
      this._accountOpen &&
      !isAuthenticated(this._payload) &&
      !this._payload?.principal?.is_admin
    ) {
      this._accountOpen = false;
    }
    this._syncDocListeners();
    this._syncAddButton();
    this._syncReadOnlyHint();
    this._view?.render({
      payload: this._payload,
      activeLibraryId: getActiveLibraryId(),
      settingsLibraryId: this._settingsLibraryId,
      accountOpen: this._accountOpen,
      loading: this._loading,
      loadError: this._loadError,
      switchingLibraryId: this._switchingLibraryId,
      renamingLibraryId: this._renamingLibraryId,
      renameError: this._renameError,
      visibilityBusy: this._visibilityBusy,
      logoutBusy: this._logoutBusy,
      accountError: this._accountError,
      adminOpen: this._adminOpen,
      adminLoading: this._adminLoading,
      adminUsers: this._adminUsers,
      adminError: this._adminError,
      adminBusy: this._adminBusy,
    });
    document.body.classList.toggle(
      "rail-popout-open",
      !!(this._settingsLibraryId || this._accountOpen),
    );
    if (this._focusSettingsInput) {
      this._focusSettingsInput = false;
      const input = byId<HTMLInputElement>("library-settings-name-input");
      input?.focus();
      input?.select();
    }
  }

  /** Admin port: "+" adds a legacy root. User port: upload to the active library. */
  private _syncAddButton(): void {
    const btn = byId<HTMLButtonElement>("btn-add-root");
    if (!btn) return;
    if (isAdminPrincipal(this._payload)) {
      btn.classList.remove("hidden");
      btn.title = "Add root folder by path";
      btn.setAttribute("aria-label", "Add root folder");
      return;
    }
    const active = this._findLibrary(getActiveLibraryId());
    const canUpload = !!active && canManageLibrary(this._payload, active);
    btn.classList.toggle("hidden", !canUpload);
    btn.title = "Upload music";
    btn.setAttribute("aria-label", "Upload music");
  }

  /** Keep the shared-port badge honest once the visitor is logged in. */
  private _syncReadOnlyHint(): void {
    const badge = document.getElementById("readonly-indicator");
    if (!badge) return;
    badge.title = isAuthenticated(this._payload)
      ? "Shared port — you can upload to and manage your own library; admin-only edits are disabled"
      : "Shared port — log in to upload to and manage your own library";
  }

  private _syncDocListeners(): void {
    const need = !!(this._settingsLibraryId || this._accountOpen);
    if (need === this._docListenersBound) return;
    this._docListenersBound = need;
    if (need) {
      document.addEventListener("click", this._onDocClick, true);
      document.addEventListener("keydown", this._onDocKeydown);
      window.addEventListener("resize", this._onDocReposition);
      document.addEventListener("scroll", this._onDocReposition, true);
    } else {
      document.removeEventListener("click", this._onDocClick, true);
      document.removeEventListener("keydown", this._onDocKeydown);
      window.removeEventListener("resize", this._onDocReposition);
      document.removeEventListener("scroll", this._onDocReposition, true);
    }
  }

  private _returnFocusLibraryId: string | null = null;

  private _restorePopoutFocus(): void {
    if (this._returnFocusLibraryId) {
      const gear = Array.from(
        document.querySelectorAll<HTMLElement>(".library-settings-btn"),
      ).find((btn) => btn.dataset.libraryId === this._returnFocusLibraryId);
      if (gear) {
        gear.focus();
        return;
      }
    }
    document.querySelector<HTMLElement>(".library-profile-btn.logged-in")?.focus();
  }

  private _openSettings(libraryId: string): void {
    if (this._settingsLibraryId === libraryId) {
      this._closeSettings();
      return;
    }
    this._returnFocusLibraryId = libraryId;
    this._settingsLibraryId = libraryId;
    this._accountOpen = false;
    this._renameError = null;
    this._renamingLibraryId = null;
    this._focusSettingsInput = true;
    this._render();
  }

  private _closeSettings(): void {
    if (!this._settingsLibraryId) return;
    const id = this._settingsLibraryId;
    this._settingsLibraryId = null;
    this._renameError = null;
    this._render();
    const gear = Array.from(
      document.querySelectorAll<HTMLElement>(".library-settings-btn"),
    ).find((btn) => btn.dataset.libraryId === id);
    gear?.focus();
  }

  private _openAccount(): void {
    if (this._accountOpen) {
      this._closeAccount();
      return;
    }
    this._returnFocusLibraryId = null;
    this._accountOpen = true;
    this._accountError = null;
    this._settingsLibraryId = null;
    this._render();
    const panel = document.getElementById("library-account-popout");
    panel?.setAttribute("tabindex", "-1");
    panel?.focus();
  }

  private _closeAccount(): void {
    if (!this._accountOpen) return;
    this._accountOpen = false;
    this._accountError = null;
    this._render();
    document.querySelector<HTMLElement>(".library-profile-btn.logged-in")?.focus();
  }

  private _findLibrary(id: string | null | undefined): LibraryInfo | null {
    if (!id || !this._payload) return null;
    return this._payload.libraries.find((lib) => lib.id === id) ?? null;
  }

  private _onRailClick(e: MouseEvent): void {
    const target = e.target as HTMLElement;
    const actionEl = target.closest<HTMLElement>("[data-rail-action]");
    if (actionEl) {
      e.stopPropagation();
      const action = actionEl.dataset.railAction;
      const libraryId = actionEl.dataset.libraryId;
      if (action === "login") this._openAuth("login");
      else if (action === "retry-libraries") void this._retryLoadLibraries();
      else if (action === "profile") this._openAccount();
      else if (action === "logout") void this._logout();
      else if (action === "settings" && libraryId) this._openSettings(libraryId);
      else if (action === "close-settings") this._closeSettings();
      else if (action === "upload" && libraryId) this._openUploadModal(libraryId);
      else if (action === "toggle-visibility" && libraryId) {
        void this._toggleVisibility(libraryId);
      }
      return;
    }
    const row = target.closest<HTMLElement>(".library-row");
    if (row?.dataset.libraryId) {
      this._selectLibrary(row.dataset.libraryId);
    }
  }

  private _onAccountPopoutClick(e: MouseEvent): void {
    const target = e.target as HTMLElement;
    const actionEl = target.closest<HTMLElement>("[data-rail-action]");
    if (!actionEl) return;
    e.stopPropagation();
    const action = actionEl.dataset.railAction;
    if (action === "close-account") this._closeAccount();
    else if (action === "logout") void this._logout();
    else if (action === "open-admin") this._openAdmin();
  }

  private _onAdminModalClick(e: MouseEvent): void {
    const target = e.target as HTMLElement;
    if (
      target.closest("#admin-users-close") ||
      target.closest("[data-admin-action='close']")
    ) {
      this._closeAdmin();
      return;
    }
    const delBtn = target.closest<HTMLElement>("[data-admin-action='delete']");
    if (!delBtn) return;
    const userId = Number(delBtn.dataset.userId);
    if (!Number.isFinite(userId)) return;
    void this._adminDeleteUser(userId, delBtn.dataset.username ?? "");
  }

  private async _onAdminModalSubmit(e: Event): Promise<void> {
    e.preventDefault();
    const form = (e.target as HTMLElement).closest<HTMLFormElement>("form");
    if (!form || !form.dataset.userId) return;
    const userId = Number(form.dataset.userId);
    if (!Number.isFinite(userId)) return;
    if (form.classList.contains("admin-user-rename-form")) {
      const input = form.querySelector<HTMLInputElement>(".admin-user-name-input");
      const name = (input?.value ?? "").trim();
      if (!name) {
        this._adminError = "Library name cannot be empty";
        this._render();
        return;
      }
      await this._adminRenameLibrary(userId, name);
      return;
    }
    if (form.classList.contains("admin-user-password-form")) {
      const input = form.querySelector<HTMLInputElement>(".admin-user-password-input");
      const password = input?.value ?? "";
      if (!password) {
        this._adminError = "Password is required";
        this._render();
        return;
      }
      await this._adminResetPassword(userId, password);
    }
  }

  private _openAdmin(): void {
    if (this._adminOpen) return;
    this._accountOpen = false;
    this._settingsLibraryId = null;
    this._adminOpen = true;
    this._adminUsers = null;
    this._adminError = null;
    this._adminBusy = null;
    this._adminLoading = true;
    this._adminModal.open();
    this._render();
    void this._loadAdminUsers();
  }

  private _closeAdmin(): void {
    if (!this._adminOpen) return;
    this._adminOpen = false;
    this._adminLoading = false;
    this._adminUsers = null;
    this._adminError = null;
    this._adminBusy = null;
    this._adminModal.close();
    this._render();
  }

  private async _loadAdminUsers(): Promise<void> {
    if (!this._adminOpen) return;
    this._adminLoading = true;
    this._render();
    try {
      const res = await api<AdminUsersPayload>(
        "/api/admin/users",
        undefined,
        true,
        { timeoutMs: SUBMIT_TIMEOUT_MS },
      );
      if (!this._adminOpen) return;
      this._adminUsers = res.users ?? [];
    } catch (err) {
      if (!this._adminOpen) return;
      this._adminError = errorMessage(err, "Could not load users");
    } finally {
      if (this._adminOpen) {
        this._adminLoading = false;
        this._render();
      }
    }
  }

  private async _adminRenameLibrary(userId: number, name: string): Promise<void> {
    const user = this._adminUsers?.find((u) => u.id === userId);
    const libraryId = user?.library?.id;
    if (!libraryId) return;
    if (this._adminBusy) return;
    this._adminBusy = `rename:${userId}`;
    this._adminError = null;
    this._render();
    try {
      await postJSON<{ ok: boolean; name?: string }>(
        `/api/libraries/${encodeURIComponent(libraryId)}/rename`,
        { name },
        true,
        { timeoutMs: SUBMIT_TIMEOUT_MS },
      );
      await Promise.all([this._loadAdminUsers(), this.refreshLibraries()]);
      toast(`Renamed library to “${name}”`, "ok");
    } catch (err) {
      this._adminError = errorMessage(err, "Could not rename library");
    } finally {
      this._adminBusy = null;
      this._render();
    }
  }

  private async _adminResetPassword(
    userId: number,
    password: string,
  ): Promise<void> {
    if (this._adminBusy) return;
    this._adminBusy = `password:${userId}`;
    this._adminError = null;
    this._render();
    try {
      await postJSON<{ ok: boolean }>(
        `/api/admin/users/${userId}/password`,
        { password },
        true,
        { timeoutMs: SUBMIT_TIMEOUT_MS },
      );
      await this._loadAdminUsers();
      toast("Password updated", "ok");
    } catch (err) {
      this._adminError = errorMessage(err, "Could not reset password");
    } finally {
      this._adminBusy = null;
      this._render();
    }
  }

  private async _adminDeleteUser(userId: number, username: string): Promise<void> {
    if (this._adminBusy) return;
    const label = username || "this user";
    const confirmed =
      typeof window.confirm === "function"
        ? window.confirm(
            `Delete “${label}”? Their library will be archived and the account removed.`,
          )
        : true;
    if (!confirmed) return;
    this._adminBusy = `delete:${userId}`;
    this._adminError = null;
    this._render();
    try {
      await api<{
        ok: boolean;
        archived?: boolean;
      }>(
        `/api/admin/users/${userId}`,
        { method: "DELETE" },
        true,
        { timeoutMs: SUBMIT_TIMEOUT_MS },
      );
      await this.refreshLibraries();
      await this._ensureActiveLibraryVisible();
      await this._loadAdminUsers();
      toast(`Deleted ${label}`, "ok");
    } catch (err) {
      this._adminError = errorMessage(err, "Could not delete user");
    } finally {
      this._adminBusy = null;
      this._render();
    }
  }

  private _onSettingsClick(e: MouseEvent): void {
    const target = e.target as HTMLElement;
    const actionEl = target.closest<HTMLElement>("[data-rail-action]");
    if (!actionEl) return;
    e.stopPropagation();
    const action = actionEl.dataset.railAction;
    const libraryId = actionEl.dataset.libraryId;
    if (action === "close-settings") this._closeSettings();
    else if (action === "upload" && libraryId) this._openUploadModal(libraryId);
    else if (action === "toggle-visibility" && libraryId) {
      void this._toggleVisibility(libraryId);
    }
  }

  private async _retryLoadLibraries(): Promise<void> {
    if (this._loading) return;
    this._loading = true;
    this._loadError = null;
    this._render();
    try {
      const loader = this._deps.loadSelection ?? loadLibrarySelection;
      this._payload = await loader();
      this._authRules = this._payload.auth_rules ?? DEFAULT_AUTH_RULES;
      this._loadError = null;
    } catch (err) {
      this._loadError = errorMessage(err, "Could not load libraries");
    } finally {
      this._loading = false;
      this._render();
    }
  }

  private async _onSettingsSubmit(e: Event): Promise<void> {
    e.preventDefault();
    const form = (e.target as HTMLElement).closest<HTMLFormElement>(
      ".library-settings-form",
    );
    if (!form) return;
    const libraryId = this._settingsLibraryId;
    if (!libraryId || this._renamingLibraryId) return;
    const input = form.querySelector<HTMLInputElement>(
      ".library-settings-name-input",
    );
    const name = (input?.value ?? "").trim();
    if (!name) {
      this._renameError = "Name cannot be empty";
      this._focusSettingsInput = true;
      this._render();
      return;
    }
    await this._renameLibrary(libraryId, name);
  }

  private async _renameLibrary(libraryId: string, name: string): Promise<void> {
    const lib = this._findLibrary(libraryId);
    if (!lib) return;
    if (lib.name === name) return;
    const duplicate = this._payload?.libraries.some(
      (other) =>
        other.id !== libraryId &&
        displayOwner(other) === displayOwner(lib) &&
        other.name.trim().toLowerCase() === name.toLowerCase(),
    );
    if (duplicate) {
      this._renameError = "You already have a library with that name";
      this._focusSettingsInput = true;
      this._render();
      return;
    }
    this._renamingLibraryId = libraryId;
    this._renameError = null;
    this._render();
    try {
      const res = await postJSON<{ ok: boolean; name?: string }>(
        `/api/libraries/${encodeURIComponent(libraryId)}/rename`,
        { name },
        true,
        { timeoutMs: SUBMIT_TIMEOUT_MS },
      );
      lib.name = res.name ?? name;
      this._renamingLibraryId = null;
      this._renameError = null;
      this._focusSettingsInput = true;
      this._render();
      if (this._uploadLibraryId === libraryId) {
        const title = byId<HTMLElement>("upload-modal-title");
        if (title) title.textContent = `Upload music — ${lib.name}`;
        const target = byId<HTMLElement>("upload-target");
        if (target) {
          target.textContent = destinationLabel(lib);
        }
      }
    } catch (err) {
      this._renamingLibraryId = null;
      this._renameError = errorMessage(err, "Could not rename library");
      this._focusSettingsInput = true;
      this._render();
    }
  }

  private _selectLibrary(id: string): void {
    if (this._switchingLibraryId) return;
    const previous = getActiveLibraryId();
    if (id === previous) {
      // Clicking the already-active library is a no-op (no reload flash).
      this._render();
      return;
    }
    setActiveLibraryId(id);
    this._switchingLibraryId = id;
    // Highlight the new row immediately while the controller swaps the data.
    this._render();
    const switchFn = this._deps.onSelectLibrary;
    if (!switchFn) {
      this._reload();
      return;
    }
    void Promise.resolve(switchFn(id))
      .then(() => {
        if (this._switchingLibraryId === id) {
          this._switchingLibraryId = null;
          this._render();
        }
      })
      .catch((err) => {
        // Keep the rail and the canvas in agreement: revert the optimistic
        // selection instead of reloading into a broken library.
        if (this._switchingLibraryId === id) {
          setActiveLibraryId(previous);
          this._switchingLibraryId = null;
          this._render();
          toast(errorMessage(err, "Could not switch library"), "error");
        }
      });
  }

  private async _ensureActiveLibraryVisible(): Promise<void> {
    const activeId = getActiveLibraryId();
    const visible = this._payload?.libraries ?? [];
    if (activeId && visible.some((lib) => lib.id === activeId)) return;
    const fallback =
      this._payload?.default_library_id ?? visible[0]?.id ?? null;
    if (!fallback) return;
    setActiveLibraryId(fallback);
    this._render();
    const switchFn = this._deps.onSelectLibrary;
    if (switchFn) {
      try {
        await switchFn(fallback);
      } catch (err) {
        toast(errorMessage(err, "Could not switch library"), "error");
        this._reload();
      }
    }
  }

  /* ── Auth ──────────────────────────────────────────────── */

  private _openAuth(
    mode: AuthMode,
    opts: { context?: string; pending?: PendingAuthAction } = {},
  ): void {
    if (this._authCooldownTimer) {
      clearTimeout(this._authCooldownTimer);
      this._authCooldownTimer = null;
    }
    this._authCooldown = 0;
    this._authMode = mode;
    this._authBusy = false;
    this._authAbort = null;
    this._authContext = opts.context ?? null;
    this._pendingAuthAction = opts.pending ?? null;
    this._hideAuthError();
    this._clearFieldInvalid();
    const password = byId<HTMLInputElement>("auth-password");
    const confirm = byId<HTMLInputElement>("auth-confirm");
    if (password) password.value = "";
    if (confirm) confirm.value = "";
    this._resetPasswordVisibility();
    this._renderAuthMode();
    this._authModal.open();
    const username = byId<HTMLInputElement>("auth-username");
    const focusTarget =
      mode === "login" && username && username.value.trim()
        ? byId<HTMLInputElement>("auth-password")
        : username;
    focusTarget?.focus();
  }

  private _closeAuth(): void {
    const controller = this._authAbort;
    this._authAbort = null;
    controller?.abort();
    if (this._authCooldownTimer) {
      clearTimeout(this._authCooldownTimer);
      this._authCooldownTimer = null;
    }
    this._authCooldown = 0;
    this._authBusy = false;
    this._hideAuthError();
    this._clearFieldInvalid();
    this._pendingAuthAction = null;
    this._uploadAuthHandled = false;
    this._authModal.close();
    this._renderAuthMode();
  }

  private _resetPasswordVisibility(): void {
    for (const [inputId, btnId] of [
      ["auth-password", "auth-password-toggle"],
      ["auth-confirm", "auth-confirm-toggle"],
    ] as const) {
      const input = byId<HTMLInputElement>(inputId);
      const btn = byId<HTMLButtonElement>(btnId);
      if (input) input.type = "password";
      if (btn) {
        btn.textContent = "Show";
        btn.setAttribute("aria-label", `Show ${inputId === "auth-confirm" ? "password confirmation" : "password"}`);
        btn.setAttribute("aria-pressed", "false");
      }
    }
  }

  private _togglePasswordVisibility(inputId: string, btnId: string): void {
    const input = byId<HTMLInputElement>(inputId);
    const btn = byId<HTMLButtonElement>(btnId);
    if (!input || !btn) return;
    const show = input.type === "password";
    input.type = show ? "text" : "password";
    btn.textContent = show ? "Hide" : "Show";
    btn.setAttribute("aria-pressed", String(show));
    btn.setAttribute(
      "aria-label",
      `${show ? "Hide" : "Show"} ${inputId === "auth-confirm" ? "password confirmation" : "password"}`,
    );
  }

  private _renderAuthMode(): void {
    const register = this._authMode === "register";
    for (const tab of document.querySelectorAll<HTMLElement>("[data-auth-tab]")) {
      const active = tab.dataset.authTab === this._authMode;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
    }
    const title = byId<HTMLElement>("auth-modal-title");
    if (title) title.textContent = register ? "Create account" : "Log in";
    const subtitle = byId<HTMLElement>("auth-modal-subtitle");
    if (subtitle) {
      subtitle.textContent =
        this._authContext ??
        (register
          ? "Create an account and your own music library."
          : "Access your own library and uploads.");
    }
    const form = byId<HTMLFormElement>("auth-form");
    form?.setAttribute("aria-labelledby", register ? "auth-tab-register" : "auth-tab-login");
    byId<HTMLElement>("auth-confirm-row")?.classList.toggle("hidden", !register);
    const password = byId<HTMLInputElement>("auth-password");
    if (password) {
      password.autocomplete = register ? "new-password" : "current-password";
    }
    const rules = this._authRules;
    const usernameHint = byId<HTMLElement>("auth-username-hint");
    if (usernameHint) {
      usernameHint.textContent = `${rules.username_min}–${rules.username_max} characters: ${rules.username_charset}`;
      usernameHint.classList.toggle("hidden", !register);
    }
    const passwordHint = byId<HTMLElement>("auth-password-hint");
    if (passwordHint) {
      passwordHint.textContent = `At least ${rules.password_min} characters`;
      passwordHint.classList.toggle("hidden", !register);
    }
    const username = byId<HTMLInputElement>("auth-username");
    if (username) {
      username.maxLength = rules.username_max;
      username.minLength = register ? rules.username_min : 0;
      username.required = true;
    }
    if (password) {
      password.maxLength = rules.password_max;
      password.minLength = register ? rules.password_min : 0;
      password.required = true;
    }
    const submit = byId<HTMLButtonElement>("auth-submit");
    if (submit) {
      submit.disabled = this._authBusy || this._authCooldown > 0;
      if (this._authCooldown > 0) {
        submit.textContent = `Try again in ${this._authCooldown}s`;
      } else if (this._authBusy) {
        submit.textContent = register ? "Creating account…" : "Logging in…";
      } else {
        submit.textContent = register ? "Sign up" : "Log in";
      }
    }
    const cancel = byId<HTMLButtonElement>("auth-cancel");
    if (cancel) cancel.textContent = this._authBusy ? "Cancel request" : "Cancel";
  }

  private _onAuthModalClick(e: MouseEvent): void {
    const target = e.target as HTMLElement;
    if (target.closest("[data-auth-close]")) {
      this._closeAuth();
      return;
    }
    if (target.closest("#auth-password-toggle")) {
      this._togglePasswordVisibility("auth-password", "auth-password-toggle");
      return;
    }
    if (target.closest("#auth-confirm-toggle")) {
      this._togglePasswordVisibility("auth-confirm", "auth-confirm-toggle");
      return;
    }
    const tab = target.closest<HTMLElement>("[data-auth-tab]");
    if (tab?.dataset.authTab === "login" || tab?.dataset.authTab === "register") {
      this._switchAuthMode(tab.dataset.authTab);
    }
  }

  private _onAuthKeydown(e: KeyboardEvent): void {
    const tab = (e.target as HTMLElement).closest<HTMLElement>("[data-auth-tab]");
    if (!tab) return;
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
    e.preventDefault();
    const modes: AuthMode[] = ["login", "register"];
    let idx = modes.indexOf(this._authMode);
    if (e.key === "ArrowLeft") idx = (idx + modes.length - 1) % modes.length;
    else if (e.key === "ArrowRight") idx = (idx + 1) % modes.length;
    else if (e.key === "Home") idx = 0;
    else idx = modes.length - 1;
    this._switchAuthMode(modes[idx], true);
  }

  private _switchAuthMode(mode: AuthMode, focusTab = false): void {
    if (this._authBusy) return;
    if (this._authMode === mode) return;
    this._authMode = mode;
    this._hideAuthError();
    this._clearFieldInvalid();
    const password = byId<HTMLInputElement>("auth-password");
    const confirm = byId<HTMLInputElement>("auth-confirm");
    if (password) password.value = "";
    if (confirm) confirm.value = "";
    this._resetPasswordVisibility();
    this._renderAuthMode();
    if (focusTab) {
      document
        .querySelector<HTMLElement>(
          `[data-auth-tab='${mode}']`,
        )
        ?.focus();
    }
  }

  private _clearFieldInvalid(): void {
    for (const id of ["auth-username", "auth-password", "auth-confirm"]) {
      byId<HTMLElement>(id)?.removeAttribute("aria-invalid");
      byId<HTMLElement>(id)?.classList.remove("invalid");
    }
  }

  private _hideAuthError(): void {
    const error = byId<HTMLElement>("auth-error");
    if (!error) return;
    error.textContent = "";
    error.classList.add("hidden");
  }

  private _showAuthError(message: string, field: AuthField = null): void {
    const error = byId<HTMLElement>("auth-error");
    if (!error) return;
    error.textContent = message;
    error.classList.remove("hidden");
    this._clearFieldInvalid();
    if (field) {
      const input = byId<HTMLElement>(`auth-${field}`);
      input?.setAttribute("aria-invalid", "true");
      input?.classList.add("invalid");
      input?.focus();
    }
  }

  private _setAuthBusy(busy: boolean): void {
    this._authBusy = busy;
    this._renderAuthMode();
  }

  private _startAuthCooldown(seconds: number): void {
    if (this._authCooldownTimer) clearTimeout(this._authCooldownTimer);
    this._authCooldown = Math.max(1, Math.ceil(seconds));
    this._renderAuthMode();
    const tick = () => {
      this._authCooldown = Math.max(0, this._authCooldown - 1);
      this._renderAuthMode();
      if (this._authCooldown > 0) {
        this._authCooldownTimer = setTimeout(tick, 1000);
      } else {
        this._authCooldownTimer = null;
        this._hideAuthError();
      }
    };
    this._authCooldownTimer = setTimeout(tick, 1000);
  }

  private _validateAuthForm(
    username: string,
    password: string,
    confirm: string,
  ): { field: AuthField; message: string } | null {
    const rules = this._authRules;
    const register = this._authMode === "register";
    if (!username) return { field: "username", message: "Username is required" };
    if (register) {
      if (
        username.length < rules.username_min ||
        username.length > rules.username_max
      ) {
        return {
          field: "username",
          message: `Username must be ${rules.username_min}–${rules.username_max} characters`,
        };
      }
      if (!/^[A-Za-z0-9_.-]+$/.test(username)) {
        return {
          field: "username",
          message: `Username can only use ${rules.username_charset}`,
        };
      }
      if (username.toLowerCase() === rules.reserved_username.toLowerCase()) {
        return {
          field: "username",
          message: `Username “${rules.reserved_username}” is reserved`,
        };
      }
    }
    if (!password) return { field: "password", message: "Password is required" };
    if (register) {
      if (password.length < rules.password_min) {
        return {
          field: "password",
          message: `Password must be at least ${rules.password_min} characters`,
        };
      }
      if (password.length > rules.password_max) {
        return {
          field: "password",
          message: `Password must be at most ${rules.password_max} characters`,
        };
      }
      if (password !== confirm) {
        return { field: "confirm", message: "Passwords do not match" };
      }
    }
    return null;
  }

  private async _onAuthSubmit(e: Event): Promise<void> {
    e.preventDefault();
    if (this._authBusy || this._authCooldown > 0) return;
    const username = (byId<HTMLInputElement>("auth-username")?.value ?? "").trim();
    const password = byId<HTMLInputElement>("auth-password")?.value ?? "";
    const confirm = byId<HTMLInputElement>("auth-confirm")?.value ?? "";
    const invalid = this._validateAuthForm(username, password, confirm);
    if (invalid) {
      this._showAuthError(invalid.message, invalid.field);
      return;
    }
    this._hideAuthError();
    this._clearFieldInvalid();
    this._setAuthBusy(true);
    const controller = new AbortController();
    this._authAbort = controller;
    const url =
      this._authMode === "register" ? "/api/auth/register" : "/api/auth/login";
    try {
      const res = await postJSON<AuthResponse>(
        url,
        { username, password },
        true,
        { timeoutMs: AUTH_TIMEOUT_MS, signal: controller.signal },
      );
      if (this._authAbort !== controller) return;
      if (res && res.authenticated === false) {
        throw new Error(
          "Couldn't save your session — make sure cookies are allowed for this site.",
        );
      }
      this._authAbort = null;
      this._authBusy = false;
      this._authContext = null;
      this._renderAuthMode();
      this._authModal.close();
      await this._afterAuthChange();
    } catch (err) {
      if (this._authAbort !== controller) return;
      this._authAbort = null;
      this._setAuthBusy(false);
      if (controller.signal.aborted) return;
      this._handleAuthError(err);
    }
  }

  private _handleAuthError(err: unknown): void {
    const message = errorMessage(err, "Could not complete the request");
    const field =
      err instanceof ApiError &&
      (err.field === "username" || err.field === "password")
        ? err.field
        : null;
    this._showAuthError(message, field);
    if (err instanceof ApiError && err.status === 429) {
      this._startAuthCooldown(err.retryAfterSeconds ?? 60);
    }
  }

  private async _afterAuthChange(): Promise<void> {
    const pending = this._pendingAuthAction;
    this._pendingAuthAction = null;
    const ok = await this.refreshLibraries();
    if (!ok) {
      this._reload();
      return;
    }
    await this._ensureActiveLibraryVisible();
    if (pending?.kind === "resume-upload") {
      this._uploadAuthHandled = false;
      this._showProgressPanel();
      if (this._uploadJob) await this._retryUpload();
      return;
    }
    if (pending?.kind === "upload" && pending.libraryId) {
      const lib = this._findLibrary(pending.libraryId);
      if (lib && canManageLibrary(this._payload, lib)) {
        this._openUploadModal(pending.libraryId, { skipAuth: true });
        if (pending.entries?.length) await this._stageEntries(pending.entries);
      }
    }
  }

  private async _logout(): Promise<void> {
    if (this._logoutBusy) return;
    this._logoutBusy = true;
    this._accountError = null;
    this._render();
    try {
      const res = await postJSON<AuthResponse>(
        "/api/auth/logout",
        {},
        true,
        { timeoutMs: SUBMIT_TIMEOUT_MS },
      );
      if (res && res.authenticated === true) {
        throw new Error("Could not log out — try again");
      }
      this._logoutBusy = false;
      this._accountOpen = false;
      await this.refreshLibraries();
      await this._ensureActiveLibraryVisible();
      this._render();
      toast("Logged out", "ok");
    } catch (err) {
      this._logoutBusy = false;
      this._accountError = errorMessage(err, "Could not log out");
      this._render();
    }
  }

  private async _handleUnauthorized(): Promise<void> {
    if (this._authModal.isOpen()) return;
    const wasLoggedIn =
      isAuthenticated(this._payload) || !!this._payload?.principal?.is_admin;
    await this.refreshLibraries();
    if (wasLoggedIn && !isAuthenticated(this._payload)) {
      toast("Your session expired — please log in again", "warn");
      this._openAuth("login", { context: "Your session expired. Log in to continue." });
    }
  }

  /* ── Library visibility ────────────────────────────────── */

  private async _toggleVisibility(libraryId: string): Promise<void> {
    if (this._visibilityBusy) return;
    const lib = this._findLibrary(libraryId);
    if (!lib) return;
    const next = lib.visibility === "private" ? "public" : "private";
    this._visibilityBusy = true;
    this._render();
    const ok = await this._setVisibility(libraryId, next);
    this._visibilityBusy = false;
    this._render();
    if (!ok) return;
    if (next === "private") {
      toast(`“${lib.name}” is now private`, "ok");
    } else {
      toast(`“${lib.name}” is now public`, "ok");
    }
  }

  private async _setVisibility(
    libraryId: string,
    visibility: "public" | "private",
  ): Promise<boolean> {
    const lib = this._findLibrary(libraryId);
    if (lib && lib.visibility === visibility) return true;
    try {
      const res = await postJSON<{
        ok: boolean;
        visibility?: "public" | "private";
      }>(
        `/api/libraries/${encodeURIComponent(libraryId)}/visibility`,
        { visibility },
        true,
        { timeoutMs: SUBMIT_TIMEOUT_MS },
      );
      if (lib) lib.visibility = res.visibility ?? visibility;
      this._render();
      if (this._uploadLibraryId === libraryId) this._renderUploadSetup();
      return true;
    } catch (err) {
      toast(errorMessage(err, "Could not change visibility"), "error");
      return false;
    }
  }

  /* ── Upload flow ───────────────────────────────────────── */

  private _uploadActive(): boolean {
    return (
      this._uploadJobState === "uploading" || this._uploadJobState === "paused"
    );
  }

  private _showProgressPanel(): void {
    if (this._uploadSnapshot) {
      this._renderUploadProgress(this._uploadSnapshot);
    }
    this._deps.onShowProgress?.();
  }

  /** Open the non-blocking upload chooser, or focus an active upload's panel. */
  private _openUploadModal(
    libraryId: string,
    opts: { skipAuth?: boolean } = {},
  ): string | null {
    const lib = this._findLibrary(libraryId);
    if (!lib) return null;
    if (!opts.skipAuth && !isAuthenticated(this._payload)) {
      this._openAuth("login", {
        context: "Log in to upload music to your library.",
        pending: { kind: "upload", libraryId },
      });
      return null;
    }
    if (!canManageLibrary(this._payload, lib)) {
      toast("You can't upload to this library", "error");
      return null;
    }
    if (this._uploadJob && this._uploadActive()) {
      if (this._uploadLibraryId !== libraryId) {
        const active = this._findLibrary(this._uploadLibraryId);
        toast(
          `An upload to “${active?.name ?? "another library"}” is still running`,
          "warn",
        );
      }
      this._showProgressPanel();
      return this._uploadLibraryId;
    }
    this._uploadLibraryId = libraryId;
    this._resetUploadState();
    const title = byId<HTMLElement>("upload-modal-title");
    if (title) title.textContent = `Upload music — ${lib.name}`;
    const target = byId<HTMLElement>("upload-target");
    if (target) {
      target.textContent = destinationLabel(lib);
    }
    const privateBox = byId<HTMLInputElement>("upload-private-checkbox");
    if (privateBox) {
      privateBox.checked = lib.visibility === "private";
      privateBox.disabled = false;
    }
    this._renderUploadSetup();
    this._uploadModal.open();
    byId<HTMLElement>("upload-choose-btn")?.focus();
    void Promise.all([
      this._loadOpenSessions(libraryId),
      this._loadUploadQuota(libraryId),
    ]).then(() => {
      if (this._uploadLibraryId === libraryId) this._renderUploadSetup();
    });
    return libraryId;
  }

  private _resetUploadState(): void {
    this._uploadJob = null;
    this._uploadJobState = "idle";
    this._uploadSnapshot = null;
    this._uploadImportedAny = false;
    this._uploadStarting = false;
    this._uploadCancelPending = false;
    this._uploadAuthHandled = false;
    this._uploadRefreshed = false;
    this._resetUploadRefresh();
    this._staged = null;
    this._uploadQuota = null;
    this._openSessions = [];
    this._uploadRowEls.clear();
    this._ingestProblems = [];
    this._ingestProblemsPending = false;
    this._deps.onUploadProgress?.(null);
    byId<HTMLElement>("upload-setup")?.classList.remove("hidden");
    byId<HTMLElement>("upload-setup")?.classList.remove("drop-active");
    byId<HTMLElement>("upload-section")?.classList.add("hidden");
    const summary = byId<HTMLElement>("upload-staged-summary");
    if (summary) summary.textContent = "";
    const preview = byId<HTMLElement>("upload-staged-preview");
    if (preview) {
      preview.replaceChildren();
      preview.classList.add("hidden");
    }
    const ignored = byId<HTMLElement>("upload-ignored");
    if (ignored) {
      ignored.textContent = "";
      ignored.classList.add("hidden");
    }
    const sessions = byId<HTMLElement>("upload-open-sessions");
    if (sessions) {
      sessions.replaceChildren();
      sessions.classList.add("hidden");
    }
    const resume = byId<HTMLElement>("upload-resume-hint");
    if (resume) {
      resume.textContent = "";
      resume.classList.add("hidden");
    }
    const quotaWarning = byId<HTMLElement>("upload-quota-warning");
    if (quotaWarning) {
      quotaWarning.textContent = "";
      quotaWarning.classList.add("hidden");
    }
    const result = byId<HTMLElement>("upload-result");
    if (result) {
      result.textContent = "";
      result.classList.add("hidden");
    }
    byId<HTMLElement>("upload-file-list")?.replaceChildren();
  }

  private async _loadOpenSessions(libraryId: string): Promise<void> {
    try {
      const res = await this._transport.listOpenSessions(libraryId);
      if (this._uploadLibraryId !== libraryId) return;
      this._openSessions = res?.sessions ?? [];
    } catch {
      if (this._uploadLibraryId !== libraryId) return;
      this._openSessions = [];
    }
  }

  private async _loadUploadQuota(libraryId: string): Promise<void> {
    if (!this._transport.quota) {
      this._uploadQuota = null;
      return;
    }
    try {
      const quota = await this._transport.quota(libraryId);
      if (this._uploadLibraryId !== libraryId) return;
      this._uploadQuota = quota;
    } catch {
      if (this._uploadLibraryId !== libraryId) return;
      this._uploadQuota = null;
    }
  }

  private async _discardSession(uploadId: string): Promise<void> {
    try {
      await this._transport.abort(uploadId, this._uploadLibraryId ?? "");
      this._openSessions = this._openSessions.filter(
        (s) => s.upload_id !== uploadId,
      );
      this._renderUploadSetup();
      toast("Unfinished upload discarded", "ok");
    } catch (err) {
      toast(errorMessage(err, "Could not discard upload"), "error");
    }
  }

  private async _stageEntries(entries: RawFileEntry[]): Promise<void> {
    const libraryId = this._uploadLibraryId;
    if (!libraryId) return;
    if (!this._payload || !isAuthenticated(this._payload)) {
      this._openAuth("login", {
        context: "Log in to upload music to your library.",
        pending: { kind: "upload", libraryId, entries },
      });
      return;
    }
    const prepared = prepareSelection(entries);
    this._staged = prepared;
    await Promise.all([
      this._loadOpenSessions(libraryId),
      this._loadUploadQuota(libraryId),
    ]);
    if (this._uploadLibraryId !== libraryId) return;
    this._renderUploadSetup();
  }

  private _renderUploadSetup(): void {
    const staged = this._staged;
    const summary = byId<HTMLElement>("upload-staged-summary");
    const preview = byId<HTMLElement>("upload-staged-preview");
    const ignored = byId<HTMLElement>("upload-ignored");
    const resume = byId<HTMLElement>("upload-resume-hint");
    const quotaWarning = byId<HTMLElement>("upload-quota-warning");
    const start = byId<HTMLButtonElement>("upload-start-btn");

    if (!staged) {
      if (quotaWarning) {
        quotaWarning.textContent = "";
        quotaWarning.classList.add("hidden");
      }
      if (summary) summary.textContent = "No folder selected yet.";
      if (preview) {
        preview.replaceChildren();
        preview.classList.add("hidden");
      }
      ignored?.classList.add("hidden");
      if (resume) {
        if (this._openSessions.length > 0) {
          resume.textContent =
            "Select the same folder to resume an unfinished upload, or discard it below.";
          resume.classList.remove("hidden");
        } else {
          resume.textContent = "";
          resume.classList.add("hidden");
        }
      }
      if (start) start.disabled = true;
      this._renderOpenSessions();
      return;
    }

    const totalBytes = staged.accepted.reduce((sum, file) => sum + file.size, 0);
    const count = staged.accepted.length;
    if (summary) {
      summary.textContent =
        count > 0
          ? `${count} audio file${count === 1 ? "" : "s"} · ${formatBytes(totalBytes)} selected`
          : "No supported audio files selected.";
    }
    if (preview) {
      preview.replaceChildren();
      const shown = staged.accepted.slice(0, 5);
      for (const file of shown) {
        const item = document.createElement("li");
        item.textContent = file.relpath;
        item.title = file.relpath;
        preview.append(item);
      }
      if (staged.accepted.length > shown.length) {
        const more = document.createElement("li");
        more.className = "upload-staged-more";
        more.textContent = `… and ${staged.accepted.length - shown.length} more`;
        preview.append(more);
      }
      preview.classList.toggle("hidden", shown.length === 0);
    }
    if (ignored) {
      if (staged.ignored.length > 0) {
        ignored.textContent = `${staged.ignored.length} non-audio file${
          staged.ignored.length === 1 ? "" : "s"
        } will be ignored.`;
        ignored.classList.remove("hidden");
      } else {
        ignored.textContent = "";
        ignored.classList.add("hidden");
      }
    }
    if (resume) {
      const match = matchLatestOpenSession(
        staged.accepted.map((file) => ({ relpath: file.relpath, size: file.size })),
        this._openSessions,
      );
      if (match && match.files.size > 0) {
        resume.textContent = `Resuming ${match.files.size} file${
          match.files.size === 1 ? "" : "s"
        } from an earlier upload.`;
        resume.classList.remove("hidden");
      } else if (this._openSessions.length > 0) {
        resume.textContent =
          "An unfinished upload is available for a different selection.";
        resume.classList.remove("hidden");
      } else {
        resume.textContent = "";
        resume.classList.add("hidden");
      }
    }
    if (quotaWarning) {
      const quota = this._uploadQuota;
      if (quota && quota.used_bytes + totalBytes > quota.quota_bytes) {
        quotaWarning.textContent = `This selection (${formatBytes(totalBytes)}) exceeds the library's remaining space (${formatBytes(quota.remaining_bytes)} of ${formatBytes(quota.quota_bytes)}). Uploading will be rejected.`;
        quotaWarning.classList.remove("hidden");
      } else {
        quotaWarning.textContent = "";
        quotaWarning.classList.add("hidden");
      }
    }
    if (start) start.disabled = count === 0;
    this._renderOpenSessions();
  }

  private _renderOpenSessions(): void {
    const host = byId<HTMLElement>("upload-open-sessions");
    if (!host) return;
    host.replaceChildren();
    if (!this._openSessions.length) {
      host.classList.add("hidden");
      return;
    }
    host.classList.remove("hidden");
    for (const session of this._openSessions) {
      const files = session.files ?? [];
      const received = files.reduce((sum, f) => sum + (f.received ?? 0), 0);
      const total = files.reduce((sum, f) => sum + (f.size ?? 0), 0);
      const row = document.createElement("div");
      row.className = "upload-open-session-row";
      const info = document.createElement("div");
      info.className = "upload-open-session-info";
      const title = document.createElement("span");
      title.className = "upload-open-session-title";
      title.textContent = `${files.length} file${files.length === 1 ? "" : "s"} · ${formatBytes(received)} / ${formatBytes(total)}`;
      const meta = document.createElement("span");
      meta.className = "upload-open-session-meta";
      const when = relativeTime(session.last_activity);
      meta.textContent = when ? `Unfinished · last active ${when}` : "Unfinished";
      info.append(title, meta);
      const actions = document.createElement("div");
      actions.className = "upload-open-session-actions";
      const discard = document.createElement("button");
      discard.type = "button";
      discard.className = "upload-session-discard-btn";
      discard.dataset.uploadDiscard = session.upload_id;
      discard.textContent = "Discard";
      discard.title = "Discard this unfinished upload and its staged bytes";
      discard.setAttribute(
        "aria-label",
        `Discard unfinished upload with ${files.length} files`,
      );
      actions.append(discard);
      row.append(info, actions);
      host.append(row);
    }
  }

  private async _startUpload(): Promise<void> {
    if (this._uploadStarting) return;
    const libraryId = this._uploadLibraryId;
    const staged = this._staged;
    if (!libraryId || !staged || staged.accepted.length === 0) return;
    if (!this._payload || !isAuthenticated(this._payload)) {
      this._openAuth("login", {
        context: "Log in to upload music to your library.",
        pending: {
          kind: "upload",
          libraryId,
          entries: staged.accepted.map((f) => ({
            file: f.file,
            relpath: f.relpath,
          })),
        },
      });
      return;
    }
    const lib = this._findLibrary(libraryId);
    if (!lib || !canManageLibrary(this._payload, lib)) return;

    this._uploadStarting = true;
    const start = byId<HTMLButtonElement>("upload-start-btn");
    if (start) start.disabled = true;
    const privateBox = byId<HTMLInputElement>("upload-private-checkbox");
    try {
      if (privateBox?.checked && lib.visibility !== "private") {
        const ok = await this._setVisibility(libraryId, "private");
        if (!ok) {
          if (start) start.disabled = false;
          return;
        }
      }
      if (this._uploadLibraryId !== libraryId) return;
      if (privateBox) privateBox.disabled = true;
      this._uploadModal.close();
      this._uploadImportedAny = false;
      this._uploadJobState = "uploading";
      this._uploadCancelPending = false;
      this._uploadAuthHandled = false;
      this._uploadRefreshed = false;
      this._resetUploadRefresh();
      this._uploadRowEls.clear();
      byId<HTMLElement>("upload-file-list")?.replaceChildren();
      byId<HTMLElement>("upload-section")?.classList.remove("hidden");

      let job: UploadJob;
      job = new UploadJob({
        libraryId,
        files: staged.accepted,
        transport: this._transport,
        onUpdate: (snapshot) => this._onUploadUpdate(job, snapshot),
        onAuthRequired: () => this._onUploadAuthRequired(),
      });
      this._uploadJob = job;
      this._showProgressPanel();
      await job.start();
      if (this._uploadJob === job && this._uploadSnapshot) {
        this._onUploadUpdate(job, job.snapshot);
      }
    } catch (err) {
      toast(errorMessage(err, "Upload could not start"), "error");
      this._uploadStarting = false;
      if (start) start.disabled = false;
    } finally {
      this._uploadStarting = false;
    }
  }

  private _onUploadAuthRequired(): void {
    if (this._authModal.isOpen() || this._authBusy) return;
    this._uploadAuthHandled = true;
    this._openAuth("login", {
      context: "Log in to continue your upload.",
      pending: { kind: "resume-upload" },
    });
  }

  private _onUploadUpdate(job: UploadJob, snapshot: UploadSnapshot): void {
    if (job !== this._uploadJob) return;
    const previousState = this._uploadJobState;
    this._uploadSnapshot = snapshot;
    this._uploadJobState = snapshot.state;
    if (snapshot.importedCount > 0) this._uploadImportedAny = true;
    if (snapshot.authRequired && !this._uploadAuthHandled) {
      this._onUploadAuthRequired();
    }
    this._emitUploadProgress(snapshot);
    this._renderUploadProgress(snapshot);
    const terminal =
      snapshot.state === "completed" ||
      snapshot.state === "failed" ||
      snapshot.state === "cancelled";
    if (terminal) this._uploadCancelPending = false;
    if (!terminal && snapshot.importedCount > this._uploadRefreshCount) {
      this._uploadRefreshCount = snapshot.importedCount;
      this._maybeRefreshTracks(false);
    }
    if (terminal && previousState !== snapshot.state) {
      if (!this._uploadRefreshed && snapshot.importedCount > 0) {
        this._uploadRefreshed = true;
        this._uploadRefreshCount = snapshot.importedCount;
        this._maybeRefreshTracks(true);
      }
      if (snapshot.importedCount > 0) this.refreshIngestProblems();
      if (snapshot.state === "completed") {
        if (snapshot.importedCount > 0) {
          toast(
            `${snapshot.importedCount} file${snapshot.importedCount === 1 ? "" : "s"} uploaded — analysis continues in the background`,
            "ok",
          );
        } else {
          toast("No new files were uploaded", "info");
        }
      } else if (snapshot.state === "failed") {
        toast(
          snapshot.authRequired
            ? "Upload paused — log in to continue"
            : "Some files failed to upload",
          "error",
        );
      }
    }
  }

  /**
   * Refetch failed ingest/transcode jobs for the active upload target so the
   * upload result can name any committed file whose conversion failed.
   */
  refreshIngestProblems(): void {
    const libraryId = this._uploadLibraryId;
    const snapshot = this._uploadSnapshot;
    if (!libraryId || !snapshot) return;
    if (!snapshot.files.some((f) => f.status === "done")) return;
    if (this._ingestProblemsInFlight) {
      this._ingestProblemsPending = true;
      return;
    }
    void this._fetchIngestProblems(libraryId);
  }

  private async _fetchIngestProblems(libraryId: string): Promise<void> {
    this._ingestProblemsInFlight = true;
    try {
      const d = await api<{ failed?: IngestProblemRow[] }>(
        `/api/analysis/problems?library=${encodeURIComponent(libraryId)}`,
        undefined,
        true,
      );
      if (this._uploadLibraryId !== libraryId) return;
      this._ingestProblems = d.failed ?? [];
      if (this._uploadSnapshot) this._renderUploadProgress(this._uploadSnapshot);
    } catch {
      /* transient; the next ingest event retries */
    } finally {
      this._ingestProblemsInFlight = false;
      if (this._ingestProblemsPending) {
        this._ingestProblemsPending = false;
        this.refreshIngestProblems();
      }
    }
  }

  private _ingestFailureNote(
    failures: Array<{ relpath: string; error: string }>,
  ): string {
    if (!failures.length) return "";
    const shown = failures
      .slice(0, 3)
      .map((f) => `${f.relpath} (${f.error})`);
    const more =
      failures.length > shown.length
        ? ` and ${failures.length - shown.length} more`
        : "";
    return ` ${failures.length} file${failures.length === 1 ? "" : "s"} failed to import or convert: ${shown.join("; ")}${more}. See Broken files below to retry.`;
  }

  private _emitUploadProgress(snapshot: UploadSnapshot | null): void {
    const lib = this._findLibrary(this._uploadLibraryId);
    this._deps.onUploadProgress?.(
      snapshot ? toUploadProgressView(snapshot, lib?.name) : null,
    );
  }

  private _renderUploadProgress(snapshot: UploadSnapshot): void {
    byId<HTMLElement>("upload-section")?.classList.remove("hidden");
    const summary = byId<HTMLElement>("upload-progress-summary");
    const totalFiles = snapshot.files.length;
    const stateWords: Record<UploadJobState, string> = {
      idle: "",
      uploading: "Uploading",
      paused: "Paused",
      completed: "Upload complete",
      failed: "Upload needs attention",
      cancelled: "Upload cancelled",
    };
    if (summary) {
      const prefix = stateWords[snapshot.state];
      summary.textContent = `${prefix ? `${prefix} · ` : ""}${snapshot.importedCount}/${totalFiles} files · ${formatBytes(
        snapshot.uploadedBytes,
      )} / ${formatBytes(snapshot.totalBytes)}`;
    }
    const pct = Math.round(snapshot.overallFraction * 100);
    const bar = byId<HTMLElement>("upload-overall-bar");
    if (bar) bar.style.width = `${pct}%`;
    byId<HTMLElement>("upload-overall-track")?.setAttribute(
      "aria-valuenow",
      String(pct),
    );

    this._renderUploadFileList(snapshot);

    const result = byId<HTMLElement>("upload-result");
    const pause = byId<HTMLButtonElement>("upload-pause-btn");
    const cancel = byId<HTMLButtonElement>("upload-cancel-btn");
    const retryAll = byId<HTMLButtonElement>("upload-retry-btn");
    const loginBtn = byId<HTMLButtonElement>("upload-login-btn");
    const close = byId<HTMLButtonElement>("upload-close-btn");
    const keep = byId<HTMLButtonElement>("upload-keep-btn");

    const extras: string[] = [];
    if (snapshot.skippedCount > 0) extras.push(`${snapshot.skippedCount} already present`);
    if (snapshot.rejectedCount > 0) extras.push(`${snapshot.rejectedCount} rejected`);
    if (this._staged?.ignored.length) {
      extras.push(`${this._staged.ignored.length} non-audio ignored`);
    }
    const extraText = extras.length ? ` (${extras.join(", ")})` : "";
    const ingestFailures = ingestFailuresForRelpaths(
      snapshot.files.filter((f) => f.status === "done").map((f) => f.relpath),
      this._ingestProblems,
    );

    if (result) {
      let text = "";
      if (snapshot.authRequired) {
        text = "Your session ended — log in again to continue this upload.";
      } else if (snapshot.state === "completed") {
        text =
          snapshot.importedCount > 0
            ? `${snapshot.importedCount} file${
                snapshot.importedCount === 1 ? "" : "s"
              } imported — analysis continues in the background${extraText}.`
            : `No files were imported${extraText}.`;
      } else if (snapshot.state === "failed") {
        text = `${snapshot.importedCount} imported, ${snapshot.failedCount} failed${extraText}. Retry failed files, or resume the same folder later.`;
      } else if (snapshot.state === "paused") {
        text = this._uploadCancelPending
          ? `Cancel this upload? ${snapshot.importedCount} imported file${
              snapshot.importedCount === 1 ? "" : "s"
            } will be kept; unfinished upload data is discarded.`
          : "Paused — resume when you're ready, or cancel to discard unfinished data.";
      } else if (snapshot.state === "cancelled") {
        text = `Upload cancelled — ${snapshot.importedCount} file${
          snapshot.importedCount === 1 ? "" : "s"
        } already imported were kept${extraText}.`;
      } else if (this._uploadCancelPending) {
        text = `Cancel this upload? ${snapshot.importedCount} imported file${
          snapshot.importedCount === 1 ? "" : "s"
        } will be kept; unfinished upload data is discarded.`;
      }
      const terminal =
        snapshot.state === "completed" ||
        snapshot.state === "failed" ||
        snapshot.state === "cancelled";
      if (terminal && ingestFailures.length) {
        text += this._ingestFailureNote(ingestFailures);
      }
      result.textContent = text;
      result.classList.toggle("hidden", !text);
      result.dataset.tone =
        snapshot.authRequired ||
        snapshot.state === "failed" ||
        (terminal && ingestFailures.length > 0)
          ? "error"
          : snapshot.state === "cancelled"
            ? "muted"
            : "ok";
    }

    const terminal =
      snapshot.state === "completed" ||
      snapshot.state === "failed" ||
      snapshot.state === "cancelled";
    if (pause) {
      pause.classList.toggle(
        "hidden",
        terminal || snapshot.authRequired || this._uploadCancelPending,
      );
      pause.textContent = snapshot.state === "paused" ? "Resume" : "Pause";
      pause.setAttribute(
        "aria-label",
        snapshot.state === "paused" ? "Resume upload" : "Pause upload",
      );
    }
    if (cancel) {
      cancel.classList.toggle("hidden", terminal || snapshot.authRequired);
      cancel.textContent = this._uploadCancelPending
        ? "Confirm cancel"
        : "Cancel";
      cancel.disabled = false;
      cancel.title = this._uploadCancelPending
        ? "Click again to cancel and discard unfinished upload data"
        : "Stop the upload and discard unfinished data";
    }
    if (keep) {
      keep.classList.toggle("hidden", !this._uploadCancelPending);
    }
    if (retryAll) {
      const showRetry =
        snapshot.state === "failed" &&
        snapshot.failedCount > 0 &&
        !snapshot.authRequired;
      retryAll.classList.toggle("hidden", !showRetry);
      retryAll.textContent = `Retry failed (${snapshot.failedCount})`;
    }
    if (loginBtn) {
      loginBtn.classList.toggle("hidden", !snapshot.authRequired);
    }
    if (close) {
      close.classList.toggle("hidden", !terminal);
    }
  }

  private _renderUploadFileList(snapshot: UploadSnapshot): void {
    const list = byId<HTMLElement>("upload-file-list");
    if (!list) return;
    const seen = new Set<string>();
    let cursor = list.firstElementChild;
    for (const file of snapshot.files) {
      seen.add(file.relpath);
      let row = this._uploadRowEls.get(file.relpath);
      if (!row) {
        row = document.createElement("div");
        row.className = "upload-file-row";
        row.dataset.relpath = file.relpath;
        const name = document.createElement("span");
        name.className = "upload-file-name";
        const reason = document.createElement("span");
        reason.className = "upload-file-reason";
        const status = document.createElement("span");
        status.className = "upload-file-status";
        row.append(name, reason, status);
        this._uploadRowEls.set(file.relpath, row);
      }
      row.className = `upload-file-row ${file.status}`;
      row.dataset.relpath = file.relpath;
      row.title = file.error || file.relpath;
      const name = row.querySelector<HTMLElement>(".upload-file-name");
      if (name && name.textContent !== file.relpath) {
        name.textContent = file.relpath;
        name.title = file.relpath;
      }
      const reason = row.querySelector<HTMLElement>(".upload-file-reason");
      if (reason) {
        const error =
          file.status === "failed" ||
          file.status === "rejected" ||
          file.status === "skipped"
            ? file.error || ""
            : "";
        reason.textContent = error;
        reason.classList.toggle("hidden", !error);
      }
      const status = row.querySelector<HTMLElement>(".upload-file-status");
      if (status) {
        let text: string;
        if (file.status === "uploading") {
          const pct =
            file.size > 0 ? Math.round((100 * file.received) / file.size) : 0;
          text = `${pct}%`;
        } else {
          const labels: Record<string, string> = {
            queued: "Queued",
            done: "Done",
            skipped: "Skipped",
            rejected: "Rejected",
            failed: "Failed",
            cancelled: "Cancelled",
          };
          text = labels[file.status] ?? file.status;
        }
        if (status.textContent !== text) status.textContent = text;
      }
      const existingRetry = row.querySelector<HTMLElement>("[data-upload-retry]");
      if (file.status === "failed") {
        if (!existingRetry) {
          const retry = document.createElement("button");
          retry.type = "button";
          retry.className = "upload-file-retry";
          retry.dataset.uploadRetry = file.relpath;
          retry.textContent = "Retry";
          retry.setAttribute("aria-label", `Retry ${file.relpath}`);
          retry.title = `Retry ${file.relpath}`;
          row.append(retry);
        }
      } else if (existingRetry) {
        existingRetry.remove();
      }
   }
    for (const [relpath, row] of [...this._uploadRowEls.entries()]) {
      if (!seen.has(relpath)) {
        row.remove();
        this._uploadRowEls.delete(relpath);
      }
    }
  }

  private _dismissUploadStatus(): void {
    if (this._uploadActive()) return;
    this._uploadSnapshot = null;
    this._uploadJob = null;
    this._uploadJobState = "idle";
    this._uploadRowEls.clear();
    this._uploadCancelPending = false;
    byId<HTMLElement>("upload-section")?.classList.add("hidden");
    byId<HTMLElement>("upload-file-list")?.replaceChildren();
    this._emitUploadProgress(null);
  }

  private async _togglePause(): Promise<void> {
    const job = this._uploadJob;
    if (!job) return;
    this._uploadCancelPending = false;
    if (this._uploadJobState === "paused") {
      const snap = await job.resume();
      this._onUploadUpdate(job, snap);
    } else if (this._uploadJobState === "uploading") {
      job.pause();
    }
  }

  private async _retryUpload(relpath?: string): Promise<void> {
    const job = this._uploadJob;
    if (!job) return;
    this._uploadCancelPending = false;
    this._uploadAuthHandled = false;
    const snap = await job.retryFailed(relpath);
    this._onUploadUpdate(job, snap);
  }

  private async _requestCancelUpload(): Promise<void> {
    const job = this._uploadJob;
    if (!job) return;
    if (!this._uploadCancelPending) {
      this._uploadCancelPending = true;
      if (this._uploadSnapshot) {
        this._renderUploadProgress(this._uploadSnapshot);
      }
      return;
    }
    this._uploadCancelPending = false;
    const cancelBtn = byId<HTMLButtonElement>("upload-cancel-btn");
    if (cancelBtn) {
      cancelBtn.disabled = true;
      cancelBtn.textContent = "Cancelling…";
    }
    const snap = await job.cancel();
    this._onUploadUpdate(job, snap);
  }

  private _onUploadClose(): void {
    this._uploadModal.close();
  }

  private _resetUploadRefresh(): void {
    if (this._uploadRefreshTimer !== null) {
      clearTimeout(this._uploadRefreshTimer);
      this._uploadRefreshTimer = null;
    }
    this._uploadRefreshCount = 0;
    this._uploadRefreshPending = false;
    this._uploadRefreshFinal = false;
  }

  private _maybeRefreshTracks(final: boolean): void {
    if (this._uploadLibraryId !== getActiveLibraryId()) return;
    if (this._deps.onRefreshTracks) {
      this._scheduleTrackRefresh(final);
      return;
    }
    if (final) this._refreshActiveLibrary();
  }

  private _scheduleTrackRefresh(final: boolean): void {
    this._uploadRefreshPending = true;
    this._uploadRefreshFinal = this._uploadRefreshFinal || final;
    if (this._uploadRefreshInFlight) return;
    if (this._uploadRefreshTimer !== null) {
      // Coalesce into the pending slot; a terminal refresh runs immediately.
      if (!this._uploadRefreshFinal) return;
      clearTimeout(this._uploadRefreshTimer);
      this._uploadRefreshTimer = null;
    }
    const delay = this._uploadRefreshFinal
      ? 0
      : UPLOAD_TRACK_REFRESH_DEBOUNCE_MS;
    this._uploadRefreshTimer = setTimeout(() => {
      this._uploadRefreshTimer = null;
      void this._runTrackRefresh();
    }, delay);
  }

  private async _runTrackRefresh(): Promise<void> {
    const refresh = this._deps.onRefreshTracks;
    const libraryId = this._uploadLibraryId;
    if (!refresh || libraryId !== getActiveLibraryId()) {
      this._uploadRefreshPending = false;
      this._uploadRefreshFinal = false;
      return;
    }
    if (this._uploadRefreshInFlight) return;
    const final = this._uploadRefreshFinal;
    this._uploadRefreshPending = false;
    this._uploadRefreshFinal = false;
    this._uploadRefreshInFlight = true;
    try {
      await refresh({ final });
    } catch (err) {
      console.warn("Could not refresh library during upload", err);
    } finally {
      this._uploadRefreshInFlight = false;
      if (this._uploadRefreshPending) {
        this._scheduleTrackRefresh(this._uploadRefreshFinal);
      }
    }
  }

  /** Refresh the active library in place after an upload (fallback: reload). */
  private _refreshActiveLibrary(): void {
    const id = getActiveLibraryId();
    const switchFn = this._deps.onSelectLibrary;
    if (switchFn && id) {
      void Promise.resolve(switchFn(id)).catch((err) => {
        console.warn("Could not refresh library after upload", err);
      });
      return;
    }
    this._reload();
  }

  /* ── Drag and drop onto own library rows ──────────────── */

  private _dropRowFromEvent(e: DragEvent): HTMLElement | null {
    const row = (e.target as HTMLElement).closest<HTMLElement>(
      "#library-rail .library-row",
    );
    if (!row?.dataset.libraryId) return null;
    const lib = this._findLibrary(row.dataset.libraryId);
    if (!lib || !canManageLibrary(this._payload, lib)) return null;
    return row;
  }

  private _onRailDragOver(e: DragEvent): void {
    const row = this._dropRowFromEvent(e);
    if (!row) return;
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
    row.classList.add("drop-target");
  }

  private _onRailDragLeave(e: DragEvent): void {
    const row = (e.target as HTMLElement).closest<HTMLElement>(
      "#library-rail .library-row",
    );
    if (!row) return;
    const related = e.relatedTarget as Node | null;
    if (related && row.contains(related)) return;
    row.classList.remove("drop-target");
  }

  private async _onRailDrop(e: DragEvent): Promise<void> {
    const row = this._dropRowFromEvent(e);
    e.preventDefault();
    for (const node of document.querySelectorAll(
      "#library-rail .library-row.drop-target",
    )) {
      node.classList.remove("drop-target");
    }
    if (!row?.dataset.libraryId || !e.dataTransfer) return;
    const libraryId = row.dataset.libraryId;
    if (!this._payload || !isAuthenticated(this._payload)) {
      const entries = await collectDroppedFiles(e.dataTransfer);
      this._openAuth("login", {
        context: "Log in to upload music to your library.",
        pending: { kind: "upload", libraryId, entries },
      });
      return;
    }
    const target = this._openUploadModal(libraryId);
    if (!target || target !== libraryId) return;
    const entries = await collectDroppedFiles(e.dataTransfer);
    if (entries.length) await this._stageEntries(entries);
  }
}
