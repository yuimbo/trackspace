// ─── Active library selection ────────────────────────────────
//
// The backend scopes every library-wide operation to the library named by
// `?library=<id>` (or `X-Trackspace-Library`). The selected library is one
// piece of shared client state, read by the HTTP helpers (`lib/api.ts`), SSE
// subscriptions (`lib/async.ts`) and direct URL builders (HTMX partials,
// EventSource) so no call site can forget to pass it.

export const ACTIVE_LIBRARY_KEY = "trackspace.activeLibrary";

export interface LibraryInfo {
  id: string;
  owner: string | null;
  name: string;
  visibility: "public" | "private";
  is_legacy: boolean;
  is_own: boolean;
  can_manage: boolean;
}

export interface LibraryPrincipal {
  is_admin: boolean;
  user_id: number | null;
  username: string | null;
}

/** Account rules mirrored from the server so hints never drift from validation. */
export interface AuthRules {
  username_min: number;
  username_max: number;
  username_charset: string;
  password_min: number;
  password_max: number;
  reserved_username: string;
}

export const DEFAULT_AUTH_RULES: AuthRules = {
  username_min: 3,
  username_max: 32,
  username_charset: "letters, digits, '.', '_' or '-'",
  password_min: 6,
  password_max: 256,
  reserved_username: "admin",
};

export interface LibrariesPayload {
  ok: boolean;
  libraries: LibraryInfo[];
  default_library_id: string;
  principal: LibraryPrincipal;
  auth_rules?: AuthRules;
}

export interface AdminUserInfo {
  id: number;
  username: string;
  created_at: number;
  library: {
    id: string;
    name: string;
    visibility: "public" | "private";
    created_at?: number;
  } | null;
  disk_usage: {
    used_bytes: number;
    quota_bytes: number;
    remaining_bytes: number;
  };
}

export interface AdminUsersPayload {
  ok: boolean;
  users: AdminUserInfo[];
}

let _activeLibraryId: string | null = null;

function _readSaved(): string | null {
  try {
    return localStorage.getItem(ACTIVE_LIBRARY_KEY);
  } catch {
    return null;
  }
}

function _writeSaved(id: string | null): void {
  try {
    if (id) localStorage.setItem(ACTIVE_LIBRARY_KEY, id);
    else localStorage.removeItem(ACTIVE_LIBRARY_KEY);
  } catch {
    /* storage may be unavailable (private mode); keep the in-memory value */
  }
}

export function getActiveLibraryId(): string | null {
  return _activeLibraryId;
}

/** Set the active library and persist it to localStorage. */
export function setActiveLibraryId(id: string | null): void {
  _activeLibraryId = id || null;
  _writeSaved(_activeLibraryId);
}

/**
 * Append `library=<active>` to *url*, preserving existing query parameters
 * and the hash fragment. Idempotent: a URL that already names a library is
 * returned unchanged. When no library is active the URL is untouched.
 */
export function withLibraryParam(url: string): string {
  const id = _activeLibraryId;
  if (!id) return url;
  const hashIndex = url.indexOf("#");
  const beforeHash = hashIndex >= 0 ? url.slice(0, hashIndex) : url;
  const hash = hashIndex >= 0 ? url.slice(hashIndex) : "";
  const queryIndex = beforeHash.indexOf("?");
  const path = queryIndex >= 0 ? beforeHash.slice(0, queryIndex) : beforeHash;
  const query = queryIndex >= 0 ? beforeHash.slice(queryIndex + 1) : "";
  const params = new URLSearchParams(query);
  if (params.has("library")) return url;
  params.set("library", id);
  return `${path}?${params.toString()}${hash}`;
}

/**
 * Choose the library the app should start on from a `/api/libraries` payload:
 * the saved selection when it is still visible, otherwise the server default.
 */
export function pickActiveLibraryId(
  payload: LibrariesPayload,
  saved: string | null,
): string | null {
  const visible = payload.libraries ?? [];
  if (saved && visible.some((lib) => lib.id === saved)) return saved;
  if (payload.default_library_id) return payload.default_library_id;
  return visible[0]?.id ?? null;
}

/**
 * Fetch the visible libraries, resolve the active one (saved selection or the
 * server default) and store it. Must run before the controller starts its own
 * fetches so every subsequent request is scoped to the chosen library.
 */
export async function loadLibrarySelection(): Promise<LibrariesPayload> {
  const res = await fetch("/api/libraries");
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = (await res.json()) as { error?: unknown };
      if (body && typeof body.error === "string" && body.error) detail = body.error;
    } catch {
      /* keep the status line */
    }
    throw new Error(detail);
  }
  const payload = (await res.json()) as LibrariesPayload;
  setActiveLibraryId(pickActiveLibraryId(payload, _readSaved()));
  return payload;
}
