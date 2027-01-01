// ─── API helpers ─────────────────────────────────────────────
import { toast } from "./toast";
import { isEvalReadOnly } from "./eval-readonly";
import { withLibraryParam } from "./library";

const READ_METHODS = new Set(["GET", "HEAD"]);

export interface RequestOptions {
  /** Abort the request after this many milliseconds (no timeout when omitted). */
  timeoutMs?: number;
  /** Caller-owned abort signal (e.g. a dialog closed mid-request). */
  signal?: AbortSignal;
  /** Override the user-facing message for network/timeout failures. */
  networkErrorMessage?: string;
}

/** Structured API failure with the backend's optional field/code/retry hints. */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string | null;
  readonly field: string | null;
  readonly retryAfterSeconds: number | null;

  constructor(
    message: string,
    opts: {
      status?: number;
      code?: string | null;
      field?: string | null;
      retryAfterSeconds?: number | null;
    } = {},
  ) {
    super(message);
    this.name = "ApiError";
    this.status = opts.status ?? 0;
    this.code = opts.code ?? null;
    this.field = opts.field ?? null;
    this.retryAfterSeconds = opts.retryAfterSeconds ?? null;
  }
}

function parseRetryAfter(res: Response): number | null {
  const raw = res.headers?.get?.("Retry-After");
  if (!raw) return null;
  const n = Number(raw);
  if (Number.isFinite(n) && n > 0) return n;
  const at = Date.parse(raw);
  if (Number.isFinite(at)) {
    const seconds = Math.ceil((at - Date.now()) / 1000);
    return seconds > 0 ? seconds : null;
  }
  return null;
}

function friendlyStatusFallback(status: number, statusText: string): string {
  if (status === 429) return "Too many requests — try again shortly";
  if (status === 401) return "Please log in to continue";
  if (status === 403) return "You don't have permission to do that";
  if (status === 404) return "Not found";
  if (status >= 500) return "Server error — please try again";
  return statusText ? `${status} ${statusText}` : `Request failed (${status})`;
}

interface ErrorBody {
  error?: unknown;
  code?: unknown;
  field?: unknown;
}

async function readErrorBody(res: Response): Promise<ErrorBody> {
  try {
    const body = (await res.json()) as ErrorBody;
    return body && typeof body === "object" ? body : {};
  } catch {
    return {};
  }
}

function notifyUnauthorized(status: number): void {
  if (status !== 401 || typeof window?.dispatchEvent !== "function") return;
  try {
    window.dispatchEvent(
      new CustomEvent("trackspace:unauthorized", { detail: { status } }),
    );
  } catch {
    /* non-browser environment */
  }
}

/**
 * Fetch JSON and surface backend errors as a toast.
 *
 * The backend returns ``{"ok": false, "error": "..."}`` for every failure, so
 * that message is preferable to a bare status line. Pass ``silent`` to suppress
 * the toast when the caller surfaces the error itself (e.g. commands, whose
 * manager already reports "action failed — reverted").
 */
async function request<T>(
  url: string,
  init: RequestInit | undefined,
  silent: boolean,
  options: RequestOptions = {},
): Promise<T> {
  // Read-only eval gallery: a write (POST/PATCH/DELETE/PUT) must never reach the
  // server here. Central and owned — not a fetch monkey-patch — so every command,
  // coordinator and panel write is gated by one check.
  const method = (init?.method ?? "GET").toUpperCase();
  if (!READ_METHODS.has(method) && isEvalReadOnly()) {
    throw new Error(
      "Read-only layout evaluation is active — writes are disabled. " +
        "Exit the gallery (remove ?layout_eval=1) to edit.",
    );
  }

  const controller = new AbortController();
  let timedOut = false;
  const timeout =
    options.timeoutMs && options.timeoutMs > 0
      ? setTimeout(() => {
          timedOut = true;
          controller.abort();
        }, options.timeoutMs)
      : null;
  const external = options.signal;
  const onExternalAbort = () => controller.abort();
  if (external) {
    if (external.aborted) controller.abort();
    else external.addEventListener("abort", onExternalAbort, { once: true });
  }

  let res: Response;
  try {
    res = await fetch(withLibraryParam(url), { ...init, signal: controller.signal });
  } catch (err) {
    if (timedOut) {
      const message =
        options.networkErrorMessage ??
        "Request timed out — check your connection and try again.";
      if (!silent) toast(message, "error");
      throw new ApiError(message, { code: "timeout" });
    }
    if (external?.aborted) {
      const message = "Request cancelled";
      throw new ApiError(message, { code: "aborted" });
    }
    const message =
      options.networkErrorMessage ??
      "Could not reach the server — check your connection and try again.";
    if (!silent) toast(message, "error");
    throw new ApiError(message, { code: "network" });
  } finally {
    if (timeout) clearTimeout(timeout);
    external?.removeEventListener("abort", onExternalAbort);
  }

  if (!res.ok) {
    const body = await readErrorBody(res);
    const detail =
      typeof body.error === "string" && body.error
        ? body.error
        : friendlyStatusFallback(res.status, res.statusText);
    if (!silent) toast(detail, "error");
    if (!url.startsWith("/api/auth/")) notifyUnauthorized(res.status);
    throw new ApiError(detail, {
      status: res.status,
      code: typeof body.code === "string" ? body.code : null,
      field: typeof body.field === "string" ? body.field : null,
      retryAfterSeconds: parseRetryAfter(res),
    });
  }
  try {
    return (await res.json()) as T;
  } catch {
    const message = "Unexpected response from the server — please try again.";
    if (!silent) toast(message, "error");
    throw new ApiError(message, { status: res.status, code: "bad_json" });
  }
}

/**
 * ``api`` toasts failures by default; pass ``silent`` when the caller renders the
 * error itself (e.g. an inline error in a panel rather than a global toast).
 */
export function api<T = unknown>(
  url: string,
  opts?: RequestInit,
  silent = false,
  options?: RequestOptions,
): Promise<T> {
  return request<T>(url, opts, silent, options);
}

export function postJSON<T = unknown>(
  url: string,
  body: unknown,
  silent = false,
  options?: RequestOptions,
): Promise<T> {
  return request<T>(
    url,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    silent,
    options,
  );
}

/** POST a ``FormData`` body (file uploads); no ``Content-Type`` — the browser sets it. */
export function postForm<T = unknown>(
  url: string,
  form: FormData,
  silent = false,
  options?: RequestOptions,
): Promise<T> {
  return request<T>(url, { method: "POST", body: form }, silent, options);
}

/** Fetch a binary response (a file download), surfacing errors the same way. */
export async function apiBlob(url: string, silent = false): Promise<Blob> {
  const res = await fetch(withLibraryParam(url));
  if (!res.ok) {
    const body = await readErrorBody(res);
    const detail =
      typeof body.error === "string" && body.error
        ? body.error
        : friendlyStatusFallback(res.status, res.statusText);
    if (!silent) toast(detail, "error");
    throw new ApiError(detail, { status: res.status });
  }
  return res.blob();
}

/** Human message for any thrown error, including structured API failures. */
export function errorMessage(err: unknown, fallback = "Something went wrong"): string {
  if (err instanceof Error && err.message) return err.message;
  if (typeof err === "string" && err) return err;
  return fallback;
}

/** HTTP operations coordinators depend on. Inject a fake in tests instead of stubbing `fetch`. */
export interface ApiClient {
  api<T = unknown>(
    url: string,
    opts?: RequestInit,
    silent?: boolean,
    options?: RequestOptions,
  ): Promise<T>;
  postJSON<T = unknown>(
    url: string,
    body: unknown,
    silent?: boolean,
    options?: RequestOptions,
  ): Promise<T>;
  postForm<T = unknown>(
    url: string,
    form: FormData,
    silent?: boolean,
    options?: RequestOptions,
  ): Promise<T>;
  apiBlob(url: string, silent?: boolean): Promise<Blob>;
}

/** Default client backed by this module's `fetch`-based helpers. */
export const defaultApiClient: ApiClient = {
  api,
  postJSON,
  postForm,
  apiBlob,
};
