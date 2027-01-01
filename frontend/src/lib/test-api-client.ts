// ─── Fake ApiClient for coordinator tests ─────────────────────
//
// Wraps a route table in an `ApiClient` so coordinators can be tested without
// `vi.stubGlobal("fetch", …)`. The underlying mock keeps a fetch-shaped call
// log `[url, init]` (method/body included), so assertions can inspect requests
// the same way they did before injection.
import { vi } from "vitest";
import { ApiError, type ApiClient, type RequestOptions } from "./api";

/** Route handler: return a body, a Response, or a promise of either. */
export type FakeApiRoutes = (
  url: string,
  init?: RequestInit,
) => unknown | Promise<unknown>;

function jsonResponse(body: unknown, ok = true, status = ok ? 200 : 500): Response {
  return {
    ok,
    status,
    statusText: ok ? "OK" : "Internal Server Error",
    json: () => Promise.resolve(body),
    blob: () => Promise.resolve(new Blob([JSON.stringify(body)])),
  } as Response;
}

function isResponseLike(value: unknown): value is Response {
  return (
    !!value &&
    typeof value === "object" &&
    "ok" in value &&
    typeof (value as Response).json === "function"
  );
}

export interface FakeApiClient extends ApiClient {
  /** Underlying fetch-shaped mock; call records are `[url, init]`. */
  fetchSpy: ReturnType<typeof vi.fn>;
}

export function makeFakeApiClient(
  routes: FakeApiRoutes = () => ({}),
): FakeApiClient {
  const fetchSpy = vi.fn(
    async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
      const value = await routes(String(input), init);
      return isResponseLike(value) ? value : jsonResponse(value);
    },
  );

  const parse = async <T>(pending: Promise<Response>): Promise<T> => {
    const res = await pending;
    const body = (await res.json().catch(() => ({}))) as Record<string, unknown>;
    if (!res.ok) {
      const message =
        typeof body?.error === "string" && body.error
          ? body.error
          : `Request failed (${res.status})`;
      throw new ApiError(message, { status: res.status });
    }
    return body as T;
  };

  return {
    fetchSpy,
    api<T>(
      url: string,
      opts?: RequestInit,
      _silent?: boolean,
      _options?: RequestOptions,
    ): Promise<T> {
      return parse<T>(fetchSpy(url, opts));
    },
    postJSON<T>(
      url: string,
      body: unknown,
      _silent?: boolean,
      _options?: RequestOptions,
    ): Promise<T> {
      return parse<T>(
        fetchSpy(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }),
      );
    },
    postForm<T>(
      url: string,
      form: FormData,
      _silent?: boolean,
      _options?: RequestOptions,
    ): Promise<T> {
      return parse<T>(fetchSpy(url, { method: "POST", body: form }));
    },
    async apiBlob(url: string): Promise<Blob> {
      const res = await fetchSpy(url);
      if (!res.ok) {
        const body = (await res.json().catch(() => ({}))) as Record<string, unknown>;
        const message =
          typeof body?.error === "string" && body.error
            ? body.error
            : `Request failed (${res.status})`;
        throw new ApiError(message, { status: res.status });
      }
      return res.blob();
    },
  };
}
