// All calls go to the same origin (the backend serves the dashboard). Provider keys never reach the browser.
export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) { super(message); this.status = status; }
}
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const TIMEOUT_MS = 20000;

// Bounded retries for transient conditions only (database busy 503 with retry flag, network blips).
export async function api(path: string, opts: { method?: string; body?: unknown; signal?: AbortSignal } = {}): Promise<any> {
  const { method = "GET", body, signal } = opts;
  const attempts = method === "GET" ? 4 : 1; // a POST is never resent automatically (not idempotent)
  for (let attempt = 0; attempt < attempts; attempt++) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
    const forward = () => ctrl.abort();
    signal?.addEventListener("abort", forward);
    try {
      const r = await fetch(path, {
        method, signal: ctrl.signal,
        headers: body === undefined ? {} : { "Content-Type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
      });
      const data = await r.json().catch(() => ({}));
      if (r.status === 503 && data.retry && attempt < attempts - 1) { await sleep(400 * 2 ** attempt); continue; }
      if (!r.ok) { const e: any = new ApiError(data.error || `Request failed (${r.status})`, r.status); e.data = data; throw e; }
      return data;
    } catch (e: any) {
      if (signal?.aborted) throw e;                       // the caller moved on: stay silent
      if (e instanceof ApiError) throw e;
      if (e?.name === "AbortError") throw new ApiError("The server took too long to respond. Try Refresh.", 0);
      if (attempt < attempts - 1) { await sleep(400 * 2 ** attempt); continue; }
      throw new ApiError("Cannot reach the backend. Start it with scripts\\start_all.bat.", 0);
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener("abort", forward);
    }
  }
  throw new ApiError("Request failed", 0);
}

export const post = (path: string, body: unknown = {}) => api(path, { method: "POST", body });
export const qs = (params: Record<string, any>) =>
  new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== "").map(([k, v]) => [k, String(v)])).toString();
