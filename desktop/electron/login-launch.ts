// Pure, shared validation for the renderer and Electron main process.
// Compare an exact serialization instead of normalizing an untrusted URL.
export const loginOrigins = {
  cn: "https://xn--api-o99fw79b.com",
  global: "https://cosmicapi.online",
} as const;
type Site = keyof typeof loginOrigins;
export function isLoginState(state: unknown): state is string {
  return typeof state === "string" && state.length === 43 && /^[A-Za-z0-9_-]+$/.test(state);
}

export function readLoginLaunch(url: unknown): { url: string; state: string; site: Site } | null {
  if (typeof url !== "string" || url.length > 256) return null;
  // Both forms are emitted by the local gateway with the state at the end.
  const state = url.slice(-43);
  if (!isLoginState(state)) return null;
  for (const site of ["cn", "global"] as const) {
    const query = new URLSearchParams({ mode: "login", redirect: "/desktop-auth/complete?state=" + state });
    if (url === "https://cosmicagi.cn/connect/desktop?site=" + site + "#" + state ||
        url === loginOrigins[site] + "/sign-in?" + query.toString()) return { url, state, site };
  }
  return null;
}

export async function authorizeDesktopLogin(
  url: unknown,
  port: number,
  trustedFrame: () => boolean,
  request: typeof fetch = fetch,
): Promise<string> {
  const invalid = () => new Error("登录地址无效或授权已过期，请重试。");
  const target = readLoginLaunch(url);
  if (!target || !Number.isInteger(port) || port < 1 || port > 65535 || !trustedFrame()) throw invalid();
  // Never accept a matching URL/state supplied entirely by the renderer.
  // The loopback gateway verifies its own live flow, including the selected issuer.
  try {
    const response = await request("http://127.0.0.1:" + port + "/api/account/oauth/status", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ state: target.state, launch_url: target.url }),
      credentials: "omit", redirect: "error", cache: "no-store",
      signal: AbortSignal.timeout(4000),
    });
    if (response.status === 200 && !response.redirected) {
      const result = await response.json();
      if (result?.status === "pending" && result.launch_allowed === true && trustedFrame()) return target.url;
    }
  } catch { /* Never include the authorization URL or gateway response in an IPC error. */ }
  throw invalid();
}
