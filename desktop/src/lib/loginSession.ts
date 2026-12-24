import { isLoginState, loginOrigins as origins, readLoginLaunch } from "../../electron/login-launch.ts";
export { isLoginState };
export type Site = "cn" | "global";
export type LoginStage = "connecting" | "waiting";
type Flow = { state: string; expires_at: number; auth_url: string; origin: string; site: string };
type LoginApi = {
  accountOAuthStart(site: Site, returnToApp?: boolean): Promise<Flow>;
  accountSwitchSite(site: Site, returnToApp?: boolean): Promise<Flow>;
  accountOAuthStatus(state: string, signal: AbortSignal): Promise<{status: string; reason?: string}>;
  accountOAuthCancel(state: string): Promise<unknown>;
};
type LoginOptions = {
  site: Site; signal: AbortSignal; switching?: boolean; automatic?: boolean; chinese: boolean;
  open(url: string): Promise<void>; closed(): boolean;
  navigate?(url: string, state: string): void;
  stage?(stage: LoginStage): void;
  onAuthUrl?(url: string, site: Site): void;
  delay?(ms: number): Promise<void>;
};
function statusOf(error: unknown): number | undefined {
  return error && typeof error === "object" && "status" in error && typeof error.status === "number" ? error.status : undefined;
}
function shouldFallbackSite(error: unknown): boolean {
  const code = statusOf(error);
  if (code !== undefined && code !== 451 && code !== 502 && code !== 503 && code !== 504) return false;
  const reason = error && typeof error === "object" && "reason" in error ? (error as { reason?: unknown }).reason : undefined;
  return reason !== "denied";
}

function waitForPoll(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise(resolve => {
    const done = () => {
      clearTimeout(timer);
      signal.removeEventListener("abort", done);
      resolve();
    };
    const timer = setTimeout(done, ms);
    signal.addEventListener("abort", done, {once: true});
  });
}

/** A site choice applies to a new authorization only. No credentials or one-use
 * codes are replayed to a different origin. */
export async function runLogin(api: LoginApi, options: LoginOptions): Promise<Site | "navigating" | undefined> {
  const {signal} = options;
  const line = (zh: string, en: string) => options.chinese ? zh : en;
  const failed = (why?: string) => new Error(why === "site_region"
    ? line("当前网络无法使用所选站点，请核对站点设置。", "This site is unavailable on your network. Check your site settings.")
    : why === "timeout" ? line("连接授权服务超时，请检查网络后重试。", "Sign-in timed out. Check your connection and try again.")
    : why === "network" ? line("无法连接授权服务，请检查网络后重试。", "Could not reach the sign-in service. Check your connection.")
    : why === "denied" ? line("授权未通过，请重新登录。", "Authorization declined. Sign in again.")
    : line("登录未完成，请重新登录。", "Sign-in was not completed. Try again."));
  const closed = () => new Error(line("登录窗口已关闭，请重试。", "The sign-in window was closed. Try again."));
  let selected = options.site;
  let flow: Flow | undefined;
  let complete = false;
  let transferred = false;
  let cancelled = false;
  const cancel = () => {
    const state = flow?.state;
    if (cancelled || complete || transferred || !isLoginState(state)) return;
    cancelled = true;
    void api.accountOAuthCancel(state).catch(() => {});
  };
  if (signal.aborted) return;
  signal.addEventListener("abort", cancel, { once: true });
  try {
    options.stage?.("connecting");
    try {
      if (options.switching) flow = await api.accountSwitchSite(selected, !!options.navigate);
      else {
        try { flow = await api.accountOAuthStart(selected, !!options.navigate); }
        catch (error) {
          if (signal.aborted) return;
          if (!options.automatic || !shouldFallbackSite(error)) throw error;
          selected = selected === "cn" ? "global" : "cn";
          flow = await api.accountOAuthStart(selected, !!options.navigate);
        }
      }
    } catch (error) {
      if (signal.aborted) return;
      const code = statusOf(error);
      if (code === 451) throw failed("site_region");
      if (code === 504) throw failed("timeout");
      if (code === 401 || code === 403) throw failed("denied");
      if (code === 502 && error && typeof error === "object" && "reason" in error &&
          (error.reason === "network" || error.reason === "denied")) throw failed(error.reason);
      throw failed(code == null ? "network" : undefined);
    }
    if (signal.aborted) return;
    const invalid = () => new Error(line("授权链接无效，请更新奇点工厂后重试。", "Invalid login link. Update Cosmic Factory and try again."));
    if (!flow || !isLoginState(flow.state) ||
        flow.site !== selected || flow.origin !== origins[selected] || typeof flow.auth_url !== "string" ||
        !Number.isFinite(flow.expires_at) || flow.expires_at * 1000 <= Date.now()) throw invalid();
    const target = readLoginLaunch(flow.auth_url);
    if (!target || target.site !== selected || target.state !== flow.state) throw invalid();
    if (options.navigate) {
      // The local server completes the exchange and sends the browser back to
      // the root. No second tab, polling loop or premature success toast.
      options.navigate(target.url, flow.state);
      transferred = true;
      return "navigating";
    }
    const deadline = Math.min(Date.now() + 300_000, flow.expires_at * 1000);
    if (options.closed()) throw closed();
    options.onAuthUrl?.(target.url, selected);
    await options.open(target.url);
    if (signal.aborted) return;
    options.stage?.("waiting");
    let failures = 0;
    while (!signal.aborted && Date.now() < deadline) {
      // Retry only local status reads. Never repeat start, browser launch or exchange.
      const pause = Math.min(1000 * 2 ** Math.min(failures, 2), deadline - Date.now());
      await (options.delay?.(pause) ?? waitForPoll(pause, signal));
      if (signal.aborted) return;
      if (options.closed()) throw closed();
      const remaining = deadline - Date.now();
      if (remaining <= 0) break;
      const timeout = AbortSignal.timeout(Math.min(8000, Math.max(1, Math.floor(remaining))));
      let result;
      try {
        result = await api.accountOAuthStatus(flow.state, AbortSignal.any([signal, timeout]));
        failures = 0;
      } catch (error) {
        if (signal.aborted) return;
        if (options.closed()) throw closed();
        const code = statusOf(error);
        if (code === 410) { failures = 0; break; }
        if (code === 401 || code === 403 ||
            (error && typeof error === "object" && "reason" in error && error.reason === "denied")) throw failed("denied");
        if (code === 451) throw failed("site_region");
        if (code != null && ![408, 429, 500, 502, 503, 504].includes(code)) throw failed();
        failures++;
        continue;
      }
      if (signal.aborted) return;
      if (options.closed()) throw closed();
      if (Date.now() >= deadline) break;
      if (result?.status === "complete") {
        complete = true;
        return selected;
      }
      if (result?.status === "failed") throw failed(result.reason);
      if (result?.status === "expired") break;
      if (result?.status !== "pending") throw failed();
    }
    if (!signal.aborted && failures) throw new Error(line("无法连接本机登录服务，请重试。", "Cannot reach the local sign-in service. Please try again."));
    if (!signal.aborted) throw new Error(line("登录已超时，请重新登录。", "This login has expired. Sign in again."));
  } finally {
    signal.removeEventListener("abort", cancel);
    cancel();
  }
}
