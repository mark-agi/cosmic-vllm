import { api } from "./api";

type Site = "cn" | "global";
const rememberedSite = "cosmic.vllm.authorized-site";
const origins = { cn: "https://xn--api-o99fw79b.com", global: "https://cosmicapi.online" };

export function preferredLoginSite(detectedSite?: Site | null): Site {
  try {
    const saved = localStorage.getItem(rememberedSite);
    if (saved === "cn" || saved === "global") return saved;
  } catch { /* Storage can be disabled by browser policy. */ }
  const locale = window.cosmic?.systemLanguage || navigator.languages?.[0] || navigator.language || "";
  const language = locale.replace(/_/g, "-").toLowerCase();
  if (/(^|-)cn($|-)/.test(language) || /^(zh|zh-hans)$/.test(language)) {
    return "cn";
  }
  if (detectedSite === "cn" || detectedSite === "global") return detectedSite;
  return "global";
}

export function rememberSite(site: Site) {
  try { localStorage.setItem(rememberedSite, site); } catch { /* Session remains valid. */ }
}

// Share the same handoff for initial login, reauthorization, and switching sites.
// A normal web browser requires the new window to be created inside the click event.
export async function loginInBrowser(site: Site, signal: AbortSignal, switching = false): Promise<void> {
  const desktop = window.cosmic?.openLogin;
  const tab = desktop ? null : window.open("about:blank", "_blank");
  if (!desktop && !tab) throw new Error("浏览器拦截了登录窗口，请允许后重试。");
  if (tab) tab.opener = null;
  let activeSite: Site = site;
  let flow;
  try {
    if (switching) {
      flow = await api.accountSwitchSite(activeSite);
    } else {
      try {
        flow = await api.accountOAuthStart(activeSite);
      } catch (primaryError) {
        if (signal.aborted) throw new Error("登录已取消。");
        const fallbackSite: Site = activeSite === "cn" ? "global" : "cn";
        try {
          flow = await api.accountOAuthStart(fallbackSite);
          activeSite = fallbackSite;
        } catch {
          throw primaryError;
        }
      }
    }
    if (signal.aborted) throw new Error("登录已取消。");
    const target = new URL(flow.auth_url);
    const state = flow.state;
    if (flow.site !== activeSite || !/^[\w-]{43}$/.test(state) || target.origin !== origins[activeSite]
        || target.username || target.password || target.hash || target.pathname !== "/sign-in"
        || target.searchParams.get("mode") !== "login" || [...target.searchParams].length !== 2
        || target.searchParams.get("redirect") !== "/desktop-auth/complete?state=" + state) {
      throw new Error("授权链接无效，请更新 Cosmic vLLM 后重试。");
    }
    if (desktop) {
      try { await desktop(target.href); }
      catch { throw new Error("无法打开默认浏览器，请确认系统的浏览器设置。"); }
    }
    else if (tab && !tab.closed) tab.location.replace(target.href);
    else throw new Error("登录窗口已关闭，请重试。");
  } catch (error) {
    tab?.close();
    throw error;
  }

  const deadline = Math.min(Date.now() + 300_000, flow.expires_at * 1000);
  let failures = 0;
  while (!signal.aborted && Date.now() < deadline) {
    await new Promise(resolve => window.setTimeout(resolve, 1000));
    if (signal.aborted) return;
    let status;
    try {
      status = (await api.accountOAuthStatus(flow.state, signal)).status;
      failures = 0;
    } catch {
      if (signal.aborted) return;
      if (++failures >= 3) throw new Error("无法连接本机登录服务，请重试。");
      continue;
    }
    if (signal.aborted) return;
    if (status === "complete") {
      rememberSite(activeSite);
      return;
    }
    if (status === "failed") throw new Error("登录未完成，请重新登录。");
    if (status === "expired") break;
    if (tab?.closed) throw new Error("登录窗口已关闭，请重试。");
  }
  if (!signal.aborted) throw new Error("登录已超时，请重新登录。");
}
