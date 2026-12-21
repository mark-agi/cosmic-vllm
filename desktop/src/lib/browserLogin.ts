import { api } from "./api";

import { isChinese } from "./brand";
import { isLoginState, runLogin, type Site, type LoginStage } from "./loginSession";
const rememberedSite = "cosmic.vllm.authorized-site";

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

const pendingBrowserLogin = "cosmic.factory.pending-login";

function loopbackBrowser(): boolean {
  return !window.cosmic && window.location.protocol === "http:" &&
    ["127.0.0.1", "localhost", "[::1]"].includes(window.location.hostname) &&
    window.top === window && !window.location.pathname.startsWith("/vllm-tunnel/");
}

export function resumeLocalLogin() {
  if (!loopbackBrowser()) return;
  // Back or refresh must retire this tab's own uncompleted ticket. The server
  // ignores a cancel after success or after a newer attempt from another tab.
  try {
    const state = sessionStorage.getItem(pendingBrowserLogin);
    sessionStorage.removeItem(pendingBrowserLogin);
    if (isLoginState(state)) void api.accountOAuthCancel(state).catch(() => {});
  } catch { /* The in-memory server timeout still applies. */ }
}

// Native clients use the OS browser. A browser served from the same loopback
// server navigates in place, with a fixed same-origin return after the exchange.
export async function loginInBrowser(site: Site, signal: AbortSignal, switching = false, options?: { automatic: boolean; stage: (stage: LoginStage) => void }): Promise<boolean> {
  if (signal.aborted) return false;
  const desktop = window.cosmic?.openLogin;
  const browser = loopbackBrowser();
  const cannotOpen = () => new Error(isChinese ? "无法打开默认浏览器，请确认系统的浏览器设置。" : "Check your default browser and try again.");
  if (!desktop && !browser) throw cannotOpen();
  const selected = await runLogin(api, {
    site, signal, switching, automatic: options?.automatic === true, stage: options?.stage, chinese: isChinese,
    closed: () => false,
    navigate: browser ? (url, state) => {
      try { sessionStorage.setItem(pendingBrowserLogin, state); } catch { /* No persistent secret is required. */ }
      try { window.location.assign(url); }
      catch { throw cannotOpen(); }
    } : undefined,
    async open(url) {
      if (!desktop) throw cannotOpen();
      try { await desktop(url); }
      catch { throw cannotOpen(); }
    },
  });
  if (!selected || selected === "navigating" || signal.aborted) return false;
  rememberSite(selected);
  return true;
}
