import { api } from "./api";

import { isChinese } from "./brand";
import { isLoginState, runLogin, type Site, type LoginStage } from "./loginSession";
const rememberedSite = "cosmic.vllm.authorized-site";

export function preferredLoginSite(detectedSite?: Site | null): Site {
  if (detectedSite === "cn" || detectedSite === "global") return detectedSite;
  try {
    const saved = localStorage.getItem(rememberedSite);
    if (saved === "cn" || saved === "global") return saved;
  } catch { /* Storage can be disabled by browser policy. */ }
  const locale = window.cosmic?.systemLanguage || navigator.languages?.[0] || navigator.language || "";
  const language = locale.replace(/_/g, "-").toLowerCase();
  if (/(^|-)cn($|-)/.test(language) || /^(zh|zh-hans)$/.test(language)) {
    return "cn";
  }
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

function cleanDesktopIpcError(err: unknown): string {
  const raw = err instanceof Error ? err.message : String(err || "");
  return raw.replace(/^Error invoking remote method '[^']+':\s*(?:Error:\s*)?/i, "").trim();
}

export async function reopenLoginUrl(url: string, mode: "window" | "external" = "window"): Promise<void> {
  if (!url) return;
  if (window.cosmic?.openLogin) {
    try {
      await window.cosmic.openLogin(url, mode);
      return;
    } catch (err) {
      if (mode === "external" && window.cosmic.openExternal) {
        await window.cosmic.openExternal(url);
        return;
      }
      const msg = cleanDesktopIpcError(err);
      throw new Error(msg || (isChinese ? "登录窗口打开失败，请复制链接在浏览器中打开。" : "Could not open the sign-in window. Copy the link and open it in your browser."));
    }
  }
  if (window.cosmic?.openExternal) {
    await window.cosmic.openExternal(url);
    return;
  }
  window.open(url, "_blank", "noopener,noreferrer");
}

// Native desktop opens a focused dedicated sign-in window (with external-browser fallback).
// A browser served from the same loopback server navigates in place, with a fixed same-origin return.
export async function loginInBrowser(
  site: Site,
  signal: AbortSignal,
  switching = false,
  options?: {
    automatic?: boolean;
    stage?: (stage: LoginStage) => void;
    onAuthUrl?: (url: string, site: Site) => void;
    mode?: "window" | "external";
  },
): Promise<boolean> {
  if (signal.aborted) return false;
  const desktop = window.cosmic?.openLogin;
  const browser = loopbackBrowser();
  const cannotOpen = () => new Error(isChinese ? "无法弹出登录窗口，请尝试在默认浏览器中打开或复制登录链接。" : "Could not open the sign-in window. Try opening in your browser or copying the link.");
  if (!desktop && !browser) throw cannotOpen();
  const selected = await runLogin(api, {
    site, signal, switching, automatic: options?.automatic === true, stage: options?.stage,
    onAuthUrl: options?.onAuthUrl, chinese: isChinese,
    closed: () => false,
    navigate: browser ? (url, state) => {
      try { sessionStorage.setItem(pendingBrowserLogin, state); } catch { /* No persistent secret is required. */ }
      try { window.location.assign(url); }
      catch { throw cannotOpen(); }
    } : undefined,
    async open(url) {
      if (!desktop) throw cannotOpen();
      try {
        await desktop(url, options?.mode);
      } catch (err) {
        const msg = cleanDesktopIpcError(err);
        throw new Error(msg || cannotOpen().message);
      }
    },
  });
  if (!selected || selected === "navigating" || signal.aborted) return false;
  void window.cosmic?.closeLoginWindow?.().catch(() => {});
  rememberSite(selected);
  return true;
}
