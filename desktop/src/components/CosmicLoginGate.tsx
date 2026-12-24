import { AgiSignInNotice } from "./AgiSignInNotice";
import { isChinese } from "../lib/brand";
import React, { useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import { loginInBrowser, preferredLoginSite, reopenLoginUrl } from "../lib/browserLogin";
import type { GateInfo } from "../types";
import { CosmicLogo } from "./Icons";

interface Props {
  gateInfo: GateInfo | null;
  onAuthenticated: () => void;
}

async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    /* fallback below */
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

export const CosmicLoginGate: React.FC<Props> = ({ gateInfo, onAuthenticated }) => {
  const remote = Boolean(gateInfo?.is_remote || window.location.pathname.startsWith("/vllm-tunnel/"));
  const locked = remote && gateInfo?.logged_in && !gateInfo?.remote_unlocked;
  const password = gateInfo?.dashboard_auth === "password";
  const line = (zh: string, en: string) => isChinese ? zh : en;
  const credential = password ? line("管理员密码", "Admin password") : line("主机控制台 PIN", "Console PIN");
  const [pin, setPin] = useState("");
  const [busy, setBusy] = useState(false);
  const [stage, setStage] = useState<"idle" | "connecting" | "waiting">("idle");
  const [authUrl, setAuthUrl] = useState("");
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState("");
  const [detectedSite, setDetectedSite] = useState<"cn" | "global" | null>(null);
  const current = useRef<AbortController | null>(null);
  const startedAt = useRef<number>(0);

  useEffect(() => {
    if (remote || gateInfo?.logged_in) return;
    let cancelled = false;
    api.accountPreferredSite().then((res) => {
      if (!cancelled && (res.site === "cn" || res.site === "global")) {
        setDetectedSite(res.site);
      }
    }).catch(() => {});
    return () => { cancelled = true; };
  }, [remote, gateInfo?.logged_in]);

  useEffect(() => () => {
    current.current?.abort();
    void window.cosmic?.closeLoginWindow?.().catch(() => {});
  }, []);

  function cancelSignIn() {
    current.current?.abort();
    current.current = null;
    setBusy(false);
    setStage("idle");
    setAuthUrl("");
    setCopied(false);
    setError("");
    void window.cosmic?.closeLoginWindow?.().catch(() => {});
  }

  async function handleReopen(mode: "window" | "external") {
    if (!authUrl) return;
    setError("");
    try {
      await reopenLoginUrl(authUrl, mode);
    } catch (err) {
      setError(err instanceof Error ? err.message : line("无法打开登录页面，请复制链接在浏览器中打开。", "Could not open sign-in page. Copy the link instead."));
    }
  }

  async function handleCopyLink() {
    if (!authUrl) return;
    const ok = await copyText(authUrl);
    if (ok) {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2400);
    }
  }

  async function signIn(event: React.FormEvent) {
    event.preventDefault();
    if (remote && !locked) return;
    // If waiting with an active authUrl, clicking primary button immediately re-pops the focused login window
    if (!locked && busy && stage === "waiting" && authUrl) {
      await handleReopen("window");
      return;
    }
    // Guard against accidental double-click within 400ms; afterwards allow immediate cancel & retry even while connecting
    if (busy && Date.now() - startedAt.current < 400) return;

    current.current?.abort();
    const task = new AbortController();
    current.current = task;
    startedAt.current = Date.now();
    setError("");
    setAuthUrl("");
    setCopied(false);
    setBusy(true);
    setStage("connecting");
    try {
      if (locked) {
        const result = await api.accountRemoteUnlock(password ? { method: "password", password: pin } : { method: "pin", pin });
        if (!result.remote_unlocked) throw new Error(line("无法解锁，请核对主机设置。", "Cannot unlock. Check the host settings."));
      } else {
        const hint = detectedSite ?? (gateInfo?.default_site === "cn" || gateInfo?.default_site === "global" ? gateInfo.default_site : null);
        const signedIn = await loginInBrowser(preferredLoginSite(hint), task.signal, false, {
          automatic: true,
          stage: next => { if (!task.signal.aborted) setStage(next); },
          onAuthUrl: url => { if (!task.signal.aborted) setAuthUrl(url); },
        });
        if (!signedIn) return;
      }
      if (!task.signal.aborted) {
        setPin("");
        setAuthUrl("");
        setStage("idle");
        void window.cosmic?.closeLoginWindow?.().catch(() => {});
        onAuthenticated();
      }
    } catch (err) {
      if (task.signal.aborted) return;
      if (locked) {
        setPin("");
        const status = err && typeof err === "object" && "status" in err ? err.status : undefined;
        setError(status === 429 ? line("尝试次数过多，请 10 分钟后重试。", "Too many attempts. Try again in 10 minutes.")
          : status === 403 ? line("请使用主机生成的 HTTPS 控制台地址。", "Use the HTTPS address shown on the host.")
          : status === 400 ? line("无法解锁，请核对主机设置和凭据。", "Check the credential and host settings.")
          : line("无法解锁，请检查主机连接。", "Cannot unlock. Check the host connection."));
      } else {
        setError(err instanceof Error ? err.message : line("登录未完成，请重试。", "Sign-in failed. Try again."));
      }
    } finally {
      if (!task.signal.aborted) {
        current.current = null;
        setBusy(false);
        setStage("idle");
      }
    }
  }

  const primaryLabel = locked
    ? (busy ? line("正在解锁…", "Unlocking…") : line("解锁", "Unlock"))
    : busy
      ? (stage === "waiting"
        ? line("重新弹出登录窗口", "Reopen sign-in window")
        : line("正在连接…（点击重试）", "Connecting… (click to retry)"))
      : line("登录", "Sign in");

  return (
    <main className="signin-screen">
      <div className="gate-drag-strip" aria-hidden="true" />
      <form className="signin-form" onSubmit={signIn} aria-busy={busy}>
        <CosmicLogo size={80} />
        <h1>{locked ? line("解锁远程控制台", "Unlock remote dashboard") : line("欢迎使用奇点工厂", "Welcome to Cosmic Factory")}</h1>
        {locked && password && (
          <input type="password" autoComplete="current-password" minLength={12} maxLength={128}
            required aria-label={credential} placeholder={credential}
            value={pin} onChange={event => setPin(event.target.value)} />
        )}
        {locked && !password && (
          <input type="password" autoComplete="off" inputMode="numeric" minLength={4} maxLength={6}
            required pattern="[0-9]{4,6}" aria-label={credential} placeholder={credential}
            value={pin} onChange={event => setPin(event.target.value.replace(/\D/g, ""))} />
        )}
        {remote && !locked ? <p>{line("请先在主机上登录。", "Sign in on the host first.")}</p> : (
          <button type="submit" className="signin-primary-btn" disabled={locked && busy} aria-live="polite">
            {primaryLabel}
          </button>
        )}

        {!locked && !remote && busy && (
          <div className="signin-helper-bar" role="region" aria-label={line("登录辅助操作", "Sign-in helper actions")}>
            {authUrl ? (
              <>
                <span className="signin-helper-label">
                  {line("未看到登录窗口？", "Don't see the sign-in window?")}
                </span>
                <div className="signin-helper-actions">
                  {window.cosmic?.openLogin && (
                    <button type="button" className="signin-helper-link" onClick={() => void handleReopen("window")}>
                      {line("重新弹出", "Reopen")}
                    </button>
                  )}
                  <button type="button" className="signin-helper-link" onClick={() => void handleReopen("external")}>
                    {line("在默认浏览器中打开", "Open in browser")}
                  </button>
                  <button type="button" className="signin-helper-link" onClick={() => void handleCopyLink()}>
                    {copied ? line("已复制链接", "Copied") : line("复制登录链接", "Copy link")}
                  </button>
                  <button type="button" className="signin-helper-link is-muted" onClick={cancelSignIn}>
                    {line("取消", "Cancel")}
                  </button>
                </div>
              </>
            ) : (
              <div className="signin-helper-actions">
                <span className="signin-helper-label">{line("正在请求授权地址…", "Requesting sign-in session…")}</span>
                <button type="button" className="signin-helper-link is-muted" onClick={cancelSignIn}>
                  {line("取消", "Cancel")}
                </button>
              </div>
            )}
          </div>
        )}

        {!remote && <AgiSignInNotice zh={isChinese} />}
        {error && <p className="signin-alert" role="alert">{error}</p>}
      </form>
    </main>
  );
};
