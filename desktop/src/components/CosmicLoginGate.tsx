import { AgiSignInNotice } from "./AgiSignInNotice";
import { isChinese } from "../lib/brand";
import React, { useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import { loginInBrowser, preferredLoginSite } from "../lib/browserLogin";
import type { GateInfo } from "../types";
import { CosmicLogo } from "./Icons";

interface Props {
  gateInfo: GateInfo | null;
  onAuthenticated: () => void;
}

export const CosmicLoginGate: React.FC<Props> = ({ gateInfo, onAuthenticated }) => {
  const remote = Boolean(gateInfo?.is_remote || window.location.pathname.startsWith("/vllm-tunnel/"));
  const locked = remote && gateInfo?.logged_in && !gateInfo?.remote_unlocked;
  const password = gateInfo?.dashboard_auth === "password";
  const line = (zh: string, en: string) => isChinese ? zh : en;
  const credential = password ? line("管理员密码", "Admin password") : line("主机控制台 PIN", "Console PIN");
  const [pin, setPin] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [retryable, setRetryable] = useState(false);
  const [waiting, setWaiting] = useState(false);
  const [detectedSite, setDetectedSite] = useState<"cn" | "global" | null>(null);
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
  useEffect(() => {
    if (!busy || !waiting || locked || retryable) return;
    const timer = window.setTimeout(() => setRetryable(true), 12_000);
    return () => window.clearTimeout(timer);
  }, [busy, waiting, locked, retryable]);
  const current = useRef<AbortController | null>(null);
  useEffect(() => () => current.current?.abort(), []);

  async function signIn(event: React.FormEvent) {
    event.preventDefault();
    if ((current.current && !retryable) || (remote && !locked)) return;
    current.current?.abort();
    setRetryable(false);
    setWaiting(false);
    const task = new AbortController();
    current.current = task;
    setError("");
    setBusy(true);
    try {
      if (locked) {
        const result = await api.accountRemoteUnlock(password ? { method: "password", password: pin } : { method: "pin", pin });
        if (!result.remote_unlocked) throw new Error("无法解锁，请核对主机设置。");
      } else {
        const hint = detectedSite ?? (gateInfo?.default_site === "cn" || gateInfo?.default_site === "global" ? gateInfo.default_site : null);
        const signedIn = await loginInBrowser(preferredLoginSite(hint), task.signal, false, {
          automatic: true,
          stage: stage => { if (!task.signal.aborted) setWaiting(stage === "waiting"); },
        });
        if (!signedIn) return;
      }
      if (!task.signal.aborted) { setPin(""); onAuthenticated(); }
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
      }
    }
  }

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
          <button type="submit" disabled={busy && !retryable} aria-live="polite">
            {locked ? (busy ? line("正在解锁…", "Unlocking…") : line("解锁", "Unlock")) : (retryable ? (isChinese ? "重新打开登录页" : "Reopen login") : busy ? (waiting ? (isChinese ? "等待浏览器授权…" : "Waiting for approval…") : (isChinese ? "正在连接…" : "Connecting…")) : (isChinese ? "登录" : "Sign in"))}
          </button>
        )}
        {!remote && <AgiSignInNotice zh={isChinese} />}
        {error && <p role="alert">{error}</p>}
      </form>
    </main>
  );
};
