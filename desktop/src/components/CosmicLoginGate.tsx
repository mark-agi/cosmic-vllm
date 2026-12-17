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
  const [pin, setPin] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [retryable, setRetryable] = useState(false);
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
    if (!busy || locked || retryable) return;
    const timer = window.setTimeout(() => setRetryable(true), 12_000);
    return () => window.clearTimeout(timer);
  }, [busy, locked, retryable]);
  const current = useRef<AbortController | null>(null);
  useEffect(() => () => current.current?.abort(), []);

  async function signIn(event: React.FormEvent) {
    event.preventDefault();
    if ((current.current && !retryable) || (remote && !locked)) return;
    current.current?.abort();
    setRetryable(false);
    const task = new AbortController();
    current.current = task;
    setError("");
    setBusy(true);
    try {
      if (locked) {
        const result = await api.accountRemoteUnlock({ method: "pin", pin });
        if (!result.remote_unlocked) throw new Error("无法解锁，请核对 PIN。");
      } else {
        const hint = detectedSite ?? (gateInfo?.default_site === "cn" || gateInfo?.default_site === "global" ? gateInfo.default_site : null);
        await loginInBrowser(preferredLoginSite(hint), task.signal);
      }
      if (!task.signal.aborted) onAuthenticated();
    } catch (err) {
      if (!task.signal.aborted) setError(err instanceof Error ? err.message : "登录未完成，请重试。");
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
        <h1>{locked ? "解锁远程控制台" : (isChinese ? "欢迎使用奇点工厂" : "Welcome to Cosmic Factory")}</h1>
        {locked && (
          <input type="password" autoComplete="off" inputMode="numeric" minLength={4} maxLength={6}
            required pattern="[0-9]{4,6}" aria-label="主机控制台 PIN" placeholder="主机控制台 PIN"
            value={pin} onChange={event => setPin(event.target.value.replace(/\D/g, ""))} />
        )}
        {remote && !locked ? <p>请先在主机上登录。</p> : (
          <button type="submit" disabled={busy && !retryable} aria-live="polite">
            {locked ? (busy ? "正在解锁…" : "解锁") : (retryable ? (isChinese ? "重新打开登录页" : "Reopen login") : busy ? (isChinese ? "等待浏览器授权…" : "Waiting for approval…") : (isChinese ? "登录" : "Sign in"))}
          </button>
        )}
        {error && <p role="alert">{error}</p>}
      </form>
    </main>
  );
};
