import React, { useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api } from "../lib/api";
import type { GateInfo } from "../types";
import { CosmicLogo, IconCheck, IconCloud, IconGlobe, IconLock, IconShield } from "./Icons";

gsap.registerPlugin(useGSAP);

interface Props {
  edition: "windows" | "linux";
  gateInfo: GateInfo | null;
  theme: "light" | "dark";
  onToggleTheme: () => void;
  onAuthenticated: () => void;
}

type HostAuthTab = "password" | "token";
type RemoteUnlockTab = "pin" | "password";

export const CosmicLoginGate: React.FC<Props> = ({ edition, gateInfo, theme, onToggleTheme, onAuthenticated }) => {
  const rootRef = useRef<HTMLDivElement | null>(null);

  const isRemote =
    Boolean(gateInfo?.is_remote) ||
    (typeof window !== "undefined" && window.location.pathname.startsWith("/vllm-tunnel/"));
  const boundAccount = gateInfo?.bound_account || null;
  const isRemoteLockedMode = Boolean(isRemote && gateInfo?.logged_in && !gateInfo?.remote_unlocked && boundAccount);

  // Silently auto-detected site (no bulky CN/Global selector box on screen!)
  const [site, setSite] = useState<"global" | "cn">(gateInfo?.default_site || "cn");
  const [siteTouched, setSiteTouched] = useState(false);
  const [showFallbackLogin, setShowFallbackLogin] = useState(false);
  const [hostTab, setHostTab] = useState<HostAuthTab>("password");
  const [identifier, setIdentifier] = useState("");
  const [password, setPassword] = useState("");
  const [totpCode, setTotpCode] = useState("");
  const [flowToken, setFlowToken] = useState("");
  const [termsAccepted, setTermsAccepted] = useState(true);
  const [tokenUsername, setTokenUsername] = useState("");
  const [apiToken, setApiToken] = useState("");
  const [oauthWaiting, setOauthWaiting] = useState(false);

  // Remote locked-account unlock state
  const [remoteTab, setRemoteTab] = useState<RemoteUnlockTab>("pin");
  const [pinInput, setPinInput] = useState("");
  const [remotePwd, setRemotePwd] = useState("");
  const [remoteTotp, setRemoteTotp] = useState("");
  const [remoteFlow, setRemoteFlow] = useState("");

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  useEffect(() => {
    if (!siteTouched && gateInfo?.default_site) {
      setSite(gateInfo.default_site);
    }
  }, [gateInfo?.default_site, siteTouched]);

  const siteOrigin = site === "cn" ? "https://xn--api-o99fw79b.com" : "https://cosmicapi.cn";

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.from(".gate-anim", {
          y: 12,
          opacity: 0,
          duration: 0.34,
          ease: "power3.out",
          clearProps: "transform,opacity",
        });
      });
    },
    { scope: rootRef },
  );

  // Poll OAuth completion on local host
  useEffect(() => {
    if (!oauthWaiting) return;
    const timer = window.setInterval(() => {
      api
        .accountStatus()
        .then((st) => {
          if (st.logged_in) {
            setOauthWaiting(false);
            onAuthenticated();
          }
        })
        .catch(() => {});
    }, 1400);
    return () => window.clearInterval(timer);
  }, [oauthWaiting, onAuthenticated]);

  const handleRemoteUnlock = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setNotice("");
    if (remoteTab === "pin") {
      const cleanPin = pinInput.replace(/[^0-9]/g, "");
      if (cleanPin.length < 4 || cleanPin.length > 6) {
        setError("请输入 4 至 6 位远程控制台数字密码（PIN 码）。");
        return;
      }
      setBusy(true);
      try {
        const res = await api.accountRemoteUnlock({ method: "pin", pin: cleanPin });
        if (res.ok) onAuthenticated();
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setBusy(false);
      }
      return;
    }

    if (!remoteFlow && !remotePwd) {
      setError("请输入已绑定 Cosmic 账号的登录密码。");
      return;
    }
    setBusy(true);
    try {
      const res = await api.accountRemoteUnlock({
        method: "password",
        password: remotePwd,
        totp_code: remoteTotp.trim(),
        flow_token: remoteFlow,
      });
      if (res.two_fa_required && res.flow_token) {
        setRemoteFlow(res.flow_token);
        setNotice(res.message || "该账号已开启两步验证，请输入 6 位动态验证码。");
        return;
      }
      if (res.ok) onAuthenticated();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleHostPasswordSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setNotice("");
    if (!termsAccepted) {
      setError("请先勾选同意 Cosmic 服务协议与隐私政策。");
      return;
    }
    if (!flowToken && (!identifier.trim() || !password)) {
      setError("请输入您的 Cosmic 用户名/手机号与登录密码。");
      return;
    }
    setBusy(true);
    try {
      const res = await api.accountLoginPassword({
        site,
        identifier: identifier.trim(),
        password,
        terms_accepted: termsAccepted,
        totp_code: totpCode.trim(),
        flow_token: flowToken,
      });
      if (res.two_fa_required && res.flow_token) {
        setFlowToken(res.flow_token);
        setNotice(res.message || "该账号已开启两步验证，请输入 6 位动态验证码。");
        return;
      }
      if (res.ok) onAuthenticated();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleOAuthStart = async () => {
    setError("");
    setNotice("");
    setBusy(true);
    try {
      const res = await api.accountOAuthStart(site);
      window.open(res.auth_url, "_blank", "noopener,noreferrer");
      setOauthWaiting(true);
      setNotice("已拉起 Cosmic 官方登录页，在浏览器完成授权后将自动进入工作台。");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleTokenSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setNotice("");
    if (!apiToken.trim().startsWith("sk-")) {
      setError("请输入有效的 Cosmic API Key（需以 sk- 开头）。");
      return;
    }
    setBusy(true);
    try {
      const res = await api.accountLoginToken({
        site,
        username: tokenUsername.trim(),
        api_token: apiToken.trim(),
      });
      if (res.ok) onAuthenticated();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const hwSummary = gateInfo?.gpu_name
    ? `${gateInfo.gpu_count}× ${gateInfo.gpu_name} · ${Math.round(gateInfo.total_vram_gib)}G VRAM · ${gateInfo.ram_total_gib}G RAM`
    : gateInfo?.ram_total_gib
      ? `${gateInfo.ram_total_gib}G RAM`
      : "正在识别本机硬件";

  return (
    <div
      ref={rootRef}
      style={{
        position: "relative",
        zIndex: 2,
        width: "100dvw",
        height: "100dvh",
        overflow: "auto",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: "56px 20px 24px",
      }}
    >
      <div className="gate-drag-strip" aria-hidden="true" />

      {/* Top-right subtle theme toggle (matches macOS native minimalism) */}
      <div
        style={{
          position: "fixed",
          top: 14,
          left: 16,
          zIndex: 20,
          display: "flex",
          alignItems: "center",
          gap: 8,
          WebkitAppRegion: "no-drag",
        } as React.CSSProperties}
      >
        <button
          type="button"
          className="btn btn-sm"
          onClick={onToggleTheme}
          style={{ height: 28, fontSize: 12, padding: "0 10px" }}
        >
          {theme === "dark" ? "浅色外观" : "深色外观"}
        </button>
      </div>

      {/* Single Apple Pro Studio Centered Card — ZERO clipping on Windows 125–200% DPI */}
      <div
        className="glass-card gate-anim gate-card scroll-area"
        style={{
          background: "var(--surface-panel)",
          border: "1px solid var(--glass-border)",
          boxShadow: "var(--shadow-modal)",
        }}
      >
        <div className="gate-pane" style={{ display: "flex", flexDirection: "column", gap: 18 }}>
          {/* Brand Header */}
          <div style={{ display: "flex", flexDirection: "column", alignItems: "center", textAlign: "center", gap: 12 }}>
            <div
              style={{
                width: 56,
                height: 56,
                borderRadius: 16,
                background: theme === "dark" ? "#191c25" : "#0d1117",
                color: "#ffffff",
                border: "1px solid var(--line-strong)",
                boxShadow: "0 10px 28px rgba(0, 0, 0, 0.22)",
                display: "grid",
                placeItems: "center",
              }}
            >
              <CosmicLogo size={24} />
            </div>

            <div>
              <div style={{ display: "inline-flex", alignItems: "center", gap: 7, marginBottom: 6 }}>
                <span style={{ fontSize: 12, fontWeight: 700, letterSpacing: "0.08em", color: "var(--ink-muted)" }}>
                  COSMIC VLLM
                </span>
                <span className="tag" style={{ height: 20, fontSize: 11, fontFamily: "var(--font-mono)" }}>
                  v2.6.0
                </span>
                <span className="tag" style={{ height: 20, fontSize: 11 }}>
                  {edition === "linux" ? "Linux" : "Windows"}
                </span>
              </div>
              <h1
                style={{
                  margin: 0,
                  fontSize: "1.45rem",
                  fontWeight: 750,
                  letterSpacing: "-0.025em",
                  color: "var(--ink)",
                  lineHeight: 1.25,
                }}
              >
                {isRemoteLockedMode
                  ? "解锁远程控制台"
                  : isRemote
                    ? "绑定主机 Cosmic 账号"
                    : "欢迎使用 CosmicVLLM"}
              </h1>
              <p style={{ margin: "6px 0 0", fontSize: 13, color: "var(--ink-muted)", lineHeight: 1.55 }}>
                {isRemoteLockedMode
                  ? "输入主机数字 PIN 码或绑定账号密码即可接管算力控制"
                  : "已自动识别本机网络与显卡环境，一键登录即可同步算力与穿透通道"}
              </p>
            </div>
          </div>

          {/* Compact Hardware Telemetry Pill */}
          <div
            style={{
              padding: "10px 13px",
              borderRadius: 11,
              background: "var(--surface-subtle)",
              border: "1px solid var(--line)",
              display: "flex",
              flexDirection: "column",
              gap: 4,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span style={{ fontSize: 11.5, fontWeight: 600, color: "var(--ink-muted)" }}>
                本机算力节点 · {gateInfo?.hostname || "Workstation"}
              </span>
              <span
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 4,
                  fontSize: 11,
                  fontWeight: 600,
                  color: gateInfo?.tunnel_connected ? "var(--ok)" : "var(--cyan-600)",
                }}
              >
                <IconGlobe size={11} />
                {gateInfo?.tunnel_connected ? "穿透在线" : "就绪"}
              </span>
            </div>
            <div
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: 11.5,
                fontWeight: 600,
                color: "var(--ink)",
                fontVariantNumeric: "tabular-nums",
                whiteSpace: "nowrap",
                overflow: "hidden",
                textOverflow: "ellipsis",
              }}
              title={hwSummary}
            >
              {hwSummary}
            </div>
          </div>

          {error && (
            <div
              role="alert"
              style={{
                padding: "9px 12px",
                borderRadius: 10,
                background: "var(--danger-soft)",
                border: "1px solid rgba(220,38,38,0.26)",
                color: "var(--danger)",
                fontSize: 12.5,
                fontWeight: 600,
                lineHeight: 1.45,
              }}
            >
              {error}
            </div>
          )}

          {notice && (
            <div
              style={{
                padding: "9px 12px",
                borderRadius: 10,
                background: "var(--cyan-soft)",
                border: "1px solid rgba(14,165,233,0.26)",
                color: "var(--cyan-600)",
                fontSize: 12.5,
                fontWeight: 600,
                lineHeight: 1.45,
              }}
            >
              {notice}
            </div>
          )}

          {isRemoteLockedMode && boundAccount ? (
            <>
              <div
                style={{
                  padding: "10px 13px",
                  borderRadius: 11,
                  background: "var(--surface-pin-banner)",
                  border: "1px solid var(--glass-outline-strong)",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  gap: 8,
                }}
              >
                <div style={{ minWidth: 0 }}>
                  <div style={{ fontSize: 11, fontWeight: 600, color: "var(--ink-muted)", display: "flex", alignItems: "center", gap: 4 }}>
                    <IconLock size={11} /> 已锁定归属账号
                  </div>
                  <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: 13.5, color: "var(--ink)", marginTop: 2 }}>
                    {boundAccount.username}
                  </div>
                </div>
                <span className="tag" style={{ height: 22, fontSize: 11 }}>
                  {boundAccount.site === "cn" ? "中国站" : "国际站"}
                </span>
              </div>

              <div className="seg-pills" style={{ width: "100%" }} role="tablist" aria-label="远程解锁方式">
                <button
                  type="button"
                  role="tab"
                  aria-selected={remoteTab === "pin"}
                  style={{ flex: 1 }}
                  className={`seg-btn ${remoteTab === "pin" ? "active" : ""}`}
                  onClick={() => {
                    setRemoteTab("pin");
                    setError("");
                    setNotice("");
                  }}
                >
                  数字 PIN 码
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={remoteTab === "password"}
                  style={{ flex: 1 }}
                  className={`seg-btn ${remoteTab === "password" ? "active" : ""}`}
                  onClick={() => {
                    setRemoteTab("password");
                    setError("");
                    setNotice("");
                  }}
                >
                  绑定账号密码
                </button>
              </div>

              <form onSubmit={handleRemoteUnlock} style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                {remoteTab === "pin" ? (
                  <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                    <label htmlFor="remote-pin" style={{ fontSize: 12, fontWeight: 600, color: "var(--ink-secondary)" }}>
                      主机 4–6 位数字控制密码
                    </label>
                    <input
                      id="remote-pin"
                      type="password"
                      inputMode="numeric"
                      pattern="[0-9]*"
                      maxLength={6}
                      className="input input-num"
                      style={{ fontSize: 20, letterSpacing: "0.35em", textAlign: "center", height: 46 }}
                      placeholder="••••••"
                      value={pinInput}
                      onChange={(e) => setPinInput(e.target.value.replace(/[^0-9]/g, "").slice(0, 6))}
                      disabled={busy}
                      autoFocus
                    />
                  </div>
                ) : (
                  <>
                    <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                      <label htmlFor="locked-pwd" style={{ fontSize: 12, fontWeight: 600, color: "var(--ink-secondary)" }}>
                        账号密码（{boundAccount.masked_identifier || boundAccount.username}）
                      </label>
                      <input
                        id="locked-pwd"
                        type="password"
                        autoComplete="current-password"
                        className="input"
                        placeholder="输入此 Cosmic 账号密码"
                        value={remotePwd}
                        onChange={(e) => setRemotePwd(e.target.value)}
                        disabled={busy}
                        autoFocus
                      />
                    </div>
                    {remoteFlow && (
                      <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                        <label htmlFor="remote-totp" style={{ fontSize: 12, fontWeight: 600, color: "var(--cyan-600)" }}>
                          6 位两步验证动态码
                        </label>
                        <input
                          id="remote-totp"
                          type="text"
                          inputMode="numeric"
                          className="input input-num"
                          placeholder="输入 6 位动态码"
                          value={remoteTotp}
                          onChange={(e) => setRemoteTotp(e.target.value)}
                          disabled={busy}
                        />
                      </div>
                    )}
                  </>
                )}

                <button type="submit" className="btn btn-primary btn-lg" disabled={busy} style={{ width: "100%", height: 44 }}>
                  <IconShield size={16} />
                  {busy ? "正在验证..." : "验证并进入控制台"}
                </button>
              </form>
            </>
          ) : (
            <>
              {/* Flagship Single One-Click Login Button — Auto-Detects CN vs Global Silently! */}
              {!isRemote && (
                <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                  <button
                    type="button"
                    className="btn btn-primary btn-lg"
                    onClick={handleOAuthStart}
                    disabled={busy}
                    style={{
                      width: "100%",
                      height: 46,
                      fontSize: 14.5,
                      fontWeight: 700,
                      borderRadius: 12,
                    }}
                  >
                    <IconCloud size={17} />
                    {busy
                      ? "正在拉起 Cosmic 官方登录..."
                      : oauthWaiting
                        ? "等待浏览器完成授权..."
                        : "一键登录 Cosmic"}
                  </button>

                  {oauthWaiting && (
                    <button
                      type="button"
                      className="btn"
                      style={{ width: "100%", height: 40 }}
                      onClick={() => api.accountStatus().then((st) => { if (st.logged_in) onAuthenticated(); })}
                    >
                      <IconCheck size={14} /> 我已完成网页授权，立即进入
                    </button>
                  )}

                  {/* Whisper-quiet footer links (Zero visual clutter!) */}
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      flexWrap: "wrap",
                      gap: 8,
                      fontSize: 12,
                      color: "var(--ink-muted)",
                      paddingTop: 2,
                    }}
                  >
                    <button
                      type="button"
                      onClick={() => {
                        setShowFallbackLogin((v) => !v);
                        setError("");
                      }}
                      style={{
                        background: "none",
                        border: "none",
                        padding: 0,
                        color: "var(--ink-muted)",
                        fontSize: 12,
                        fontWeight: 500,
                        cursor: "pointer",
                      }}
                    >
                      {showFallbackLogin ? "收起其他方式 ▴" : "密码 / API Key 登录"}
                    </button>

                    <div style={{ display: "inline-flex", alignItems: "center", gap: 10 }}>
                      <button
                        type="button"
                        onClick={() => {
                          setSiteTouched(true);
                          setSite((prev) => (prev === "cn" ? "global" : "cn"));
                          setError("");
                          setNotice("");
                          setFlowToken("");
                        }}
                        style={{
                          background: "none",
                          border: "none",
                          padding: 0,
                          color: "var(--ink-muted)",
                          fontSize: 12,
                          cursor: "pointer",
                        }}
                        title="默认已按当前网络环境自动路由，仅在跨区账号时需要手动切换"
                      >
                        {site === "cn" ? "自动路由：国内" : "自动路由：国际"} · 切换
                      </button>
                      <a
                        href={`${siteOrigin}/sign-in?mode=register`}
                        target="_blank"
                        rel="noopener noreferrer"
                        style={{ color: "var(--cyan-600)", fontWeight: 600, textDecoration: "none" }}
                      >
                        注册账号
                      </a>
                    </div>
                  </div>
                </div>
              )}

              {/* Collapsible Fallback Login (Password / API Key) */}
              {(isRemote || showFallbackLogin) && (
                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 11,
                    paddingTop: isRemote ? 0 : 12,
                    borderTop: isRemote ? "none" : "1px solid var(--line)",
                  }}
                >
                  {!isRemote && (
                    <div className="seg-pills" style={{ width: "100%" }} role="tablist" aria-label="其他登录方式">
                      <button
                        type="button"
                        role="tab"
                        aria-selected={hostTab === "password"}
                        style={{ flex: 1 }}
                        className={`seg-btn ${hostTab === "password" ? "active" : ""}`}
                        onClick={() => {
                          setHostTab("password");
                          setError("");
                          setNotice("");
                        }}
                      >
                        账号密码
                      </button>
                      <button
                        type="button"
                        role="tab"
                        aria-selected={hostTab === "token"}
                        style={{ flex: 1 }}
                        className={`seg-btn ${hostTab === "token" ? "active" : ""}`}
                        onClick={() => {
                          setHostTab("token");
                          setError("");
                          setNotice("");
                        }}
                      >
                        API Key
                      </button>
                    </div>
                  )}

                  {(isRemote || hostTab === "password") && (
                    <form onSubmit={handleHostPasswordSubmit} style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                      <input
                        id="cosmic-ident"
                        type="text"
                        autoComplete="username"
                        className="input"
                        placeholder="Cosmic 用户名或手机号"
                        value={identifier}
                        onChange={(e) => setIdentifier(e.target.value)}
                        disabled={busy}
                      />
                      <input
                        id="cosmic-pwd"
                        type="password"
                        autoComplete="current-password"
                        className="input"
                        placeholder="登录密码"
                        value={password}
                        onChange={(e) => setPassword(e.target.value)}
                        disabled={busy}
                      />
                      {flowToken && (
                        <input
                          id="cosmic-totp"
                          type="text"
                          inputMode="numeric"
                          className="input input-num"
                          placeholder="6 位两步验证动态码"
                          value={totpCode}
                          onChange={(e) => setTotpCode(e.target.value)}
                          disabled={busy}
                        />
                      )}
                      <label
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: 8,
                          fontSize: 12,
                          color: "var(--ink-muted)",
                          cursor: "pointer",
                          userSelect: "none",
                        }}
                      >
                        <input
                          type="checkbox"
                          checked={termsAccepted}
                          onChange={(e) => setTermsAccepted(e.target.checked)}
                          style={{ width: 14, height: 14, accentColor: "var(--cyan-600)" }}
                        />
                        <span>
                          同意{" "}
                          <a href={`${siteOrigin}/terms`} target="_blank" rel="noopener noreferrer" style={{ color: "var(--cyan-600)" }}>
                            服务协议
                          </a>{" "}
                          与{" "}
                          <a href={`${siteOrigin}/privacy`} target="_blank" rel="noopener noreferrer" style={{ color: "var(--cyan-600)" }}>
                            隐私政策
                          </a>
                        </span>
                      </label>
                      <button type="submit" className="btn btn-primary" disabled={busy} style={{ width: "100%", height: 40 }}>
                        {busy ? "正在验证..." : flowToken ? "验证 2FA 并进入" : "使用密码登录"}
                      </button>
                    </form>
                  )}

                  {!isRemote && hostTab === "token" && (
                    <form onSubmit={handleTokenSubmit} style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                      <input
                        id="tok-user"
                        type="text"
                        className="input"
                        placeholder="账号备注（选填）"
                        value={tokenUsername}
                        onChange={(e) => setTokenUsername(e.target.value)}
                        disabled={busy}
                      />
                      <input
                        id="tok-key"
                        type="password"
                        className="input input-num"
                        placeholder="sk-xxxxxxxxxxxxxxxxxxxxxxxx"
                        value={apiToken}
                        onChange={(e) => setApiToken(e.target.value)}
                        disabled={busy}
                      />
                      <button type="submit" className="btn btn-primary" disabled={busy} style={{ width: "100%", height: 40 }}>
                        {busy ? "正在校验..." : "校验 API Key 并进入"}
                      </button>
                    </form>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
