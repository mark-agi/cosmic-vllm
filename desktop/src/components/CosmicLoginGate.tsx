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

type HostAuthTab = "password" | "oauth" | "token";
type RemoteUnlockTab = "pin" | "password";

export const CosmicLoginGate: React.FC<Props> = ({ edition, gateInfo, theme, onToggleTheme, onAuthenticated }) => {
  const rootRef = useRef<HTMLDivElement | null>(null);

  const isRemote =
    Boolean(gateInfo?.is_remote) ||
    (typeof window !== "undefined" && window.location.pathname.startsWith("/vllm-tunnel/"));
  const boundAccount = gateInfo?.bound_account || null;
  const isRemoteLockedMode = Boolean(isRemote && gateInfo?.logged_in && !gateInfo?.remote_unlocked && boundAccount);

  // Host binding state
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
          y: 16,
          opacity: 0,
          duration: 0.42,
          stagger: 0.06,
          ease: "power3.out",
          clearProps: "transform,opacity",
        });
        gsap.to(".gate-orbit", {
          rotation: 360,
          duration: 28,
          repeat: -1,
          ease: "none",
          transformOrigin: "50% 50%",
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
    }, 1500);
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
      setNotice("已打开 Cosmic 官方授权页，登录完成后本页面将自动解锁进入工作台。");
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

  return (
    <div
      ref={rootRef}
      style={{
        position: "relative",
        zIndex: 2,
        width: "100dvw",
        height: "100dvh",
        overflow: "auto",
        display: "grid",
        placeItems: "center",
        padding: "clamp(48px, 5vh, 64px) clamp(16px, 3vw, 36px) clamp(18px, 3vw, 36px)",
      }}
    >
      <div className="gate-drag-strip" aria-hidden="true" />
      <div className="glass-card hud-card gate-anim gate-card">
        {/* Left Architectural Showcase Pane — ZERO fake Windows/Linux switcher! */}
        <section
          className="gate-pane"
          style={{
            background: "var(--surface-panel-alt)",
            borderRight: "1px solid var(--line)",
            display: "flex",
            flexDirection: "column",
            justifyContent: "space-between",
            gap: 24,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10 }}>
            <span className="brand-title" style={{ fontSize: "1.2rem" }}>
              <CosmicLogo size={22} />
              CosmicVLLM
              <span className="brand-version">v2.5.0</span>
            </span>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <button
                type="button"
                className="btn btn-sm"
                onClick={onToggleTheme}
                aria-label={theme === "dark" ? "切换至浅色液态玻璃" : "切换至深色暗夜模式"}
                title={theme === "dark" ? "切换浅色模式" : "切换深色模式"}
              >
                {theme === "dark" ? "☀ 浅色" : "🌙 深色"}
              </button>
              <span className="tag cyan" style={{ height: 28 }}>
                {edition === "linux" ? "Linux 原生节点" : "Windows 节点"}
              </span>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 16, alignItems: "flex-start" }}>
            <div style={{ position: "relative", width: 88, height: 88, display: "grid", placeItems: "center" }}>
              <svg
                className="gate-orbit"
                viewBox="0 0 120 120"
                style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }}
                aria-hidden="true"
              >
                <circle
                  cx="60"
                  cy="60"
                  r="54"
                  fill="none"
                  stroke="rgba(14,165,233,0.42)"
                  strokeWidth="1.5"
                  strokeDasharray="7 7"
                />
                <circle cx="60" cy="6" r="3.5" fill="#0ea5e9" />
                <circle cx="60" cy="114" r="3" fill="#4f46e5" />
              </svg>
              <div
                style={{
                  width: 66,
                  height: 66,
                  borderRadius: 18,
                  overflow: "hidden",
                  boxShadow: "0 14px 32px rgba(14, 165, 233, 0.28)",
                  display: "grid",
                  placeItems: "center",
                }}
              >
                <img
                  src="./favicon.png"
                  alt="CosmicVLLM"
                  style={{ width: "100%", height: "100%", display: "block" }}
                />
              </div>
            </div>

            <div>
              <p className="page-eyebrow" style={{ marginBottom: 6 }}>
                {isRemoteLockedMode
                  ? "REMOTE CHANNEL DASHBOARD · LOCKED ACCOUNT"
                  : "UNIFIED COSMIC ACCOUNT · CHINA & GLOBAL"}
              </p>
              <h1
                style={{
                  margin: 0,
                  fontSize: "clamp(1.5rem, 1.25rem + 1vw, 2.05rem)",
                  fontWeight: 800,
                  lineHeight: 1.22,
                  letterSpacing: "-0.03em",
                }}
              >
                {isRemoteLockedMode ? (
                  <>
                    远程控制台已锁定，
                    <br />
                    请核验归属身份后操控本机
                  </>
                ) : (
                  <>
                    绑定 Cosmic 账号，
                    <br />
                    启动本地大模型超算工作台
                  </>
                )}
              </h1>
              <p style={{ margin: "10px 0 0", fontSize: "0.95rem", color: "var(--ink-secondary)", lineHeight: 1.65 }}>
                {isRemoteLockedMode
                  ? "本远程控制台已与主机绑定的 Cosmic 账号强锁定，无法混用其他账号。输入主机设置的 4–6 位数字控制密码，或验证该绑定账号的登录密码即可立即接管控制。"
                  : "同一套软件自动识别中国站与国际站环境：登录您的 Cosmic 账号完成强绑定后，即可一键开启公网内网穿透、自动同步专属算力 Channel 并一键导入 Cosmic Bot。"}
              </p>
            </div>

            {/* Live Machine Telemetry Pill */}
            <div
              style={{
                width: "100%",
                padding: "13px 15px",
                borderRadius: 16,
                background: "var(--surface-elevated)",
                border: "1px solid var(--glass-outline)",
                display: "flex",
                flexDirection: "column",
                gap: 6,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <span style={{ fontSize: "0.82rem", fontWeight: 700, color: "var(--ink-muted)" }}>
                  目标算力节点 · {gateInfo?.hostname || "CosmicVLLM"}
                </span>
                <span className={`tag ${gateInfo?.tunnel_connected ? "ok" : "cyan"}`} style={{ height: 22, fontSize: "0.78rem" }}>
                  <IconGlobe size={11} />
                  {gateInfo?.tunnel_connected ? "内网穿透在线" : "本地工作站就绪"}
                </span>
              </div>
              <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: "0.9rem", color: "var(--ink)" }}>
                {gateInfo?.gpu_name
                  ? `${gateInfo.gpu_count}× ${gateInfo.gpu_name} · ${Math.round(gateInfo.total_vram_gib)}G VRAM · ${gateInfo.ram_total_gib}G RAM`
                  : `${gateInfo?.ram_total_gib || 0}G RAM`}
              </div>
            </div>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
            {[
              edition === "linux" ? "⚡ 5 大内核 + GPU Unlock" : "⚡ 4 大开箱推理内核",
              "🔒 账号与通道强绑定",
              "🤖 自动互联 Cosmic Bot",
              "🧮 44 卡 0.5B–3000B 测算",
            ].map((item) => (
              <div
                key={item}
                style={{
                  fontSize: "0.85rem",
                  fontWeight: 600,
                  color: "var(--ink-secondary)",
                  padding: "9px 11px",
                  borderRadius: 11,
                  background: "var(--surface-pill)",
                  border: "1px solid var(--line)",
                }}
              >
                {item}
              </div>
            ))}
          </div>
        </section>

        {/* Right Interactive Pane: Remote Locked-Account Unlock OR Host Initial Binding */}
        <section
          className="gate-pane"
          style={{
            background: "var(--surface-panel)",
            display: "flex",
            flexDirection: "column",
            justifyContent: "center",
            gap: 16,
          }}
        >
          {isRemoteLockedMode && boundAccount ? (
            <>
              <div>
                <div style={{ display: "flex", alignItems: "center", gap: 7, fontSize: "1.25rem", fontWeight: 800, color: "var(--ink)" }}>
                  <IconLock size={18} />
                  解锁远程控制台
                </div>
                <div style={{ fontSize: "0.88rem", color: "var(--ink-muted)", marginTop: 3 }}>
                  已强锁定主机归属账号，仅支持数字密码或同账号核验
                </div>
              </div>

              {/* Locked Pre-filled Bound Account Display (Read-Only!) */}
              <div
                style={{
                  padding: "13px 15px",
                  borderRadius: 15,
                  background: "var(--surface-pin-banner)",
                  border: "1px solid var(--glass-outline-strong)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                  <span style={{ fontSize: 11.5, fontWeight: 700, color: "var(--cyan-600)", display: "inline-flex", alignItems: "center", gap: 5 }}>
                    <IconLock size={12} /> 主机已强绑定 Cosmic 账号（不可切换）
                  </span>
                  <span className="tag indigo" style={{ height: 21, fontSize: 11 }}>
                    {boundAccount.site_label}
                  </span>
                </div>
                <div style={{ fontFamily: "var(--font-mono)", fontWeight: 800, fontSize: 15, color: "var(--ink)" }}>
                  {boundAccount.username}
                  {boundAccount.masked_identifier && boundAccount.masked_identifier !== boundAccount.username && (
                    <span style={{ fontWeight: 500, fontSize: 12.5, color: "var(--ink-muted)", marginLeft: 8 }}>
                      ({boundAccount.masked_identifier})
                    </span>
                  )}
                </div>
              </div>

              {/* Two Clean Remote Unlock Tabs: 4-6 Digit PIN OR Bound Account Password */}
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
                  🔢 数字密码解锁 (4–6 位)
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
                  🔐 绑定账号密码验证
                </button>
              </div>

              {error && (
                <div
                  role="alert"
                  style={{
                    padding: "10px 13px",
                    borderRadius: 12,
                    background: "var(--danger-soft)",
                    border: "1px solid rgba(220,38,38,0.28)",
                    color: "var(--danger)",
                    fontSize: 12.5,
                    fontWeight: 600,
                  }}
                >
                  ⚠️ {error}
                </div>
              )}

              {notice && (
                <div
                  style={{
                    padding: "10px 13px",
                    borderRadius: 12,
                    background: "var(--cyan-soft)",
                    border: "1px solid rgba(14,165,233,0.28)",
                    color: "var(--cyan-600)",
                    fontSize: 12.5,
                    fontWeight: 600,
                  }}
                >
                  ℹ️ {notice}
                </div>
              )}

              <form onSubmit={handleRemoteUnlock} style={{ display: "flex", flexDirection: "column", gap: 13 }}>
                {remoteTab === "pin" ? (
                  <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                    <label htmlFor="remote-pin" style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>
                      主机端设置的 4–6 位数字控制密码（PIN 码）
                    </label>
                    <input
                      id="remote-pin"
                      type="password"
                      inputMode="numeric"
                      pattern="[0-9]*"
                      maxLength={6}
                      className="input input-num"
                      style={{ fontSize: 20, letterSpacing: "0.35em", textAlign: "center", height: 48 }}
                      placeholder="••••••"
                      value={pinInput}
                      onChange={(e) => setPinInput(e.target.value.replace(/[^0-9]/g, "").slice(0, 6))}
                      disabled={busy}
                      autoFocus
                    />
                    <span style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                      可在主机 CosmicVLLM「网关」页面查看或自定义修改该 4–6 位数字密码。
                    </span>
                  </div>
                ) : (
                  <>
                    <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                      <label htmlFor="locked-ident" style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>
                        已锁定 Cosmic 账号（不可更改）
                      </label>
                      <input
                        id="locked-ident"
                        type="text"
                        className="input input-num"
                        value={boundAccount.masked_identifier || boundAccount.username}
                        readOnly
                        disabled
                        style={{ opacity: 0.85, cursor: "not-allowed" }}
                      />
                    </div>
                    <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                      <label htmlFor="locked-pwd" style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>
                        输入该绑定账号的登录密码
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
                        <label htmlFor="remote-totp" style={{ fontSize: 12, fontWeight: 700, color: "var(--cyan-600)" }}>
                          6 位两步验证动态码 (2FA)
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

                <button type="submit" className="btn btn-primary btn-lg" disabled={busy} style={{ width: "100%", marginTop: 4 }}>
                  <IconShield size={17} />
                  {busy
                    ? "正在核验身份..."
                    : remoteTab === "pin"
                      ? "验证数字密码并进入控制台"
                      : remoteFlow
                        ? "验证 2FA 并解锁控制台"
                        : "验证绑定账号密码并解锁"}
                </button>
              </form>
            </>
          ) : (
            <>
              <div>
                <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: "1.35rem", fontWeight: 800, color: "var(--ink)" }}>
                  <IconCloud size={20} />
                  {isRemote ? "首次远程初始化 · 绑定主机 Cosmic 账号" : "一键登录 Cosmic"}
                </div>
                <div style={{ fontSize: "0.88rem", color: "var(--ink-muted)", marginTop: 6, lineHeight: 1.6 }}>
                  {isRemote
                    ? "请用您本人的 Cosmic 账号完成首次绑定，后续可通过穿透地址与数字密码秒登。"
                    : "已自动识别本机网络环境与硬件规格，点击下方按钮前往网页一键授权即可进入工作台。"}
                </div>
              </div>

              {isRemote && (
                <div
                  style={{
                    padding: "10px 13px",
                    borderRadius: 12,
                    background: "var(--cyan-soft)",
                    border: "1px solid rgba(14,165,233,0.28)",
                    color: "var(--cyan-600)",
                    fontSize: 12,
                    lineHeight: 1.55,
                    fontWeight: 600,
                  }}
                >
                  🛰️ 该主机尚未绑定归属账号。请用您本人的 Cosmic 账号完成首次绑定；绑定完成后将强锁定至该账号。
                </div>
              )}

              {/* Compact Auto-Detected Region Pill with 1-Click Switch */}
              <div
                style={{
                  padding: "10px 14px",
                  borderRadius: 14,
                  background: "var(--surface-subtle)",
                  border: "1px solid var(--line)",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  gap: 10,
                  flexWrap: "wrap",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13, fontWeight: 700, color: "var(--ink)" }}>
                  <span style={{ fontSize: 12, fontWeight: 600, color: "var(--ink-muted)" }}>
                    {siteTouched ? "当前站点" : "自动识别"}
                  </span>
                  <span className="tag cyan" style={{ height: 24, fontSize: 12 }}>
                    {site === "cn" ? "🇨🇳 中国站 · 牛来API" : "🌐 国际站 · cosmicapi.cn"}
                  </span>
                </div>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setSiteTouched(true);
                    setSite((prev) => (prev === "cn" ? "global" : "cn"));
                    setError("");
                    setNotice("");
                    setFlowToken("");
                  }}
                >
                  切换至{site === "cn" ? "国际站" : "中国站"}
                </button>
              </div>

              {error && (
                <div
                  role="alert"
                  style={{
                    padding: "10px 13px",
                    borderRadius: 12,
                    background: "var(--danger-soft)",
                    border: "1px solid rgba(220,38,38,0.28)",
                    color: "var(--danger)",
                    fontSize: 12.5,
                    fontWeight: 600,
                  }}
                >
                  ⚠️ {error}
                </div>
              )}

              {notice && (
                <div
                  style={{
                    padding: "10px 13px",
                    borderRadius: 12,
                    background: "var(--cyan-soft)",
                    border: "1px solid rgba(14,165,233,0.28)",
                    color: "var(--cyan-600)",
                    fontSize: 12.5,
                    fontWeight: 600,
                  }}
                >
                  ℹ️ {notice}
                </div>
              )}

              {/* Flagship Single-Button Cosmic One-Click Login (Desktop Local Mode) */}
              {!isRemote && (
                <div style={{ display: "flex", flexDirection: "column", gap: 12, marginTop: 2 }}>
                  <button
                    type="button"
                    className="btn btn-primary btn-lg"
                    onClick={handleOAuthStart}
                    disabled={busy}
                    style={{
                      width: "100%",
                      height: 52,
                      fontSize: 15.5,
                      fontWeight: 800,
                      borderRadius: 15,
                      boxShadow: "0 14px 32px rgba(14, 165, 233, 0.34)",
                    }}
                  >
                    <IconCloud size={19} />
                    {busy
                      ? "正在拉起 Cosmic 官方授权..."
                      : oauthWaiting
                        ? "等待浏览器完成一键授权..."
                        : `一键登录 Cosmic（${site === "cn" ? "中国站" : "国际站"}）`}
                  </button>

                  {oauthWaiting && (
                    <button
                      type="button"
                      className="btn"
                      style={{ width: "100%" }}
                      onClick={() => api.accountStatus().then((st) => { if (st.logged_in) onAuthenticated(); })}
                    >
                      <IconCheck size={15} /> 我已完成网页授权，立即进入工作台
                    </button>
                  )}

                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 12, color: "var(--ink-muted)" }}>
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
                        fontWeight: 600,
                        cursor: "pointer",
                      }}
                    >
                      {showFallbackLogin ? "收起其他登录方式 ▴" : "使用账号密码 / API Key 登录 ▾"}
                    </button>
                    <a
                      href={`${siteOrigin}/sign-in?mode=register`}
                      target="_blank"
                      rel="noopener noreferrer"
                      style={{ color: "var(--cyan-600)", fontWeight: 700, textDecoration: "none" }}
                    >
                      免费注册账号 →
                    </a>
                  </div>
                </div>
              )}

              {/* Collapsible Fallback Login (Password / API Key) or Remote First-Time Password Binding */}
              {(isRemote || showFallbackLogin) && (
                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 12,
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
                        账号密码登录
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
                        API Key 登录
                      </button>
                    </div>
                  )}

                  {(isRemote || hostTab === "password") && (
                    <form onSubmit={handleHostPasswordSubmit} style={{ display: "flex", flexDirection: "column", gap: 11 }}>
                      <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                        <label htmlFor="cosmic-ident" style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>
                          Cosmic 用户名或手机号
                        </label>
                        <input
                          id="cosmic-ident"
                          type="text"
                          autoComplete="username"
                          className="input"
                          placeholder={site === "cn" ? "输入牛来API 用户名或手机号" : "输入 CosmicAPI 用户名或手机号"}
                          value={identifier}
                          onChange={(e) => setIdentifier(e.target.value)}
                          disabled={busy}
                        />
                      </div>
                      <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                        <label htmlFor="cosmic-pwd" style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>
                          登录密码
                        </label>
                        <input
                          id="cosmic-pwd"
                          type="password"
                          autoComplete="current-password"
                          className="input"
                          placeholder="输入 Cosmic 账号密码"
                          value={password}
                          onChange={(e) => setPassword(e.target.value)}
                          disabled={busy}
                        />
                      </div>
                      {flowToken && (
                        <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                          <label htmlFor="cosmic-totp" style={{ fontSize: 12, fontWeight: 700, color: "var(--cyan-600)" }}>
                            6 位两步验证动态码 (2FA)
                          </label>
                          <input
                            id="cosmic-totp"
                            type="text"
                            inputMode="numeric"
                            className="input input-num"
                            placeholder="输入 6 位验证器动态码"
                            value={totpCode}
                            onChange={(e) => setTotpCode(e.target.value)}
                            disabled={busy}
                          />
                        </div>
                      )}
                      <label
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: 8,
                          fontSize: 12,
                          color: "var(--ink-secondary)",
                          cursor: "pointer",
                          userSelect: "none",
                        }}
                      >
                        <input
                          type="checkbox"
                          checked={termsAccepted}
                          onChange={(e) => setTermsAccepted(e.target.checked)}
                          style={{ width: 15, height: 15, accentColor: "var(--cyan-600)" }}
                        />
                        <span>
                          我已阅读并同意{" "}
                          <a href={`${siteOrigin}/terms`} target="_blank" rel="noopener noreferrer" style={{ color: "var(--cyan-600)" }}>
                            服务协议
                          </a>{" "}
                          与{" "}
                          <a href={`${siteOrigin}/privacy`} target="_blank" rel="noopener noreferrer" style={{ color: "var(--cyan-600)" }}>
                            隐私政策
                          </a>
                        </span>
                      </label>
                      <button type="submit" className="btn btn-primary" disabled={busy} style={{ width: "100%", height: 42 }}>
                        <IconCloud size={16} />
                        {busy ? "正在验证并绑定本机..." : flowToken ? "验证 2FA 并绑定进入" : "使用密码登录并绑定"}
                      </button>
                    </form>
                  )}

                  {!isRemote && hostTab === "token" && (
                    <form onSubmit={handleTokenSubmit} style={{ display: "flex", flexDirection: "column", gap: 11 }}>
                      <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                        <label htmlFor="tok-user" style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>
                          账号名称 / 备注（选填）
                        </label>
                        <input
                          id="tok-user"
                          type="text"
                          className="input"
                          placeholder="例如：mark"
                          value={tokenUsername}
                          onChange={(e) => setTokenUsername(e.target.value)}
                          disabled={busy}
                        />
                      </div>
                      <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                        <label htmlFor="tok-key" style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>
                          Cosmic API Key（实时验权）
                        </label>
                        <input
                          id="tok-key"
                          type="password"
                          className="input input-num"
                          placeholder="sk-xxxxxxxxxxxxxxxxxxxxxxxx"
                          value={apiToken}
                          onChange={(e) => setApiToken(e.target.value)}
                          disabled={busy}
                        />
                      </div>
                      <button type="submit" className="btn btn-primary" disabled={busy} style={{ width: "100%", height: 42 }}>
                        <IconShield size={16} />
                        {busy ? "正在校验 API Key..." : "校验密钥并绑定本机"}
                      </button>
                    </form>
                  )}
                </div>
              )}
            </>
          )}
        </section>
      </div>
    </div>
  );
};
