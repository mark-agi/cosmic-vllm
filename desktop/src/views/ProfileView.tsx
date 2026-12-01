import React, { useCallback, useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api, getApiBase } from "../lib/api";
import type { CosmicProfilePayload, NavTab } from "../types";
import {
  IconAlertTriangle,
  IconBolt,
  IconCamera,
  IconCheck,
  IconCloud,
  IconGlobe,
  IconLock,
  IconLogOut,
  IconMoon,
  IconRefresh,
  IconShield,
  IconSparkle,
  IconSun,
  IconWallet,
} from "../components/Icons";

interface Props {
  isRemote: boolean;
  theme: "light" | "dark";
  onToggleTheme: () => void;
  onRefreshAll: () => void;
  onLogout: () => void;
  onNavigate: (tab: NavTab) => void;
}

export const ProfileView: React.FC<Props> = ({ isRemote, theme, onToggleTheme, onRefreshAll, onLogout, onNavigate }) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [profile, setProfile] = useState<CosmicProfilePayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [toast, setToast] = useState<{ ok: boolean; msg: string } | null>(null);

  // Nickname edit state
  const [editingName, setEditingName] = useState(false);
  const [nameDraft, setNameDraft] = useState("");
  const [savingName, setSavingName] = useState(false);

  // Avatar upload state
  const [avatarBusy, setAvatarBusy] = useState(false);

  // Region switch state
  const [switchingSite, setSwitchingSite] = useState<"cn" | "global" | null>(null);
  const [awaitingSiteSwitch, setAwaitingSiteSwitch] = useState<"cn" | "global" | null>(null);

  const loadProfile = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const p = await api.accountProfile();
      setProfile(p);
      setNameDraft(p.display_name || p.username || "");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadProfile();
  }, [loadProfile]);

  // Poll until OAuth completes after clicking "Switch Region"
  useEffect(() => {
    if (!awaitingSiteSwitch) return;
    const t = window.setInterval(() => {
      api
        .accountStatus()
        .then((st) => {
          if (st.logged_in && st.account?.site === awaitingSiteSwitch) {
            setAwaitingSiteSwitch(null);
            setToast({
              ok: true,
              msg: `已成功切换至${awaitingSiteSwitch === "cn" ? "中国站 · 牛来API" : "国际站 · cosmicapi.cn"}并同步算力通道！`,
            });
            onRefreshAll();
            void loadProfile();
          }
        })
        .catch(() => {});
    }, 1800);
    return () => window.clearInterval(t);
  }, [awaitingSiteSwitch, loadProfile, onRefreshAll]);

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.from(".prof-anim", {
          y: 12,
          opacity: 0,
          duration: 0.32,
          stagger: 0.05,
          ease: "power2.out",
          clearProps: "transform,opacity",
        });
      });
    },
    { scope: rootRef },
  );

  const handleSaveName = async (e: React.FormEvent) => {
    e.preventDefault();
    const clean = nameDraft.trim();
    if (!clean) return;
    setSavingName(true);
    setToast(null);
    try {
      const res = await api.updateAccountProfile(clean);
      setEditingName(false);
      setToast({ ok: true, msg: res.message || "昵称已更新" });
      onRefreshAll();
      await loadProfile();
    } catch (err) {
      setToast({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setSavingName(false);
    }
  };

  const handleAvatarSelected = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setToast({ ok: false, msg: "请选择 PNG / JPG / WEBP / GIF 图片文件" });
      return;
    }
    if (file.size > 3.5 * 1024 * 1024) {
      setToast({ ok: false, msg: "头像文件不能超过 3.5 MB" });
      return;
    }
    setAvatarBusy(true);
    setToast(null);
    try {
      const dataUrl = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result || ""));
        reader.onerror = () => reject(new Error("读取图片失败"));
        reader.readAsDataURL(file);
      });
      const res = await api.uploadAccountAvatar(dataUrl, file.name);
      setToast({ ok: true, msg: res.message || "头像已更新" });
      onRefreshAll();
      await loadProfile();
    } catch (err) {
      setToast({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setAvatarBusy(false);
    }
  };

  const handleSwitchSite = async (targetSite: "cn" | "global") => {
    if (profile?.site === targetSite) return;
    setSwitchingSite(targetSite);
    setToast(null);
    try {
      const res = await api.accountSwitchSite(targetSite);
      window.open(res.auth_url, "_blank", "noopener,noreferrer");
      setAwaitingSiteSwitch(targetSite);
      setToast({
        ok: true,
        msg: `已打开${targetSite === "cn" ? "中国站（牛来API）" : "国际站（cosmicapi.cn）"}官方授权页，确认登录后将自动切换并重新绑定本机！`,
      });
    } catch (err) {
      setToast({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setSwitchingSite(null);
    }
  };

  const resolvedAvatarSrc = (() => {
    if (!profile) return "";
    const raw = profile.local_avatar_url || profile.avatar_url || "";
    if (!raw) return "";
    if (raw.startsWith("/")) return `${getApiBase()}${raw}`;
    return raw;
  })();

  const initials = (profile?.display_name || profile?.username || "C").slice(0, 1).toUpperCase();

  return (
    <div ref={rootRef} className="page-scroll scroll-area">
      <div className="page-header">
        <div>
          <p className="page-eyebrow">ACCOUNT & PREFERENCES</p>
          <h1 className="page-title">账号与偏好设置</h1>
          <p className="page-sub">
            账号资料、钱包余额、外观主题与换区设置
          </p>
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button type="button" className="btn" onClick={() => void loadProfile()} disabled={loading}>
            <IconRefresh size={14} />
            {loading ? "同步中…" : "刷新资料与额度"}
          </button>
          <button type="button" className="btn btn-danger" onClick={onLogout}>
            {isRemote ? <IconLock size={14} /> : <IconLogOut size={14} />}
            {isRemote ? "锁定远程控制台" : "退出当前账号"}
          </button>
        </div>
      </div>

      {toast && (
        <div
          className="glass-card"
          style={{
            padding: "11px 15px",
            borderColor: toast.ok ? "rgba(63, 115, 84, 0.34)" : "rgba(181, 63, 55, 0.34)",
            color: toast.ok ? "var(--ok)" : "var(--danger)",
            fontSize: 13,
            fontWeight: 500,
            display: "flex",
            alignItems: "center",
            gap: 8,
          }}
        >
          {toast.ok ? <IconCheck size={15} /> : <IconAlertTriangle size={15} />}
          <span>{toast.msg}</span>
        </div>
      )}

      {error && (
        <div className="glass-card" style={{ padding: "12px 16px", color: "var(--danger)", fontWeight: 500, display: "flex", alignItems: "center", gap: 8 }}>
          <IconAlertTriangle size={15} />
          <span>加载个人资料失败：{error}</span>
        </div>
      )}

      {/* Identity + Wallet Two-Column Hero */}
      <div className="grid-2">
        {/* Identity Card */}
        <section className="glass-card prof-anim" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
            <div style={{ position: "relative", flexShrink: 0 }}>
              <div
                style={{
                  width: 72,
                  height: 72,
                  borderRadius: 18,
                  overflow: "hidden",
                  border: "1px solid var(--line-strong)",
                  background: "var(--btn-primary-bg)",
                  display: "grid",
                  placeItems: "center",
                  color: "var(--btn-primary-ink)",
                  fontFamily: "var(--font-serif)",
                  fontSize: 28,
                  fontWeight: 500,
                }}
              >
                {resolvedAvatarSrc ? (
                  <img src={resolvedAvatarSrc} alt="用户头像" style={{ width: "100%", height: "100%", objectFit: "cover" }} />
                ) : (
                  initials
                )}
              </div>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/png,image/jpeg,image/webp,image/gif"
                style={{ display: "none" }}
                onChange={handleAvatarSelected}
              />
            </div>

            <div style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column", gap: 6 }}>
              {editingName ? (
                <form onSubmit={handleSaveName} style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                  <input
                    type="text"
                    className="input"
                    style={{ height: 34, maxWidth: 220 }}
                    value={nameDraft}
                    maxLength={40}
                    onChange={(e) => setNameDraft(e.target.value)}
                    placeholder="输入新昵称"
                    autoFocus
                  />
                  <button type="submit" className="btn btn-primary btn-sm" disabled={savingName || !nameDraft.trim()}>
                    {savingName ? "保存中…" : "保存"}
                  </button>
                  <button type="button" className="btn btn-sm" onClick={() => setEditingName(false)}>
                    取消
                  </button>
                </form>
              ) : (
                <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                  <span style={{ fontSize: 19, fontWeight: 600, color: "var(--ink)" }}>
                    {profile?.display_name || profile?.username || "Cosmic 用户"}
                  </span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => {
                      setNameDraft(profile?.display_name || profile?.username || "");
                      setEditingName(true);
                    }}
                  >
                    修改昵称
                  </button>
                </div>
              )}

              <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                <span className="tag cyan">
                  <IconGlobe size={11} />
                  {profile?.site === "cn" ? "中国站 · 牛来API" : "国际站 · cosmicapi.cn"}
                </span>
                <span className="tag">@{profile?.username || "—"}</span>
                {profile?.group && <span className="tag indigo">用户组: {profile.group}</span>}
              </div>

              <div style={{ display: "flex", gap: 8, marginTop: 4, flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={avatarBusy}
                  onClick={() => fileInputRef.current?.click()}
                >
                  <IconCamera size={13} />
                  {avatarBusy ? "正在上传…" : "更换头像"}
                </button>
                {profile?.email && (
                  <span style={{ fontSize: 12, color: "var(--ink-muted)", alignSelf: "center" }}>{profile.email}</span>
                )}
              </div>
            </div>
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
              gap: 10,
              paddingTop: 12,
              borderTop: "1px solid var(--line)",
            }}
          >
            <div className="kpi-tile" style={{ padding: "10px 12px" }}>
              <div className="kpi-label">账号 ID</div>
              <div style={{ fontFamily: "var(--font-mono)", fontWeight: 600, fontSize: 14, marginTop: 3 }}>
                {profile?.account_id || "—"}
              </div>
            </div>
            <div className="kpi-tile" style={{ padding: "10px 12px" }}>
              <div className="kpi-label">登录方式</div>
              <div style={{ fontWeight: 600, fontSize: 13.5, marginTop: 3 }}>
                {profile?.auth_method === "oauth"
                  ? "一键网页授权"
                  : profile?.auth_method === "api_key"
                    ? "API Key 密钥"
                    : "账号密码登录"}
              </div>
            </div>
            <div className="kpi-tile" style={{ padding: "10px 12px" }}>
              <div className="kpi-label">算力绑定</div>
              <div style={{ fontWeight: 600, fontSize: 13.5, marginTop: 3, color: profile?.channel_bound ? "var(--ok)" : "var(--warn)" }}>
                {profile?.channel_bound ? "已绑定云端" : "未绑定"}
              </div>
            </div>
          </div>
        </section>

        {/* Live Wallet & Coding Plan Card */}
        <section className="glass-card prof-anim" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
            <div style={{ fontWeight: 600, fontSize: 15, display: "flex", alignItems: "center", gap: 7 }}>
              <IconWallet size={16} />
              Cosmic 钱包余额与套餐额度
            </div>
            <span className={`tag ${profile?.balance_live ? "ok" : "warn"}`}>
              {profile?.balance_live ? "云端实时同步" : "本地模式"}
            </span>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <div className="kpi-tile" style={{ padding: "14px 16px" }}>
              <div className="kpi-label">可用余额</div>
              <div style={{ fontFamily: "var(--font-mono)", fontWeight: 600, fontSize: 24, color: "var(--accent)", marginTop: 4 }}>
                {profile?.balance_amount !== null && profile?.balance_amount !== undefined
                  ? `${profile.currency}${profile.balance_amount.toFixed(2)}`
                  : "—"}
              </div>
              <div className="kpi-sub">
                {profile?.quota !== null && profile?.quota !== undefined
                  ? `${profile.quota.toLocaleString()} Quota`
                  : "一键登录后自动同步余额"}
              </div>
            </div>

            <div className="kpi-tile" style={{ padding: "14px 16px" }}>
              <div className="kpi-label">累计消耗</div>
              <div style={{ fontFamily: "var(--font-mono)", fontWeight: 600, fontSize: 24, color: "var(--ink)", marginTop: 4 }}>
                {profile?.used_amount !== null && profile?.used_amount !== undefined
                  ? `${profile.currency}${profile.used_amount.toFixed(2)}`
                  : "—"}
              </div>
              <div className="kpi-sub">
                {profile?.subscription?.active
                  ? `套餐：${profile.subscription.plan_name}`
                  : "本地 Cosmic vLLM 推理免费"}
              </div>
            </div>
          </div>

          {profile?.subscription && (
            <div
              style={{
                padding: "10px 13px",
                borderRadius: 10,
                background: "var(--ok-soft)",
                border: "1px solid rgba(63, 115, 84, 0.25)",
                color: "var(--ok)",
                fontSize: 12.5,
                fontWeight: 600,
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: 8,
              }}
            >
              <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <IconSparkle size={14} />
                当前已开通：{profile.subscription.plan_name}
              </span>
              {profile.subscription.expires_at && (
                <span style={{ fontFamily: "var(--font-mono)", fontSize: 11.5 }}>
                  到期: {String(profile.subscription.expires_at)}
                </span>
              )}
            </div>
          )}

          {profile?.sync_note && (
            <div style={{ fontSize: 12, color: "var(--ink-muted)", lineHeight: 1.5 }}>{profile.sync_note}</div>
          )}

          <div style={{ marginTop: "auto", display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => {
                if (profile?.wallet_url) window.open(profile.wallet_url, "_blank", "noopener,noreferrer");
              }}
            >
              <IconWallet size={14} />
              前往钱包充值 / 查看账单
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => {
                if (profile?.origin) window.open(profile.origin, "_blank", "noopener,noreferrer");
              }}
            >
              <IconGlobe size={14} />
              打开云端控制台
            </button>
          </div>
        </section>
      </div>

      {/* Appearance & Theme Preferences */}
      <section className="glass-card prof-anim" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <div style={{ fontWeight: 600, fontSize: 15, display: "flex", alignItems: "center", gap: 7 }}>
            {theme === "dark" ? <IconMoon size={15} /> : <IconSun size={15} />}
            工作台外观与配色主题
          </div>
          <span className="tag">实时切换 · 自动保存</span>
        </div>

        <div className="grid-2">
          <button
            type="button"
            onClick={() => { if (theme !== "light") onToggleTheme(); }}
            className="glass-card-subtle"
            style={{
              padding: "13px 15px",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 12,
              cursor: "pointer",
              textAlign: "left",
              background: theme === "light" ? "var(--surface-panel)" : "var(--surface-subtle)",
              borderColor: theme === "light" ? "var(--accent)" : "var(--line)",
              boxShadow: theme === "light" ? "0 0 0 1px var(--accent)" : undefined,
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
              <span
                style={{
                  width: 38,
                  height: 28,
                  borderRadius: 7,
                  background: "#FAF9F5",
                  border: "1px solid #DCD7CB",
                  display: "flex",
                  overflow: "hidden",
                  flexShrink: 0,
                }}
              >
                <span style={{ width: 12, background: "#F3F1EA", borderRight: "1px solid #E6E2D8" }} />
                <span style={{ flex: 1, display: "grid", placeItems: "center" }}>
                  <span style={{ width: 10, height: 3, borderRadius: 2, background: "#C96442" }} />
                </span>
              </span>
              <div>
                <div style={{ fontWeight: 600, fontSize: 13.5, color: "var(--ink)" }}>暖白浅色（默认）</div>
                <div style={{ fontSize: 12, color: "var(--ink-muted)" }}>Warm Alabaster · 柔和纸感护眼阅读</div>
              </div>
            </div>
            {theme === "light" && <span className="tag cyan"><IconCheck size={11} /> 当前</span>}
          </button>

          <button
            type="button"
            onClick={() => { if (theme !== "dark") onToggleTheme(); }}
            className="glass-card-subtle"
            style={{
              padding: "13px 15px",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 12,
              cursor: "pointer",
              textAlign: "left",
              background: theme === "dark" ? "var(--surface-panel)" : "var(--surface-subtle)",
              borderColor: theme === "dark" ? "var(--accent)" : "var(--line)",
              boxShadow: theme === "dark" ? "0 0 0 1px var(--accent)" : undefined,
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
              <span
                style={{
                  width: 38,
                  height: 28,
                  borderRadius: 7,
                  background: "#1F1E1B",
                  border: "1px solid #3D3A33",
                  display: "flex",
                  overflow: "hidden",
                  flexShrink: 0,
                }}
              >
                <span style={{ width: 12, background: "#181714", borderRight: "1px solid #32302A" }} />
                <span style={{ flex: 1, display: "grid", placeItems: "center" }}>
                  <span style={{ width: 10, height: 3, borderRadius: 2, background: "#D97757" }} />
                </span>
              </span>
              <div>
                <div style={{ fontWeight: 600, fontSize: 13.5, color: "var(--ink)" }}>暖炭深色</div>
                <div style={{ fontSize: 12, color: "var(--ink-muted)" }}>Warm Charcoal · 低眩光夜间专注模式</div>
              </div>
            </div>
            {theme === "dark" && <span className="tag cyan"><IconCheck size={11} /> 当前</span>}
          </button>
        </div>
      </section>

      {/* Region Switcher + Bound Compute Machine */}
      <div className="grid-2">
        <section className="glass-card prof-anim" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div style={{ fontWeight: 600, fontSize: 15, display: "flex", alignItems: "center", gap: 7 }}>
            <IconGlobe size={16} />
            中国站 / 国际站一键换区
          </div>
          <p style={{ margin: 0, fontSize: 12.5, color: "var(--ink-secondary)", lineHeight: 1.6 }}>
            Cosmic vLLM 统一支持中国站与国际站，点击即可自动授权切换。
          </p>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
            <button
              type="button"
              className={`btn ${profile?.site === "cn" ? "btn-primary" : ""}`}
              style={{ height: 46, justifyContent: "space-between", padding: "0 14px" }}
              disabled={profile?.site === "cn" || switchingSite !== null}
              onClick={() => void handleSwitchSite("cn")}
            >
              <span>中国站 · 牛来API</span>
              {profile?.site === "cn" ? (
                <span className="tag" style={{ background: "rgba(255,255,255,0.18)", color: "inherit", border: "none" }}>
                  <IconCheck size={11} /> 当前
                </span>
              ) : switchingSite === "cn" ? (
                <span>授权中…</span>
              ) : (
                <span style={{ fontSize: 11.5, opacity: 0.85 }}>点击切换</span>
              )}
            </button>

            <button
              type="button"
              className={`btn ${profile?.site === "global" ? "btn-primary" : ""}`}
              style={{ height: 46, justifyContent: "space-between", padding: "0 14px" }}
              disabled={profile?.site === "global" || switchingSite !== null}
              onClick={() => void handleSwitchSite("global")}
            >
              <span>国际站 · cosmicapi.cn</span>
              {profile?.site === "global" ? (
                <span className="tag" style={{ background: "rgba(255,255,255,0.18)", color: "inherit", border: "none" }}>
                  <IconCheck size={11} /> 当前
                </span>
              ) : switchingSite === "global" ? (
                <span>授权中…</span>
              ) : (
                <span style={{ fontSize: 11.5, opacity: 0.85 }}>点击切换</span>
              )}
            </button>
          </div>
        </section>

        <section className="glass-card prof-anim" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
            <div style={{ fontWeight: 600, fontSize: 15, display: "flex", alignItems: "center", gap: 7 }}>
              <IconCloud size={16} />
              当前算力节点绑定状态
            </div>
            <span className={`tag ${profile?.tunnel_connected ? "ok" : "warn"}`}>
              {profile?.tunnel_connected ? "内网穿透在线" : "穿透未连接"}
            </span>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: 12.5, color: "var(--ink-secondary)" }}>
            <div>
              节点名称：<strong style={{ color: "var(--ink)" }}>{profile?.channel?.channel_name || "本机 Cosmic vLLM 节点"}</strong>
            </div>
            <div style={{ fontFamily: "var(--font-mono)", fontSize: 12 }}>
              设备标识：{profile?.device_id || "—"}
            </div>
            {profile?.tunnel_dashboard_url && (
              <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "var(--accent)", wordBreak: "break-all" }}>
                远程地址：{profile.tunnel_dashboard_url}
              </div>
            )}
          </div>

          <div style={{ marginTop: "auto", display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button type="button" className="btn" onClick={() => onNavigate("developer")}>
              <IconLock size={14} />
              管理网关密钥 / 远程 PIN 码
            </button>
            <button type="button" className="btn" onClick={() => onNavigate("plugins")}>
              <IconShield size={14} />
              检查组件与算力状态
            </button>
          </div>
        </section>
      </div>
    </div>
  );
};
