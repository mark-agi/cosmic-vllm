import { version as buildVersion } from "../../package.json";
import React, { useCallback, useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { loginInBrowser } from "../lib/browserLogin";
import { api, fmtBytes, getApiBase } from "../lib/api";
import type { AppEdition, AppUpdateCheckResult, AppUpdateStatus, CosmicProfilePayload, NavTab } from "../types";
import {
  IconAlertTriangle,
  IconBolt,
  IconCamera,
  IconCheck,
  IconCloud,
  IconDownload,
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
  edition: AppEdition;
  isRemote: boolean;
  theme: "light" | "dark";
  initialUpdateInfo?: AppUpdateCheckResult | null;
  autoCheckUpdateNonce?: number;
  onUpdateInfoChange?: (info: AppUpdateCheckResult | null) => void;
  onToggleTheme: () => void;
  onRefreshAll: () => void;
  onLogout: () => void;
  onNavigate: (tab: NavTab) => void;
}

export const ProfileView: React.FC<Props> = ({
  edition,
  isRemote,
  theme,
  initialUpdateInfo = null,
  autoCheckUpdateNonce = 0,
  onUpdateInfoChange,
  onToggleTheme,
  onRefreshAll,
  onLogout,
  onNavigate,
}) => {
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

  // Region switch & re-auth state
  const [switchingSite, setSwitchingSite] = useState<"cn" | "global" | null>(null);
  const loginTask = useRef<AbortController | null>(null);
  useEffect(() => () => loginTask.current?.abort(), []);
  const [reauthBusy, setReauthBusy] = useState(false);

  // Hardware payback ROI cost edit state
  const [editingRigCost, setEditingRigCost] = useState(false);
  const [rigCostDraft, setRigCostDraft] = useState("");
  const [savingRigCost, setSavingRigCost] = useState(false);

  // Desktop background residency, auto-start, auto-restore & in-app hot update
  const [closeToTray, setCloseToTray] = useState<boolean>(true);
  const [autoStart, setAutoStart] = useState<boolean>(false);
  const [autoRestoreModel, setAutoRestoreModel] = useState<boolean>(true);
  const [lastLoadedName, setLastLoadedName] = useState<string>("");
  const [savingPref, setSavingPref] = useState<string>("");
  const [updateInfo, setUpdateInfo] = useState<AppUpdateCheckResult | null>(initialUpdateInfo);
  const [updateChecking, setUpdateChecking] = useState<boolean>(false);
  const [updateStatus, setUpdateStatus] = useState<AppUpdateStatus | null>(null);
  const [updateMsg, setUpdateMsg] = useState<string>("");
  const [autoInstallAfterDownload, setAutoInstallAfterDownload] = useState<boolean>(false);
  const autoInstallTriggeredRef = useRef<boolean>(false);

  const hasDesktopBridge = typeof window !== "undefined" && Boolean(window.cosmic?.getDesktopPrefs);

  const loadDesktopPrefs = useCallback(async () => {
    try {
      const cfg = await api.config();
      if (typeof cfg.close_to_tray === "boolean") setCloseToTray(cfg.close_to_tray);
      if (typeof cfg.auto_start === "boolean") setAutoStart(cfg.auto_start);
      if (typeof cfg.auto_restore_last_model === "boolean") setAutoRestoreModel(cfg.auto_restore_last_model);
      const last = cfg.last_loaded_model as { model_name?: string } | undefined;
      if (last?.model_name) setLastLoadedName(last.model_name);
    } catch {
      /* noop */
    }
    try {
      const nativePrefs = await window.cosmic?.getDesktopPrefs?.();
      if (nativePrefs) {
        setCloseToTray(nativePrefs.closeToTray);
        setAutoStart(nativePrefs.autoStart);
      }
    } catch {
      /* noop */
    }
    try {
      const st = await api.appUpdateStatus();
      if (st && st.status !== "idle") setUpdateStatus(st);
    } catch {
      /* noop */
    }
  }, []);

  const handleCheckUpdate = useCallback(async () => {
    setUpdateChecking(true);
    setUpdateMsg("");
    try {
      const res = await api.appUpdateCheck(edition);
      setUpdateInfo(res);
      onUpdateInfoChange?.(res);
      setUpdateMsg(res.message || (res.has_update ? `发现新版本 v${res.latest_version}` : `当前已是最新版本 v${res.current_version}`));
    } catch (e) {
      setUpdateMsg(`检查更新失败：${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setUpdateChecking(false);
    }
  }, [edition, onUpdateInfoChange]);

  const handleDownloadUpdate = async () => {
    if (!updateInfo?.download_url) {
      setUpdateMsg("当前更新源未提供直链安装包，请稍后重试检查更新。");
      return;
    }
    setUpdateMsg("正在下载并校验更新包，验证成功后将启动安装流程…");
    autoInstallTriggeredRef.current = false;
    setAutoInstallAfterDownload(true);
    try {
      const st = await api.appUpdateDownload({
        download_url: updateInfo.download_url,
        mirrors: updateInfo.mirrors || [],
        version: updateInfo.latest_version,
        filename: updateInfo.filename,
        sha256: updateInfo.sha256,
      });
      setUpdateStatus(st);
    } catch (e) {
      setAutoInstallAfterDownload(false);
      setUpdateMsg(`启动下载失败：${e instanceof Error ? e.message : String(e)}`);
    }
  };

  const handleInstallDownloadedUpdate = useCallback(async () => {
    if (!updateStatus?.file_path || !updateStatus.sha256_verified) return;
    if (window.cosmic?.openUpdateInstaller) {
      setUpdateMsg("正在复核安装包，请稍候…");
      const res = await window.cosmic.openUpdateInstaller(updateStatus.file_path);
      if (!res.ok) {
        setUpdateMsg(`应用更新失败：${res.error || "未知错误"}`);
      } else {
        setUpdateMsg("已启动安装流程，请按系统提示完成更新。");
      }
    } else {
      setUpdateMsg(`安装包已就绪：${updateStatus.file_path}`);
    }
  }, [updateStatus?.file_path, updateStatus?.sha256_verified]);

  const handleToggleDesktopPref = async (key: "close_to_tray" | "auto_start" | "auto_restore_last_model", nextVal: boolean) => {
    setSavingPref(key);
    if (key === "close_to_tray") setCloseToTray(nextVal);
    if (key === "auto_start") setAutoStart(nextVal);
    if (key === "auto_restore_last_model") setAutoRestoreModel(nextVal);
    try {
      await api.patchConfig({ [key]: nextVal });
      if (key === "close_to_tray") {
        await window.cosmic?.setDesktopPrefs?.({ closeToTray: nextVal });
      } else if (key === "auto_start") {
        await window.cosmic?.setDesktopPrefs?.({ autoStart: nextVal });
      }
      setToast({
        ok: true,
        msg:
          key === "close_to_tray"
            ? nextVal
              ? "已开启关窗最小化到系统托盘（后台持续运行不断网）"
              : "已设为关闭窗口时直接退出应用"
            : key === "auto_start"
              ? nextVal
                ? "已开启开机自动启动（后台静默拉起网关）"
                : "已关闭开机自动启动"
              : nextVal
                ? "已开启启动后自动恢复上次加载的模型"
                : "已关闭启动自动恢复模型",
      });
    } catch (e) {
      setToast({ ok: false, msg: `保存设置失败：${e instanceof Error ? e.message : String(e)}` });
    } finally {
      setSavingPref("");
    }
  };

  const loadProfile = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const p = await api.accountProfile();
      setProfile(p);
      setNameDraft(p.display_name || p.username || "");
      if (p.local_usage?.hardware_cost_cny) {
        setRigCostDraft(String(Math.round(p.local_usage.hardware_cost_cny)));
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadProfile();
    void loadDesktopPrefs();
  }, [loadProfile, loadDesktopPrefs]);

  useEffect(() => {
    if (initialUpdateInfo) setUpdateInfo(initialUpdateInfo);
  }, [initialUpdateInfo]);

  useEffect(() => {
    if (autoCheckUpdateNonce > 0) {
      void handleCheckUpdate();
    }
  }, [autoCheckUpdateNonce, handleCheckUpdate]);

  useEffect(() => {
    if (updateStatus?.status !== "downloading") return;
    const t = window.setInterval(() => {
      api.appUpdateStatus().then(setUpdateStatus).catch(() => {});
    }, 700);
    return () => window.clearInterval(t);
  }, [updateStatus?.status]);

  // True 1-click flow: once verified download finishes, trigger in-place upgrade & relaunch automatically
  useEffect(() => {
    if (
      autoInstallAfterDownload &&
      !autoInstallTriggeredRef.current &&
      updateStatus?.status === "ready" &&
      updateStatus.sha256_verified &&
      updateStatus.file_path &&
      window.cosmic?.openUpdateInstaller
    ) {
      autoInstallTriggeredRef.current = true;
      setAutoInstallAfterDownload(false);
      void handleInstallDownloadedUpdate();
    }
  }, [autoInstallAfterDownload, updateStatus?.status, updateStatus?.file_path, handleInstallDownloadedUpdate]);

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

  const authorize = async (site: "cn" | "global", switching: boolean) => {
    if (loginTask.current || (switching && profile?.site === site)) return;
    const task = new AbortController();
    loginTask.current = task;
    if (switching) setSwitchingSite(site);
    else setReauthBusy(true);
    setToast(null);
    try {
      await loginInBrowser(site, task.signal, switching);
      if (task.signal.aborted) return;
      setToast({ ok: true, msg: switching ? "已切换到" + (site === "cn" ? "牛来 API" : "CosmicAPI") : "已重新授权" });
      onRefreshAll();
      void loadProfile();
    } catch (err) {
      if (!task.signal.aborted) setToast({ ok: false, msg: err instanceof Error ? err.message : "授权未完成" });
    } finally {
      loginTask.current = null;
      if (!task.signal.aborted) {
        setSwitchingSite(null);
        setReauthBusy(false);
      }
    }
  };
  const handleSwitchSite = (site: "cn" | "global") => authorize(site, true);
  const handleReauthSync = () => profile && authorize(profile.site, false);

  const handleSaveRigCost = async (e: React.FormEvent) => {
    e.preventDefault();
    const val = Number(rigCostDraft);
    if (!Number.isFinite(val) || val < 0) return;
    setSavingRigCost(true);
    try {
      const res = await api.updateRoiSettings(val);
      setProfile((prev) => (prev ? { ...prev, local_usage: res.local_usage } : prev));
      setEditingRigCost(false);
      setToast({ ok: true, msg: `已更新本机投入成本为 ¥${Math.round(res.local_usage.hardware_cost_cny).toLocaleString()}，回本进度已实时重算。` });
    } catch (err) {
      setToast({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setSavingRigCost(false);
    }
  };

  const fmtTok = (n: number | null | undefined) => {
    const v = Number(n || 0);
    if (v >= 1_000_000_000) return `${(v / 1_000_000_000).toFixed(2)}B`;
    if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
    if (v >= 10_000) return `${(v / 1_000).toFixed(1)}K`;
    return v.toLocaleString();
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
        <h1 className="page-title">账号与偏好</h1>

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
        {/* Identity Card (Brushed Titanium Apple Wallet Hero) */}
        <section className="apple-titanium-card prof-anim" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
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
                  fontFamily: "var(--font-display)",
                  fontSize: 28,
                  fontWeight: 600,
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
                  {profile?.site === "cn" ? "牛来 API" : "CosmicAPI"}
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
            <div style={{ fontSize: 12, color: profile.needs_reauth ? "var(--warn)" : "var(--ink-muted)", lineHeight: 1.55 }}>
              {profile.sync_note}
            </div>
          )}

          <div style={{ marginTop: "auto", display: "flex", gap: 8, flexWrap: "wrap" }}>
            {profile?.needs_reauth && (
              <button
                type="button"
                className="btn btn-primary"
                disabled={reauthBusy || switchingSite !== null}
                onClick={() => void handleReauthSync()}
              >
                <IconRefresh size={14} />
                {reauthBusy ? "等待浏览器授权…" : "重新授权同步云端余额"}
              </button>
            )}
            <button
              type="button"
              className={profile?.needs_reauth ? "btn" : "btn btn-primary"}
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

      {/* Local vLLM Token Metering, Equivalent Cloud API Savings & Hardware Payback ROI */}
      {profile?.local_usage && (() => {
        const lu = profile.local_usage;
        const cloudTok = profile.cloud_total_tokens || 0;
        const combinedTok = profile.combined_total_tokens || (cloudTok + lu.total_tokens);
        return (
          <section className="glass-card prof-anim" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 12, flexWrap: "wrap" }}>
              <div>
                <div style={{ fontWeight: 600, fontSize: 15.5, display: "flex", alignItems: "center", gap: 7, color: "var(--ink)" }}>
                  <IconBolt size={16} />
                  本机推理消耗、API 省钱与回本看板
                </div>
                <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 3 }}>
                  实时记录本机所有免费推理的 Tokens，自动折算等价云端 API 省下的费用，并同步至 Cosmic API 账号
                </div>
              </div>
              <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                <span className={`tag ${lu.last_cloud_sync_at > 0 ? "ok" : "cyan"}`}>
                  {lu.last_cloud_sync_at > 0 ? "已同步至云端总账" : "本地实时记账"}
                </span>
              </div>
            </div>

            {/* 4 Core ROI KPIs */}
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))", gap: 12 }}>
              <div className="kpi-tile" style={{ padding: "14px 16px" }}>
                <div className="kpi-label">本机 vLLM 累计推理</div>
                <div style={{ fontFamily: "var(--font-mono)", fontWeight: 600, fontSize: 23, color: "var(--ink)", marginTop: 4 }}>
                  {fmtTok(lu.total_tokens)} <span style={{ fontSize: 12, fontWeight: 500, color: "var(--ink-muted)" }}>tokens</span>
                </div>
                <div className="kpi-sub">
                  输入 {fmtTok(lu.total_prompt_tokens)} · 输出 {fmtTok(lu.total_completion_tokens)} · {lu.total_requests} 次
                </div>
              </div>

              <div className="kpi-tile" style={{ padding: "14px 16px", borderColor: "rgba(201, 100, 66, 0.30)", background: "var(--accent-soft)" }}>
                <div className="kpi-label" style={{ color: "var(--accent)" }}>折合 API 累计省下</div>
                <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: 23, color: "var(--accent)", marginTop: 4 }}>
                  ¥{lu.estimated_saved_cny.toFixed(2)}
                </div>
                <div className="kpi-sub">
                  按各模型参数量级自动计价 · 约折合 ${lu.estimated_saved_usd.toFixed(2)}
                </div>
              </div>

              <div className="kpi-tile" style={{ padding: "14px 16px" }}>
                <div className="kpi-label">全账户累计总 Tokens</div>
                <div style={{ fontFamily: "var(--font-mono)", fontWeight: 600, fontSize: 23, color: "var(--ok)", marginTop: 4 }}>
                  {fmtTok(combinedTok)}
                </div>
                <div className="kpi-sub">
                  云端 API {fmtTok(cloudTok)} + 本地 {fmtTok(lu.total_tokens)}
                </div>
              </div>

              <div className="kpi-tile" style={{ padding: "14px 16px" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <span className="kpi-label">本机硬件回本进度</span>
                    <span className="tag cyan" style={{ height: 18, fontSize: 10, padding: "0 6px" }}>成本可编辑</span>
                  </div>
                  {!editingRigCost && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      style={{ height: 22, padding: "0 8px", fontSize: 11 }}
                      onClick={() => {
                        setRigCostDraft(String(Math.round(lu.hardware_cost_cny)));
                        setEditingRigCost(true);
                      }}
                    >
                      修改金额
                    </button>
                  )}
                </div>
                {editingRigCost ? (
                  <form onSubmit={handleSaveRigCost} style={{ display: "flex", gap: 6, marginTop: 6 }}>
                    <input
                      className="input"
                      type="number"
                      min={0}
                      step={500}
                      value={rigCostDraft}
                      onChange={(e) => setRigCostDraft(e.target.value)}
                      style={{ height: 30, fontSize: 12.5, width: 110 }}
                      placeholder="输入整机价格 ¥"
                      autoFocus
                    />
                    <button type="submit" className="btn btn-primary btn-sm" style={{ height: 30 }} disabled={savingRigCost}>
                      保存
                    </button>
                    <button type="button" className="btn btn-sm" style={{ height: 30 }} onClick={() => setEditingRigCost(false)}>
                      取消
                    </button>
                  </form>
                ) : (
                  <>
                    <div style={{ fontFamily: "var(--font-mono)", fontWeight: 600, fontSize: 23, color: "var(--ink)", marginTop: 4 }}>
                      {lu.payback_pct.toFixed(1)}%
                    </div>
                    <div className="kpi-sub">
                      {lu.hardware_cost_is_custom ? "自定义整机成本" : "参考整机成本"} ¥{Math.round(lu.hardware_cost_cny).toLocaleString()} · 距回本还需约 {lu.remaining_tokens_million}M tok
                    </div>
                  </>
                )}
              </div>
            </div>

            {/* Hardware Payback Progress Bar */}
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, fontSize: 12, color: "var(--ink-secondary)" }}>
                <span>
                  整机投入 <strong style={{ color: "var(--ink)" }}>¥{Math.round(lu.hardware_cost_cny).toLocaleString()}</strong>
                  <button
                    type="button"
                    onClick={() => {
                      setRigCostDraft(String(Math.round(lu.hardware_cost_cny)));
                      setEditingRigCost(true);
                    }}
                    style={{
                      marginLeft: 6,
                      padding: "1px 6px",
                      fontSize: 11,
                      borderRadius: 6,
                      border: "1px solid var(--line-strong)",
                      background: "var(--surface-subtle)",
                      color: "var(--accent)",
                      cursor: "pointer",
                    }}
                  >
                    点击修改整机价格
                  </button>
                  {" "}· 累计跑满约 <strong style={{ color: "var(--ink)" }}>{lu.payback_total_tokens_million}M tokens</strong> 即可回本
                </span>
                <span style={{ fontFamily: "var(--font-mono)", fontWeight: 600, color: "var(--accent)" }}>
                  已回本 ¥{lu.estimated_saved_cny.toFixed(2)} / ¥{Math.round(lu.hardware_cost_cny).toLocaleString()}
                </span>
              </div>
              <div className="progress-track" style={{ height: 6 }}>
                <div className="progress-fill" style={{ width: `${Math.max(lu.total_tokens > 0 ? 1.5 : 0, Math.min(100, lu.payback_pct))}%` }} />
              </div>
            </div>

            {/* Per-Model Breakdown Table (cleanly hides internal unit rates) */}
            {lu.models.length > 0 ? (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>本机推理模型</th>
                      <th>参数档位</th>
                      <th>累计 Tokens</th>
                      <th>调用次数</th>
                      <th>折合省下</th>
                    </tr>
                  </thead>
                  <tbody>
                    {lu.models.slice(0, 12).map((m) => (
                      <tr key={m.model}>
                        <td style={{ fontWeight: 600, color: "var(--ink)", fontFamily: "var(--font-mono)", fontSize: 12.5 }}>
                          {m.model}
                        </td>
                        <td>
                          <span className="tag">{m.params_b}B · {m.tier_label}</span>
                        </td>
                        <td style={{ fontFamily: "var(--font-mono)", fontWeight: 600 }}>
                          {m.total_tokens.toLocaleString()}
                        </td>
                        <td style={{ fontFamily: "var(--font-mono)" }}>{m.requests}</td>
                        <td style={{ fontFamily: "var(--font-mono)", fontWeight: 600, color: "var(--accent)" }}>
                          ¥{m.saved_cny.toFixed(3)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div
                style={{
                  padding: "14px 16px",
                  borderRadius: 10,
                  background: "var(--surface-subtle)",
                  border: "1px dashed var(--line-strong)",
                  fontSize: 12.5,
                  color: "var(--ink-muted)",
                }}
              >
                本机尚无推理记录；在「对话」工作台或通过 API 网关发起任意一次本地模型调用后，系统将自动按模型参数档位计入累计 Tokens 与折合省钱账单。
              </div>
            )}
          </section>
        );
      })()}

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
                  background: "#F5F5F7",
                  border: "1px solid #DCDCE0",
                  display: "flex",
                  overflow: "hidden",
                  flexShrink: 0,
                }}
              >
                <span style={{ width: 12, background: "#FFFFFF", borderRight: "1px solid #E5E5EA" }} />
                <span style={{ flex: 1, display: "grid", placeItems: "center" }}>
                  <span style={{ width: 10, height: 3, borderRadius: 2, background: "#C96442" }} />
                </span>
              </span>
              <div>
                <div style={{ fontWeight: 600, fontSize: 13.5, color: "var(--ink)" }}>纯净浅色（默认）</div>
                <div style={{ fontSize: 12, color: "var(--ink-muted)" }}>Apple Porcelain · 澄澈液态玻璃</div>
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
                  background: "#1C1C1E",
                  border: "1px solid #3A3A3C",
                  display: "flex",
                  overflow: "hidden",
                  flexShrink: 0,
                }}
              >
                <span style={{ width: 12, background: "#121214", borderRight: "1px solid #2C2C2E" }} />
                <span style={{ flex: 1, display: "grid", placeItems: "center" }}>
                  <span style={{ width: 10, height: 3, borderRadius: 2, background: "#D97757" }} />
                </span>
              </span>
              <div>
                <div style={{ fontWeight: 600, fontSize: 13.5, color: "var(--ink)" }}>深空暗黑</div>
                <div style={{ fontSize: 12, color: "var(--ink-muted)" }}>Space Black · 低眩光深邃钛金</div>
              </div>
            </div>
            {theme === "dark" && <span className="tag cyan"><IconCheck size={11} /> 当前</span>}
          </button>
        </div>
      </section>

      {/* Desktop Background Residency, Auto-Start, Auto-Restore & In-App Hot Update */}
      <section className="glass-card prof-anim" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
          <div>
            <div style={{ fontWeight: 600, fontSize: 15, display: "flex", alignItems: "center", gap: 7 }}>
              <IconDownload size={16} />
              后台运行、自启动与自动更新
            </div>
            <div style={{ fontSize: 12.5, color: "var(--ink-muted)", marginTop: 2 }}>
              关窗不中断本地 API 与内网穿透，支持开机后台自启、模型自动恢复与客户端一键热更新
            </div>
          </div>
          <span className="tag" style={{ fontFamily: "var(--font-mono)" }}>
            v{updateInfo?.current_version || buildVersion} · {edition === "macos" ? "macOS" : edition === "linux" ? "Linux" : "Windows"}
          </span>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div
            className="glass-card-subtle"
            style={{ padding: "12px 15px", display: "flex", alignItems: "center", justifyContent: "space-between", gap: 14 }}
          >
            <div>
              <div style={{ fontWeight: 600, fontSize: 13.5, color: "var(--ink)" }}>关闭窗口后后台运行（关窗不断网）</div>
              <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 2 }}>
                点击窗口关闭按钮时最小化到系统托盘，本地推理网关、API 与公网穿透持续在线
              </div>
            </div>
            <button
              type="button"
              role="switch"
              aria-label="关闭窗口后后台运行"
              aria-checked={closeToTray}
              disabled={savingPref === "close_to_tray"}
              className={`apple-switch ${closeToTray ? "is-on" : ""}`}
              onClick={() => void handleToggleDesktopPref("close_to_tray", !closeToTray)}
            >
              <span className="apple-switch-thumb" />
            </button>
          </div>

          <div
            className="glass-card-subtle"
            style={{ padding: "12px 15px", display: "flex", alignItems: "center", justifyContent: "space-between", gap: 14 }}
          >
            <div>
              <div style={{ fontWeight: 600, fontSize: 13.5, color: "var(--ink)" }}>开机自动启动</div>
              <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 2 }}>
                系统登录后自动在后台托盘拉起 Cosmic vLLM，适合 7×24 小时个人算力节点
              </div>
            </div>
            <button
              type="button"
              role="switch"
              aria-label="开机自动启动"
              aria-checked={autoStart}
              disabled={savingPref === "auto_start"}
              className={`apple-switch ${autoStart ? "is-on" : ""}`}
              onClick={() => void handleToggleDesktopPref("auto_start", !autoStart)}
            >
              <span className="apple-switch-thumb" />
            </button>
          </div>

          <div
            className="glass-card-subtle"
            style={{ padding: "12px 15px", display: "flex", alignItems: "center", justifyContent: "space-between", gap: 14 }}
          >
            <div>
              <div style={{ fontWeight: 600, fontSize: 13.5, color: "var(--ink)" }}>启动后自动恢复上次加载的模型</div>
              <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 2 }}>
                {lastLoadedName
                  ? `上次运行模型：${lastLoadedName}（重启客户端后将自动挂载）`
                  : "下次启动时自动按上次参数挂载模型，开箱即用"}
              </div>
            </div>
            <button
              type="button"
              role="switch"
              aria-label="启动后自动恢复上次加载的模型"
              aria-checked={autoRestoreModel}
              disabled={savingPref === "auto_restore_last_model"}
              className={`apple-switch ${autoRestoreModel ? "is-on" : ""}`}
              onClick={() => void handleToggleDesktopPref("auto_restore_last_model", !autoRestoreModel)}
            >
              <span className="apple-switch-thumb" />
            </button>
          </div>
        </div>

        {/* In-App Update Bar */}
        <div
          className="glass-card-subtle"
          style={{
            padding: "14px 16px",
            display: "flex",
            flexDirection: "column",
            gap: 10,
            borderColor: updateInfo?.has_update ? "var(--accent-border)" : undefined,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <span style={{ fontWeight: 600, fontSize: 13.5, color: "var(--ink)" }}>客户端热更新</span>
              {updateInfo?.has_update ? (
                <span className="tag cyan">发现新版本 v{updateInfo.latest_version}</span>
              ) : (
                <span className="tag">当前 v{updateInfo?.current_version || buildVersion}</span>
              )}
              {updateMsg && (
                <span style={{ fontSize: 12, color: updateInfo?.has_update ? "var(--accent)" : "var(--ink-secondary)" }}>
                  {updateMsg}
                </span>
              )}
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <button
                type="button"
                className="btn btn-sm"
                disabled={updateChecking}
                onClick={() => void handleCheckUpdate()}
              >
                <IconRefresh size={13} />
                {updateChecking ? "正在检查…" : "检查更新"}
              </button>

              {updateInfo?.has_update && updateStatus?.status !== "downloading" && updateStatus?.status !== "ready" && (
                <button type="button" className="btn btn-primary btn-sm" onClick={() => void handleDownloadUpdate()}>
                  <IconDownload size={13} />
                  一键更新到 v{updateInfo.latest_version}
                </button>
              )}

              {updateStatus?.status === "ready" && (
                <button type="button" className="btn btn-primary btn-sm" onClick={() => void handleInstallDownloadedUpdate()}>
                  <IconCheck size={13} />
                  立即原地重启更新
                </button>
              )}

              {hasDesktopBridge && (
                <button type="button" className="btn btn-sm" onClick={() => window.cosmic?.hideToTray?.()}>
                  最小化到托盘
                </button>
              )}
            </div>
          </div>

          {updateInfo?.has_update && updateInfo.release_notes && (
            <div
              style={{
                fontSize: 12.5,
                lineHeight: 1.6,
                color: "var(--ink-secondary)",
                whiteSpace: "pre-wrap",
                padding: "8px 10px",
                borderRadius: 10,
                background: "var(--surface-panel)",
                border: "1px solid var(--line)",
              }}
            >
              {updateInfo.release_notes}
            </div>
          )}

          {updateStatus && (updateStatus.status === "downloading" || updateStatus.status === "error" || updateStatus.status === "ready") && (
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, fontFamily: "var(--font-mono)", color: "var(--ink-secondary)" }}>
                <span>
                  {updateStatus.status === "downloading"
                    ? `正在下载 ${updateStatus.filename || "更新包"}…`
                    : updateStatus.status === "ready"
                      ? `更新包已就绪：${updateStatus.filename}`
                      : updateStatus.error}
                </span>
                <span>
                  {updateStatus.progress}%
                  {updateStatus.speed_bps > 0 && updateStatus.status === "downloading"
                    ? ` · ${fmtBytes(updateStatus.speed_bps)}/s`
                    : ""}
                </span>
              </div>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${Math.max(4, Math.min(100, updateStatus.progress || 0))}%` }} />
              </div>
            </div>
          )}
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
            切换后将通过浏览器重新登录。
          </p>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
            <button
              type="button"
              className={`btn ${profile?.site === "cn" ? "btn-primary" : ""}`}
              style={{ height: 46, justifyContent: "space-between", padding: "0 14px" }}
              disabled={profile?.site === "cn" || switchingSite !== null || reauthBusy}
              onClick={() => void handleSwitchSite("cn")}
            >
              <span>牛来 API</span>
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
              disabled={profile?.site === "global" || switchingSite !== null || reauthBusy}
              onClick={() => void handleSwitchSite("global")}
            >
              <span>CosmicAPI</span>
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
