import { gpuInventoryKey, hardwareOffer } from "./lib/gpuInventory";
import { RemoteDashboard } from "./components/RemoteDashboard";
import { remainingLabel } from "./lib/loadTiming";
import { version as buildVersion } from "../package.json";
import { factoryName, isChinese } from "./lib/brand";
import { rememberSite } from "./lib/browserLogin";
import React, { useCallback, useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api, formatRunMode, getApiBase } from "./lib/api";
import type {
  AppUpdateCheckResult,
  CosmicAccountStatus,
  DownloadTask,
  EngineCustomConfig,
  EngineInfo,
  GateInfo,
  HardwareSnapshot,
  LocalModel,
  NavTab,
  PerformanceMode,
  PerformanceModeId,
  PluginsPayload,
  RuntimeStatus,
  TunnelStatus,
} from "./types";
import {
  CosmicLogo,
  IconCalculator,
  IconChat,
  IconChevronDown,
  IconDiscover,
  IconDownload,
  IconFinetune,
  IconLock,
  IconLogOut,
  IconModels,
  IconMoon,
  IconPlugins,
  IconSettings,
  IconStop,
  IconSun,
  IconTerminal,
  IconVideo,
} from "./components/Icons";
import { LoadModelModal } from "./components/LoadModelModal";
import { AppUpdateDialog } from "./components/AppUpdateDialog";
import { CosmicLoginGate } from "./components/CosmicLoginGate";
import { ChatView } from "./views/ChatView";
import { MediaStudioView, type MediaStudioSubTab } from "./views/MediaStudioView";
import { DeveloperView } from "./views/DeveloperView";
import { ModelsView } from "./views/ModelsView";
import { DiscoverView } from "./views/DiscoverView";
import { CalculatorView } from "./views/CalculatorView";
import { PluginsView } from "./views/PluginsView";
import { FinetuneView } from "./views/FinetuneView";
import { ProfileView } from "./views/ProfileView";

gsap.registerPlugin(useGSAP);
if (typeof window !== "undefined" && window.cosmic?.softwareUi) {
  gsap.ticker.fps(30);
}

export const App: React.FC = () => {
  const shellRef = useRef<HTMLDivElement | null>(null);
  const viewWrapRef = useRef<HTMLDivElement | null>(null);

  const [theme, setTheme] = useState<"light" | "dark">(() => {
    if (typeof window !== "undefined") {
      try {
        const saved = localStorage.getItem("cosmicvllm_theme");
        if (saved === "dark" || saved === "light") return saved;
        if (document.documentElement.dataset.theme === "dark") return "dark";
      } catch {
        /* noop */
      }
    }
    return "light";
  });
  const [navVisible, setNavVisible] = useState(false);
  const menuToggle = useRef<HTMLButtonElement>(null);
  const navigation = useRef<HTMLElement>(null);
  const contentColumn = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!navVisible) return;
    const wide = window.matchMedia("(min-width: 871px)");
    const close = () => setNavVisible(false);
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") close(); };
    const column = contentColumn.current;
    if (column) column.inert = true;
    navigation.current?.querySelector<HTMLButtonElement>(".nav-close")?.focus();
    wide.addEventListener("change", close);
    window.addEventListener("keydown", key);
    return () => {
      if (column) column.inert = false;
      wide.removeEventListener("change", close);
      window.removeEventListener("keydown", key);
      if (!wide.matches) menuToggle.current?.focus({ preventScroll: true });
    };
  }, [navVisible]);
  const [tab, setTab] = useState<NavTab>("chat");
  const [mediaSubTab, setMediaSubTab] = useState<MediaStudioSubTab>("image");
  const openMediaTab = (sub: MediaStudioSubTab) => {
    setMediaSubTab(sub);
    setTab("media");
  };
  const [hardware, setHardware] = useState<HardwareSnapshot | null>(null);
  const [engines, setEngines] = useState<EngineInfo[]>([]);
  const [modes, setModes] = useState<PerformanceMode[]>([]);
  const [activeMode, setActiveMode] = useState<PerformanceModeId>("balanced");
  const [models, setModels] = useState<LocalModel[]>([]);
  const [repairModel, setRepairModel] = useState<LocalModel | null>(null);
  useEffect(() => {
    if (tab !== "discover") setRepairModel(null);
  }, [tab]);
  const [modelDirs, setModelDirs] = useState<string[]>([]);
  const [runtime, setRuntime] = useState<RuntimeStatus | null>(null);
  const [plugins, setPlugins] = useState<PluginsPayload | null>(null);
  const [tunnel, setTunnel] = useState<TunnelStatus | null>(null);
  const [account, setAccount] = useState<CosmicAccountStatus | null>(null);
  const [accountChecked, setAccountChecked] = useState<boolean>(false);
  const [gateInfo, setGateInfo] = useState<GateInfo | null>(null);
  const [downloads, setDownloads] = useState<DownloadTask[]>([]);
  const [loadModalOpen, setLoadModalOpen] = useState(false);
  const [preselectModelId, setPreselectModelId] = useState<string | null>(null);
  const [updateInfo, setUpdateInfo] = useState<AppUpdateCheckResult | null>(null);
  const [updateOpen, setUpdateOpen] = useState(false);

  // Resolve host identity in the same render that grants access. The browser
  // may itself be on an entirely different OS from the connected machine.
  const edition = gateInfo?.edition;
  const hostReady = edition === "macos" || edition === "linux" || edition === "windows";
  const isRemote = Boolean(gateInfo?.is_remote || account?.is_remote);
  const isLoggedIn = Boolean(account?.logged_in);
  const isRemoteUnlocked = !isRemote || Boolean(gateInfo?.remote_unlocked ?? account?.remote_unlocked);
  const canAccessWorkspace = hostReady && isLoggedIn && Boolean(gateInfo?.logged_in) && isRemoteUnlocked && !isRemote;
  // Persist the site confirmed by the local server, including a return from
  // same-tab browser login. Remote viewers never overwrite desktop preferences.
  useEffect(() => {
    const site = account?.account?.site;
    if (canAccessWorkspace && (site === "global" || site === "cn")) rememberSite(site);
  }, [account?.account?.site, canAccessWorkspace]);
  const gateSequence = useRef(0);

  const staticRequest = useRef(0);

  useEffect(() => {
    if (typeof document !== "undefined") {
      document.documentElement.dataset.theme = theme;
      if (window.cosmic?.platform === "win32") {
        document.body.classList.add("platform-win32");
      } else if (window.cosmic?.platform === "darwin") {
        document.body.classList.add("platform-darwin");
      }
    }
    window.cosmic?.setTheme?.(theme);
    try {
      localStorage.setItem("cosmicvllm_theme", theme);
    } catch {
      /* noop */
    }
  }, [theme]);

  const toggleTheme = () => setTheme((t) => (t === "dark" ? "light" : "dark"));

  const workspaceNav: { id: NavTab; label: string; title: string; icon: React.FC<{ size?: number }> }[] = [
    { id: "chat", label: "对话", title: "本地大模型对话", icon: IconChat },
    { id: "media", label: "多模态工坊", title: "图片 · 视频 · 语音 · 数字人", icon: IconVideo },
    { id: "models", label: "模型库", title: "本地模型库", icon: IconModels },
    { id: "discover", label: "模型广场", title: "开源模型广场", icon: IconDiscover },
    { id: "calculator", label: "算力计算器", title: "显存与速度测算", icon: IconCalculator },
  ];

  const systemNav: { id: NavTab; label: string; title: string; icon: React.FC<{ size?: number }> }[] = [
    { id: "developer", label: "API 网关", title: "接口与内网穿透", icon: IconTerminal },
    { id: "finetune", label: "模型微调", title: "本地微调", icon: IconFinetune },
    { id: "plugins", label: "引擎与硬件", title: "引擎、硬件与组件", icon: IconPlugins },
  ];

  // Calm entrance animation
  useGSAP(
    () => {
      if (!canAccessWorkspace || !viewWrapRef.current) return;
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.fromTo(
          viewWrapRef.current,
          { opacity: 0, y: 6 },
          { opacity: 1, y: 0, duration: 0.22, ease: "power2.out", clearProps: "transform,opacity" },
        );
      });
    },
    { scope: shellRef, dependencies: [tab, canAccessWorkspace] },
  );

  const checkAccountGate = useCallback(() => {
    const sequence = ++gateSequence.current;
    Promise.allSettled([api.accountStatus(true), api.gateInfo(undefined, true)]).then(([accRes, gateRes]) => {
      if (sequence !== gateSequence.current) return;
      setAccount(accRes.status === "fulfilled" ? accRes.value : null);
      setGateInfo(gateRes.status === "fulfilled" ? gateRes.value : null);
      setAccountChecked(true);
    });
  }, []);

  const expireRemote = useCallback(() => {
    gateSequence.current++;
    setGateInfo(prev => prev ? { ...prev, remote_unlocked: false } : null);
    setAccount(prev => prev ? { ...prev, remote_unlocked: false } : null);
    checkAccountGate();
  }, [checkAccountGate]);
  useEffect(() => {
    if (!isRemote) return;
    window.addEventListener("cosmic:remote-expired", expireRemote);
    return () => window.removeEventListener("cosmic:remote-expired", expireRemote);
  }, [isRemote, expireRemote]);

  const refreshStatic = useCallback(() => {
    if (!canAccessWorkspace) return;
    const run = ++staticRequest.current;
    const accountRun = gateSequence.current;
    api.engines(edition).then(r => {
      if (run !== staticRequest.current || r.edition !== edition) return;
      setEngines(r.engines);
      setModes(r.modes);
    }).catch(() => {});
    api.library().then(r => {
      if (run !== staticRequest.current) return;
      setModels(r.models);
      setModelDirs(r.model_dirs);
    }).catch(() => {});
    api.plugins(edition).then(r => {
      if (run === staticRequest.current && (!r.edition || r.edition === edition)) setPlugins(r);
    }).catch(() => {});
    api.accountStatus().then(r => {
      if (run === staticRequest.current && accountRun === gateSequence.current) setAccount(r);
    }).catch(() => {});
  }, [edition, canAccessWorkspace]);

  const liveInFlightRef = useRef(false);
  const refreshLive = useCallback(() => {
    if (!canAccessWorkspace || liveInFlightRef.current) return;
    liveInFlightRef.current = true;
    Promise.allSettled([
      api.hardware().then(setHardware),
      api.runtimeStatus().then((r) => {
        setRuntime(r);
        if (r.mode) setActiveMode(r.mode);
      }),
      api.tunnelStatus().then(setTunnel),
      api.downloads().then((r) => setDownloads(r.tasks)),
    ]).finally(() => {
      liveInFlightRef.current = false;
    });
  }, [canAccessWorkspace]);

  const liveBusy = Boolean(
    runtime?.status === "loading" ||
    runtime?.status === "ready" ||
    runtime?.slots?.some((s) => s.status === "loading" || s.status === "ready") ||
    downloads.some((d) => d.status === "downloading" || d.status === "queued"),
  );

  useEffect(() => {
    checkAccountGate();
  }, [checkAccountGate]);

  useEffect(() => {
    if (!canAccessWorkspace) return;
    refreshStatic();
    refreshLive();
    return () => {
      staticRequest.current++;
    };
  }, [canAccessWorkspace, refreshStatic, refreshLive]);

  useEffect(() => {
    if (!canAccessWorkspace) return;
    const pollMs = liveBusy ? 3500 : 7000;
    const tick = () => {
      if (!document.hidden) refreshLive();
    };
    const timer = window.setInterval(tick, pollMs);
    const onVis = () => {
      if (!document.hidden) refreshLive();
    };
    document.addEventListener("visibilitychange", onVis);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVis);
    };
  }, [canAccessWorkspace, liveBusy, refreshLive]);

  // Downloads finish outside the library view. Refresh once per newly
  // completed batch so that a repaired card becomes loadable without restart.
  const previousCompleted = useRef<Set<string> | null>(null);
  useEffect(() => {
    if (!canAccessWorkspace) {
      previousCompleted.current = null;
      return;
    }
    const completed = new Set(downloads.filter(t => t.status === "completed").map(t => t.id));
    const previous = previousCompleted.current;
    previousCompleted.current = completed;
    if (previous && [...completed].some(id => !previous.has(id))) refreshStatic();
  }, [canAccessWorkspace, downloads, refreshStatic]);

  const pluginInventory = edition ? gpuInventoryKey(edition, hardware) : "";
  const priorInventory = useRef("");
  useEffect(() => {
    if (!canAccessWorkspace || !pluginInventory) {
      priorInventory.current = "";
      return;
    }
    if (priorInventory.current && priorInventory.current !== pluginInventory) refreshStatic();
    priorInventory.current = pluginInventory;
  }, [canAccessWorkspace, pluginInventory, refreshStatic]);

  // Silent background check for new Cosmic Factory desktop releases
  useEffect(() => {
    if (!canAccessWorkspace || updateOpen) return;
    let cancelled = false;
    const t = window.setTimeout(() => {
      api.appUpdateCheck(edition).then((res) => {
        if (!cancelled) setUpdateInfo(res);
      }).catch(() => {});
    }, 3200);
    return () => { cancelled = true; window.clearTimeout(t); };
  }, [canAccessWorkspace, edition, updateOpen]);

  // Sync live model + tunnel status to OS system tray tooltip & menu
  useEffect(() => {
    window.cosmic?.updateTrayStatus?.({
      modelName: runtime?.model?.name || "",
      status: runtime?.status || "idle",
      tunnelConnected: Boolean(tunnel?.connected),
    });
  }, [runtime?.model?.name, runtime?.status, tunnel?.connected]);

  // Handle native OS tray navigation & preference toggles
  useEffect(() => {
    const offNav = window.cosmic?.onNavigate?.((payload) => {
      if (payload?.tab === "profile") {
        if (payload.action === "check-update") setUpdateOpen(true);
        else setTab("profile");
      }
    });
    const offPrefs = window.cosmic?.onPrefsChanged?.((prefs) => {
      api.patchConfig({
        close_to_tray: prefs.closeToTray,
        auto_start: prefs.autoStart,
      }).catch(() => {});
    });
    return () => {
      offNav?.();
      offPrefs?.();
    };
  }, []);

  const anyLoading = runtime?.status === "loading" || runtime?.slots?.some(s => s.status === "loading");
  useEffect(() => {
    if (!canAccessWorkspace || !anyLoading) return;
    let pending = false;
    let stopped = false;
    const fast = window.setInterval(() => {
      if (pending) return;
      pending = true;
      api.runtimeStatus().then((r) => {
        if (stopped) return;
        setRuntime(r);
        if (r.status === "ready" && !r.slots?.some(s => s.status === "loading")) {
          refreshStatic();
          refreshLive();
        }
      }).catch(() => {}).finally(() => { pending = false; });
    }, 800);
    return () => { stopped = true; window.clearInterval(fast); };
  }, [canAccessWorkspace, anyLoading, runtime?.slot_id, refreshStatic, refreshLive]);

  const handleLogout = async () => {
    try {
      if (isRemote) {
        await api.accountRemoteLock();
      } else {
        await api.accountLogout();
      }
    } catch {
      /* noop */
    }
    checkAccountGate();
  };

  const handleOpenLoadModal = (modelId?: string) => {
    setPreselectModelId(modelId ?? runtime?.model?.id ?? models[0]?.id ?? null);
    setLoadModalOpen(true);
  };

  const handleLoadModel = async (opts: {
    model_id: string;
    mode: PerformanceModeId;
    engine?: string;
    context_length: number;
    kv_cache: string;
    speculative: boolean;
    engine_config?: EngineCustomConfig;
    keep_existing?: boolean;
    gpu_ids?: string;
  }) => {
    setActiveMode(opts.mode);
    const next = await api.loadModel(opts);
    setRuntime(next);
    refreshLive();
    refreshStatic();
  };

  const handleEject = async (slotId?: string) => {
    const cleanSlotId = typeof slotId === "string" && slotId.trim() ? slotId.trim() : undefined;
    const next = await api.ejectModel(cleanSlotId);
    setRuntime(next);
    refreshLive();
  };

  const handleSetPrimarySlot = async (slotId: string) => {
    const next = await api.setPrimarySlot(slotId);
    setRuntime(next);
    refreshLive();
  };

  const primaryGpu = hardware?.gpus?.[0];
  const cpuPct = Math.max(0, Math.min(100, Math.round(hardware?.cpu_usage_pct ?? 0)));
  const vramPct = hardware && (hardware.total_vram_gib ?? 0) > 0
    ? Math.max(0, Math.min(100, Math.round(((hardware.used_vram_gib ?? 0) / hardware.total_vram_gib) * 100)))
    : 0;
  const ramPct = hardware?.ram ? Math.max(0, Math.min(100, Math.round(hardware.ram.used_pct ?? 0))) : 0;
  const activeDownloadsCount = new Set(
    downloads
      .filter((d) => ["queued", "downloading", "verifying"].includes(d.status))
      .map((d) => `${d.source || "hub"}::${d.repo_id || d.id}`),
  ).size;
  const recommendedPlugin = edition && hardwareOffer(edition, hardware, plugins?.addons);
  const pendingComponentsCount = plugins?.pending_required_count || 0;
  const runtimeModeLabel = formatRunMode(runtime?.mode);
  const isModelLoaded = runtime?.status === "ready" && Boolean(runtime.model);
  const accountDisplayName = account?.account?.display_name || account?.account?.username || "Cosmic 用户";
  const accountInitial = (accountDisplayName.trim()[0] || "C").toUpperCase();
  const accountAvatarUrl = account?.account?.avatar_url
    ? account.account.avatar_url.startsWith("http")
      ? account.account.avatar_url
      : `${getApiBase()}${account.account.avatar_url}`
    : "";

  if (!accountChecked) {
    return <div className="signin-screen" role="status" aria-label={isChinese ? "正在连接" : "Connecting"}><CosmicLogo size={80} /></div>;
  }

  if (!edition || !hostReady || !account || (isLoggedIn && !gateInfo?.logged_in)) {
    return <main className="signin-screen">
      <div role="alert" style={{ display: "grid", justifyItems: "center", gap: 16 }}>
        <CosmicLogo size={80} />
        <span>{isChinese ? "未能确认主机信息或登录状态。" : "Could not confirm the host or sign-in status."}</span>
        <button type="button" className="btn btn-primary" onClick={() => {
          setAccountChecked(false);
          checkAccountGate();
        }}>{isChinese ? "重新连接" : "Reconnect"}</button>
      </div>
    </main>;
  }

  if (isRemote && isLoggedIn && isRemoteUnlocked) {
    return <RemoteDashboard onExpired={expireRemote} />;
  }

  // The tray can check for a login fix before sign-in, on the host only.
  const updateDialog = !isRemote && updateOpen
    ? <AppUpdateDialog edition={edition} onInfo={setUpdateInfo} onClose={() => setUpdateOpen(false)} />
    : null;
  if (!canAccessWorkspace) {
    return <>
      <CosmicLoginGate gateInfo={gateInfo} onAuthenticated={checkAccountGate} />
      {updateDialog}
    </>;
  }

  return (
    <div ref={shellRef} className="app-shell">
      {/* Claude × Apple Tahoe Floating Frosted Left Sidebar */}
      {navVisible && <button type="button" className="nav-backdrop" tabIndex={-1} aria-label="收起导航" onClick={() => setNavVisible(false)} />}
      <aside ref={navigation} id="factory-navigation" className={"app-sidebar scroll-area" + (navVisible ? " nav-visible" : "")}
        onClick={event => { if (navVisible && (event.target as Element).closest("button")) setNavVisible(false); }}
        aria-label="主导航栏">
        <button type="button" className="nav-close icon-btn" aria-label="关闭导航" onClick={() => setNavVisible(false)}>×</button>
        <div className="sidebar-brand">
          <button
            type="button"
            className="sidebar-brand-btn"
            onClick={() => setTab("chat")}
            title={`${factoryName} v${buildVersion} · ${edition === "macos" ? "macOS" : edition === "linux" ? "Linux" : "Windows"}`}
          >
            <CosmicLogo size={26} />
            <span className="sidebar-wordmark">{factoryName}</span>
          </button>
          <span className="brand-version">{buildVersion}</span>
        </div>

        <div className="sidebar-group-label">工作台</div>
        <nav className="sidebar-nav-list" aria-label="工作台导航">
          {workspaceNav.map((item) => {
            const Icon = item.icon;
            const isActive = tab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                className={`sidebar-nav-item ${isActive ? "active" : ""}`}
                onClick={() => setTab(item.id)}
                title={item.title}
                aria-current={isActive ? "page" : undefined}
              >
                <Icon size={15} />
                <span className="sidebar-nav-label">{item.label}</span>
                {item.id === "models" && models.length > 0 && (
                  <span className="dock-badge">{models.length}</span>
                )}
                {item.id === "discover" && activeDownloadsCount > 0 && (
                  <span className="dock-badge accent">{activeDownloadsCount}</span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-group-label" style={{ marginTop: 6 }}>系统</div>
        <nav className="sidebar-nav-list" aria-label="系统导航">
          {systemNav.map((item) => {
            const Icon = item.icon;
            const isActive = tab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                className={`sidebar-nav-item ${isActive ? "active" : ""}`}
                onClick={() => setTab(item.id)}
                title={item.title}
                aria-current={isActive ? "page" : undefined}
              >
                <Icon size={15} />
                <span className="sidebar-nav-label">{item.label}</span>
                {item.id === "developer" && tunnel?.connected && (
                  <span className="dock-live-dot" title="内网穿透在线" />
                )}
                {item.id === "plugins" && !pendingComponentsCount && recommendedPlugin?.recommendation === "recommended" && (
                  <span className="dock-badge accent" title={recommendedPlugin.name}>推荐</span>
                )}
                {item.id === "plugins" && pendingComponentsCount > 0 && (
                  <span className="dock-badge danger" title={`有 ${pendingComponentsCount} 项必装基础组件尚未安装`}>
                    {pendingComponentsCount}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-spacer" />

        <div className="sidebar-footer">
          <button
            type="button"
            className={`sidebar-account ${tab === "profile" ? "active" : ""}`}
            onClick={() => setTab("profile")}
            title="账号与偏好"
            aria-current={tab === "profile" ? "page" : undefined}
          >
            <span className="sidebar-avatar">
              {accountAvatarUrl ? (
                <img src={accountAvatarUrl} alt={accountDisplayName} />
              ) : (
                accountInitial
              )}
            </span>
            <span className="sidebar-account-meta">
              <div className="sidebar-account-name">{accountDisplayName}</div>
              <div className="sidebar-account-sub">
                {account?.account?.site === "cn" ? "中国站" : "国际站"}
              </div>
            </span>
            <IconSettings size={14} />
          </button>
        </div>
      </aside>

      {/* Main Column: Whisper-Quiet Topbar + Airy Workspace + Slim Telemetry Bar */}
      <div className="main-col" ref={contentColumn}>
        <header className="topbar">
          <button ref={menuToggle} className="nav-trigger icon-btn" type="button"
            aria-controls="factory-navigation" aria-expanded={navVisible} aria-label="打开导航" onClick={() => setNavVisible(true)}>
            <svg width="21" height="21" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path d="M4 6h16M4 12h16M4 18h11" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round"/>
            </svg>
          </button>
          <div className="topbar-pill-cluster no-drag">
            <button
              type="button"
              className="model-pill"
              onClick={() => handleOpenLoadModal()}
              title={
                isModelLoaded
                  ? `${runtime.model?.name || ""}（${runtimeModeLabel}）· 点击切换`
                  : runtime?.status === "loading"
                    ? [remainingLabel(runtime), runtime.load_stage].filter(Boolean).join(" · ")
                    : "选择并加载本地模型"
              }
            >
              <span className={`status-dot ${runtime?.status || "idle"}`} />
              <span className="model-pill-name">
                {isModelLoaded && runtime?.model
                  ? runtime.model.name
                  : runtime?.status === "loading"
                    ? remainingLabel(runtime, true)
                    : "选择模型"}
              </span>
              {(runtime?.slots?.length || 0) > 1 && (
                <span className="dock-badge accent" title={`当前共 ${runtime?.slots?.length} 个模型并发在线`}>
                  {runtime?.slots?.length} 并发
                </span>
              )}
              {runtime?.status === "loading" && (
                <span
                  style={{
                    width: 34,
                    height: 4,
                    borderRadius: 99,
                    background: "var(--line-strong)",
                    overflow: "hidden",
                    display: "inline-block",
                    flexShrink: 0,
                  }}
                >
                  <span
                    style={{
                      display: "block",
                      height: "100%",
                      width: `${Math.max(8, Math.min(100, runtime.load_progress_pct ?? 10))}%`,
                      background: "var(--accent)",
                      transition: "width 0.35s ease",
                    }}
                  />
                </span>
              )}
              <IconChevronDown size={13} />
            </button>

            {isModelLoaded && (
              <button
                type="button"
                className="btn btn-danger btn-sm"
                style={{ minHeight: 30, padding: "0 10px" }}
                onClick={() => void handleEject()}
                title="卸载模型释放显存"
              >
                <IconStop size={10} />
                卸载
              </button>
            )}

            {(updateInfo?.has_update || updateInfo?.manual_update) && (
              <button
                type="button"
                className="topbar-update-pill"
                onClick={() => setUpdateOpen(true)}
                title="查看软件更新"
              >
                <IconDownload size={12} />
                <span>{updateInfo.has_update ? `新版 v${updateInfo.latest_version}` : `手动下载 v${updateInfo.manual_update?.version}`}</span>
              </button>
            )}

            <button
              type="button"
              className="icon-btn"
              onClick={toggleTheme}
              title={theme === "dark" ? "切换浅色" : "切换深色"}
              aria-label="切换外观主题"
            >
              {theme === "dark" ? <IconSun size={15} /> : <IconMoon size={15} />}
            </button>

            {account?.logged_in && (
              <button
                type="button"
                className="icon-btn"
                onClick={handleLogout}
                title={isRemote ? "锁定控制台" : "退出账号"}
                aria-label={isRemote ? "锁定控制台" : "退出登录"}
              >
                {isRemote ? <IconLock size={14} /> : <IconLogOut size={14} />}
              </button>
            )}
          </div>
        </header>

        <main className="workspace">
          <div ref={viewWrapRef} style={{ width: "100%", height: "100%", minHeight: 0 }}>
            {tab === "chat" && (
              <ChatView
                runtime={runtime}
                activeMode={activeMode}
                onStarted={(status, mode) => { setActiveMode(mode); setRuntime(status); refreshLive(); }}
                edition={edition}
                apiKey={tunnel?.api_key || ""}
                onOpenLoadModal={() => handleOpenLoadModal()}
                onEject={handleEject}
                onNavigate={(t) => setTab(t)}
              />
            )}
            {tab === "media" && (
              <MediaStudioView
                edition={edition}
                tunnel={tunnel}
                initialSubTab={mediaSubTab}
                onNavigateDeveloper={() => setTab("developer")}
              />
            )}
            {tab === "developer" && (
              <DeveloperView
                runtime={runtime}
                plugins={plugins}
                tunnel={tunnel}
                account={account}
                models={models}
                onOpenLoadModal={() => handleOpenLoadModal()}
                onEject={handleEject}
                onSetPrimary={handleSetPrimarySlot}
                onRefreshAll={() => {
                  checkAccountGate();
                  refreshLive();
                  refreshStatic();
                }}
              />
            )}
            {tab === "models" && (
              <ModelsView
                edition={edition}
                models={models}
                modelDirs={modelDirs}
                hardware={hardware}
                runtime={runtime}
                downloads={downloads}
                onRefresh={refreshStatic}
                onRefreshDownloads={() => {
                  refreshLive();
                  refreshStatic();
                }}
                onLoadModelClick={(id) => handleOpenLoadModal(id)}
                onEject={handleEject}
                onOpenMediaTab={openMediaTab}
                onNavigateDiscover={(model) => {
                  setRepairModel(model ?? null);
                  setTab("discover");
                }}
              />
            )}
            {tab === "discover" && (
              <DiscoverView
                repairModel={repairModel}
                edition={edition}
                downloads={downloads}
                onOpenMediaTab={openMediaTab}
                onRefreshDownloads={() => {
                  refreshLive();
                  refreshStatic();
                }}
              />
            )}
            {tab === "calculator" && (
              <CalculatorView
                hardware={hardware}
                edition={edition}
                onRefreshDownloads={() => {
                  refreshLive();
                  refreshStatic();
                }}
                onNavigateToDiscover={() => setTab("discover")}
              />
            )}
            {tab === "plugins" && (
              <PluginsView
                hardware={hardware}
                engines={engines}
                plugins={plugins}
                runtime={runtime}
                edition={edition}
                onOpenFinetune={() => setTab("finetune")}
                onOpenMediaTab={openMediaTab}
                onRefresh={() => {
                  refreshStatic();
                  refreshLive();
                }}
              />
            )}
            {tab === "finetune" && (
              <FinetuneView
                edition={edition}
                runtime={runtime}
                models={models}
                onEject={handleEject}
                onRefreshLibrary={refreshStatic}
              />
            )}
            {tab === "profile" && (
              <ProfileView
                edition={edition}
                isRemote={isRemote}
                theme={theme}
                initialUpdateInfo={updateInfo}
                onCheckUpdate={() => setUpdateOpen(true)}
                onToggleTheme={toggleTheme}
                onRefreshAll={() => {
                  checkAccountGate();
                  refreshLive();
                  refreshStatic();
                }}
                onLogout={handleLogout}
                onNavigate={(t) => setTab(t)}
              />
            )}
          </div>
        </main>

        <footer className="statusbar">
          <div className="status-group">
            {hardware && (
              <span className="mini-meter" title="CPU 实时占用">
                CPU {cpuPct}%
                <span className="mini-bar">
                  <div style={{ width: `${cpuPct}%` }} />
                </span>
              </span>
            )}
            {primaryGpu ? (
              hardware?.is_apple_silicon || primaryGpu.unified_memory ? (
                <>
                  <span style={{ color: "var(--ink)", fontWeight: 600 }}>{primaryGpu.name}</span>
                  <span className="mini-meter" title="Apple 统一内存实时占用">
                    统一内存 {hardware?.ram ? `${(hardware.ram.used_gib ?? 0).toFixed(1)}/${(hardware.ram.total_gib ?? 0).toFixed(0)}G` : "—"}
                    <span className="mini-bar">
                      <div style={{ width: `${ramPct}%` }} />
                    </span>
                  </span>
                </>
              ) : (
                <>
                  <span style={{ color: "var(--ink)", fontWeight: 600 }}>{hardware && hardware.gpus.length > 1 ? hardware.gpus.length + " 张 GPU" : primaryGpu.name}</span>
                  <span className="mini-meter" title="显存占用">
                    VRAM {(hardware?.used_vram_gib ?? 0).toFixed(1)}/{(hardware?.total_vram_gib ?? 0).toFixed(0)}G
                    <span className="mini-bar">
                      <div style={{ width: `${vramPct}%` }} />
                    </span>
                  </span>
                  {hardware?.gpus.map(g => <span key={g.index} title={g.name}>GPU {g.index} · {g.utilization_pct ?? 0}% · {(g.temperature_c ?? 0) > 0 ? g.temperature_c + "°C" : "—"}{g.thermal_slowdown === true && " · 温度降频"}</span>)}
                </>
              )
            ) : (
              <span>{hardware?.cpu_model ? `CPU ${hardware.cpu_model}` : "硬件遥测…"}</span>
            )}
            {hardware && !(hardware.is_apple_silicon || primaryGpu?.unified_memory) && (
              <span className="mini-meter" title="系统内存占用">
                RAM {(hardware.ram?.used_gib ?? 0).toFixed(1)}/{(hardware.ram?.total_gib ?? 0).toFixed(0)}G
                <span className="mini-bar">
                  <div style={{ width: `${ramPct}%` }} />
                </span>
              </span>
            )}
          </div>

          <div className="status-group status-group-right">
            {isModelLoaded && runtime?.engine_id && (
              <span className="status-chip">{runtimeModeLabel}</span>
            )}
            {hardware?.driver_version && (
              <span className="status-chip">
                {hardware.is_apple_silicon || edition === "macos"
                  ? hardware.driver_version
                  : `CUDA ${hardware.cuda_version || "12"}`}
              </span>
            )}
            {tunnel?.connected && (
              <button
                type="button"
                className="status-chip ok"
                style={{ cursor: "pointer" }}
                onClick={() => setTab("developer")}
              >
                穿透在线
              </button>
            )}
            <span className="status-chip brand">
              {edition === "macos" ? "macOS" : edition === "linux" ? "Linux" : "Windows"}
            </span>
          </div>
        </footer>
      </div>

      {updateDialog}
      <LoadModelModal
        open={loadModalOpen}
        onClose={() => setLoadModalOpen(false)}
        models={models}
        engines={engines}
        runtime={runtime}
        hardware={hardware}
        edition={edition}
        initialModelId={preselectModelId}
        onLoad={handleLoadModel}
        onEject={handleEject}
        onSetPrimary={handleSetPrimarySlot}
      />
    </div>
  );
};
