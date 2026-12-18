import { remainingLabel } from "./lib/loadTiming";
import { version as buildVersion } from "../package.json";
import { factoryName } from "./lib/brand";
import React, { useCallback, useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api, formatEngineLabel, getApiBase } from "./lib/api";
import type {
  AppEdition,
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

function initialEditionFromUrl(): AppEdition {
  if (typeof window !== "undefined") {
    const p = new URLSearchParams(window.location.search).get("edition")?.toLowerCase();
    if (p === "linux" || p === "windows" || p === "macos") return p;
    if (window.cosmic?.platform === "darwin") return "macos";
    if (window.cosmic?.platform === "linux") return "linux";
  }
  return "windows";
}

export const App: React.FC = () => {
  const shellRef = useRef<HTMLDivElement | null>(null);
  const viewWrapRef = useRef<HTMLDivElement | null>(null);

  const [edition, setEdition] = useState<AppEdition>(initialEditionFromUrl);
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
  const [updateCheckNonce, setUpdateCheckNonce] = useState<number>(0);

  const isRemote = Boolean(gateInfo?.is_remote || account?.is_remote);
  const isLoggedIn = Boolean(account?.logged_in);
  const isRemoteUnlocked = !isRemote || Boolean(gateInfo?.remote_unlocked ?? account?.remote_unlocked);
  const canAccessWorkspace = isLoggedIn && isRemoteUnlocked;

  useEffect(() => {
    const queryEd = typeof window !== "undefined" ? new URLSearchParams(window.location.search).get("edition")?.toLowerCase() : null;
    if (!queryEd && gateInfo?.edition && (gateInfo.edition === "windows" || gateInfo.edition === "linux" || gateInfo.edition === "macos")) {
      setEdition(gateInfo.edition);
    }
  }, [gateInfo?.edition]);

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
    Promise.allSettled([api.accountStatus(true), api.gateInfo()]).then(([accRes, gateRes]) => {
      if (accRes.status === "fulfilled") setAccount(accRes.value);
      if (gateRes.status === "fulfilled") setGateInfo(gateRes.value);
      setAccountChecked(true);
    });
  }, []);

  const refreshStatic = useCallback(() => {
    if (!canAccessWorkspace) return;
    api.engines(edition).then((r) => {
      setEngines(r.engines);
      setModes(r.modes);
    }).catch(() => {});
    api.library().then((r) => {
      setModels(r.models);
      setModelDirs(r.model_dirs);
    }).catch(() => {});
    api.plugins(edition).then(setPlugins).catch(() => {});
    api.accountStatus().then(setAccount).catch(() => {});
  }, [edition, canAccessWorkspace]);

  const refreshLive = useCallback(() => {
    if (!canAccessWorkspace) return;
    api.hardware().then(setHardware).catch(() => {});
    api.runtimeStatus().then((r) => {
      setRuntime(r);
      if (r.mode) setActiveMode(r.mode);
    }).catch(() => {});
    api.tunnelStatus().then(setTunnel).catch(() => {});
    api.downloads().then((r) => setDownloads(r.tasks)).catch(() => {});
  }, [canAccessWorkspace]);

  useEffect(() => {
    checkAccountGate();
  }, [checkAccountGate]);

  useEffect(() => {
    if (!canAccessWorkspace) return;
    refreshStatic();
    refreshLive();
    const timer = window.setInterval(refreshLive, 3500);
    return () => window.clearInterval(timer);
  }, [canAccessWorkspace, refreshStatic, refreshLive]);

  // Silent background check for new Cosmic Factory desktop releases
  useEffect(() => {
    if (!canAccessWorkspace) return;
    const t = window.setTimeout(() => {
      api.appUpdateCheck(edition).then((res) => {
        setUpdateInfo(res);
      }).catch(() => {});
    }, 3200);
    return () => window.clearTimeout(t);
  }, [canAccessWorkspace, edition]);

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
        setTab("profile");
        if (payload.action === "check-update") {
          setUpdateCheckNonce((n) => n + 1);
        }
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
  const vramPct = hardware && hardware.total_vram_gib > 0
    ? Math.round((hardware.used_vram_gib / hardware.total_vram_gib) * 100)
    : 0;
  const ramPct = hardware ? Math.round(hardware.ram.used_pct) : 0;
  const activeDownloadsCount = new Set(
    downloads
      .filter((d) => ["queued", "downloading", "verifying"].includes(d.status))
      .map((d) => `${d.source || "hub"}::${d.repo_id || d.id}`),
  ).size;
  const pendingComponentsCount = plugins?.pending_required_count || 0;
  const runtimeModeLabel = runtime?.engine_label || formatEngineLabel(runtime?.engine_id, edition);
  const isModelLoaded = runtime?.status === "ready" && Boolean(runtime.model);
  const accountDisplayName = account?.account?.display_name || account?.account?.username || "Cosmic 用户";
  const accountInitial = (accountDisplayName.trim()[0] || "C").toUpperCase();
  const accountAvatarUrl = account?.account?.avatar_url
    ? account.account.avatar_url.startsWith("http")
      ? account.account.avatar_url
      : `${getApiBase()}${account.account.avatar_url}`
    : "";

  if (!accountChecked) {
    return <div className="signin-screen" role="status" aria-label="正在连接"><CosmicLogo size={80} /></div>;
  }

  if (!canAccessWorkspace) {
    return (
      <CosmicLoginGate
        gateInfo={gateInfo}
        onAuthenticated={checkAccountGate}
      />
    );
  }

  return (
    <div ref={shellRef} className="app-shell">
      {/* Claude × Apple Tahoe Floating Frosted Left Sidebar */}
      <aside className="app-sidebar scroll-area" aria-label="主导航栏">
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
          <span className="brand-version">4.1</span>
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
      <div className="main-col">
        <header className="topbar">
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

            {updateInfo?.has_update && (
              <button
                type="button"
                className="topbar-update-pill"
                onClick={() => setTab("profile")}
                title={`发现新版本 v${updateInfo.latest_version}，点击前往一键更新`}
              >
                <IconDownload size={12} />
                <span>新版 v{updateInfo.latest_version}</span>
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
                onRefresh={refreshStatic}
                onLoadModelClick={(id) => handleOpenLoadModal(id)}
                onEject={handleEject}
                onOpenMediaTab={openMediaTab}
                onNavigateDiscover={() => setTab("discover")}
              />
            )}
            {tab === "discover" && (
              <DiscoverView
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
                autoCheckUpdateNonce={updateCheckNonce}
                onUpdateInfoChange={setUpdateInfo}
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
                    统一内存 {hardware ? `${hardware.ram.used_gib.toFixed(1)}/${hardware.ram.total_gib.toFixed(0)}G` : "—"}
                    <span className="mini-bar">
                      <div style={{ width: `${ramPct}%` }} />
                    </span>
                  </span>
                </>
              ) : (
                <>
                  <span style={{ color: "var(--ink)", fontWeight: 600 }}>{hardware && hardware.gpus.length > 1 ? hardware.gpus.length + " 张 GPU" : primaryGpu.name}</span>
                  <span className="mini-meter" title="显存占用">
                    VRAM {hardware?.used_vram_gib.toFixed(1)}/{hardware?.total_vram_gib.toFixed(0)}G
                    <span className="mini-bar">
                      <div style={{ width: `${vramPct}%` }} />
                    </span>
                  </span>
                  {hardware?.gpus.map(g => <span key={g.index} title={g.name}>GPU {g.index} · {g.utilization_pct}% · {g.temperature_c}°C</span>)}
                </>
              )
            ) : (
              <span>{hardware?.cpu_model ? `CPU ${hardware.cpu_model}` : "硬件遥测…"}</span>
            )}
            {hardware && !(hardware.is_apple_silicon || primaryGpu?.unified_memory) && (
              <span className="mini-meter" title="系统内存占用">
                RAM {hardware.ram.used_gib.toFixed(1)}/{hardware.ram.total_gib.toFixed(0)}G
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
