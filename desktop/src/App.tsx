import React, { useCallback, useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api, formatEngineLabel, getApiBase } from "./lib/api";
import type {
  AppEdition,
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
  IconFinetune,
  IconLock,
  IconLogOut,
  IconModels,
  IconMoon,
  IconPlugins,
  IconPlus,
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
    { id: "chat", label: "对话", title: "本地大模型对话工作台", icon: IconChat },
    { id: "media", label: "多模态工坊", title: "口播数字人 · 视频生成 · 语音合成与克隆本地部署", icon: IconVideo },
    { id: "models", label: "模型库", title: "已下载的本地模型库", icon: IconModels },
    { id: "discover", label: "模型广场", title: "ModelScope · GitHub · HuggingFace 模型广场", icon: IconDiscover },
    { id: "calculator", label: "算力计算器", title: "显存占用、Tokens 速度与并发测算", icon: IconCalculator },
  ];

  const systemNav: { id: NavTab; label: string; title: string; icon: React.FC<{ size?: number }> }[] = [
    { id: "developer", label: "API 网关", title: "OpenAI 兼容接口 · 内网穿透 · Cosmic Bots 一键接入", icon: IconTerminal },
    { id: "finetune", label: "模型微调", title: "Cosmic 模型微调工坊", icon: IconFinetune },
    { id: "plugins", label: "引擎与组件", title: "推理引擎 · 运行环境 · 硬件速度基准矩阵", icon: IconPlugins },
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
    Promise.allSettled([api.accountStatus(), api.gateInfo()]).then(([accRes, gateRes]) => {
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

  // Fast 800ms runtime progress polling while a model is loading
  useEffect(() => {
    if (!canAccessWorkspace || runtime?.status !== "loading") return;
    const fast = window.setInterval(() => {
      api.runtimeStatus().then((r) => {
        setRuntime(r);
        if (r.status === "ready") {
          refreshStatic();
          refreshLive();
        }
      }).catch(() => {});
    }, 800);
    return () => window.clearInterval(fast);
  }, [canAccessWorkspace, runtime?.status, refreshStatic, refreshLive]);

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
  }) => {
    setActiveMode(opts.mode);
    const next = await api.loadModel(opts);
    setRuntime(next);
    refreshLive();
    refreshStatic();
  };

  const handleEject = async () => {
    const next = await api.ejectModel();
    setRuntime(next);
    refreshLive();
  };

  const primaryGpu = hardware?.gpus?.[0];
  const vramPct = primaryGpu && primaryGpu.vram_total_mib > 0
    ? Math.round((primaryGpu.vram_used_mib / primaryGpu.vram_total_mib) * 100)
    : 0;
  const ramPct = hardware ? Math.round(hardware.ram.used_pct) : 0;
  const activeDownloadsCount = downloads.filter((d) => ["queued", "downloading", "verifying"].includes(d.status)).length;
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

  const currentTabTitle: Record<NavTab, string> = {
    chat: "对话工作台",
    media: "多模态工坊",
    models: "本地模型库",
    discover: "模型广场",
    calculator: "算力计算器",
    developer: "API 网关与穿透",
    finetune: "模型微调",
    plugins: "引擎与组件",
    profile: "账号与偏好设置",
  };

  if (!accountChecked) {
    return (
      <div
        style={{
          width: "100dvw",
          height: "100dvh",
          display: "grid",
          placeItems: "center",
          background: "var(--bg-canvas)",
        }}
      >
        <div className="glass-card" style={{ display: "flex", alignItems: "center", gap: 12, padding: "16px 24px" }}>
          <CosmicLogo size={32} />
          <span style={{ fontWeight: 500, fontSize: 13.5, color: "var(--ink)" }}>正在连接 Cosmic 账号…</span>
        </div>
      </div>
    );
  }

  if (!canAccessWorkspace) {
    return (
      <CosmicLoginGate
        edition={edition}
        gateInfo={gateInfo}
        theme={theme}
        onToggleTheme={toggleTheme}
        onAuthenticated={checkAccountGate}
      />
    );
  }

  return (
    <div ref={shellRef} className="app-shell">
      {/* Claude-Style Warm Sand Grouped Sidebar */}
      <aside className="app-sidebar scroll-area" aria-label="主导航栏">
        <div className="sidebar-brand">
          <button
            type="button"
            className="sidebar-brand-btn"
            onClick={() => setTab("chat")}
            title={`Cosmic vLLM v3.1.0 · ${edition === "macos" ? "macOS Apple Silicon" : edition === "linux" ? "Linux" : "Windows"}`}
          >
            <CosmicLogo size={28} />
            <span className="sidebar-wordmark">Cosmic vLLM</span>
          </button>
          <span className="brand-version">2.9</span>
        </div>

        <button
          type="button"
          className="sidebar-new-btn"
          onClick={() => {
            setTab("chat");
            if (!isModelLoaded && runtime?.status !== "loading") {
              handleOpenLoadModal();
            }
          }}
        >
          <IconPlus size={15} />
          <span>{isModelLoaded ? "新建对话" : "加载本地模型"}</span>
        </button>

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
                <Icon size={16} />
                <span className="sidebar-nav-label">{item.label}</span>
                {item.id === "models" && models.length > 0 && (
                  <span className="sidebar-badge">{models.length}</span>
                )}
                {item.id === "discover" && activeDownloadsCount > 0 && (
                  <span className="sidebar-badge accent">{activeDownloadsCount}</span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-group-label" style={{ marginTop: 10 }}>
          系统与开发
        </div>
        <nav className="sidebar-nav-list" aria-label="系统与开发导航">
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
                <Icon size={16} />
                <span className="sidebar-nav-label">{item.label}</span>
                {item.id === "developer" && tunnel?.connected && (
                  <span className="sidebar-dot" title="内网穿透在线" />
                )}
                {item.id === "plugins" && pendingComponentsCount > 0 && (
                  <span className="sidebar-badge danger" title={`有 ${pendingComponentsCount} 项必装基础组件尚未安装`}>
                    {pendingComponentsCount}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-spacer" />

        {/* Bottom Account & Settings Card */}
        <div className="sidebar-footer">
          <button
            type="button"
            className={`sidebar-account ${tab === "profile" ? "active" : ""}`}
            onClick={() => setTab("profile")}
            title="账号中心与偏好设置"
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
                {account?.account?.site === "cn" ? "中国站" : "国际站"} · 个人与设置
              </div>
            </span>
            <IconSettings size={15} />
          </button>
        </div>
      </aside>

      {/* Main Content Column */}
      <div className="main-col">
        <header className="topbar">
          <div className="brand-group">
            <span style={{ fontSize: 13.5, fontWeight: 600, color: "var(--ink)" }}>{currentTabTitle[tab]}</span>
            <span className="tag" style={{ height: 21, fontSize: 11 }}>
              {edition === "macos" ? "macOS" : edition === "linux" ? "Linux" : "Windows"}
            </span>
          </div>

          <div className="top-center">
            <button
              type="button"
              className="model-pill"
              onClick={() => handleOpenLoadModal()}
              title={
                isModelLoaded
                  ? "模型运行中，点击查看配置或卸载切换"
                  : runtime?.status === "loading"
                    ? runtime.load_stage || "正在加载模型…"
                    : "选择要加载的本地模型与推理模式"
              }
            >
              <span className={`status-dot ${runtime?.status || "idle"}`} />
              <span className="model-pill-name">
                {isModelLoaded && runtime?.model
                  ? runtime.model.name
                  : runtime?.status === "loading"
                    ? `加载中 ${runtime.load_progress_pct ?? 8}% · ${runtime.model?.name || "…"}`
                    : "选择本地模型"}
              </span>
              {runtime?.status === "loading" && (
                <span
                  style={{
                    width: 48,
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
                      width: `${Math.max(6, Math.min(100, runtime.load_progress_pct ?? 10))}%`,
                      background: "var(--accent)",
                      transition: "width 0.35s ease",
                    }}
                  />
                </span>
              )}
              {isModelLoaded && runtime?.engine_id && (
                <span className="tag cyan" style={{ height: 21, fontSize: 11 }}>
                  <IconLock size={10} />
                  {runtimeModeLabel}
                </span>
              )}
              <IconChevronDown size={14} />
            </button>

            {isModelLoaded && (
              <button
                type="button"
                className="btn btn-danger btn-sm"
                onClick={handleEject}
                title="卸载模型以释放显存并解锁引擎切换"
              >
                <IconStop size={11} />
                卸载
              </button>
            )}
          </div>

          <div className="top-right">
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setTab("developer")}
              style={{
                borderColor: tunnel?.connected ? "rgba(63, 115, 84, 0.3)" : undefined,
                color: tunnel?.connected ? "var(--ok)" : "var(--ink-secondary)",
              }}
              title="查看 API 网关与内网穿透状态"
            >
              <span className={`status-dot ${tunnel?.connected ? "ready" : "idle"}`} style={{ width: 6, height: 6 }} />
              {tunnel?.connected ? "穿透在线" : "内网穿透"}
            </button>

            <button
              type="button"
              className="icon-btn"
              onClick={toggleTheme}
              title={theme === "dark" ? "切换至暖白浅色主题" : "切换至暖炭深色主题"}
              aria-label="切换外观主题"
            >
              {theme === "dark" ? <IconSun size={16} /> : <IconMoon size={16} />}
            </button>

            {account?.logged_in && (
              <button
                type="button"
                className="icon-btn"
                onClick={handleLogout}
                title={isRemote ? "锁定当前远程控制台" : "退出当前账号"}
                aria-label={isRemote ? "锁定控制台" : "退出登录"}
              >
                {isRemote ? <IconLock size={15} /> : <IconLogOut size={15} />}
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
                isRemote={isRemote}
                theme={theme}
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
            {primaryGpu ? (
              hardware?.is_apple_silicon || primaryGpu.unified_memory ? (
                <>
                  <span style={{ color: "var(--ink)", fontWeight: 600 }}>{primaryGpu.name}</span>
                  <span className="mini-meter" title="Apple 统一内存实时占用">
                    统一内存 {hardware ? `${hardware.ram.used_gib.toFixed(1)}/${hardware.ram.total_gib.toFixed(0)}G` : `${(primaryGpu.vram_used_mib / 1024).toFixed(1)}/${(primaryGpu.vram_total_mib / 1024).toFixed(0)}G`}
                    <span className="mini-bar">
                      <div style={{ width: `${ramPct}%` }} />
                    </span>
                  </span>
                  <span>Metal 统一内存直连</span>
                </>
              ) : (
                <>
                  <span style={{ color: "var(--ink)", fontWeight: 600 }}>{primaryGpu.name}</span>
                  <span className="mini-meter" title="显存占用">
                    VRAM {(primaryGpu.vram_used_mib / 1024).toFixed(1)}/{(primaryGpu.vram_total_mib / 1024).toFixed(0)}G
                    <span className="mini-bar">
                      <div style={{ width: `${vramPct}%` }} />
                    </span>
                  </span>
                  <span>GPU {primaryGpu.utilization_pct}%</span>
                  <span>{primaryGpu.temperature_c}°C · {Math.round(primaryGpu.power_draw_w)}W</span>
                </>
              )
            ) : (
              <span>{hardware?.cpu_model ? `CPU ${hardware.cpu_model}` : "正在读取硬件遥测…"}</span>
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
            {hardware?.driver_version && (
              <span className="status-chip">
                {hardware.is_apple_silicon || edition === "macos"
                  ? `${hardware.driver_version} · Metal`
                  : `DRV ${hardware.driver_version} · CUDA ${hardware.cuda_version || "12"}`}
              </span>
            )}
            {tunnel?.connected && <span className="status-chip ok">穿透在线</span>}
            <span className="status-chip brand">
              {edition === "macos" ? "macOS · 苹果超频引擎" : edition === "linux" ? "Linux 5核 · GPU Unlock" : "Windows 独立版"}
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
        edition={edition}
        initialModelId={preselectModelId}
        onLoad={handleLoadModel}
        onEject={handleEject}
      />
    </div>
  );
};
