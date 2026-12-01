import React, { useCallback, useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api, formatEngineLabel } from "./lib/api";
import type {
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
  IconModels,
  IconPlugins,
  IconStop,
  IconTerminal,
  IconUser,
} from "./components/Icons";
import { LoadModelModal } from "./components/LoadModelModal";
import { CosmicLoginGate } from "./components/CosmicLoginGate";
import { ChatView } from "./views/ChatView";
import { DeveloperView } from "./views/DeveloperView";
import { ModelsView } from "./views/ModelsView";
import { DiscoverView } from "./views/DiscoverView";
import { CalculatorView } from "./views/CalculatorView";
import { PluginsView } from "./views/PluginsView";
import { FinetuneView } from "./views/FinetuneView";
import { ProfileView } from "./views/ProfileView";

gsap.registerPlugin(useGSAP);

function initialEditionFromUrl(): "windows" | "linux" {
  if (typeof window !== "undefined") {
    const p = new URLSearchParams(window.location.search).get("edition")?.toLowerCase();
    if (p === "linux" || p === "windows") return p;
    if (window.cosmic?.platform === "linux") return "linux";
  }
  return "windows";
}

export const App: React.FC = () => {
  const shellRef = useRef<HTMLDivElement | null>(null);
  const viewWrapRef = useRef<HTMLDivElement | null>(null);

  const [edition, setEdition] = useState<"windows" | "linux">(initialEditionFromUrl);
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    if (typeof window !== "undefined") {
      try {
        const saved = localStorage.getItem("cosmicvllm_theme");
        if (saved === "light" || saved === "dark") return saved;
        if (document.documentElement.dataset.theme === "light") return "light";
      } catch {
        /* noop */
      }
    }
    return "dark";
  });
  const [tab, setTab] = useState<NavTab>("chat");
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
    if (!queryEd && gateInfo?.edition && (gateInfo.edition === "windows" || gateInfo.edition === "linux")) {
      setEdition(gateInfo.edition);
    }
  }, [gateInfo?.edition]);

  useEffect(() => {
    if (typeof document !== "undefined") {
      document.documentElement.dataset.theme = theme;
      if (window.cosmic?.platform === "win32") {
        document.body.classList.add("platform-win32");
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

  const navItems: { id: NavTab; short: string; label: string; icon: React.FC<{ size?: number }> }[] = [
    { id: "chat", short: "对话", label: "本地超算对话工作台", icon: IconChat },
    { id: "developer", short: "网关", label: "API 网关 · 内网穿透 · Cosmic Bot & 账号绑定", icon: IconTerminal },
    { id: "models", short: "模型库", label: "本地模型库", icon: IconModels },
    { id: "discover", short: "广场", label: "模型广场 (ModelScope / GitHub / HF)", icon: IconDiscover },
    { id: "calculator", short: "计算器", label: "Tokens 算力与并发计算器", icon: IconCalculator },
    { id: "plugins", short: "组件", label: "基础组件 · 核心引擎 · 驱动与硬件遥测", icon: IconPlugins },
    { id: "finetune", short: "微调", label: "模型微调 (LLaMA-Factory WebUI)", icon: IconFinetune },
  ];

  // GSAP initial entrance choreography (runs once authenticated workspace mounts)
  useGSAP(
    () => {
      if (!canAccessWorkspace) return;
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.from(".left-rail .rail-btn", {
          x: -14,
          opacity: 0,
          duration: 0.42,
          stagger: 0.045,
          ease: "power3.out",
          clearProps: "transform,opacity",
        });
        gsap.from(".topbar", {
          y: -12,
          opacity: 0,
          duration: 0.38,
          ease: "power2.out",
          clearProps: "transform,opacity",
        });
      });
    },
    { scope: shellRef, dependencies: [canAccessWorkspace] },
  );

  // Smooth GSAP view transition on tab change
  useGSAP(
    () => {
      if (!canAccessWorkspace || !viewWrapRef.current) return;
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.fromTo(
          viewWrapRef.current,
          { opacity: 0, y: 10 },
          { opacity: 1, y: 0, duration: 0.28, ease: "power2.out", clearProps: "transform,opacity" },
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

  // Fast 800ms runtime progress polling while a model is loading so the live progress bar moves smoothly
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

  const switchEdition = (next: "windows" | "linux") => {
    setEdition(next);
    if (typeof window !== "undefined" && window.history?.replaceState) {
      const url = new URL(window.location.href);
      url.searchParams.set("edition", next);
      window.history.replaceState({}, "", url.toString());
    }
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
  const runtimeModeLabel = runtime?.engine_label || formatEngineLabel(runtime?.engine_id);
  const isModelLoaded = runtime?.status === "ready" && Boolean(runtime.model);

  if (!accountChecked) {
    return (
      <div
        style={{
          width: "100dvw",
          height: "100dvh",
          display: "grid",
          placeItems: "center",
          position: "relative",
          zIndex: 2,
        }}
      >
        <div className="glass-card" style={{ display: "flex", alignItems: "center", gap: 14, padding: "18px 26px" }}>
          <CosmicLogo size={22} />
          <span style={{ fontWeight: 700, color: "var(--ink)" }}>正在校验 Cosmic 账号授权状态...</span>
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
      <nav className="left-rail" aria-label="主导航栏">
        <button
          type="button"
          className="rail-logo"
          onClick={() => setTab("chat")}
          title={`CosmicVLLM v2.6.0 · ${edition === "linux" ? "Linux 独立版" : "Windows 独立版"}`}
          style={{
            padding: 0,
            width: 44,
            height: 44,
            borderRadius: 13,
            overflow: "hidden",
            background: "transparent",
            border: "none",
            boxShadow: "0 8px 22px rgba(56, 189, 248, 0.24)",
          }}
        >
          <img
            src="./favicon.png"
            alt="CosmicVLLM"
            style={{ width: 44, height: 44, display: "block", borderRadius: 13 }}
          />
        </button>

        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = tab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              className={`rail-btn ${isActive ? "active" : ""}`}
              onClick={() => setTab(item.id)}
              title={item.label}
              aria-label={item.label}
              aria-current={isActive ? "page" : undefined}
            >
              <Icon size={19} />
              <span className="rail-btn-label">{item.short}</span>
              {item.id === "discover" && activeDownloadsCount > 0 && (
                <span className="rail-badge">{activeDownloadsCount}</span>
              )}
              {item.id === "models" && models.length > 0 && (
                <span className="rail-badge">{models.length}</span>
              )}
              {item.id === "plugins" && pendingComponentsCount > 0 && (
                <span className="rail-badge-danger" title={`有 ${pendingComponentsCount} 项必装基础组件尚未安装`}>
                  {pendingComponentsCount}
                </span>
              )}
            </button>
          );
        })}

        <div className="rail-spacer" />

        <button
          type="button"
          className={`rail-btn ${tab === "profile" ? "active" : ""}`}
          onClick={() => setTab("profile")}
          title="个人中心 · 头像、余额、换区与账号管理"
          aria-label="个人中心"
          aria-current={tab === "profile" ? "page" : undefined}
        >
          <IconUser size={19} />
          <span className="rail-btn-label">我的</span>
        </button>
      </nav>

      <div className="main-col">
        <header className="topbar">
          <div className="brand-group">
            <span className="brand-title">
              <CosmicLogo size={17} />
              CosmicVLLM
            </span>
            <span className="brand-version">v2.6.0</span>
            <span className="tag" style={{ height: 24, fontSize: 11 }}>
              {edition === "linux" ? "Linux" : "Windows"}
            </span>
          </div>

          <div className="top-center">
            <button
              type="button"
              className="model-pill"
              onClick={() => handleOpenLoadModal()}
              title={isModelLoaded ? "模式已锁定，点击查看或卸载模型" : runtime?.status === "loading" ? (runtime.load_stage || "正在加载模型…") : "选择要加载的本地模型与模式"}
            >
              <span className={`status-dot ${runtime?.status || "idle"}`} />
              <span className="model-pill-name">
                {isModelLoaded && runtime?.model
                  ? runtime.model.name
                  : runtime?.status === "loading"
                    ? `加载中 ${runtime.load_progress_pct ?? 8}% · ${runtime.model?.name || "..."}`
                    : "选择要加载的模型"}
              </span>
              {runtime?.status === "loading" && (
                <span
                  style={{
                    width: 48,
                    height: 6,
                    borderRadius: 99,
                    background: "rgba(56,189,248,0.18)",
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
                      background: "linear-gradient(90deg, #0ea5e9, #6366f1)",
                      transition: "width 0.35s ease",
                    }}
                  />
                </span>
              )}
              {isModelLoaded && runtime?.engine_id && (
                <span className="tag cyan" style={{ height: 22, fontSize: 11 }}>
                  <IconLock size={11} />
                  {runtimeModeLabel}
                </span>
              )}
              <IconChevronDown size={15} />
            </button>

            {isModelLoaded && (
              <button type="button" className="btn btn-danger btn-sm" onClick={handleEject} title="卸载模型以释放显存并解锁模式切换">
                <IconStop size={12} />
                卸载解锁
              </button>
            )}
          </div>

          <div className="top-right">
            <button
              type="button"
              className="btn btn-sm"
              onClick={toggleTheme}
              title={theme === "dark" ? "切换至浅色液态玻璃主题" : "切换至深色暗夜主题"}
            >
              {theme === "dark" ? "☀ 浅色" : "🌙 深色"}
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setTab("developer")}
              style={{
                borderColor: tunnel?.connected ? "rgba(5,150,105,0.32)" : undefined,
                color: tunnel?.connected ? "var(--ok)" : undefined,
              }}
            >
              <span className={`status-dot ${tunnel?.connected ? "ready" : "idle"}`} style={{ width: 7, height: 7 }} />
              {tunnel?.connected ? "穿透在线" : "内网穿透"}
            </button>
            {account?.logged_in && (
              <>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setTab("profile")}
                  title="打开个人中心：修改头像/昵称、查看余额、一键切换中国站/国际站"
                >
                  👤 {account.account?.display_name || account.account?.username || "Cosmic"} · {account.account?.site === "cn" ? "中国站" : "国际站"}
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={handleLogout}
                  title={isRemote ? "锁定当前远程浏览器控制台（不解绑主机账号）" : "退出并解绑当前 Cosmic 账号"}
                >
                  {isRemote ? "🔒 锁定" : "退出"}
                </button>
              </>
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
                models={models}
                modelDirs={modelDirs}
                hardware={hardware}
                runtime={runtime}
                onRefresh={refreshStatic}
                onLoadModelClick={(id) => handleOpenLoadModal(id)}
                onEject={handleEject}
              />
            )}
            {tab === "discover" && (
              <DiscoverView
                downloads={downloads}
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
                onRefresh={() => {
                  refreshStatic();
                  refreshLive();
                }}
              />
            )}
            {tab === "finetune" && (
              <FinetuneView
                runtime={runtime}
                onEject={handleEject}
              />
            )}
            {tab === "profile" && (
              <ProfileView
                isRemote={isRemote}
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
              <>
                <span style={{ color: "var(--cyan-600)", fontWeight: 700 }}>{primaryGpu.name}</span>
                <span className="mini-meter" title="显存占用">
                  VRAM {(primaryGpu.vram_used_mib / 1024).toFixed(1)}/{(primaryGpu.vram_total_mib / 1024).toFixed(0)}G
                  <span className="mini-bar">
                    <div style={{ width: `${vramPct}%` }} />
                  </span>
                </span>
                <span>GPU {primaryGpu.utilization_pct}%</span>
                <span>{primaryGpu.temperature_c}°C · {Math.round(primaryGpu.power_draw_w)}W</span>
              </>
            ) : (
              <span>{hardware?.cpu_model ? `CPU ${hardware.cpu_model}` : "正在读取硬件遥测..."}</span>
            )}
            {hardware && (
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
              <span className="status-chip">DRV {hardware.driver_version} · CUDA {hardware.cuda_version || "12"}</span>
            )}
            {tunnel?.connected && <span className="status-chip ok">● 穿透在线</span>}
            <span className="status-chip brand">
              {edition === "linux" ? "Linux 5核 · GPU Unlock" : "Windows 独立版"}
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
