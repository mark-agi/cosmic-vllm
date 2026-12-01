import React, { useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api } from "../lib/api";
import type {
  AddonItem,
  AddonTask,
  BenchmarkResult,
  DriverCheckResult,
  EngineInfo,
  HardwareSnapshot,
  HardwareSpeedMatrix,
  PluginsPayload,
  RuntimeStatus,
} from "../types";
import { IconBolt, IconDownload, IconLock, IconRefresh, IconShield, IconX } from "../components/Icons";

interface Props {
  hardware: HardwareSnapshot | null;
  engines: EngineInfo[];
  plugins: PluginsPayload | null;
  runtime?: RuntimeStatus | null;
  edition: "windows" | "linux";
  onRefresh: () => void;
}

export const PluginsView: React.FC<Props> = ({ hardware, engines, plugins, runtime, edition, onRefresh }) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [installingAddonId, setInstallingAddonId] = useState<string | null>(null);
  const [installingEngineId, setInstallingEngineId] = useState<string | null>(null);
  const [driverCheckBusy, setDriverCheckBusy] = useState(false);
  const [driverReport, setDriverReport] = useState<DriverCheckResult | null>(null);
  const [activeTask, setActiveTask] = useState<AddonTask | null>(null);
  const [toast, setToast] = useState<{ ok: boolean; message: string } | null>(null);
  const [speedMatrix, setSpeedMatrix] = useState<HardwareSpeedMatrix | null>(null);
  const [benchBusy, setBenchBusy] = useState(false);
  const [benchResult, setBenchResult] = useState<BenchmarkResult | null>(null);
  const [benchErr, setBenchErr] = useState("");

  // Privilege escalation password modal (when system sudo needs password)
  const [sudoPromptAddon, setSudoPromptAddon] = useState<AddonItem | null>(null);
  const [sudoPassword, setSudoPassword] = useState("");
  const [sudoBusy, setSudoBusy] = useState(false);

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.from(".hw-card-anim", {
          y: 12,
          opacity: 0,
          duration: 0.34,
          stagger: 0.045,
          ease: "power2.out",
          clearProps: "transform,opacity",
        });
      });
    },
    { scope: rootRef, dependencies: [edition] },
  );

  // Fetch hardware-calibrated per-mode speed estimates for THIS detected GPU
  useEffect(() => {
    const activeCtx = runtime?.context_length || 32768;
    const activeMid = runtime?.model?.id || "";
    api
      .hardwareSpeedMatrix(activeMid, activeCtx)
      .then((res) => setSpeedMatrix(res))
      .catch(() => {});
  }, [hardware?.total_vram_gib, runtime?.model?.id, runtime?.context_length]);

  const handleRunBenchmark = async () => {
    setBenchBusy(true);
    setBenchErr("");
    try {
      const res = await api.runtimeBenchmark();
      setBenchResult(res);
    } catch (e) {
      setBenchErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBenchBusy(false);
    }
  };

  // Poll active background addon task logs
  useEffect(() => {
    if (!activeTask || activeTask.status !== "running") return;
    const t = window.setInterval(() => {
      api
        .addonTaskDetail(activeTask.id)
        .then((next) => {
          setActiveTask(next);
          if (next.status !== "running") onRefresh();
        })
        .catch(() => {});
    }, 1200);
    return () => window.clearInterval(t);
  }, [activeTask, onRefresh]);

  // Poll engine install progress while any engine is installing
  useEffect(() => {
    const busyEngine = engines.some((e) => e.install_state?.status === "installing");
    if (!busyEngine) return;
    const t = window.setInterval(onRefresh, 1800);
    return () => window.clearInterval(t);
  }, [engines, onRefresh]);

  const handleCheckDriver = async () => {
    setDriverCheckBusy(true);
    setToast(null);
    try {
      const res = await api.checkDriver(edition);
      setDriverReport(res);
      onRefresh();
    } catch (e) {
      setToast({ ok: false, message: `驱动检测失败：${e instanceof Error ? e.message : String(e)}` });
    } finally {
      setDriverCheckBusy(false);
    }
  };

  const handleInstallAddon = async (addon: AddonItem, pwd = "") => {
    setInstallingAddonId(addon.id);
    setToast(null);
    try {
      const res = await api.installAddon(addon.id, edition, pwd);
      if (res.needs_sudo_password) {
        setSudoPromptAddon(addon);
        setSudoPassword("");
        return;
      }
      if (res.task) {
        setActiveTask(res.task);
      } else {
        setToast({ ok: res.ok, message: res.message });
      }
      if (res.open_url) {
        window.open(res.open_url, "_blank", "noopener,noreferrer");
      }
      onRefresh();
    } catch (e) {
      setToast({ ok: false, message: e instanceof Error ? e.message : String(e) });
    } finally {
      setInstallingAddonId(null);
    }
  };

  const submitSudoInstall = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!sudoPromptAddon || !sudoPassword) return;
    const addon = sudoPromptAddon;
    const p = sudoPassword;
    setSudoPassword("");
    setSudoBusy(true);
    try {
      await handleInstallAddon(addon, p);
      setSudoPromptAddon(null);
    } finally {
      setSudoBusy(false);
    }
  };

  const handleInstallEngine = async (engineId: string) => {
    setInstallingEngineId(engineId);
    setToast(null);
    try {
      const res = await api.enginesInstall(engineId);
      setToast({ ok: res.ok, message: res.state?.message || res.message || "已开始后台部署核心组件" });
      onRefresh();
    } catch (e) {
      setToast({ ok: false, message: e instanceof Error ? e.message : String(e) });
    } finally {
      setInstallingEngineId(null);
    }
  };

  // v2.4.0: Show ALL addons including Linux-exclusive GPU Unlock transparently on Windows too
  const visibleAddons = plugins?.addons || [];
  const pendingItems = plugins?.pending_required_items || [];
  const pendingCount = plugins?.pending_required_count || 0;

  const ramPct = hardware ? Math.round(hardware.ram.used_pct) : 0;
  const bareGpus = hardware?.bare_gpus || [];

  return (
    <div ref={rootRef} className="page-scroll scroll-area">
      <div className="page-header">
        <div>
          <p className="page-eyebrow">COMPONENTS · ENGINES · HARDWARE TELEMETRY</p>
          <h1 className="page-title">基础组件与硬件算力监控</h1>
          <p className="page-sub">
            一站式管理 Cosmic 推理核心、显卡驱动、FlashAttention-2、Multi-TurboQuant、ToDesk 与 Linux 专属 GPU Unlock / 压缩宇宙内核
          </p>
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button type="button" className="btn btn-primary" onClick={handleCheckDriver} disabled={driverCheckBusy}>
            <IconShield size={14} />
            {driverCheckBusy ? "正在深度检测显卡..." : "一键检查显卡驱动"}
          </button>
          <button type="button" className="btn" onClick={onRefresh}>
            <IconRefresh size={14} />
            刷新硬件遥测
          </button>
        </div>
      </div>

      {/* Required Components Alert Banner */}
      {pendingCount > 0 && (
        <section
          className="glass-card"
          style={{
            padding: "13px 16px",
            borderColor: "rgba(239,68,68,0.42)",
            background: "linear-gradient(135deg, rgba(239,68,68,0.12) 0%, rgba(245,158,11,0.08) 100%)",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 12,
            flexWrap: "wrap",
          }}
        >
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <div style={{ fontWeight: 800, fontSize: 13.5, color: "var(--danger)", display: "flex", alignItems: "center", gap: 7 }}>
              <span
                style={{
                  display: "inline-grid",
                  placeItems: "center",
                  width: 20,
                  height: 20,
                  borderRadius: 999,
                  background: "#ef4444",
                  color: "#fff",
                  fontSize: 12,
                  fontWeight: 900,
                }}
              >
                !
              </span>
              检测到 {pendingCount} 项必装基础组件尚未安装
            </div>
            <div style={{ fontSize: 12.5, color: "var(--ink-secondary)", display: "flex", gap: 8, flexWrap: "wrap" }}>
              {pendingItems.map((it) => (
                <span key={it.id} className="tag danger" style={{ fontSize: 11.5 }}>
                  ! {it.name} · {it.reason}
                </span>
              ))}
            </div>
          </div>
          {pendingItems.some((it) => it.id === "cosmic_core") && (
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={installingEngineId !== null}
              onClick={() => handleInstallEngine("cosmic_turbo")}
            >
              <IconDownload size={13} />
              一键安装 Cosmic 核心组件
            </button>
          )}
        </section>
      )}

      {/* Driver Check Result Banner */}
      {driverReport && (
        <section
          className="glass-card"
          style={{
            padding: "13px 16px",
            borderColor: driverReport.driver_installed ? "rgba(5,150,105,0.35)" : "rgba(217,119,6,0.4)",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 12,
            flexWrap: "wrap",
          }}
        >
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <div style={{ fontWeight: 800, fontSize: 13.5, color: driverReport.driver_installed ? "var(--ok)" : "var(--warn)" }}>
              🔍 显卡与驱动深度检测结果
            </div>
            <div style={{ fontSize: 12.5, color: "var(--ink-secondary)" }}>{driverReport.message}</div>
            {driverReport.available_packages?.length > 0 && (
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 2 }}>
                {driverReport.available_packages.slice(0, 5).map((pkg) => (
                  <span key={pkg} className="tag" style={{ fontSize: 11 }}>{pkg}</span>
                ))}
              </div>
            )}
          </div>
          {(!driverReport.driver_installed || driverReport.upgrade_suggested) && (
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={() => {
                const drvAddon = visibleAddons.find((a) => a.id === "nvidia_driver");
                if (drvAddon) handleInstallAddon(drvAddon);
              }}
            >
              <IconDownload size={13} />
              一键自动安装推荐驱动
            </button>
          )}
        </section>
      )}

      {/* Live Hardware Telemetry Grid */}
      <section className="grid-4">
        <div className="glass-card hud-card hw-card-anim" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-muted)" }}>🖥️ 处理器 CPU</span>
            <span className="tag cyan">{hardware?.arch || "x86_64"}</span>
          </div>
          <div style={{ fontWeight: 800, fontSize: 14.5, lineHeight: 1.35, color: "var(--ink)" }}>
            {hardware?.cpu_model || "正在识别处理器..."}
          </div>
          <div style={{ marginTop: "auto", display: "flex", gap: 6, flexWrap: "wrap" }}>
            <span className="tag">{hardware?.cpu_count || 0} 线程</span>
            <span className="tag">{hardware?.os || edition.toUpperCase()}</span>
          </div>
        </div>

        <div className="glass-card hud-card hw-card-anim" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-muted)" }}>🧠 系统内存 RAM</span>
            <span className="tag ok">{ramPct}% 已用</span>
          </div>
          <div style={{ fontFamily: "var(--font-mono)", fontWeight: 800, fontSize: 20 }}>
            {hardware ? `${hardware.ram.used_gib.toFixed(1)} / ${hardware.ram.total_gib.toFixed(0)} GiB` : "—"}
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${ramPct}%` }} />
          </div>
          <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
            统一算力池: <strong style={{ color: "var(--cyan-600)" }}>{hardware?.unified_budget_gib.toFixed(1) || 0} GiB</strong>
          </div>
        </div>

        <div className="glass-card hud-card hw-card-anim" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
            <span style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-muted)" }}>⚡ 驱动与 CUDA</span>
            {(() => {
              const drvCheck = plugins?.doctor?.checks?.find((c) => c.id === "driver");
              const drvOk = drvCheck ? drvCheck.status === "ok" : Boolean(hardware?.driver_version);
              return (
                <span className={`tag ${drvOk ? "ok" : "warn"}`}>
                  {drvOk ? "驱动就绪" : "需安装/检查"}
                </span>
              );
            })()}
          </div>
          <div style={{ fontFamily: "var(--font-mono)", fontWeight: 800, fontSize: 18 }}>
            Driver {hardware?.driver_version || "未安装"}
          </div>
          <div style={{ fontSize: 12.5, fontFamily: "var(--font-mono)", color: "var(--cyan-600)", fontWeight: 700 }}>
            CUDA {hardware?.cuda_version || "待安装驱动"} · 主机 {hardware?.hostname || "localhost"}
          </div>
          <div style={{ marginTop: "auto", fontSize: 11.5, color: "var(--ink-muted)" }}>
            推荐驱动版本: {plugins?.doctor?.recommended_driver || "580+"}
          </div>
        </div>

        <div className="glass-card hud-card hw-card-anim" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-muted)" }}>💾 模型存储磁盘</span>
            <span className="tag">{hardware?.disks?.length || 0} 卷</span>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
            {(hardware?.disks || []).slice(0, 3).map((d) => (
              <div key={d.mount} style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, fontFamily: "var(--font-mono)" }}>
                  <span style={{ fontWeight: 700 }}>{d.mount}</span>
                  <span>
                    剩余 {d.free_gib.toFixed(0)}G / {d.total_gib.toFixed(0)}G
                  </span>
                </div>
                <div className="progress-track" style={{ height: 5 }}>
                  <div className="progress-fill" style={{ width: `${Math.min(100, Math.round(d.used_pct))}%` }} />
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* GPU Detailed Telemetry Cards OR Bare-Metal PCIe Fallback */}
      {hardware && hardware.gpus.length > 0 ? (
        <section style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <h2 style={{ margin: 0, fontSize: 15.5, fontWeight: 800 }}>🎮 GPU 算力卡实时监控 ({hardware.gpus.length} 张)</h2>
          <div className={hardware.gpus.length > 1 ? "grid-2" : ""}>
            {hardware.gpus.map((gpu) => {
              const vPct = gpu.vram_total_mib > 0 ? Math.round((gpu.vram_used_mib / gpu.vram_total_mib) * 100) : 0;
              return (
                <div
                  key={gpu.index}
                  className="glass-card hw-card-anim"
                  style={{ display: "flex", flexDirection: "column", gap: 12 }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                      <span className="tag cyan" style={{ fontFamily: "var(--font-mono)" }}>GPU #{gpu.index}</span>
                      <span style={{ fontWeight: 800, fontSize: 15.5 }}>{gpu.name}</span>
                    </div>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                      <span className="tag">PCIe Gen{gpu.pcie_gen} ×{gpu.pcie_width}</span>
                      {gpu.pci_device_id && <span className="tag" style={{ fontFamily: "var(--font-mono)" }}>{gpu.pci_device_id}</span>}
                    </div>
                  </div>

                  <div style={{ display: "grid", gridTemplateColumns: "2fr 1fr 1fr 1fr", gap: 12, alignItems: "center" }}>
                    <div>
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 5 }}>
                        <span style={{ color: "var(--ink-muted)" }}>显存占用</span>
                        <span style={{ fontFamily: "var(--font-mono)", fontWeight: 700 }}>
                          {(gpu.vram_used_mib / 1024).toFixed(1)} / {(gpu.vram_total_mib / 1024).toFixed(0)} GiB ({vPct}%)
                        </span>
                      </div>
                      <div className="progress-track">
                        <div className="progress-fill" style={{ width: `${vPct}%` }} />
                      </div>
                    </div>
                    <div className="kpi-tile" style={{ padding: "10px 12px" }}>
                      <div className="kpi-label">核心负载</div>
                      <div style={{ fontFamily: "var(--font-mono)", fontWeight: 800, fontSize: 16 }}>{gpu.utilization_pct}%</div>
                    </div>
                    <div className="kpi-tile" style={{ padding: "10px 12px" }}>
                      <div className="kpi-label">核心温度</div>
                      <div style={{ fontFamily: "var(--font-mono)", fontWeight: 800, fontSize: 16 }}>{gpu.temperature_c}°C</div>
                    </div>
                    <div className="kpi-tile" style={{ padding: "10px 12px" }}>
                      <div className="kpi-label">实时功耗</div>
                      <div style={{ fontFamily: "var(--font-mono)", fontWeight: 800, fontSize: 16 }}>
                        {Math.round(gpu.power_draw_w)}W
                      </div>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      ) : bareGpus.length > 0 ? (
        <section className="glass-card hw-card-anim" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap", borderColor: "rgba(217,119,6,0.4)" }}>
          <div>
            <div style={{ fontWeight: 800, fontSize: 15, color: "var(--warn)" }}>
              ⚡ 已在总线检测到裸机显卡：{bareGpus.map((b) => b.name).join(" / ")}（尚未安装驱动）
            </div>
            <div style={{ fontSize: 12.5, color: "var(--ink-secondary)", marginTop: 4 }}>
              无需手动查官网或装驱动后再打开，直接点击右侧「一键自动安装驱动」即可完成全部显卡驱动初始化。
            </div>
          </div>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => {
              const drvAddon = visibleAddons.find((a) => a.id === "nvidia_driver");
              if (drvAddon) handleInstallAddon(drvAddon);
            }}
          >
            <IconDownload size={14} />
            一键自动安装驱动
          </button>
        </section>
      ) : null}

      {/* Core Inference Engines — Truthful Status + Single-Flight One-Click Deploy */}
      <section style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
          <h2 style={{ margin: 0, fontSize: 15.5, fontWeight: 800 }}>
            ⚙️ 五大推理引擎内核（直连 Cosmic 官方高速源 · 共享核心一次安装全部就绪）
          </h2>
          <span className="tag cyan">白牌官方源 · 并发安装防冲突</span>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))", gap: 14 }}>
          {engines.map((eng) => {
            const inst = eng.install_state;
            const isInstalling = inst?.status === "installing" || installingEngineId === eng.id;
            const isLinuxOnlyOnWin = eng.available_on_edition === false || (edition === "windows" && eng.linux_exclusive);
            const isRequiredMissing = !eng.available && !isLinuxOnlyOnWin && ["standard", "cosmic_turbo", "cosmic_compress"].includes(eng.id);
            return (
              <div
                key={eng.id}
                className="glass-card hw-card-anim"
                style={{
                  display: "flex",
                  flexDirection: "column",
                  gap: 8,
                  borderColor: isRequiredMissing ? "rgba(239,68,68,0.38)" : eng.available ? "rgba(5,150,105,0.28)" : undefined,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 6 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <span style={{ fontWeight: 800, fontSize: 14, whiteSpace: "nowrap" }}>{eng.name}</span>
                    {isRequiredMissing && !isInstalling && (
                      <span
                        className="tag danger"
                        style={{ height: 20, fontSize: 10.5, fontWeight: 800, padding: "0 7px" }}
                        title="必装推理基础核心，一键部署即可解锁全部 GGUF 引擎"
                      >
                        ! 必装
                      </span>
                    )}
                  </div>
                  <span className={`tag ${eng.available ? "ok" : isLinuxOnlyOnWin ? "indigo" : isInstalling ? "cyan" : "warn"}`}>
                    {isInstalling
                      ? `部署中 ${inst?.progress || 0}%`
                      : isLinuxOnlyOnWin
                        ? "Linux 专属内核"
                        : eng.status_label || (eng.available ? "已就绪" : "待安装")}
                  </span>
                </div>
                <div style={{ fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.5 }}>{eng.description}</div>
                <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                  {eng.formats.map((f) => (
                    <span key={f} className="tag" style={{ height: 20, fontSize: 10.5 }}>
                      {f.toUpperCase()}
                    </span>
                  ))}
                  {eng.linux_exclusive && <span className="tag indigo" style={{ height: 20, fontSize: 10.5 }}>Linux 专属</span>}
                  {eng.supports_moe_offload && <span className="tag cyan" style={{ height: 20, fontSize: 10.5 }}>MoE 卸载</span>}
                </div>
                {isInstalling && (
                  <div className="progress-track" style={{ height: 5 }}>
                    <div className="progress-fill" style={{ width: `${Math.max(6, inst?.progress || 8)}%` }} />
                  </div>
                )}
                {inst?.message && (
                  <div style={{ fontSize: 11, color: inst.status === "failed" ? "var(--danger)" : "var(--cyan-600)" }}>
                    {inst.message}
                  </div>
                )}
                {isLinuxOnlyOnWin ? (
                  <button
                    type="button"
                    className="btn btn-sm"
                    style={{ marginTop: "auto" }}
                    onClick={() => window.open("https://cosmicagi.cn/software#cosmic-vllm", "_blank", "noopener,noreferrer")}
                  >
                    🐧 仅限 Linux 节点 · 获取 Linux 版
                  </button>
                ) : eng.available ? (
                  <div
                    style={{
                      marginTop: "auto",
                      padding: "7px 11px",
                      borderRadius: 10,
                      background: "var(--ok-soft)",
                      border: "1px solid rgba(5,150,105,0.28)",
                      color: "var(--ok)",
                      fontSize: 12,
                      fontWeight: 700,
                      textAlign: "center",
                    }}
                  >
                    ✓ 已安装 · 自动就绪
                  </div>
                ) : eng.installable ? (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    style={{ marginTop: "auto" }}
                    disabled={isInstalling}
                    onClick={() => handleInstallEngine(eng.id)}
                  >
                    <IconDownload size={13} />
                    {isInstalling ? `正在部署 (${inst?.progress || 0}%)...` : `一键部署 ${eng.name}`}
                  </button>
                ) : null}
              </div>
            );
          })}
        </div>
      </section>

      {/* Active Addon Privileged Task Live Logs */}
      {activeTask && (
        <section className="glass-card hud-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10 }}>
            <div style={{ fontWeight: 800, fontSize: 14 }}>
              🔧 {activeTask.title} · {activeTask.message}
            </div>
            <span className={`tag ${activeTask.status === "completed" ? "ok" : activeTask.status === "failed" ? "danger" : "cyan"}`}>
              {activeTask.status === "completed" ? "已完成" : activeTask.status === "failed" ? "失败" : `${activeTask.progress}% 执行中`}
            </span>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${activeTask.progress}%` }} />
          </div>
          {activeTask.logs.length > 0 && (
            <pre className="code-block scroll-area" style={{ maxHeight: 170, fontSize: 11.5 }}>
              {activeTask.logs.join("\n")}
            </pre>
          )}
        </section>
      )}

      {toast && (
        <div
          className="glass-card"
          style={{
            padding: "11px 15px",
            borderColor: toast.ok ? "rgba(5,150,105,0.35)" : "rgba(217,119,6,0.4)",
            color: toast.ok ? "var(--ok)" : "var(--warn)",
            fontSize: 13,
            fontWeight: 600,
          }}
        >
          {toast.message}
        </div>
      )}

      {/* One-Click Drivers, GPU Unlock & ToDesk Add-ons Center */}
      <section style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
          <h2 style={{ margin: 0, fontSize: 15.5, fontWeight: 800 }}>
            🧩 加速内核、驱动、GPU Unlock 与 ToDesk 组件中心
          </h2>
          <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>
            内置加速组件随核心自动启用 · 驱动 / GPU Unlock / ToDesk 支持一键后台安装
          </span>
        </div>

        <div className="grid-2">
          {visibleAddons.map((addon) => {
            const isLinuxOnlyOnWin = !addon.available_on_edition && addon.linux_only;
            const isBuiltinReady = Boolean(addon.installed && addon.builtin_ready);
            const isRequiredMissing = !addon.installed && addon.available_on_edition && ["nvidia_driver", "todesk_addon", "gpu_unlock"].includes(addon.id);
            return (
              <div
                key={addon.id}
                className={`glass-card interactive hw-card-anim ${addon.id === "gpu_unlock" || addon.id === "todesk_addon" ? "hud-card" : ""}`}
                style={{
                  display: "flex",
                  flexDirection: "column",
                  gap: 10,
                  borderColor: isBuiltinReady || addon.installed
                    ? "rgba(5,150,105,0.32)"
                    : isRequiredMissing
                      ? "rgba(239,68,68,0.36)"
                      : undefined,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 10 }}>
                  <div>
                    <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                      <span style={{ fontWeight: 800, fontSize: 15 }}>{addon.name}</span>
                      {addon.linux_only && <span className="tag indigo">Linux 专属内核</span>}
                      {isRequiredMissing && (
                        <span className="tag danger" style={{ fontWeight: 800 }}>
                          ! {addon.id === "nvidia_driver" ? "必装" : "推荐安装"}
                        </span>
                      )}
                      {addon.requires_sudo && addon.available_on_edition && <span className="tag">系统提权自动执行</span>}
                    </div>
                    <div style={{ fontSize: 12.5, color: "var(--ink-secondary)", marginTop: 4, lineHeight: 1.55 }}>
                      {addon.summary}
                    </div>
                  </div>
                  <span className={`tag ${addon.installed ? "ok" : isLinuxOnlyOnWin ? "indigo" : "cyan"}`}>
                    {addon.installed ? "✓ 已安装" : isLinuxOnlyOnWin ? "Linux 专属" : "待安装"}
                  </span>
                </div>

                <div style={{ marginTop: "auto", display: "flex", gap: 8, paddingTop: 4 }}>
                  {isBuiltinReady ? (
                    <div
                      style={{
                        flex: 1,
                        padding: "9px 14px",
                        borderRadius: 12,
                        background: "var(--ok-soft)",
                        border: "1px solid rgba(5,150,105,0.34)",
                        color: "var(--ok)",
                        fontSize: 13,
                        fontWeight: 800,
                        textAlign: "center",
                      }}
                    >
                      ✓ 已安装 · 自动就绪（无需手动点击）
                    </div>
                  ) : isLinuxOnlyOnWin ? (
                    <button
                      type="button"
                      className="btn"
                      style={{ flex: 1 }}
                      onClick={() => window.open(addon.download_url || "https://cosmicagi.cn/software#cosmic-vllm", "_blank", "noopener,noreferrer")}
                    >
                      🐧 Linux 节点专属 · 前往下载 Linux 版
                    </button>
                  ) : (
                    <button
                      type="button"
                      className={`btn ${addon.installed ? "" : "btn-primary"}`}
                      style={{ flex: 1 }}
                      disabled={installingAddonId === addon.id}
                      onClick={() => handleInstallAddon(addon)}
                    >
                      {addon.id === "gpu_unlock" ? <IconBolt size={14} /> : <IconDownload size={14} />}
                      {installingAddonId === addon.id ? "正在启动后台任务..." : addon.action_label}
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* This-Machine Hardware-Calibrated Mode Speed Matrix + 1-Click Live Benchmark */}
      {speedMatrix && (
        <section className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
            <div>
              <p className="page-eyebrow" style={{ marginBottom: 4 }}>
                THIS MACHINE · {speedMatrix.gpu_name.toUpperCase()} ({speedMatrix.total_vram_gib.toFixed(0)}G VRAM · {speedMatrix.total_ram_gib.toFixed(0)}G RAM)
              </p>
              <h2 style={{ margin: 0, fontSize: 16, fontWeight: 800 }}>
                本机硬件各模式预估速度对照与一键实测
              </h2>
              <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 3 }}>
                基于本机真实识别的显卡带宽与显存/内存余量，针对「{speedMatrix.model_name}」（{speedMatrix.model_size_gib.toFixed(1)} GB · {Math.round(speedMatrix.context_length / 1024)}K 上下文）实时推算
              </div>
            </div>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={benchBusy || runtime?.status !== "ready"}
              onClick={handleRunBenchmark}
              title={runtime?.status === "ready" ? "对当前已加载模型运行真实流式生成测速" : "请先加载任意模型后即可一键本机实测"}
            >
              <IconBolt size={13} />
              {benchBusy
                ? "正在本机实测中…"
                : runtime?.status === "ready"
                  ? "一键本机实测测速"
                  : "加载模型后可本机实测"}
            </button>
          </div>

          {benchErr && (
            <div className="tag danger" style={{ alignSelf: "flex-start" }}>
              {benchErr}
            </div>
          )}

          {benchResult && (
            <div
              className="glass-card-subtle"
              style={{
                padding: "11px 14px",
                borderColor: "rgba(16,185,129,0.38)",
                background: "rgba(16,185,129,0.08)",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                flexWrap: "wrap",
                gap: 10,
              }}
            >
              <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                <span style={{ fontSize: 12, fontWeight: 700, color: "var(--ok)" }}>
                  本机真机实测结果 · {benchResult.gpu_name} · {benchResult.engine_label}
                </span>
                <span style={{ fontSize: 12, color: "var(--ink-secondary)" }}>
                  模型：{benchResult.model} · {Math.round(benchResult.context_length / 1024)}K 上下文 · 生成 {benchResult.completion_tokens} tokens（总耗时 {benchResult.elapsed_s}s）
                </span>
              </div>
              <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                <span className="tag ok" style={{ fontFamily: "var(--font-mono)", fontSize: 14, fontWeight: 800, height: 30 }}>
                  {benchResult.tps} tok/s
                </span>
                <span className="tag" style={{ fontFamily: "var(--font-mono)" }}>
                  首字 {Math.round(benchResult.ttft_ms)} ms
                </span>
              </div>
            </div>
          )}

          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12.5 }}>
              <thead>
                <tr style={{ borderBottom: "1px solid var(--line)", textAlign: "left", color: "var(--ink-muted)" }}>
                  <th style={{ padding: "8px 10px" }}>引擎 / 加速模式</th>
                  <th style={{ padding: "8px 10px" }}>本机预估速度</th>
                  <th style={{ padding: "8px 10px" }}>预计显存 / 内存</th>
                  <th style={{ padding: "8px 10px" }}>本机速度说明与分层备注</th>
                </tr>
              </thead>
              <tbody>
                {Object.values(speedMatrix.modes).map((m) => {
                  const isActiveMode = benchResult && benchResult.engine_id === m.engine_id;
                  const isCosmic = m.engine_id.startsWith("cosmic_");
                  return (
                    <tr
                      key={m.engine_id}
                      style={{
                        borderBottom: "1px solid var(--line)",
                        background: isCosmic ? "rgba(56,189,248,0.04)" : undefined,
                      }}
                    >
                      <td style={{ padding: "8px 10px", fontWeight: 700, color: "var(--ink)" }}>
                        {m.engine_label}
                        {isActiveMode && (
                          <span className="tag ok" style={{ marginLeft: 6, height: 19, fontSize: 10 }}>
                            刚实测 {benchResult.tps} tok/s
                          </span>
                        )}
                      </td>
                      <td
                        style={{
                          padding: "8px 10px",
                          fontFamily: "var(--font-mono)",
                          fontWeight: 750,
                          color: isCosmic ? "var(--ok)" : "var(--ink-secondary)",
                        }}
                      >
                        {m.estimated_tps_range}
                      </td>
                      <td style={{ padding: "8px 10px", fontFamily: "var(--font-mono)", color: "var(--ink-secondary)" }}>
                        {m.vram_est_gib.toFixed(1)}G 显存 · {m.ram_est_gib.toFixed(1)}G 内存
                      </td>
                      <td style={{ padding: "8px 10px", color: "var(--ink-secondary)" }}>{m.speed_note}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Real Measured Benchmark Card: Cosmic Smart MoE Auto-Offload vs Mainstream Defaults */}
      <section className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
          <div>
            <p className="page-eyebrow" style={{ marginBottom: 4 }}>REAL HARDWARE BENCHMARK · QWEN3.6-35B-A3B (21.3 GB)</p>
            <h2 style={{ margin: 0, fontSize: 16, fontWeight: 800 }}>
              实测速度对比：Cosmic 智能 MoE 分层 vs 传统默认加载 (LM Studio / 原生 llama.cpp)
            </h2>
          </div>
          <span className="tag ok">真机实测 · 最高提速 3.66×</span>
        </div>
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12.5 }}>
            <thead>
              <tr style={{ borderBottom: "1px solid var(--line)", textAlign: "left", color: "var(--ink-muted)" }}>
                <th style={{ padding: "8px 10px" }}>运行方案（同一台 RTX 3080 20GB · Qwen3.6-35B-A3B Q4）</th>
                <th style={{ padding: "8px 10px" }}>上下文</th>
                <th style={{ padding: "8px 10px" }}>显存占用</th>
                <th style={{ padding: "8px 10px" }}>加载耗时</th>
                <th style={{ padding: "8px 10px" }}>实测生成速度</th>
                <th style={{ padding: "8px 10px" }}>对比提升</th>
              </tr>
            </thead>
            <tbody>
              <tr style={{ borderBottom: "1px solid var(--line-soft)" }}>
                <td style={{ padding: "8px 10px", color: "var(--ink-secondary)" }}>传统默认 / LM Studio 默认（-ngl 99 自动溢出）</td>
                <td style={{ padding: "8px 10px", fontFamily: "var(--font-mono)" }}>16K</td>
                <td style={{ padding: "8px 10px", fontFamily: "var(--font-mono)" }}>20.2 / 20.5 GB (99%)</td>
                <td style={{ padding: "8px 10px", fontFamily: "var(--font-mono)" }}>22.3s</td>
                <td style={{ padding: "8px 10px", fontFamily: "var(--font-mono)" }}>21.7 tok/s</td>
                <td style={{ padding: "8px 10px" }}><span className="tag">1.00× 基准</span></td>
              </tr>
              <tr style={{ borderBottom: "1px solid var(--line-soft)", background: "rgba(14,165,233,0.06)" }}>
                <td style={{ padding: "8px 10px", fontWeight: 700, color: "var(--ink)" }}>Cosmic v2.5 极速狂飙（全自动 -ncmoe + FA2 + Q4 KV）</td>
                <td style={{ padding: "8px 10px", fontFamily: "var(--font-mono)", fontWeight: 700 }}>32K (2×)</td>
                <td style={{ padding: "8px 10px", fontFamily: "var(--font-mono)" }}>19.3 / 20.5 GB</td>
                <td style={{ padding: "8px 10px", fontFamily: "var(--font-mono)" }}>19.7s</td>
                <td style={{ padding: "8px 10px", fontFamily: "var(--font-mono)", fontWeight: 800, color: "var(--ok)" }}>79.4 tok/s</td>
                <td style={{ padding: "8px 10px" }}><span className="tag ok">3.66× 极速</span></td>
              </tr>
              <tr style={{ borderBottom: "1px solid var(--line-soft)" }}>
                <td style={{ padding: "8px 10px", fontWeight: 700, color: "var(--ink)" }}>Cosmic v2.5 超级压缩（长文模式 · 留 2.1GB 桌面余量）</td>
                <td style={{ padding: "8px 10px", fontFamily: "var(--font-mono)", fontWeight: 700 }}>64K (4×)</td>
                <td style={{ padding: "8px 10px", fontFamily: "var(--font-mono)" }}>18.3 / 20.5 GB</td>
                <td style={{ padding: "8px 10px", fontFamily: "var(--font-mono)" }}>18.2s</td>
                <td style={{ padding: "8px 10px", fontFamily: "var(--font-mono)", fontWeight: 800, color: "var(--cyan-500)" }}>54.0 tok/s</td>
                <td style={{ padding: "8px 10px" }}><span className="tag cyan">2.49× + 4倍上下文</span></td>
              </tr>
              <tr>
                <td style={{ padding: "8px 10px", fontWeight: 700, color: "var(--ink)" }}>Cosmic v2.5 16GB 显存档（适配 RTX 5080 / 4080 16GB）</td>
                <td style={{ padding: "8px 10px", fontFamily: "var(--font-mono)", fontWeight: 700 }}>32K–64K</td>
                <td style={{ padding: "8px 10px", fontFamily: "var(--font-mono)" }}>15.3–15.9 GB (&lt;16G)</td>
                <td style={{ padding: "8px 10px", fontFamily: "var(--font-mono)" }}>16.0s</td>
                <td style={{ padding: "8px 10px", fontFamily: "var(--font-mono)", fontWeight: 800, color: "var(--cyan-500)" }}>42.8–46.1 tok/s</td>
                <td style={{ padding: "8px 10px" }}><span className="tag ok">不爆显存 · 不卡桌面</span></td>
              </tr>
            </tbody>
          </table>
        </div>
        <div style={{ fontSize: 12, color: "var(--ink-muted)", lineHeight: 1.55 }}>
          原理说明：传统方案把整层（含 Attention + KV Cache）溢出到内存或 Windows 共享显存，速度暴跌至 8–21 tok/s 且拖卡桌面；Cosmic v2.5 自动读取 GGUF 结构，把全部 Attention/SSM、共享专家与 KV Cache 100% 锁在高速显存，仅将超出显存的那几层路由专家精准分层至内存。
        </div>
      </section>

      {/* Sudo Password Modal for Remote / Non-NOPASSWD Nodes */}
      {sudoPromptAddon && (
        <div
          style={{
            position: "fixed",
            inset: 0,
            zIndex: 80,
            background: "rgba(9, 17, 31, 0.55)",
            backdropFilter: "blur(6px)",
            display: "grid",
            placeItems: "center",
            padding: 20,
          }}
        >
          <form
            className="glass-card hud-card"
            onSubmit={submitSudoInstall}
            style={{ width: "min(440px, 100%)", padding: 22, display: "flex", flexDirection: "column", gap: 14 }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 800, fontSize: 15 }}>
                <IconLock size={16} />
                管理员提权授权 · {sudoPromptAddon.name}
              </div>
              <button type="button" className="btn btn-sm" onClick={() => setSudoPromptAddon(null)}>
                <IconX size={14} />
              </button>
            </div>
            <p style={{ margin: 0, fontSize: 12.5, color: "var(--ink-secondary)", lineHeight: 1.55 }}>
              输入一次本机 Linux 管理员密码（仅在内存中透传给 `sudo -S`，绝不落盘或记录日志），后台将自动完成安装。
            </p>
            <input
              type="password"
              className="input"
              placeholder="输入管理员 sudo 密码..."
              value={sudoPassword}
              onChange={(e) => setSudoPassword(e.target.value)}
              autoFocus
              required
            />
            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
              <button type="button" className="btn" onClick={() => setSudoPromptAddon(null)}>取消</button>
              <button type="submit" className="btn btn-primary" disabled={sudoBusy || !sudoPassword}>
                {sudoBusy ? "正在授权启动..." : "确认并自动安装"}
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
};
