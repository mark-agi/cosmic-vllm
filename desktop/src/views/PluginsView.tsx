import React, { useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api } from "../lib/api";
import type { AddonItem, AddonTask, DriverCheckResult, EngineInfo, HardwareSnapshot, PluginsPayload } from "../types";
import { IconBolt, IconDownload, IconLock, IconRefresh, IconShield, IconX } from "../components/Icons";

interface Props {
  hardware: HardwareSnapshot | null;
  engines: EngineInfo[];
  plugins: PluginsPayload | null;
  edition: "windows" | "linux";
  onRefresh: () => void;
}

export const PluginsView: React.FC<Props> = ({ hardware, engines, plugins, edition, onRefresh }) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [installingAddonId, setInstallingAddonId] = useState<string | null>(null);
  const [installingEngineId, setInstallingEngineId] = useState<string | null>(null);
  const [driverCheckBusy, setDriverCheckBusy] = useState(false);
  const [driverReport, setDriverReport] = useState<DriverCheckResult | null>(null);
  const [activeTask, setActiveTask] = useState<AddonTask | null>(null);
  const [toast, setToast] = useState<{ ok: boolean; message: string } | null>(null);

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

  const visibleAddons = (plugins?.addons || []).filter((a) => {
    if (edition === "windows" && (a.id === "gpu_unlock" || a.linux_only)) return false;
    return true;
  });

  const ramPct = hardware ? Math.round(hardware.ram.used_pct) : 0;
  const bareGpus = hardware?.bare_gpus || [];

  return (
    <div ref={rootRef} className="page-scroll scroll-area">
      <div className="page-header">
        <div>
          <p className="page-eyebrow">HARDWARE TELEMETRY & ADD-ONS</p>
          <h1 className="page-title">
            {edition === "linux" ? "硬件监控 · 五大内核与驱动 / ToDesk 扩展" : "硬件监控 · 四大内核与驱动 / ToDesk 扩展"}
          </h1>
          <p className="page-sub">
            实时监测 CPU / GPU / 显存 / 裸卡 PCIe 识别 · 内核支持开机即用与一键自动部署，驱动 / GPU Unlock / ToDesk 全程后台一键完成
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

      {/* Core Inference Engines — Truthful Status + Real One-Click Deploy */}
      <section style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
          <h2 style={{ margin: 0, fontSize: 15.5, fontWeight: 800 }}>
            ⚙️ 推理引擎内核状态（如实展示就绪状态，支持缺失组件一键后台自动安装）
          </h2>
          <span className="tag cyan">多模式开箱联动 · 不虚标</span>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(230px, 1fr))", gap: 14 }}>
          {engines.map((eng) => {
            const inst = eng.install_state;
            const isInstalling = inst?.status === "installing" || installingEngineId === eng.id;
            return (
              <div key={eng.id} className="glass-card hw-card-anim" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 6 }}>
                  <div style={{ fontWeight: 800, fontSize: 14, whiteSpace: "nowrap" }}>{eng.name}</div>
                  <span className={`tag ${eng.available ? "ok" : isInstalling ? "cyan" : "warn"}`}>
                    {isInstalling ? `部署中 ${inst?.progress || 0}%` : eng.status_label || (eng.available ? "已就绪" : "待安装")}
                  </span>
                </div>
                <div style={{ fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.5 }}>{eng.description}</div>
                <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                  {eng.formats.map((f) => (
                    <span key={f} className="tag" style={{ height: 20, fontSize: 10.5 }}>
                      {f.toUpperCase()}
                    </span>
                  ))}
                  {eng.linux_exclusive && <span className="tag indigo" style={{ height: 20, fontSize: 10.5 }}>Linux 独占</span>}
                  {eng.supports_moe_offload && <span className="tag cyan" style={{ height: 20, fontSize: 10.5 }}>MoE 卸载</span>}
                </div>
                {inst?.message && (
                  <div style={{ fontSize: 11, color: inst.status === "failed" ? "var(--danger)" : "var(--cyan-600)" }}>
                    {inst.message}
                  </div>
                )}
                {!eng.available && eng.installable && (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    style={{ marginTop: "auto" }}
                    disabled={isInstalling}
                    onClick={() => handleInstallEngine(eng.id)}
                  >
                    <IconDownload size={13} />
                    {isInstalling ? "正在后台安装..." : `一键部署 ${eng.name}`}
                  </button>
                )}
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
            🧩 驱动、GPU Unlock 与 ToDesk 一键安装中心
          </h2>
          <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>
            点击直接后台自动安装并实时回显日志 · 无需手动打开终端复制命令
          </span>
        </div>

        <div className="grid-2">
          {visibleAddons.map((addon) => (
            <div
              key={addon.id}
              className={`glass-card interactive hw-card-anim ${addon.id === "gpu_unlock" || addon.id === "todesk_addon" ? "hud-card" : ""}`}
              style={{ display: "flex", flexDirection: "column", gap: 10 }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 10 }}>
                <div>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <span style={{ fontWeight: 800, fontSize: 15 }}>{addon.name}</span>
                    {addon.linux_only && <span className="tag indigo">Linux 独占</span>}
                    {addon.requires_sudo && <span className="tag">系统提权自动执行</span>}
                  </div>
                  <div style={{ fontSize: 12.5, color: "var(--ink-secondary)", marginTop: 4, lineHeight: 1.55 }}>
                    {addon.summary}
                  </div>
                </div>
                <span className={`tag ${addon.installed ? "ok" : "cyan"}`}>
                  {addon.installed ? "已安装" : "可一键安装"}
                </span>
              </div>

              <div style={{ marginTop: "auto", display: "flex", gap: 8, paddingTop: 4 }}>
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
              </div>
            </div>
          ))}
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
