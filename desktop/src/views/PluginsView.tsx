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
import {
  IconAlertTriangle,
  IconBolt,
  IconCheck,
  IconCpu,
  IconDownload,
  IconLock,
  IconRefresh,
  IconSearch,
  IconSettings,
  IconShield,
  IconX,
} from "../components/Icons";

interface Props {
  hardware: HardwareSnapshot | null;
  engines: EngineInfo[];
  plugins: PluginsPayload | null;
  runtime?: RuntimeStatus | null;
  edition: "windows" | "linux";
  onRefresh: () => void;
}

function handleCardPointerMove(e: React.MouseEvent<HTMLElement>) {
  const rect = e.currentTarget.getBoundingClientRect();
  e.currentTarget.style.setProperty("--mx", `${e.clientX - rect.left}px`);
  e.currentTarget.style.setProperty("--my", `${e.clientY - rect.top}px`);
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
  const [sudoPromptAddon, setSudoPromptAddon] = useState<AddonItem | null>(null);
  const [sudoPassword, setSudoPassword] = useState("");
  const [sudoBusy, setSudoBusy] = useState(false);

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.from(".hw-card-anim", {
          y: 10,
          opacity: 0,
          duration: 0.3,
          stagger: 0.04,
          ease: "power2.out",
          clearProps: "transform,opacity",
        });
      });
    },
    { scope: rootRef, dependencies: [edition] },
  );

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

  const visibleAddons = plugins?.addons || [];
  const pendingItems = plugins?.pending_required_items || [];
  const pendingCount = plugins?.pending_required_count || 0;
  const primaryGpu = hardware?.gpus?.[0];
  const gpuVramPct = primaryGpu && primaryGpu.vram_total_mib > 0
    ? Math.round((primaryGpu.vram_used_mib / primaryGpu.vram_total_mib) * 100)
    : 0;
  const primaryDisk = hardware?.disks?.[0];
  const bareGpus = hardware?.bare_gpus || [];

  return (
    <div ref={rootRef} className="page-scroll scroll-area" style={{ gap: 22 }}>
      {/* Clean Page Header */}
      <div className="page-header">
        <div>
          <p className="page-eyebrow">ENGINES & HARDWARE</p>
          <h1 className="page-title">引擎与硬件</h1>
          <p className="page-sub">本机硬件概览、五大推理引擎与实测速度对比</p>
        </div>

        <div style={{ display: "flex", gap: 8 }}>
          <button type="button" className="btn btn-primary" onClick={handleCheckDriver} disabled={driverCheckBusy}>
            <IconShield size={14} />
            {driverCheckBusy ? "检测中…" : "检查驱动"}
          </button>
          <button type="button" className="btn" onClick={onRefresh}>
            <IconRefresh size={14} />
            刷新
          </button>
        </div>
      </div>

      {/* Required Components Alert Banner */}
      {pendingCount > 0 && (
        <section
          className="glass-card"
          style={{
            padding: "13px 16px",
            borderColor: "rgba(181, 63, 55, 0.34)",
            background: "var(--danger-soft)",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 12,
            flexWrap: "wrap",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <span style={{ fontWeight: 600, fontSize: 13.5, color: "var(--danger)", display: "inline-flex", alignItems: "center", gap: 6 }}>
              <IconAlertTriangle size={15} />
              有 {pendingCount} 项必装基础组件尚未安装
            </span>
            {pendingItems.map((it) => (
              <span key={it.id} className="tag danger">{it.name}</span>
            ))}
          </div>
          {pendingItems.some((it) => it.id === "cosmic_core") && (
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={installingEngineId !== null}
              onClick={() => handleInstallEngine("cosmic_turbo")}
            >
              <IconDownload size={13} /> 一键安装核心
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
            borderColor: driverReport.driver_installed ? "rgba(63, 115, 84, 0.32)" : "rgba(168, 100, 29, 0.35)",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 12,
            flexWrap: "wrap",
          }}
        >
          <div>
            <div style={{ fontWeight: 600, fontSize: 13.5, color: driverReport.driver_installed ? "var(--ok)" : "var(--warn)", display: "inline-flex", alignItems: "center", gap: 6 }}>
              <IconSearch size={14} /> 显卡与驱动检测结果
            </div>
            <div style={{ fontSize: 12.5, color: "var(--ink-secondary)", marginTop: 3 }}>{driverReport.message}</div>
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
              <IconDownload size={13} /> 自动安装推荐驱动
            </button>
          )}
        </section>
      )}

      {/* SECTION 1: Unified Single-Card Hardware Overview (Calm, Scannable, Zero Box Clutter!) */}
      <section className="glass-card hw-card-anim" style={{ padding: "20px 22px", display: "flex", flexDirection: "column", gap: 16 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <span
              style={{
                width: 40,
                height: 40,
                borderRadius: 11,
                background: "var(--surface-subtle)",
                border: "1px solid var(--line-strong)",
                display: "grid",
                placeItems: "center",
                color: "var(--ink)",
              }}
            >
              <IconCpu size={19} />
            </span>
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                <span style={{ fontWeight: 600, fontSize: 16, color: "var(--ink)" }}>
                  {primaryGpu
                    ? `${hardware && hardware.gpus.length > 1 ? `${hardware.gpus.length}× ` : ""}${primaryGpu.name}`
                    : bareGpus.length > 0
                      ? `${bareGpus[0].name}（未装驱动）`
                      : "本机算力环境"}
                </span>
                {primaryGpu && (
                  <span className="tag" style={{ fontFamily: "var(--font-mono)" }}>
                    PCIe Gen{primaryGpu.pcie_gen} ×{primaryGpu.pcie_width}
                  </span>
                )}
              </div>
              <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 2 }}>
                {hardware?.os || edition.toUpperCase()} · {hardware?.hostname || "Workstation"}
              </div>
            </div>
          </div>

          {primaryGpu && (
            <div style={{ display: "flex", alignItems: "center", gap: 18, flexWrap: "wrap", fontFamily: "var(--font-mono)", fontSize: 12.5 }}>
              <span>
                <span style={{ color: "var(--ink-muted)" }}>负载 </span>
                <strong>{primaryGpu.utilization_pct}%</strong>
              </span>
              <span>
                <span style={{ color: "var(--ink-muted)" }}>温度 </span>
                <strong>{primaryGpu.temperature_c}°C</strong>
              </span>
              <span>
                <span style={{ color: "var(--ink-muted)" }}>功耗 </span>
                <strong>{Math.round(primaryGpu.power_draw_w)}W</strong>
              </span>
            </div>
          )}
        </div>

        {primaryGpu && (
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 6 }}>
              <span style={{ color: "var(--ink-muted)" }}>显存占用</span>
              <span style={{ fontFamily: "var(--font-mono)", fontWeight: 600 }}>
                {(primaryGpu.vram_used_mib / 1024).toFixed(1)} / {(primaryGpu.vram_total_mib / 1024).toFixed(0)} GiB ({gpuVramPct}%)
              </span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${gpuVramPct}%` }} />
            </div>
          </div>
        )}

        {/* Clean 4-Column Hairline Spec Row */}
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(4, minmax(0, 1fr))",
            gap: 14,
            paddingTop: 14,
            borderTop: "1px solid var(--line)",
          }}
        >
          <div>
            <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>处理器 CPU</div>
            <div style={{ fontWeight: 600, fontSize: 13, color: "var(--ink)", marginTop: 4, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={hardware?.cpu_model}>
              {hardware?.cpu_model || "—"}
            </div>
            <div style={{ fontSize: 11.5, color: "var(--ink-muted)", marginTop: 2 }}>{hardware?.cpu_count || 0} 线程</div>
          </div>

          <div>
            <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>系统内存 RAM</div>
            <div style={{ fontFamily: "var(--font-mono)", fontWeight: 600, fontSize: 13.5, color: "var(--ink)", marginTop: 4 }}>
              {hardware ? `${hardware.ram.used_gib.toFixed(1)} / ${hardware.ram.total_gib.toFixed(0)} GiB` : "—"}
            </div>
            <div style={{ fontSize: 11.5, color: "var(--accent)", marginTop: 2 }}>
              联合算力池 {hardware?.unified_budget_gib.toFixed(1) || 0} GiB
            </div>
          </div>

          <div>
            <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>驱动与 CUDA</div>
            <div style={{ fontFamily: "var(--font-mono)", fontWeight: 600, fontSize: 13.5, color: "var(--ink)", marginTop: 4 }}>
              Driver {hardware?.driver_version || "未安装"}
            </div>
            <div style={{ fontSize: 11.5, color: "var(--ok)", marginTop: 2 }}>
              CUDA {hardware?.cuda_version || "待安装"}
            </div>
          </div>

          <div>
            <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>模型磁盘空间</div>
            <div style={{ fontFamily: "var(--font-mono)", fontWeight: 600, fontSize: 13.5, color: "var(--ink)", marginTop: 4 }}>
              {primaryDisk ? `${primaryDisk.mount} 剩余 ${primaryDisk.free_gib.toFixed(0)}G` : "—"}
            </div>
            <div style={{ fontSize: 11.5, color: "var(--ink-muted)", marginTop: 2 }}>
              共 {hardware?.disks?.length || 0} 卷可用
            </div>
          </div>
        </div>
      </section>

      {/* SECTION 2: 5 Inference Engines with Interactive Hover Motion & Cursor Spotlight */}
      <section style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="section-heading">
          <div>
            <h2 className="section-title">五大推理引擎</h2>
            <p className="section-desc">共享官方核心，悬停预览并支持一键部署</p>
          </div>
          <span className="tag">官方高速源</span>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(195px, 1fr))", gap: 12 }}>
          {engines.map((eng) => {
            const inst = eng.install_state;
            const isInstalling = inst?.status === "installing" || installingEngineId === eng.id;
            const isLinuxOnlyOnWin = eng.available_on_edition === false || (edition === "windows" && eng.linux_exclusive);
            const isRequiredMissing = !eng.available && !isLinuxOnlyOnWin && ["standard", "cosmic_turbo", "cosmic_compress"].includes(eng.id);
            return (
              <div
                key={eng.id}
                onMouseMove={handleCardPointerMove}
                className="glass-card interactive-tile hw-card-anim"
                style={{
                  display: "flex",
                  flexDirection: "column",
                  gap: 10,
                  cursor: "default",
                  borderColor: isRequiredMissing ? "rgba(181, 63, 55, 0.35)" : undefined,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                  <span
                    style={{
                      fontWeight: 600,
                      fontSize: 13.5,
                      color: "var(--ink)",
                      whiteSpace: "nowrap",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                    }}
                    title={eng.name}
                  >
                    {eng.id === "standard" ? "llama.cpp 引擎" : eng.name}
                  </span>
                  <span className={`tag ${eng.available ? "ok" : isLinuxOnlyOnWin ? "indigo" : isInstalling ? "cyan" : "warn"}`} style={{ flexShrink: 0 }}>
                    {isInstalling
                      ? `${inst?.progress || 0}%`
                      : isLinuxOnlyOnWin
                        ? "Linux"
                        : eng.status_label || (eng.available ? "就绪" : "待装")}
                  </span>
                </div>

                <div style={{ fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.55 }}>
                  {eng.role || eng.description}
                </div>

                <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                  {eng.formats.map((f) => (
                    <span key={f} className="tag" style={{ height: 20, fontSize: 10.5 }}>
                      {f.toUpperCase()}
                    </span>
                  ))}
                  {eng.supports_moe_offload && <span className="tag cyan" style={{ height: 20, fontSize: 10.5 }}>MoE 分层</span>}
                </div>

                {isInstalling && (
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${Math.max(6, inst?.progress || 8)}%` }} />
                  </div>
                )}

                {isLinuxOnlyOnWin ? (
                  <button
                    type="button"
                    className="btn btn-sm"
                    style={{ marginTop: "auto" }}
                    onClick={() => window.open("https://cosmicagi.cn/software#cosmic-vllm", "_blank", "noopener,noreferrer")}
                  >
                    获取 Linux 版
                  </button>
                ) : eng.available ? (
                  <div
                    style={{
                      marginTop: "auto",
                      padding: "6px 10px",
                      borderRadius: 8,
                      background: "var(--ok-soft)",
                      border: "1px solid rgba(63, 115, 84, 0.24)",
                      color: "var(--ok)",
                      fontSize: 12,
                      fontWeight: 600,
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      gap: 5,
                    }}
                  >
                    <IconCheck size={13} /> 已就绪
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
                    {isInstalling ? `部署中 ${inst?.progress || 0}%` : "一键部署"}
                  </button>
                ) : null}
              </div>
            );
          })}
        </div>
      </section>

      {/* Active Background Task & Toast */}
      {activeTask && (
        <section className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontWeight: 600, fontSize: 14, display: "inline-flex", alignItems: "center", gap: 7 }}>
              <IconSettings size={15} /> {activeTask.title} · {activeTask.message}
            </span>
            <span className={`tag ${activeTask.status === "completed" ? "ok" : activeTask.status === "failed" ? "danger" : "cyan"}`}>
              {activeTask.status === "completed" ? "已完成" : activeTask.status === "failed" ? "失败" : `${activeTask.progress}%`}
            </span>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${activeTask.progress}%` }} />
          </div>
          {activeTask.logs.length > 0 && (
            <pre className="code-block scroll-area" style={{ maxHeight: 160, fontSize: 11.5 }}>{activeTask.logs.join("\n")}</pre>
          )}
        </section>
      )}

      {toast && (
        <div className="glass-card" style={{ padding: "11px 15px", color: toast.ok ? "var(--ok)" : "var(--warn)", fontSize: 13 }}>
          {toast.message}
        </div>
      )}

      {/* SECTION 3: Per-Machine Speed Matrix & Benchmark */}
      {speedMatrix && (
        <section style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div className="section-heading">
            <div>
              <h2 className="section-title">本机速度预估与实测</h2>
              <p className="section-desc">
                {speedMatrix.gpu_name} · {speedMatrix.model_name}（{Math.round(speedMatrix.context_length / 1024)}K 上下文）
              </p>
            </div>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={benchBusy || runtime?.status !== "ready"}
              onClick={handleRunBenchmark}
            >
              <IconBolt size={13} />
              {benchBusy ? "实测中…" : runtime?.status === "ready" ? "一键本机测速" : "加载模型后可测速"}
            </button>
          </div>

          {benchErr && <div className="tag danger" style={{ alignSelf: "flex-start" }}>{benchErr}</div>}

          {benchResult && (
            <div
              className="glass-card"
              style={{
                padding: "12px 16px",
                borderColor: "rgba(63, 115, 84, 0.32)",
                background: "var(--ok-soft)",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                flexWrap: "wrap",
                gap: 10,
              }}
            >
              <span style={{ fontSize: 12.5, fontWeight: 600, color: "var(--ok)" }}>
                真机实测：{benchResult.engine_label} · {benchResult.model}
              </span>
              <div style={{ display: "flex", gap: 8 }}>
                <span className="tag ok" style={{ fontFamily: "var(--font-mono)", fontWeight: 700 }}>{benchResult.tps} tok/s</span>
                <span className="tag" style={{ fontFamily: "var(--font-mono)" }}>首字 {Math.round(benchResult.ttft_ms)} ms</span>
              </div>
            </div>
          )}

          <div className="glass-table-wrap">
            <table className="glass-table">
              <thead>
                <tr>
                  <th>推理模式</th>
                  <th>本机预估速度</th>
                  <th>预计显存 / 内存</th>
                  <th>分层说明</th>
                </tr>
              </thead>
              <tbody>
                {Object.values(speedMatrix.modes).map((m) => {
                  const isCosmic = m.engine_id.startsWith("cosmic_");
                  return (
                    <tr key={m.engine_id} style={{ background: isCosmic ? "var(--accent-soft)" : undefined }}>
                      <td style={{ fontWeight: 600 }}>{m.engine_label}</td>
                      <td style={{ fontFamily: "var(--font-mono)", fontWeight: 600, color: isCosmic ? "var(--ok)" : "var(--ink-secondary)" }}>
                        {m.estimated_tps_range}
                      </td>
                      <td style={{ fontFamily: "var(--font-mono)", color: "var(--ink-secondary)" }}>
                        {m.vram_est_gib.toFixed(1)}G 显存 · {m.ram_est_gib.toFixed(1)}G 内存
                      </td>
                      <td style={{ color: "var(--ink-secondary)" }}>{m.speed_note}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* SECTION 4: Acceleration Addons & Companion Tools */}
      <section style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="section-heading">
          <div>
            <h2 className="section-title">加速组件与工具</h2>
            <p className="section-desc">驱动、FlashAttention、GPU Unlock 与远程运维伴侣</p>
          </div>
        </div>

        <div className="grid-2">
          {visibleAddons.map((addon) => {
            const isLinuxOnlyOnWin = !addon.available_on_edition && addon.linux_only;
            const isBuiltinReady = Boolean(addon.installed && addon.builtin_ready);
            return (
              <div
                key={addon.id}
                onMouseMove={handleCardPointerMove}
                className="glass-card interactive-tile hw-card-anim"
                style={{ display: "flex", flexDirection: "column", gap: 10 }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 10 }}>
                  <div>
                    <div style={{ fontWeight: 600, fontSize: 14.5, color: "var(--ink)" }}>{addon.name}</div>
                    <div style={{ fontSize: 12.5, color: "var(--ink-secondary)", marginTop: 4, lineHeight: 1.55 }}>
                      {addon.summary}
                    </div>
                  </div>
                  <span className={`tag ${addon.installed ? "ok" : isLinuxOnlyOnWin ? "indigo" : ""}`}>
                    {addon.installed ? "已安装" : isLinuxOnlyOnWin ? "Linux" : "待安装"}
                  </span>
                </div>

                <div style={{ marginTop: "auto", paddingTop: 4 }}>
                  {isBuiltinReady ? (
                    <div
                      style={{
                        padding: "7px 12px",
                        borderRadius: 9,
                        background: "var(--ok-soft)",
                        border: "1px solid rgba(63, 115, 84, 0.25)",
                        color: "var(--ok)",
                        fontSize: 12,
                        fontWeight: 600,
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "center",
                        gap: 6,
                      }}
                    >
                      <IconCheck size={13} /> 已内置自动启用
                    </div>
                  ) : isLinuxOnlyOnWin ? (
                    <button
                      type="button"
                      className="btn btn-sm"
                      style={{ width: "100%" }}
                      onClick={() => window.open(addon.download_url || "https://cosmicagi.cn/software#cosmic-vllm", "_blank", "noopener,noreferrer")}
                    >
                      获取 Linux 版
                    </button>
                  ) : (
                    <button
                      type="button"
                      className={`btn btn-sm ${addon.installed ? "" : "btn-primary"}`}
                      style={{ width: "100%" }}
                      disabled={installingAddonId === addon.id}
                      onClick={() => handleInstallAddon(addon)}
                    >
                      {addon.id === "gpu_unlock" ? <IconBolt size={13} /> : <IconDownload size={13} />}
                      {installingAddonId === addon.id ? "启动中…" : addon.action_label}
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Sudo Modal */}
      {sudoPromptAddon && (
        <div
          style={{
            position: "fixed",
            inset: 0,
            zIndex: 80,
            background: "rgba(25, 24, 21, 0.42)",
            backdropFilter: "blur(4px)",
            display: "grid",
            placeItems: "center",
            padding: 20,
          }}
        >
          <form
            className="glass-card"
            onSubmit={submitSudoInstall}
            style={{ width: "min(420px, 100%)", padding: 22, display: "flex", flexDirection: "column", gap: 14 }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ display: "inline-flex", alignItems: "center", gap: 8, fontWeight: 600, fontSize: 15 }}>
                <IconLock size={15} /> 管理员授权 · {sudoPromptAddon.name}
              </span>
              <button type="button" className="btn btn-sm" onClick={() => setSudoPromptAddon(null)}>
                <IconX size={14} />
              </button>
            </div>
            <p style={{ margin: 0, fontSize: 12.5, color: "var(--ink-secondary)", lineHeight: 1.55 }}>
              输入本机管理员密码以完成后台自动安装（仅内存中透传，不落盘）。
            </p>
            <input
              type="password"
              className="input"
              placeholder="输入管理员 sudo 密码…"
              value={sudoPassword}
              onChange={(e) => setSudoPassword(e.target.value)}
              autoFocus
              required
            />
            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
              <button type="button" className="btn" onClick={() => setSudoPromptAddon(null)}>取消</button>
              <button type="submit" className="btn btn-primary" disabled={sudoBusy || !sudoPassword}>
                {sudoBusy ? "授权中…" : "确认安装"}
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
};
