import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api } from "../lib/api";
import { driverPlan, gpuInventoryKey } from "../lib/gpuInventory";
import type {
  AddonItem,
  AddonTask,
  AppEdition,
  DriverCheckResult,
  EngineInfo,
  FinetuneStatus,
  HardwareSnapshot,
  HardwareSpeedMatrix,
  MediaStudioStatus,
  PluginsPayload,
  RuntimeStatus,
} from "../types";
import {
  IconAlertTriangle,
  IconArrowUpRight,
  IconAvatar,
  IconBolt,
  IconCheck,
  IconCpu,
  IconDownload,
  IconFinetune,
  IconImage,
  IconLock,
  IconMic,
  IconPlay,
  IconRefresh,
  IconSearch,
  IconSettings,
  IconShield,
  IconVideo,
  IconX,
} from "../components/Icons";

const DRIVER_LABELS: Record<string, string> = {
  ready: "驱动正常",
  blocked: "暂不可安装",
  review: "需人工核对",
  available: "有可用驱动",
  reboot: "需重启复检",
  empty: "未检测到 NVIDIA 显卡",
  manual: "手动检查驱动",
};

interface Props {
  hardware: HardwareSnapshot | null;
  engines: EngineInfo[];
  plugins: PluginsPayload | null;
  runtime?: RuntimeStatus | null;
  edition: AppEdition;
  onRefresh: () => void;
  onOpenFinetune?: () => void;
  onOpenMediaTab?: (subTab: "image" | "video" | "speech" | "avatar" | "engines") => void;
}

function handleCardPointerMove(e: React.MouseEvent<HTMLElement>) {
  const rect = e.currentTarget.getBoundingClientRect();
  e.currentTarget.style.setProperty("--mx", `${e.clientX - rect.left}px`);
  e.currentTarget.style.setProperty("--my", `${e.clientY - rect.top}px`);
}

export const PluginsView: React.FC<Props> = ({ hardware, engines, plugins, runtime, edition, onRefresh, onOpenFinetune, onOpenMediaTab }) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [installingAddonId, setInstallingAddonId] = useState<string | null>(null);
  const [installingEngineId, setInstallingEngineId] = useState<string | null>(null);
  const inventoryKey = gpuInventoryKey(edition, hardware);
  const [driverRevision, setDriverRevision] = useState(0);
  const driverGeneration = useRef(0);
  const [driverCheckBusy, setDriverCheckBusy] = useState(false);
  const [driverError, setDriverError] = useState("");
  const [driverReport, setDriverReport] = useState<DriverCheckResult | null>(null);
  const [activeTask, setActiveTask] = useState<AddonTask | null>(null);
  const [toast, setToast] = useState<{ ok: boolean; message: string } | null>(null);
  const [speedMatrix, setSpeedMatrix] = useState<HardwareSpeedMatrix | null>(null);
  const [finetuneSt, setFinetuneSt] = useState<FinetuneStatus | null>(null);
  const [finetuneBusy, setFinetuneBusy] = useState(false);
  const [mediaSt, setMediaSt] = useState<MediaStudioStatus | null>(null);
  const [mediaInstBusyId, setMediaInstBusyId] = useState<string | null>(null);
  const [sudoPrompt, setSudoPrompt] = useState<{ addon: AddonItem; planId?: string } | null>(null);
  const sudoPromptAddon = sudoPrompt?.addon;
  const closeSudoPrompt = () => {
    setSudoPrompt(null);
    setSudoPassword("");
  };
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
    let disposed = false;
    setSpeedMatrix(null);
    const activeCtx = runtime?.context_length || 32768;
    const activeMid = runtime?.model?.id || "";
    api
      .hardwareSpeedMatrix(activeMid, activeCtx)
      .then((res) => { if (!disposed) setSpeedMatrix(res); })
      .catch(() => {});
    return () => { disposed = true; };
  }, [inventoryKey, hardware?.total_vram_gib, runtime?.model?.id, runtime?.context_length]);

  useEffect(() => {
    api
      .finetuneStatus(edition)
      .then((st) => setFinetuneSt(st))
      .catch(() => {});
    api
      .mediaStatus(edition)
      .then((st) => setMediaSt(st))
      .catch(() => {});
  }, [edition, runtime?.status]);

  useEffect(() => {
    const busy = mediaSt?.engines.some((e) => e.installing);
    if (!busy) return;
    const t = window.setInterval(() => {
      api.mediaStatus(edition).then((st) => setMediaSt(st)).catch(() => {});
    }, 1800);
    return () => window.clearInterval(t);
  }, [mediaSt, edition]);

  const handleInstallMediaEngine = async (engId: string) => {
    setMediaInstBusyId(engId);
    setToast(null);
    try {
      const res = await api.mediaInstallEngine(engId, edition);
      setMediaSt(res.status);
      setToast({ ok: true, message: "已开始后台初始化多模态引擎独立运行环境" });
    } catch (e) {
      setToast({ ok: false, message: e instanceof Error ? e.message : String(e) });
    } finally {
      setMediaInstBusyId(null);
    }
  };

  const handleOpenOrStartFinetune = async () => {
    if (edition === "macos" || finetuneSt?.backend === "apple_mlx") {
      onOpenFinetune?.();
      return;
    }
    if (!finetuneSt?.installed) {
      onOpenFinetune?.();
      return;
    }
    if (finetuneSt.running) {
      onOpenFinetune?.();
      return;
    }
    setFinetuneBusy(true);
    setToast(null);
    try {
      const st = await api.finetuneStart(finetuneSt.port || 7860);
      setFinetuneSt(st);
      onOpenFinetune?.();
    } catch (e) {
      setToast({ ok: false, message: `启动微调界面失败：${e instanceof Error ? e.message : String(e)}` });
      onOpenFinetune?.();
    } finally {
      setFinetuneBusy(false);
    }
  };

  useEffect(() => {
    if (!activeTask || activeTask.status !== "running") return;
    const t = window.setInterval(() => {
      api
        .addonTaskDetail(activeTask.id)
        .then((next) => {
          setActiveTask(next);
          if (next.status !== "running") {
            if (next.addon_id === "nvidia_driver") setDriverRevision(v => v + 1);
            onRefresh();
          }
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

  const refreshRef = useRef(onRefresh);
  useLayoutEffect(() => { refreshRef.current = onRefresh; }, [onRefresh]);

  useLayoutEffect(() => {
    const generation = ++driverGeneration.current;
    setDriverError("");
    setDriverReport(null);
    if (sudoPrompt?.planId) closeSudoPrompt();
    if (!inventoryKey || edition === "macos") {
      setDriverCheckBusy(false);
      return;
    }
    const controller = new AbortController();
    setDriverCheckBusy(true);
    // Defer the request so a StrictMode remount does not issue a second scan.
    const timer = window.setTimeout(async () => {
      try {
        const result = await api.checkDriver(edition, controller.signal);
        if (controller.signal.aborted || generation !== driverGeneration.current) return;
        setDriverReport(result);
        refreshRef.current();
      } catch (e) {
        if (!controller.signal.aborted && generation === driverGeneration.current) {
          setDriverError(e instanceof Error ? e.message : String(e));
        }
      } finally {
        if (!controller.signal.aborted && generation === driverGeneration.current) setDriverCheckBusy(false);
      }
    }, 100);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
      driverGeneration.current++;
    };
  }, [edition, inventoryKey, driverRevision]);

  const handleCheckDriver = () => {
    setToast(null);
    setDriverRevision(v => v + 1);
    if (!inventoryKey) onRefresh();
  };

  const plan = driverPlan(edition, hardware, driverReport);
  const driverAddon = plugins?.addons?.find(a => a.id === "nvidia_driver");
  const driverInstalling = installingAddonId === "nvidia_driver" ||
    (activeTask?.addon_id === "nvidia_driver" && activeTask.status === "running");
  const driverStatus = driverReport?.status === "available" && !plan ? "review" : driverReport?.status;
  const driverLabel = DRIVER_LABELS[driverStatus ?? ""] ?? "驱动检测结果";

  const handleInstallAddon = async (addon: AddonItem, pwd = "", planId?: string) => {
    const isDriver = addon.id === "nvidia_driver";
    if (isDriver && (!plan || plan.id !== planId || driverInstalling || driverCheckBusy)) {
      handleCheckDriver();
      return;
    }
    const generation = driverGeneration.current;
    setInstallingAddonId(addon.id);
    setToast(null);
    try {
      const res = await api.installAddon(addon.id, edition, pwd, planId);
      if (res.needs_sudo_password) {
        if (isDriver && generation !== driverGeneration.current) return;
        setSudoPrompt({ addon, planId });
        setSudoPassword("");
        return;
      }
      if (res.task) {
        setActiveTask(res.task);
        if (isDriver) setDriverReport(null);
      } else {
        setToast({ ok: res.ok, message: res.message });
        if (isDriver) setDriverRevision(v => v + 1);
      }
      if (res.open_url && !isDriver) {
        window.open(res.open_url, "_blank", "noopener,noreferrer");
      }
      onRefresh();
    } catch (e) {
      setToast({ ok: false, message: e instanceof Error ? e.message : String(e) });
    } finally {
      setInstallingAddonId(null);
    }
  };

  const confirmDriverInstall = () => {
    if (!plan || !driverAddon || driverCheckBusy || driverInstalling) return;
    const message = [
      "确认安装 NVIDIA 驱动？", plan.spec, ...plan.changes,
      "安装会更改系统驱动。请先保存工作并停止推理任务。安装完成后需要手动重启电脑。",
    ].join("\n");
    if (window.confirm(message)) void handleInstallAddon(driverAddon, "", plan.id);
  };

  const confirmUnlockRollback = (addon: AddonItem) => {
    if (addon.id !== "gpu_unlock" || !addon.can_rollback || edition !== "linux") return;
    if (window.confirm("确认备份启动设置并在下次重启后禁用 GPU Unlock？已安装文件将保留。")) {
      void handleInstallAddon({ ...addon, id: "gpu_unlock_rollback", name: "停用 GPU Unlock" });
    }
  };

  const submitSudoInstall = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!sudoPrompt || !sudoPassword || sudoBusy) return;
    const { addon, planId } = sudoPrompt;
    const p = sudoPassword;
    closeSudoPrompt();
    setSudoBusy(true);
    try {
      await handleInstallAddon(addon, p, planId);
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

  const visibleAddons = (plugins?.addons || []).filter(addon =>
    addon.id === "nvidia_driver" || addon.can_install !== false || addon.installed || addon.can_rollback
  );
  const pendingItems = plugins?.pending_required_items || [];
  const pendingCount = plugins?.pending_required_count || 0;
  const boards = hardware?.gpus || [];
  const offline = hardware?.unavailable_gpus || [];
  const count = boards.length + offline.length;
  const primaryDisk = hardware?.disks?.[0];


  return (
    <div ref={rootRef} className="page-scroll scroll-area" style={{ gap: 22 }}>
      {/* Clean Page Header */}
      <div className="page-header">
        <h1 className="page-title">引擎与硬件</h1>

        <div style={{ display: "flex", gap: 8 }}>
          {edition !== "macos" && (
            <button type="button" className="btn btn-primary" onClick={handleCheckDriver} disabled={driverCheckBusy || driverInstalling}>
              <IconShield size={14} />
              {driverCheckBusy ? "检测中…" : "检查驱动"}
            </button>
          )}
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
          {(pendingItems.some((it) => it.id === "cosmic_core" || it.id === "cosmic_turbo")) && (
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={installingEngineId !== null}
              onClick={() => handleInstallEngine(edition === "macos" ? "cosmic_turbo" : "cosmic_suite")}
            >
              <IconDownload size={13} /> 一键自动安装专属引擎
            </button>
          )}
        </section>
      )}

      {driverError && (
        <div className="glass-card" role="alert" style={{ padding: 14, color: "var(--warn)" }}>
          驱动检查失败 · {driverError}
        </div>
      )}
      {driverReport && (
        <section className="glass-card" aria-live="polite"
          style={{ padding: "14px 16px", display: "flex", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
          <div style={{ flex: "1 1 300px", minWidth: 0, overflowWrap: "anywhere" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 7, fontWeight: 600, fontSize: 14,
              color: driverStatus === "ready" ? "var(--ok)" : driverStatus === "available" ? "var(--accent)" : "var(--warn)" }}>
              <IconShield size={15} /> {driverLabel}
            </div>
            <div style={{ fontSize: 12.5, color: "var(--ink-secondary)", marginTop: 5, lineHeight: 1.6 }}>
              {driverReport.status === "available" && !plan
                ? "设备清单或安装方案尚未核实，请重新检查驱动。"
                : driverReport.message}
            </div>
            {plan && (
              <details style={{ marginTop: 8, fontSize: 12.5 }}>
                <summary style={{ cursor: "pointer" }}>{plan.spec} · 安装后需重启</summary>
                <pre className="code-block scroll-area" style={{ maxHeight: 150, whiteSpace: "pre-wrap" }}>
                  {plan.changes.join("\n")}
                </pre>
              </details>
            )}
          </div>
          {plan && driverAddon && (
            <button type="button" className="btn btn-primary btn-sm" onClick={confirmDriverInstall}
              disabled={driverCheckBusy || installingAddonId !== null || activeTask?.status === "running" || Boolean(sudoPrompt)}>
              <IconDownload size={13} /> 核对并安装
            </button>
          )}
          {edition === "windows" && driverStatus !== "empty" && (
            <button type="button" className="btn btn-sm"
              onClick={() => window.open("https://www.nvidia.cn/drivers/lookup/", "_blank", "noopener,noreferrer")}>
              NVIDIA 官方驱动查询 <IconArrowUpRight size={13} />
            </button>
          )}
        </section>
      )}

      {/* SECTION 1: Brushed Titanium Hardware Overview Hero Card + Platform 3D Studio Art */}
      <section className="apple-titanium-card hw-card-anim" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 16 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 14, minWidth: 0 }}>
            <div
              style={{
                width: 82,
                height: 54,
                borderRadius: 14,
                overflow: "hidden",
                border: "1px solid var(--glass-border)",
                boxShadow: "0 8px 20px rgba(0, 0, 0, 0.16)",
                flexShrink: 0,
              }}
            >
              <img
                src={
                  hardware?.is_apple_silicon || edition === "macos"
                    ? "./art/apple-silicon-glass.jpg"
                    : "./art/gpu-cluster-glass.jpg"
                }
                alt={hardware?.is_apple_silicon || edition === "macos" ? "Apple Silicon" : "GPU Hardware"}
                style={{ width: "100%", height: "100%", objectFit: "cover", display: "block" }}
              />
            </div>
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                <span style={{ fontFamily: "var(--font-display)", fontWeight: 600, fontSize: 19, letterSpacing: "-0.025em", color: "var(--ink)" }}>
                  {count === 0 ? "未检测到可用显卡" : hardware?.is_apple_silicon ? boards[0]?.name : "图形处理器"}
                </span>
                {count > 0 && !hardware?.is_apple_silicon && (
                  <span className="tag">{count} 张显卡 · {boards.length} 张可计算</span>
                )}
              </div>
              <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 3 }}>
                {hardware?.os || edition.toUpperCase()} · {hardware?.hostname || "Workstation"}
              </div>
            </div>
          </div>
          {!!boards.length && !hardware?.is_apple_silicon && <span style={{ fontSize: 13, color: "var(--ink-secondary)" }}>
            可用显存 {hardware?.free_vram_gib.toFixed(1)} / {hardware?.total_vram_gib.toFixed(1)} GiB
          </span>}
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 300px), 1fr))", gap: 12 }}>
          {boards.map((gpu) => {
            const apple = hardware?.is_apple_silicon || gpu.unified_memory;
            const used = apple ? hardware?.ram.used_gib ?? 0 : gpu.vram_used_mib / 1024;
            const total = apple ? hardware?.ram.total_gib ?? 0 : gpu.vram_total_mib / 1024;
            return <article key={gpu.pci_bus_id || gpu.index} className="glass-card-subtle" style={{ padding: 16, minWidth: 0 }}>
              <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                <span className="tag" style={{ color: "var(--ok)" }}>{apple ? "Metal" : "GPU " + gpu.index}</span>
                <strong style={{ fontSize: 14 }}>{apple ? "统一内存" : gpu.name}</strong>
              </div>
              <div style={{ display: "flex", justifyContent: "space-between", gap: 8, margin: "16px 0 7px", fontSize: 12 }}>
                <span>{apple ? "内存占用" : "显存占用"}</span>
                <span style={{ fontVariantNumeric: "tabular-nums" }}>{used.toFixed(1)} / {total.toFixed(1)} GiB</span>
              </div>
              <div className="progress-track"><div className="progress-fill" style={{ width: Math.min(100, total ? used / total * 100 : 0) + "%" }} /></div>
              {!apple && <div style={{ display: "flex", flexWrap: "wrap", gap: 12, color: "var(--ink-secondary)", fontSize: 12, marginTop: 12 }}>
                <span>负载 {gpu.utilization_pct}%</span><span>{gpu.temperature_c} °C</span><span>{Math.round(gpu.power_draw_w)} W</span>
                <span title={gpu.pci_bus_id}>{gpu.pcie_width ? "PCIe " + gpu.pcie_gen + " ×" + gpu.pcie_width : gpu.pci_bus_id}</span>
              </div>}
            </article>;
          })}
          {offline.map(gpu => <article key={"offline-" + (gpu.pci_bus_id || gpu.index)} className="glass-card-subtle" style={{ padding: 16 }}>
            <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
              <span className="tag" style={{ color: "var(--warn)" }}>驱动未就绪</span>
              <strong style={{ fontSize: 14 }}>{gpu.name}</strong>
            </div>
            <div style={{ fontSize: 13, marginTop: 14, color: "var(--ink-secondary)", lineHeight: 1.6 }}>{gpu.reason}</div>
            <div style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--ink-muted)", marginTop: 8 }}>{gpu.pci_bus_id}</div>
          </article>)}
        </div>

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
            <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
              {hardware?.is_apple_silicon || edition === "macos" ? "芯片加速环境" : "驱动与环境"}
            </div>
            <div style={{ fontFamily: "var(--font-mono)", fontWeight: 600, fontSize: 13.5, color: "var(--ink)", marginTop: 4 }}>
              {hardware?.is_apple_silicon || edition === "macos"
                ? "Apple 原生加速"
                : `Driver ${hardware?.driver_version || "未安装"}`}
            </div>
            <div style={{ fontSize: 11.5, color: "var(--ok)", marginTop: 2 }}>
              {hardware?.is_apple_silicon || edition === "macos"
                ? "免驱就绪"
                : `CUDA ${hardware?.cuda_version || "待安装"}`}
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

      {/* SECTION 2: Inference Engines + Fine-Tuning Card (255px min width, zero ellipsis truncation!) */}
      <section style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="section-heading">
          <h2 className="section-title">
            {edition === "macos" ? "推理引擎与微调" : "五大推理引擎与微调"}
          </h2>
          <span className="tag">官方高速源</span>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(255px, 1fr))", gap: 12 }}>
          {engines.map((eng) => {
            const inst = eng.install_state;
            const isInstalling = inst?.status === "installing" || installingEngineId === eng.id;
            const isLinuxOnlyOnWin = eng.available_on_edition === false || (edition !== "linux" && eng.linux_exclusive);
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
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8, flexWrap: "wrap" }}>
                  <span
                    style={{
                      fontWeight: 650,
                      fontSize: 14,
                      color: "var(--ink)",
                      lineHeight: 1.35,
                    }}
                    title={eng.name}
                  >
                    {eng.name}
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
                  {eng.supports_moe_offload && <span className="tag cyan" style={{ height: 20, fontSize: 10.5 }}>大参数加速</span>}
                  {eng.supports_speculative && <span className="tag" style={{ height: 20, fontSize: 10.5 }}>极速出字</span>}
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
                ) : eng.available && eng.installable && eng.runtime_tier !== "dedicated" && (eng.id === "cosmic_turbo" || eng.id === "cosmic_compress") ? (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    style={{ marginTop: "auto" }}
                    disabled={isInstalling}
                    onClick={() => handleInstallEngine(eng.id)}
                  >
                    <IconDownload size={13} />
                    {isInstalling ? `升级中 ${inst?.progress || 0}%` : "一键安装专属核心"}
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

          {/* Embedded Cosmic Fine-Tuning Studio Card right beside the inference engines */}
          <div
            onMouseMove={handleCardPointerMove}
            className="glass-card interactive-tile hw-card-anim"
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 10,
              cursor: "default",
              borderColor: finetuneSt?.running ? "rgba(63, 115, 84, 0.34)" : undefined,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8, flexWrap: "wrap" }}>
              <span
                style={{
                  fontWeight: 650,
                  fontSize: 14,
                  color: "var(--ink)",
                  lineHeight: 1.35,
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 6,
                }}
              >
                <IconFinetune size={15} />
                {edition === "macos" ? "Cosmic 苹果微调工坊" : "Cosmic 模型微调工坊"}
              </span>
              <span className={`tag ${finetuneSt?.running ? "ok" : finetuneSt?.installed ? "cyan" : ""}`} style={{ flexShrink: 0 }}>
                {finetuneSt?.running
                  ? edition === "macos"
                    ? "微调训练中"
                    : `运行中 :${finetuneSt.port}`
                  : finetuneSt?.installed
                    ? "已就绪"
                    : "可选工坊"}
              </span>
            </div>

            <div style={{ fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.55 }}>
              {edition === "macos"
                ? "Apple Silicon 原生统一内存 LoRA / DoRA 微调，16G Mac 也能开启梯度检查点本地训练，支持一键合并权重入库。"
                : "内置可视化微调工作台，支持 LoRA / QLoRA / 全参训练与本地数据集微调，启动后直接在软件内打开。"}
            </div>

            <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
              <span className="tag" style={{ height: 20, fontSize: 10.5 }}>{edition === "macos" ? "Apple LoRA" : "LoRA"}</span>
              <span className="tag" style={{ height: 20, fontSize: 10.5 }}>{edition === "macos" ? "DoRA" : "QLoRA"}</span>
              <span className="tag cyan" style={{ height: 20, fontSize: 10.5 }}>{edition === "macos" ? "低内存微调" : "可视化微调"}</span>
            </div>

            <button
              type="button"
              className={`btn btn-sm ${finetuneSt?.running ? "" : "btn-primary"}`}
              style={{ marginTop: "auto" }}
              disabled={finetuneBusy}
              onClick={edition === "macos" ? () => onOpenFinetune?.() : handleOpenOrStartFinetune}
            >
              {finetuneSt?.running || edition === "macos" ? <IconArrowUpRight size={13} /> : <IconPlay size={13} />}
              {edition === "macos"
                ? "打开苹果微调工坊"
                : finetuneBusy
                  ? "正在启动微调界面…"
                  : finetuneSt?.running
                    ? "进入微调界面"
                    : finetuneSt?.installed
                      ? "启动微调 UI"
                      : "部署并打开微调"}
            </button>
          </div>
        </div>
      </section>

      {/* SECTION 2B: Four Specialized Multimodal Engine Systems (Image · Video · Speech · Digital Human) */}
      {mediaSt && mediaSt.engines.length > 0 && (
        <section style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div className="section-heading">
            <h2 className="section-title">多模态引擎</h2>
            <span className="tag cyan">独立环境</span>
          </div>

          <div className="grid-2">
            {mediaSt.engines.map((me) => {
              const EngIcon =
                me.id === "image"
                  ? IconImage
                  : me.id === "video"
                    ? IconVideo
                    : me.id === "speech"
                      ? IconMic
                      : IconAvatar;
              const studioTab = me.id === "digital_human" ? "avatar" : me.id;
              return (
                <div
                  key={me.id}
                  onMouseMove={handleCardPointerMove}
                  className="glass-card interactive-tile hw-card-anim"
                  style={{ display: "flex", flexDirection: "column", gap: 10 }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
                    <span style={{ fontWeight: 650, fontSize: 14.2, color: "var(--ink)", display: "inline-flex", alignItems: "center", gap: 7 }}>
                      <EngIcon size={16} />
                      {me.name}
                    </span>
                    <span className={`tag ${me.installed ? "ok" : me.installing ? "cyan" : ""}`}>
                      {me.installed ? "已安装就绪" : me.installing ? `安装中 ${me.progress}%` : "待初始化"}
                    </span>
                  </div>
                  <div style={{ fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.55 }}>{me.subtitle}</div>
                  <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                    {me.api_endpoints.slice(0, 3).map((ep) => (
                      <span key={ep} className="tag" style={{ fontFamily: "var(--font-mono)", fontSize: 10.5 }}>
                        {ep}
                      </span>
                    ))}
                  </div>
                  {me.installing && (
                    <div className="progress-track">
                      <div className="progress-fill" style={{ width: `${Math.max(5, me.progress)}%` }} />
                    </div>
                  )}
                  {me.error && <div style={{ fontSize: 11.5, color: "var(--danger)" }}>{me.error}</div>}
                  <div style={{ display: "flex", gap: 8, marginTop: "auto", paddingTop: 4 }}>
                    <button
                      type="button"
                      className={`btn btn-sm ${me.installed ? "" : "btn-primary"}`}
                      style={{ flex: 1 }}
                      disabled={mediaInstBusyId === me.id || me.installing}
                      onClick={() => handleInstallMediaEngine(me.id)}
                    >
                      <IconDownload size={13} />
                      {me.installing ? `正在初始化 ${me.progress}%…` : me.installed ? "校验/修复环境" : "一键初始化引擎"}
                    </button>
                    {onOpenMediaTab && (
                      <button type="button" className="btn btn-sm" onClick={() => onOpenMediaTab(studioTab)}>
                        打开工坊
                        <IconArrowUpRight size={12} />
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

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

      {/* SECTION 3: Per-Machine Hardware-Calibrated Speed Estimation */}
      {speedMatrix && (
        <section style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div className="section-heading">
            <h2 className="section-title">本机速度预估</h2>
            <span className="tag">{speedMatrix.model_name} · {Math.round(speedMatrix.context_length / 1024)}K</span>
          </div>

          <div className="glass-table-wrap">
            <table className="glass-table">
              <thead>
                <tr>
                  <th>推理模式</th>
                  <th>本机预估速度</th>
                  <th>{edition === "macos" || hardware?.is_apple_silicon ? "预计统一内存" : "预计显存 / 内存"}</th>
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
                        {edition === "macos" || hardware?.is_apple_silicon
                          ? `${Math.max(m.vram_est_gib, m.ram_est_gib).toFixed(1)}G 统一内存`
                          : `${m.vram_est_gib.toFixed(1)}G 显存 · ${m.ram_est_gib.toFixed(1)}G 内存`}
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
          <h2 className="section-title">加速组件</h2>
        </div>

        <div className="grid-2">
          {visibleAddons.map((addon) => {
            const isDriver = addon.id === "nvidia_driver";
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
                  {isDriver ? (
                    <span className={`tag ${driverStatus === "ready" ? "ok" : driverStatus === "blocked" ? "danger" : ""}`}>
                      {driverInstalling ? "安装中" : driverCheckBusy ? "检测中" : driverReport ? driverLabel : "待检测"}
                    </span>
                  ) : (
                    <span className={`tag ${addon.installed ? "ok" : addon.required ? "danger" : isLinuxOnlyOnWin ? "indigo" : ""}`}>
                      {addon.installed ? "已安装" : addon.required ? "! 必装" : isLinuxOnlyOnWin ? "Linux" : "待安装"}
                    </span>
                  )}
                </div>

                <div style={{ marginTop: "auto", paddingTop: 4 }}>
                  {isDriver ? (
                    <button type="button" className="btn btn-sm" style={{ width: "100%" }}
                      disabled={driverCheckBusy || driverInstalling}
                      onClick={() => { handleCheckDriver(); rootRef.current?.scrollTo({ top: 0 }); }}>
                      <IconSearch size={13} /> 检查驱动兼容性
                    </button>
                  ) : addon.can_install === false ? (
                    addon.id === "gpu_unlock" && addon.can_rollback && edition === "linux" ? (
                      <button type="button" className="btn btn-sm" style={{ width: "100%" }}
                        disabled={installingAddonId !== null || activeTask?.status === "running"}
                        onClick={() => confirmUnlockRollback(addon)}>
                        本机停用
                      </button>
                    ) : null
                  ) : isBuiltinReady ? (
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
                      disabled={driverInstalling || installingAddonId === addon.id || (addon.id === "gpu_unlock" && !addon.installed && !!hardware?.has_volta_gpu)}
                      onClick={() => handleInstallAddon(addon)}
                    >
                      {addon.id === "gpu_unlock" || addon.id === "volta_revive" ? <IconBolt size={13} /> : <IconDownload size={13} />}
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
              <button type="button" className="btn btn-sm" onClick={closeSudoPrompt}>
                <IconX size={14} />
              </button>
            </div>
            <p style={{ margin: 0, fontSize: 12.5, color: "var(--ink-secondary)", lineHeight: 1.55 }}>
              {sudoPrompt?.planId
                ? `确认安装 ${plan?.spec}。完成后需手动重启电脑。`
                : sudoPromptAddon.id === "gpu_unlock_rollback"
                  ? "授权后将备份启动设置。重启后停用 GPU Unlock，保留已安装文件。"
                  : "输入本机管理员密码以完成安装。"}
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
              <button type="button" className="btn" onClick={closeSudoPrompt}>取消</button>
              <button type="submit" className="btn btn-primary" disabled={sudoBusy || !sudoPassword}>
                {sudoBusy ? "授权中…" : sudoPromptAddon.id === "gpu_unlock_rollback" ? "确认停用" : "确认安装"}
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
};
