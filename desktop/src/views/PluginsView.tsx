import { InferenceTiers } from "../components/InferenceTiers";
import { HardwareDiagnostics } from "../components/HardwareDiagnostics";
import { GpuCheck, useGpuCheck } from "../components/GpuCheck";
import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api } from "../lib/api";
import { driverPlan, gpuInventoryKey, gpuTools, inferenceCards, hardwareOffer } from "../lib/gpuInventory";
import { SystemTelemetryMonitor } from "../components/SystemTelemetryMonitor";
import type {
  AddonItem,
  AddonTask,
  AppEdition,
  CosmicHyperProbe,
  DriverCheckResult,
  EngineInfo,
  HardwareSnapshot,
  PluginsPayload,
  RuntimeStatus,
} from "../types";
import {
  IconAlertTriangle,
  IconArrowUpRight,
  IconBolt,
  IconCheck,
  IconCpu,
  IconDownload,
  IconFinetune,
  IconLock,
  IconRefresh,
  IconSearch,
  IconSettings,
  IconShield,
  IconTrash,
  IconVideo,
  IconX,
} from "../components/Icons";

import type { GpuTest } from "../lib/hardwareDiagnostics";
import "./GpuTools.css";

const cudaSetupGuide = "https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html";

const TODESK_LINUX_PAGE = "https://www.todesk.com/linux.html?product=remote&type=individual";
const GPU_TOOL_DOCS: Record<string, string> = {
  gpu_burn: "https://github.com/wilicc/gpu-burn#readme",
  dcgm: "https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/getting-started.html",
};

const DRIVER_LABELS: Record<string, string> = {
  ready: "驱动正常",
  blocked: "暂不可安装",
  review: "需重新检测",
  available: "有可用更新",
  reboot: "需重启生效",
  empty: "未检测到 NVIDIA 显卡",
  manual: "支持官方安装",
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

export const PluginsView: React.FC<Props> = ({
  hardware,
  engines,
  plugins,
  edition,
  onRefresh,
  onOpenFinetune,
  onOpenMediaTab,
}) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [installingAddonId, setInstallingAddonId] = useState<string | null>(null);
  const [installingToolId, setInstallingToolId] = useState<string | null>(null);
  const [otherRequests, setOtherRequests] = useState<Set<string>>(new Set());
  const [uninstallingTarget, setUninstallingTarget] = useState<string | null>(null);
  const inventoryKey = gpuInventoryKey(edition, hardware);
  const [driverRevision, setDriverRevision] = useState(0);
  const driverGeneration = useRef(0);
  const [driverCheckBusy, setDriverCheckBusy] = useState(false);
  const [driverError, setDriverError] = useState("");
  const [driverReport, setDriverReport] = useState<DriverCheckResult | null>(null);
  const [gpuTest, setGpuTest] = useState<GpuTest | null>(null);
  const [activeTask, setActiveTask] = useState<AddonTask | null>(null);
  useEffect(() => {
    const task = plugins?.tasks?.find(
      (t) =>
        t.status === "running" &&
        [
          "volta_revive",
          "gpu_burn",
          "dcgm",
          "nvidia_driver",
          "cuda_toolkit",
          "todesk",
          "tailscale",
          "cosmic",
          "chatgpt",
          "codex",
          "cc_switch",
          "claude_code",
          "antigravity",
          "open_codex",
        ].includes(t.addon_id),
    );
    if (task) setActiveTask(current => current?.id === task.id || current?.status === "running" ? current : task);
  }, [plugins?.tasks]);
  const [toast, setToast] = useState<{ ok: boolean; message: string } | null>(null);

  // Independent CUDA / Driver env actions
  const [envBusy, setEnvBusy] = useState<string | null>(null);
  const [selectedCudaPath, setSelectedCudaPath] = useState<string>("");

  // Hardware plugins state
  const [hyperProbe, setHyperProbe] = useState<CosmicHyperProbe | null>(null);
  const [hyperVerifyBusy, setHyperVerifyBusy] = useState(false);
  const [v100Eager, setV100Eager] = useState<boolean>(true);
  const [v100Busy, setV100Busy] = useState(false);

  // Multi-GPU & Heterogeneous test state
  const discreteGpus = useMemo(
    () => inferenceCards(hardware).filter((g) => !g.unified_memory && !hardware?.is_apple_silicon),
    [hardware],
  );
  const [selectedGpus, setSelectedGpus] = useState<number[]>([]);
  const gpuCheck = useGpuCheck(inventoryKey, discreteGpus, selectedGpus.join(","), "standard");

  // Sudo prompt state
  const [sudoPrompt, setSudoPrompt] = useState<{ addon: AddonItem; planId?: string; isCompanion?: boolean } | null>(null);
  const sudoPromptAddon = sudoPrompt?.addon;
  const [sudoPassword, setSudoPassword] = useState("");
  const [sudoBusy, setSudoBusy] = useState(false);
  const closeSudoPrompt = () => {
    setSudoPrompt(null);
    setSudoPassword("");
  };

  useEffect(() => {
    if (plugins?.cosmic_hyper_probe) setHyperProbe(plugins.cosmic_hyper_probe);
  }, [plugins?.cosmic_hyper_probe]);

  useEffect(() => {
    if (plugins?.v100_optimizer?.enforce_eager !== undefined) {
      setV100Eager(Boolean(plugins.v100_optimizer.enforce_eager));
    }
  }, [plugins?.v100_optimizer?.enforce_eager]);

  useEffect(() => {
    const installs = plugins?.cuda_toolkit?.available_installations || [];
    const pref = plugins?.cuda_toolkit?.preferred_cuda_path || plugins?.cuda_toolkit?.cuda_path || "";
    if (pref) {
      setSelectedCudaPath(pref);
    } else if (installs.length > 0 && !selectedCudaPath) {
      setSelectedCudaPath(installs[0].path);
    }
  }, [plugins?.cuda_toolkit?.preferred_cuda_path, plugins?.cuda_toolkit?.cuda_path, plugins?.cuda_toolkit?.available_installations]);

  useEffect(() => {
    if (discreteGpus.length === 0) {
      setSelectedGpus([]);
      return;
    }
    const valid = new Set(discreteGpus.map((g) => g.index));
    setSelectedGpus((prev) => {
      const kept = prev.filter((id) => valid.has(id));
      return kept.length > 0 ? kept : discreteGpus.map((g) => g.index);
    });
  }, [discreteGpus]);

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.from(".hw-card-anim", {
          y: 8,
          opacity: 0,
          duration: 0.26,
          stagger: 0.03,
          ease: "power2.out",
          clearProps: "transform,opacity",
        });
      });
    },
    { scope: rootRef, dependencies: [edition] },
  );

  useEffect(() => {
    if (!activeTask || activeTask.status !== "running") return;
    const taskId = activeTask.id;
    let stopped = false;
    let failures = 0;
    let timer: number;
    const poll = async () => {
      try {
        const next = await api.addonTaskDetail(taskId);
        if (stopped) return;
        failures = 0;
        setActiveTask(next);
        if (next.status !== "running") {
          if (next.addon_id === "nvidia_driver") setDriverRevision((v) => v + 1);
          refreshRef.current();
          return;
        }
      } catch {
        if (stopped) return;
        if (++failures >= 4) {
          setActiveTask(null);
          setToast({ ok: false, message: "暂时无法读取安装进度，请刷新组件状态。" });
          refreshRef.current();
          return;
        }
      }
      timer = window.setTimeout(poll, 1200);
    };
    timer = window.setTimeout(poll, 900);
    return () => { stopped = true; window.clearTimeout(timer); };
  }, [activeTask?.id, activeTask?.status]);

  const otherEngineBusy = engines.some(e => !["cosmic_turbo", "cosmic_compress", "cosmic_universe"].includes(e.id)
    && e.install_state?.status === "installing");
  useEffect(() => {
    if (!otherEngineBusy) return;
    const t = window.setInterval(() => {
      if (!document.hidden) refreshRef.current();
    }, 2500);
    return () => window.clearInterval(t);
  }, [otherEngineBusy]);

  const refreshRef = useRef(onRefresh);
  useLayoutEffect(() => {
    refreshRef.current = onRefresh;
  }, [onRefresh]);

  useLayoutEffect(() => {
    const generation = ++driverGeneration.current;
    setDriverError("");
    setDriverReport(null);
    if (sudoPrompt?.addon.id === "nvidia_driver" && sudoPrompt?.planId) closeSudoPrompt();
    if (!inventoryKey || edition === "macos") {
      setDriverCheckBusy(false);
      return;
    }
    const controller = new AbortController();
    setDriverCheckBusy(true);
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
    setDriverRevision((v) => v + 1);
    if (!inventoryKey) onRefresh();
  };

  const plan = driverPlan(edition, hardware, driverReport);
  const driverAddon = plugins?.addons?.find((a) => a.id === "nvidia_driver");
  const offer = hardwareOffer(edition, hardware, plugins?.addons);
  const voltaAddon = plugins?.addons?.find((a) => a.id === "volta_revive");
  const gpuUnlockAddon = plugins?.addons?.find((a) => a.id === "gpu_unlock");
  const [toDeskCopy, setToDeskCopy] = useState<"ok" | "manual" | null>(null);
  const copyToDeskLink = async () => {
    try {
      await navigator.clipboard.writeText(TODESK_LINUX_PAGE);
      setToDeskCopy("ok");
    } catch {
      setToDeskCopy("manual");
    }
  };
  const driverInstalling =
    installingAddonId === "nvidia_driver" || (activeTask?.addon_id === "nvidia_driver" && activeTask.status === "running");
  const driverStatus = driverReport?.status === "available" && !plan ? "review" : driverReport?.status;
  const driverLabel = DRIVER_LABELS[driverStatus ?? ""] ?? (plugins?.nvidia_driver?.status_label || "待检测");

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
        if (isDriver) setDriverRevision((v) => v + 1);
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
      "确认安装 NVIDIA 驱动？",
      plan.spec,
      ...plan.changes,
      "安装完成后需重启电脑生效。",
    ].join("\n");
    if (window.confirm(message)) void handleInstallAddon(driverAddon, "", plan.id);
  };

  const openOffer = (addon: AddonItem) => {
    if (addon.id === "volta_revive" && addon.can_install && addon.plan_id) {
      if (window.confirm("安装 Cosmic Volta 兼容加速 0.1.7？\n将从官方与 NVIDIA 下载约 1 GB 运行库。请预留 3 GiB 空间。仅安装到当前用户目录，不修改驱动。"))
        void handleInstallAddon(addon, "", addon.plan_id);
    } else if (addon.id === "gpu_unlock") {
      if (addon.can_install) {
        void handleInstallAddon(addon, "", addon.plan_id);
      } else {
        window.open("https://github.com/Zagitta/gpu-unlock#how-to-install", "_blank", "noopener,noreferrer");
      }
    }
  };

  const confirmUnlockRollback = (addon: AddonItem) => {
    if (addon.id !== "gpu_unlock" || !addon.can_rollback || edition !== "linux") return;
    if (window.confirm("确认在下次重启后停用 GPU Unlock？（已安装文件将保留）")) {
      void handleInstallAddon({ ...addon, id: "gpu_unlock_rollback", name: "停用 GPU Unlock" });
    }
  };

  const submitSudoInstall = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!sudoPrompt || !sudoPassword || sudoBusy) return;
    const { addon, planId, isCompanion } = sudoPrompt;
    const p = sudoPassword;
    closeSudoPrompt();
    setSudoBusy(true);
    try {
      if (isCompanion) {
        await handleInstallCompanion(addon.id, addon.download_url || "", p, addon.name);
      } else {
        await handleInstallAddon(addon, p, planId);
      }
    } finally {
      setSudoBusy(false);
    }
  };

  const handleEnvAction = async (
    target: "nvidia_driver" | "cuda_toolkit",
    action: "install" | "switch" | "repair" | "uninstall",
    extra?: { cuda_path?: string; version?: string },
  ) => {
    if (action === "uninstall") {
      const label = target === "nvidia_driver" ? "NVIDIA 显卡驱动" : "CUDA 计算环境配置";
      if (!window.confirm(`确认执行「${label}」卸载/清理操作吗？`)) return;
    }
    const key = `${target}:${action}`;
    setEnvBusy(key);
    setToast(null);
    try {
      const res = await api.envAction({
        target,
        action,
        edition,
        cuda_path: extra?.cuda_path,
        version: extra?.version,
        driver_plan: target === "nvidia_driver" && plan ? plan.id : undefined,
      });
      if (res.driver_report) setDriverReport(res.driver_report);
      if (res.task) setActiveTask(res.task);
      setToast({ ok: res.ok, message: res.message });
      if (res.open_url) {
        window.open(res.open_url, "_blank", "noopener,noreferrer");
      }
      onRefresh();
    } catch (e) {
      setToast({ ok: false, message: e instanceof Error ? e.message : String(e) });
    } finally {
      setEnvBusy(null);
    }
  };

  const handleInstallEngine = async (engineId: string) => {
    setOtherRequests(pending => new Set(pending).add(engineId));
    setToast(null);
    try {
      const res = await api.enginesInstall(engineId);
      setToast({ ok: res.ok, message: res.state?.message || res.message || "已开始后台部署" });
      onRefresh();
    } catch (e) {
      setToast({ ok: false, message: e instanceof Error ? e.message : String(e) });
    } finally {
      setOtherRequests(pending => {
        const next = new Set(pending);
        next.delete(engineId);
        return next;
      });
    }
  };

  const handleUninstallBaseline = async (engineId: string, label: string) => {
    const target = engineId === "vllm" ? "vllm" : "llama_cpp";
    if (!window.confirm(`确认停止相关工厂模型并卸载「${label}」？（不会删除模型文件）`)) return;
    setUninstallingTarget(engineId);
    setToast(null);
    try {
      const res = await api.uninstallRuntime(target, true);
      setToast({ ok: res.ok, message: res.message });
      onRefresh();
    } catch (e) {
      setToast({ ok: false, message: e instanceof Error ? e.message : String(e) });
    } finally {
      setUninstallingTarget(null);
    }
  };

  const handleVerifyHyperCore = async () => {
    setHyperVerifyBusy(true);
    setToast(null);
    try {
      const res = await api.verifyHyperCore();
      setHyperProbe(res);
      setToast({ ok: res.verified, message: res.message || (res.verified ? "单卡极限工具校验通过" : res.error || "尚未安装") });
    } catch (e) {
      setToast({ ok: false, message: e instanceof Error ? e.message : String(e) });
    } finally {
      setHyperVerifyBusy(false);
    }
  };

  const handleToggleV100Eager = async () => {
    const next = !v100Eager;
    setV100Busy(true);
    try {
      await api.patchConfig({ v100_enforce_eager: next });
      setV100Eager(next);
      setToast({ ok: true, message: `V100 即时执行模式已${next ? "开启" : "关闭"}` });
      onRefresh();
    } catch (e) {
      setToast({ ok: false, message: e instanceof Error ? e.message : String(e) });
    } finally {
      setV100Busy(false);
    }
  };

  const toggleGpu = (idx: number) => {
    setSelectedGpus((prev) => {
      if (prev.includes(idx)) {
        return prev.length > 1 ? prev.filter((i) => i !== idx) : prev;
      }
      return [...prev, idx].sort((a, b) => a - b);
    });
  };

  const handleInstallCompanion = async (toolId: string, downloadUrl: string, pwd = "", toolName?: string) => {
    setInstallingToolId(toolId);
    setToast(null);
    try {
      const res = await api.installCompanionTool(toolId, edition, pwd);
      if (res.needs_sudo_password) {
        setSudoPrompt({
          isCompanion: true,
          addon: {
            id: toolId,
            name: toolName || toolId,
            category: "companion",
            installed: false,
            available_on_edition: true,
            can_install: true,
            linux_only: false,
            action_label: "安装",
            command: "",
            summary: "",
            download_url: downloadUrl,
          },
        });
        setSudoPassword("");
        return;
      }
      if (res.task) {
        setActiveTask(res.task);
      }
      if (res.open_url) {
        window.open(res.open_url, "_blank", "noopener,noreferrer");
      }
      setToast({ ok: res.ok, message: res.message });
      onRefresh();
    } catch (e) {
      if (downloadUrl) {
        window.open(downloadUrl, "_blank", "noopener,noreferrer");
      }
      setToast({ ok: false, message: e instanceof Error ? e.message : String(e) });
    } finally {
      setInstallingToolId(null);
    }
  };

  const baselineEngines = useMemo(
    () =>
      engines.filter(
        (e) => e.group === "baseline" || (!e.group && ["standard", "vllm"].includes(e.id)),
      ),
    [engines],
  );
  const hyperEngine = useMemo(() => engines.find((e) => e.id === "cosmic_hyper") || null, [engines]);

  const pendingItems = (plugins?.pending_required_items || []).filter(item =>
    item.id !== "cosmic_core" && item.id !== "cosmic_turbo" && item.id !== "cosmic_compress");
  const pendingCount = pendingItems.length;
  const nvDriver = plugins?.nvidia_driver;
  const cudaEnv = plugins?.cuda_toolkit;
  const v100Info = plugins?.v100_optimizer || nvDriver?.v100_compat;
  const tools = gpuTools(edition, hardware, Boolean(hyperProbe?.supported), plugins?.gpu_unlock, gpuUnlockAddon?.can_rollback);
  const gpuToolsList = edition === "linux" ? plugins?.addons?.filter(a =>
    a.id === "gpu_burn" || a.id === "dcgm" ||
    (a.id === "gpu_unlock" && offer?.id !== a.id && !tools.showUnlock)
  ) : undefined;
  const isMixedSelected =
    selectedGpus.length > 1 &&
    new Set(
      discreteGpus
        .filter((g) => selectedGpus.includes(g.index))
        .map((g) => `${g.name.toLowerCase()}|${Math.round(g.vram_total_mib / 1024)}`),
    ).size > 1;

  return (
    <div ref={rootRef} className="page-scroll scroll-area" style={{ gap: 20 }}>
      {/* Clean Page Header */}
      <div className="page-header">
        <h1 className="page-title">引擎与硬件</h1>
        <div style={{ display: "flex", gap: 8 }}>
          <button type="button" className="btn" onClick={onRefresh}>
            <IconRefresh size={14} />
            刷新
          </button>
        </div>
      </div>

      <InferenceTiers key={edition} edition={edition} engines={engines} onRefresh={onRefresh} />


      {offer && (
        <section className="glass-card" aria-label="显卡插件建议" style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: 16, padding: "18px 20px" }}>
          <div style={{ flex: "1 1 320px", minWidth: 0 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <span className={offer.recommendation === "recommended" ? "tag cyan" : "tag warn"}>
                {offer.recommendation === "recommended" ? "推荐" : "实验性"}
              </span>
              <strong>{offer.name}</strong>
              <span style={{ color: "var(--ink-secondary)", fontSize: 12 }}>{offer.gpu_name}</span>
            </div>
            <div style={{ color: "var(--ink-secondary)", fontSize: 13, lineHeight: 1.6, marginTop: 7 }}>
              {offer.summary}
            </div>
          </div>
          <button type="button" className={offer.recommendation === "recommended" ? "btn btn-primary" : "btn"}
            disabled={installingAddonId !== null || activeTask?.status === "running"}
            onClick={() => openOffer(offer)}>
            {offer.id === "volta_revive" ? <IconDownload size={14} /> : <IconArrowUpRight size={14} />}
            {offer.action_label}
          </button>
        </section>
      )}

      {(edition === "windows" || edition === "linux") && <HardwareDiagnostics
        cards={discreteGpus}
        edition={edition}
        gpuTools={gpuToolsList?.filter(a => a.id === "dcgm" || a.id === "gpu_burn") || []}
        addonBusy={installingAddonId !== null || activeTask?.status === "running"}
        installingAddonId={
          installingAddonId ||
          (activeTask?.status === "running"
            ? activeTask.addon_id === "dcgm" && (activeTask.title || "").includes("修复")
              ? "dcgm_repair"
              : activeTask.addon_id
            : null)
        }
        onInstallAddon={(addon, planId) => void handleInstallAddon(addon, "", planId)}
        onRepairDcgm={() => void handleInstallAddon({ id: "dcgm_repair", name: "NVIDIA DCGM 一键修复" } as AddonItem, "")}
        dismissGpu={() => setGpuTest(null)}
        gpuTest={gpuToolsList?.some(a => a.id === gpuTest && a.diagnostic_ready) ? gpuTest : null} />}

      {activeTask && (
        <section className="glass-card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontWeight: 600, fontSize: 13.5, display: "inline-flex", alignItems: "center", gap: 6 }}>
              <IconSettings size={14} /> {activeTask.title} · {activeTask.message}
            </span>
            <span className={`tag ${activeTask.status === "completed" ? "ok" : activeTask.status === "failed" ? "danger" : "cyan"}`}>
              {activeTask.status === "completed" ? "已完成" : activeTask.status === "failed" ? "失败" : `${activeTask.progress}%`}
            </span>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${activeTask.progress}%` }} />
          </div>
          {activeTask.logs.length > 0 && (
            <pre className="code-block scroll-area" style={{ maxHeight: 140, fontSize: 11 }}>{activeTask.logs.join("\n")}</pre>
          )}
        </section>
      )}

      {/* Required Components Banner (only shown if genuine core missing, never false-positive on installed driver) */}
      {pendingCount > 0 && (
        <section
          className="glass-card"
          style={{
            padding: "12px 16px",
            borderColor: "rgba(248, 113, 113, 0.35)",
            background: "var(--danger-soft)",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 12,
            flexWrap: "wrap",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <span style={{ fontWeight: 600, fontSize: 13, color: "var(--danger)", display: "inline-flex", alignItems: "center", gap: 6 }}>
              <IconAlertTriangle size={15} />
              缺 {pendingCount} 项必要组件
            </span>
            {pendingItems.map((it) => (
              <span key={it.id} className="tag danger">
                {it.name}
              </span>
            ))}
          </div>
        </section>
      )}

      {toast && (
        <div
          className="glass-card"
          style={{
            padding: "10px 14px",
            color: toast.ok ? "var(--ok)" : "var(--warn)",
            fontSize: 12.5,
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 8,
          }}
        >
          <span>{toast.message}</span>
          <button type="button" className="btn btn-sm" style={{ padding: "2px 6px" }} onClick={() => setToast(null)}>
            <IconX size={12} />
          </button>
        </div>
      )}

      {/* SECTION 1: Cool Real-Time Dark Telemetry Monitor + Process & VRAM Cleaner + One-Click Uninstall */}
      <SystemTelemetryMonitor hardware={hardware} edition={edition} onAfterAction={onRefresh} />

      {/* SECTION 2: Decoupled NVIDIA Driver vs CUDA Environment (2 Independent Cards) */}
      {edition !== "macos" && !hardware?.is_apple_silicon && (
        <section style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="section-heading">
            <h2 className="section-title">驱动与计算环境</h2>
            </div>

          <div className="grid-2">
            {/* Card A: NVIDIA GPU Driver */}
            <div onMouseMove={handleCardPointerMove} className="glass-card interactive-tile hw-card-anim" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <span style={{ fontWeight: 700, fontSize: 14, display: "inline-flex", alignItems: "center", gap: 7 }}>
                  <IconShield size={15} /> NVIDIA 显卡驱动
                </span>
                <span
                  className={`tag ${
                    driverCheckBusy ? "" : nvDriver?.ready || driverStatus === "ready"
                      ? "ok"
                      : nvDriver?.installed
                        ? "warn"
                        : "danger"
                  }`}
                >
                  {driverCheckBusy ? "检测中…" : nvDriver?.status_label || driverLabel}
                </span>
              </div>

              <div style={{ display: "flex", gap: 10, flexWrap: "wrap", fontSize: 12, fontFamily: "var(--font-mono)", color: "var(--ink-secondary)" }}>
                <span>版本: {nvDriver?.driver_version || hardware?.driver_version || (nvDriver ? "未检测到" : "—")}</span>
                {nvDriver?.driver_mode && <span>模式: {nvDriver.driver_mode}</span>}
                <span>GPU: {nvDriver?.compute_gpu_count ?? hardware?.gpus.length ?? 0} 张就绪</span>
              </div>

              {nvDriver?.v100_compat?.has_volta && (
                <div
                  style={{
                    fontSize: 11.5,
                    padding: "7px 10px",
                    borderRadius: 8,
                    background: nvDriver.v100_compat.compatible ? "var(--ok-soft)" : "var(--danger-soft)",
                    color: nvDriver.v100_compat.compatible ? "var(--ok)" : "var(--danger)",
                  }}
                >
                  {nvDriver.v100_compat.warning || `V100 驱动兼容（推荐 ${nvDriver.v100_compat.recommended_series}）`}
                </div>
              )}

              {driverError && <div style={{ fontSize: 11.5, color: "var(--warn)" }}>{driverError}</div>}

              {plan && (
                <div style={{ fontSize: 11.5, color: "var(--ink-secondary)", padding: "6px 9px", borderRadius: 8, background: "var(--surface-subtle)" }}>
                  可安装方案: <strong>{plan.spec}</strong>（安装后需重启）
                </div>
              )}

              <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: "auto", paddingTop: 4 }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={driverCheckBusy || envBusy === "nvidia_driver:repair"}
                  onClick={() => void handleEnvAction("nvidia_driver", "repair")}
                >
                  <IconRefresh size={12} /> {envBusy === "nvidia_driver:repair" ? "检测中…" : "检测/修复"}
                </button>
                {plan && driverAddon ? (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled={driverInstalling || driverCheckBusy}
                    onClick={confirmDriverInstall}
                  >
                    <IconDownload size={12} /> 一键安装/升级
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled={envBusy === "nvidia_driver:install"}
                    onClick={() => void handleEnvAction("nvidia_driver", "install")}
                  >
                    <IconDownload size={12} /> 安装/切换驱动
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={envBusy === "nvidia_driver:uninstall"}
                  onClick={() => void handleEnvAction("nvidia_driver", "uninstall")}
                >
                  <IconTrash size={12} /> 卸载指引
                </button>
              </div>
            </div>

            {/* Card B: CUDA Compute Environment */}
            <div onMouseMove={handleCardPointerMove} className="glass-card interactive-tile hw-card-anim" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <span style={{ fontWeight: 700, fontSize: 14, display: "inline-flex", alignItems: "center", gap: 7 }}>
                  <IconCpu size={15} /> CUDA 计算环境
                </span>
                <span className={`tag ${!cudaEnv ? "" : cudaEnv.ready ? "ok" : "warn"}`}>
                  {cudaEnv?.status_label || "待检测"}
                </span>
              </div>

              <div style={{ display: "flex", gap: 10, flexWrap: "wrap", fontSize: 12, fontFamily: "var(--font-mono)", color: "var(--ink-secondary)" }}>
                <span>编译器 {cudaEnv?.nvcc_version || (cudaEnv?.toolkit_installed ? "已安装" : cudaEnv ? "未检测到" : "—")}</span>
                <span>驱动支持至 {cudaEnv?.driver_max_cuda || hardware?.cuda_version || "—"}</span>
                <span>内置运行库 {cudaEnv?.bundled_cudart?.length ?? "—"}</span>
              </div>

              {cudaEnv?.cuda_path && (
                <div style={{ fontSize: 11, fontFamily: "var(--font-mono)", color: "var(--ink-muted)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={cudaEnv.cuda_path}>
                  CUDA_PATH: {cudaEnv.cuda_path}
                </div>
              )}

              {(cudaEnv?.available_installations?.length || 0) > 1 && (
                <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                  <select
                    className="input"
                    style={{ fontSize: 11.5, padding: "4px 8px", flex: 1, fontFamily: "var(--font-mono)" }}
                    value={selectedCudaPath}
                    onChange={(e) => setSelectedCudaPath(e.target.value)}
                  >
                    {cudaEnv!.available_installations.map((inst) => (
                      <option key={inst.path} value={inst.path}>
                        CUDA {inst.version} · {inst.path}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={envBusy === "cuda_toolkit:switch" || !selectedCudaPath}
                    onClick={() => void handleEnvAction("cuda_toolkit", "switch", { cuda_path: selectedCudaPath })}
                  >
                    切换
                  </button>
                </div>
              )}

              <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: "auto", paddingTop: 4 }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={envBusy === "cuda_toolkit:repair"}
                  onClick={() => void handleEnvAction("cuda_toolkit", "repair")}
                >
                  <IconRefresh size={12} /> {envBusy === "cuda_toolkit:repair" ? "扫描中…" : "修复/重扫"}
                </button>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  disabled={envBusy === "cuda_toolkit:install"}
                  onClick={() => void handleEnvAction("cuda_toolkit", "install")}
                >
                  <IconDownload size={12} /> 安装 CUDA
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={envBusy === "cuda_toolkit:uninstall"}
                  onClick={() => void handleEnvAction("cuda_toolkit", "uninstall")}
                >
                  <IconTrash size={12} /> 重置/卸载
                </button>
              </div>
            </div>
          </div>
        </section>
      )}

      {baselineEngines.length > 0 && (
        <details className="tier-baselines">
        <summary>其他推理引擎 · 手动安装</summary>
        <div className="grid-2">
          {baselineEngines.map((eng) => {
            const inst = eng.install_state;
            const isInstalling = inst?.status === "installing" || otherRequests.has(eng.id);
            const isUninstalling = uninstallingTarget === eng.id;
            return (
              <div
                key={eng.id}
                onMouseMove={handleCardPointerMove}
                className="glass-card interactive-tile hw-card-anim"
                style={{ display: "flex", flexDirection: "column", gap: 10 }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                  <span style={{ fontWeight: 700, fontSize: 14.5, color: "var(--ink)" }}>{eng.name}</span>
                  <span className={`tag ${eng.available ? "ok" : isInstalling ? "cyan" : "warn"}`}>
                    {isInstalling ? `${inst?.progress || 0}%` : eng.status_label || (eng.available ? "已安装" : "未安装")}
                  </span>
                </div>

                <div style={{ fontSize: 12, color: "var(--ink-secondary)" }}>{eng.role}</div>

                {inst && (isInstalling || inst.status === "failed") && (
                  <div role={isInstalling ? "status" : "alert"} style={{ fontSize: 12, overflowWrap: "anywhere", color: isInstalling ? "var(--ink-secondary)" : "var(--danger)" }}>
                    {inst.message}
                  </div>
                )}
                {isInstalling && (
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${Math.max(8, inst?.progress || 8)}%` }} />
                  </div>
                )}

                <div style={{ display: "flex", gap: 8, marginTop: "auto", paddingTop: 2 }}>
                  <button
                    type="button"
                    className={`btn btn-sm ${eng.available ? "" : "btn-primary"}`}
                    style={{ flex: 1 }}
                    disabled={isInstalling || isUninstalling}
                    onClick={() => handleInstallEngine(eng.id)}
                  >
                    <IconDownload size={13} />
                    {isInstalling ? `安装中 ${inst?.progress || 0}%` : eng.available ? "重新安装/更新" : "一键安装部署"}
                  </button>
                  {eng.available && (
                    <button
                      type="button"
                      className="btn btn-danger btn-sm"
                      disabled={isInstalling || isUninstalling}
                      onClick={() => void handleUninstallBaseline(eng.id, eng.name)}
                      title={`彻底卸载 ${eng.name}`}
                    >
                      <IconTrash size={13} /> {isUninstalling ? "卸载中…" : "卸载"}
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
        </details>
      )}

      {!hardware?.is_apple_silicon && hardware?.launch_gpu_indices !== undefined && discreteGpus.length < hardware.gpus.length && (
        <div role="status" className="glass-card" style={{ padding: "12px 16px", fontSize: 13 }}>
          系统识别 {hardware.gpus.length} 张显卡，本次允许推理的有 {discreteGpus.length} 张。其余显卡仅用于监控。
        </div>
      )}
      {/* SECTION 5: Explicit Multi-GPU & Mixed Heterogeneous Verification */}
      {discreteGpus.length >= 1 && (
        <section className="glass-card hw-card-anim" style={{ padding: "14px 16px", display: "flex", flexDirection: "column", gap: 12 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span style={{ fontWeight: 700, fontSize: 14 }}>显卡组合</span>
              {isMixedSelected && <span className="tag cyan">不同型号</span>}
            </div>
            <div style={{ display: "flex", gap: 8 }}>
              {discreteGpus.length > 1 && (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setSelectedGpus(discreteGpus.map((g) => g.index))}
                >
                  全选显卡
                </button>
              )}
              <button
                type="button"
                className="btn btn-primary btn-sm"
                disabled={gpuCheck.busy || selectedGpus.length === 0}
                onClick={() => void gpuCheck.run()}
              >
                <IconBolt size={13} /> {gpuCheck.busy ? "验证中…" : "检查所选显卡"}
              </button>
            </div>
          </div>

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            {discreteGpus.map((g) => {
              const checked = selectedGpus.includes(g.index);
              const vramGb = (g.vram_total_mib / 1024).toFixed(0);
              return (
                <label
                  key={g.index}
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 6,
                    padding: "6px 10px",
                    borderRadius: 9,
                    border: `1px solid ${checked ? "var(--accent)" : "var(--line)"}`,
                    background: checked ? "var(--accent-soft)" : "var(--surface-subtle)",
                    fontSize: 12,
                    cursor: "pointer",
                  }}
                >
                  <input type="checkbox" checked={checked} onChange={() => toggleGpu(g.index)} />
                  <strong style={{ fontFamily: "var(--font-mono)" }}>GPU {g.index}</strong>
                  <span>{g.name}</span>
                  <span style={{ fontFamily: "var(--font-mono)", color: "var(--ink-muted)" }}>{vramGb}G</span>
                </label>
              );
            })}
          </div>

          <GpuCheck {...gpuCheck} />
        </section>
      )}

      {/* Active Background Task Progress */}
      {(tools.volta || (tools.showUnlock && offer?.id !== "gpu_unlock") || tools.hyper) && (
      <section style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <div className="section-heading">
          <h2 className="section-title">硬件工具</h2>
          <span className="tag">按需启用</span>
        </div>

        <div className="grid-3">
          {/* 1. V100 Dedicated Optimizer */}
          {tools.volta && (
            <div onMouseMove={handleCardPointerMove} className="glass-card interactive-tile hw-card-anim" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <span style={{ fontWeight: 700, fontSize: 14 }}>V100 专属优化</span>
                <span className={`tag ${v100Info?.has_volta ? (v100Info.compatible ? "ok" : "warn") : ""}`}>
                  {v100Info?.has_volta ? (v100Info.compatible ? "驱动兼容" : "驱动待检查") : "待检测"}
                </span>
              </div>
              <div style={{ fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.45 }}>
                为 V100 优先选择 FP16。部分引擎可关闭 CUDA Graph，降低启动时的显存需求。
              </div>
              {edition === "linux" && voltaAddon && !voltaAddon.recommendation && (
                <div style={{ fontSize: 12, color: "var(--ink-secondary)" }}>
                  Cosmic Volta 兼容加速 · {voltaAddon.summary}
                </div>
              )}
              {v100Info?.warning && (
                <div style={{ fontSize: 11.5, color: "var(--warn)" }}>{v100Info.warning}</div>
              )}
              <label
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 7,
                  fontSize: 12,
                  cursor: "pointer",
                  marginTop: "auto",
                  padding: "6px 9px",
                  borderRadius: 8,
                  background: "var(--surface-subtle)",
                }}
              >
                <input
                  type="checkbox"
                  checked={v100Eager}
                  disabled={v100Busy || !v100Info?.has_volta}
                  onChange={() => void handleToggleV100Eager()}
                />
                <span>使用即时执行模式（并发核）</span>
              </label>
            </div>
          )}

          {/* 2. GPU Unlock */}
          {tools.showUnlock && offer?.id !== "gpu_unlock" && (
            <div onMouseMove={handleCardPointerMove} className="glass-card interactive-tile hw-card-anim" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <span style={{ fontWeight: 700, fontSize: 14 }}>GPU Unlock</span>
                <span className={`tag ${plugins?.gpu_unlock?.active ? "ok" : ""}`}>
                  {tools.unlockLabel}
                </span>
              </div>
              <div style={{ fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.45 }}>
                {plugins?.gpu_unlock?.note || "显示本机内核模块的加载状态。"}
              </div>
              <div style={{ marginTop: "auto", paddingTop: 2 }}>
                {gpuUnlockAddon?.can_rollback && edition === "linux" ? (
                  <button
                    type="button"
                    className="btn btn-sm"
                    style={{ width: "100%" }}
                    disabled={installingAddonId !== null || activeTask?.status === "running"}
                    onClick={() => confirmUnlockRollback(gpuUnlockAddon)}
                  >
                    停用并回滚启动项
                  </button>
                ) : (
                  <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                    {"模块状态不能代表实际加速效果。"}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* 3. Single-GPU Hyper Tool (with fast timeout/cached verify!) */}
          {tools.hyper && (
            <div onMouseMove={handleCardPointerMove} className="glass-card interactive-tile hw-card-anim" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <span style={{ fontWeight: 700, fontSize: 14 }}>单卡极限工具</span>
                <span className={`tag ${hyperProbe?.verified ? "ok" : hyperEngine?.install_state?.status === "installing" ? "cyan" : edition === "linux" ? "warn" : "indigo"}`}>
                  {hyperVerifyBusy
                    ? "校验中…"
                    : hyperProbe?.verified
                      ? "程序可执行"
                      : hyperEngine?.install_state?.status === "installing"
                        ? `${hyperEngine.install_state.progress}%`
                        : edition === "linux"
                          ? "未就绪"
                          : "Linux"}
                </span>
              </div>
              <div style={{ fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.45 }}>
                用于匹配的单卡推理。快速校验只检查程序能否启动。
              </div>
              {hyperProbe?.error && (
                <div style={{ fontSize: 11.5, color: "var(--danger)", lineHeight: 1.4 }}>
                  {hyperProbe.error}
                </div>
              )}
              {!hyperProbe?.error && hyperProbe?.message && (
                <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>{hyperProbe.message}</div>
              )}
              <div style={{ display: "flex", gap: 6, marginTop: "auto", paddingTop: 2 }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ flex: 1 }}
                  disabled={hyperVerifyBusy}
                  onClick={() => void handleVerifyHyperCore()}
                >
                  <IconSearch size={12} /> {hyperVerifyBusy ? "检测中…" : "快速校验"}
                </button>
                {edition === "linux" && hyperEngine?.installable && !hyperProbe?.verified && (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    style={{ flex: 1 }}
                    disabled={otherRequests.has("cosmic_hyper") || hyperEngine.install_state?.status === "installing"}
                    onClick={() => handleInstallEngine("cosmic_hyper")}
                  >
                    <IconDownload size={12} /> 一键安装
                  </button>
                )}
              </div>
            </div>
          )}
        </div>
      </section>
      )}

      {/* SECTION 7: One-Click AI Ecosystem Companion Software Library + Workbenches */}
      <section style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <div className="section-heading">
          <h2 className="section-title">常用软件与扩展</h2>
          <span className="tag indigo">诊断压测 · 远控组网 · 奇点工具矩阵（11 项）</span>
        </div>

        {(plugins?.companion_tools?.length || 0) > 0 && (
          <div className="grid-3">
            {(plugins?.companion_tools || [])
              .filter((tool) => !tool.legacy_alias)
              .map((tool) => {
                const busyTool = installingToolId === tool.id || (activeTask?.addon_id === tool.id && activeTask.status === "running");
                const unsupported = tool.platform_supported === false;
                const badgeClass = tool.installed ? "ok" : unsupported ? "warn" : "";
                const badgeText = tool.status_label || (tool.installed ? "已安装" : unsupported ? "暂不支持" : "未安装");
                return (
                  <div
                    key={tool.id}
                    onMouseMove={handleCardPointerMove}
                    className="glass-card interactive-tile hw-card-anim"
                    style={{ display: "flex", flexDirection: "column", gap: 8 }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                      <span style={{ fontWeight: 700, fontSize: 13.5 }}>{tool.name}</span>
                      <span className={`tag ${badgeClass}`}>
                        {badgeText}
                      </span>
                    </div>
                    <div style={{ fontSize: 11.5, color: "var(--ink-secondary)", lineHeight: 1.45 }}>
                      {tool.summary}
                    </div>
                    {tool.version && (
                      <div style={{ fontSize: 11, fontFamily: "var(--font-mono)", color: "var(--ink-muted)" }}>
                        版本: {tool.version}
                      </div>
                    )}
                    {tool.id === "todesk" && edition === "linux" && !tool.can_auto_install ? (
                      <div className="gpu-todesk-links">
                        <button
                          type="button"
                          className="btn btn-sm btn-primary"
                          onClick={() => {
                            if (window.cosmic?.openExternal) {
                              void window.cosmic.openExternal(TODESK_LINUX_PAGE);
                            } else {
                              window.open(TODESK_LINUX_PAGE, "_blank", "noopener,noreferrer");
                            }
                          }}
                        >
                          <IconArrowUpRight size={12} /> ToDesk 官方下载
                        </button>
                        <button className="btn btn-sm" type="button" onClick={() => void copyToDeskLink()}>
                          {toDeskCopy === "ok" ? "已复制" : "复制链接"}
                        </button>
                        {toDeskCopy === "manual" && <input aria-label="ToDesk 下载链接" readOnly
                          value={TODESK_LINUX_PAGE} onFocus={event => event.currentTarget.select()} />}
                      </div>
                    ) : (
                      <div style={{ marginTop: "auto", paddingTop: 2, display: "flex", gap: 6, flexWrap: "wrap" }}>
                        <button
                          type="button"
                          className={`btn btn-sm ${tool.installed || unsupported ? "" : "btn-primary"}`}
                          style={{ flex: 1 }}
                          disabled={busyTool || unsupported}
                          onClick={() => void handleInstallCompanion(tool.id, tool.download_url, "", tool.name)}
                        >
                          <IconDownload size={12} />
                          {busyTool
                            ? "处理中…"
                            : unsupported
                              ? "当前平台不支持"
                              : tool.installed
                                ? "已安装 / 更新"
                                : tool.action_label}
                        </button>
                        {tool.id === "todesk" && edition === "linux" && (
                          <button className="btn btn-sm" type="button" onClick={() => void copyToDeskLink()}>
                            {toDeskCopy === "ok" ? "已复制" : "官方页"}
                          </button>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
          </div>
        )}

        <div
          className="glass-card"
          style={{
            padding: "11px 15px",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 10,
            flexWrap: "wrap",
          }}
        >
          <span style={{ fontSize: 12.5, color: "var(--ink-muted)" }}>独立工作台快捷入口（与五大推理模式分离，保持主界面清爽）</span>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            {onOpenFinetune && (
              <button type="button" className="btn btn-sm" onClick={onOpenFinetune}>
                <IconFinetune size={13} /> 模型微调工作台 <IconArrowUpRight size={12} />
              </button>
            )}
            {onOpenMediaTab && (
              <button type="button" className="btn btn-sm" onClick={() => onOpenMediaTab("video")}>
                <IconVideo size={13} /> 视频 / 多模态引擎 <IconArrowUpRight size={12} />
              </button>
            )}
          </div>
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
              {sudoPromptAddon.id === "nvidia_driver" && sudoPrompt?.planId
                ? `确认安装 ${plan?.spec}。完成后需手动重启电脑。`
                : sudoPromptAddon.id === "gpu_unlock_rollback"
                  ? "授权后将备份启动设置，重启后停用 GPU Unlock。"
                  : sudoPromptAddon.id === "dcgm_repair"
                    ? "授权后将重启 NVIDIA DCGM 服务并开启所有显卡的持久模式（nvidia-smi -pm 1，密码仅用于本次授权，不保存）。"
                    : `授权后将自动配置官方软件源并安装 ${sudoPromptAddon.name}（密码仅用于本次授权，不保存）。`}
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
              <button type="button" className="btn" onClick={closeSudoPrompt}>
                取消
              </button>
              <button type="submit" className="btn btn-primary" disabled={sudoBusy || !sudoPassword}>
                {sudoBusy
                  ? "授权中…"
                  : sudoPromptAddon.id === "gpu_unlock_rollback"
                    ? "确认停用"
                    : sudoPromptAddon.id === "dcgm_repair"
                      ? "确认修复"
                      : "确认安装"}
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
};
