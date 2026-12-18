import { LoadTiming } from "./LoadTiming";
import { backendName } from "../lib/loadTiming";
import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import gsap from "gsap";
import { api, formatEngineLabel } from "../lib/api";
import { gpuInventoryKey, singleCardCandidate } from "../lib/gpuInventory";
import type {
  AppEdition,
  EngineCustomConfig,
  EngineInfo,
  HardwareSnapshot,
  LoadPlanPreview,
  LocalModel,
  MultiGpuTestResult,
  PerformanceModeId,
  RuntimeSlot,
  RuntimeStatus,
} from "../types";
import { IconAlertTriangle, IconBolt, IconCheck, IconLock, IconPlus, IconShield, IconSliders, IconSparkle, IconStop, IconX, ModelAvatar } from "./Icons";
import { ApplePillDropdown } from "./ApplePillDropdown";

interface Props {
  open: boolean;
  onClose: () => void;
  models: LocalModel[];
  engines: EngineInfo[];
  runtime: RuntimeStatus | null;
  hardware?: HardwareSnapshot | null;
  edition: AppEdition;
  initialModelId?: string | null;
  onLoad: (opts: {
    model_id: string;
    mode: PerformanceModeId;
    engine?: string;
    context_length: number;
    kv_cache: string;
    speculative: boolean;
    engine_config?: EngineCustomConfig;
    keep_existing?: boolean;
    gpu_ids?: string;
  }) => Promise<void>;
  onEject: (slotId?: string) => Promise<void>;
  onSetPrimary?: (slotId: string) => Promise<void>;
}

const COSMIC_TIER_ENGINES = new Set(["cosmic_turbo", "cosmic_compress", "cosmic_universe"]);
const GPU_BLOCKED_MSG = "未检测到可用 GPU 加速环境，已阻止回退至 CPU，请先检查显卡驱动/CUDA";

const ENGINE_META: Record<string, { label: string; badge: string; desc: string; mode: PerformanceModeId }> = {
  cosmic_turbo: {
    label: "超极速模式",
    badge: "持续生成优先",
    desc: "适合长文生成，短问答请对比首字用时",
    mode: "max_speed",
  },
  cosmic_compress: {
    label: "适中模式",
    badge: "专家缓存",
    desc: "按需缓存常用专家，在显存与主存间分配权重",
    mode: "balanced",
  },
  cosmic_universe: {
    label: "超级压缩模式",
    badge: "节省显存",
    desc: "适用于显存装不下的模型，速度取决于内存与传输带宽",
    mode: "memory_tier",
  },
  standard: {
    label: "llama.cpp 官方推理",
    badge: "官方原生引擎",
    desc: "官方 llama.cpp GGUF 引擎，支持全手动调参",
    mode: "balanced",
  },
  vllm: {
    label: "vLLM 官方推理",
    badge: "官方高并发引擎",
    desc: "官方 vLLM 引擎，支持 Safetensors 与多卡 TP/PP",
    mode: "balanced",
  },
};

export const LoadModelModal: React.FC<Props> = ({
  open,
  onClose,
  models,
  engines,
  runtime,
  hardware,
  edition,
  initialModelId,
  onLoad,
  onEject,
  onSetPrimary,
}) => {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const bodyRef = useRef<HTMLDivElement | null>(null);

  const [modelId, setModelId] = useState<string>("");
  const initialChoiceFor = useRef<string | null>(null);
  const [selectedEngine, setSelectedEngine] = useState<string>("");
  const [contextLength, setContextLength] = useState<number>(32768);
  const [speculative, setSpeculative] = useState<boolean>(true);
  const [singleUser, setSingleUser] = useState(false);
  const [appendMode, setAppendMode] = useState<boolean>(false);
  const [dismissErrorPanel, setDismissErrorPanel] = useState<boolean>(false);
  const [selectedGpuIds, setSelectedGpuIds] = useState<string[]>([]);
  const [manualGpus, setManualGpus] = useState(false);
  const [gpuTestBusy, setGpuTestBusy] = useState(false);
  const [gpuTestResult, setGpuTestResult] = useState<MultiGpuTestResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [plan, setPlan] = useState<LoadPlanPreview | null>(null);
  const [planLoading, setPlanLoading] = useState(false);
  const [showLogs, setShowLogs] = useState(false);
  const [loadLogs, setLoadLogs] = useState<string[]>([]);

  // Power-user Config state for 原装 llama.cpp & 原装 vLLM
  const [stdNgl, setStdNgl] = useState<string>("99");
  const [stdNcmoe, setStdNcmoe] = useState<string>("");
  const [stdKv, setStdKv] = useState<string>("q4_0");
  const [stdParallel, setStdParallel] = useState<string>("1");
  const [stdBatch, setStdBatch] = useState<string>("2048");
  const [stdUbatch, setStdUbatch] = useState<string>("512");
  const [stdThreads, setStdThreads] = useState<string>("");
  const [stdExtra, setStdExtra] = useState<string>("");

  const [vllmGpuUtil, setVllmGpuUtil] = useState<string>("0.88");
  const [vllmDtype, setVllmDtype] = useState<string>("float16");
  const [vllmPp, setVllmPp] = useState("1");
  const [vllmTp, setVllmTp] = useState<string>("1");
  const [vllmKvDtype, setVllmKvDtype] = useState<string>("auto");
  const [vllmEager, setVllmEager] = useState<boolean>(false);
  const [vllmExtra, setVllmExtra] = useState<string>("");

  const activeSlots: RuntimeSlot[] = useMemo(() => {
    if (runtime?.slots && runtime.slots.length > 0) return runtime.slots;
    if (runtime?.status && runtime.status !== "idle" && runtime.model) {
      return [
        {
          slot_id: runtime.slot_id || "primary",
          is_primary: true,
          status: runtime.status as "loading" | "ready" | "error",
          error: runtime.error,
          error_tail: runtime.error_tail,
          verified_ready: runtime.verified_ready,
          vram_allocated_gib: runtime.vram_allocated_gib,
          engine_id: runtime.engine_id,
          engine_label: runtime.engine_label,
          mode: runtime.mode,
          backend_url: runtime.backend_url,
          supports_anthropic_native: runtime.supports_anthropic_native,
          model: runtime.model,
          served_model_id: runtime.served_model_id,
          context_length: runtime.context_length,
          plan_summary: runtime.plan_summary,
          plan_warning: runtime.plan_warning,
          load_progress_pct: runtime.load_progress_pct,
          load_stage: runtime.load_stage,
          load_elapsed_s: runtime.load_elapsed_s,
          load_remaining_s: runtime.load_remaining_s,
          load_eta_source: runtime.load_eta_source,
          load_timeout_remaining_s: runtime.load_timeout_remaining_s,
          started_at: runtime.started_at,
          ready_at: runtime.ready_at,
          load_seconds: runtime.load_seconds,
        },
      ];
    }
    return [];
  }, [runtime]);

  const isLocked = runtime?.status === "ready" && Boolean(runtime.model) && !appendMode;
  const isLoading = runtime?.status === "loading" && !appendMode;
  const isErrorState = runtime?.status === "error" && !appendMode && !dismissErrorPanel;
  const isTierEngine = COSMIC_TIER_ENGINES.has(selectedEngine);
  const detectedGpus = useMemo(() => hardware?.gpus || [], [hardware?.gpus]);
  const isApple = edition === "macos" || Boolean(hardware?.is_apple_silicon);
  const noGpuBlocked = !isApple && detectedGpus.length === 0;
  const inventoryKey = gpuInventoryKey(edition, hardware);
  const gpuPin = isApple ? "" : selectedGpuIds.join(",");

  const isMixedSelectedGpus = useMemo(() => {
    if (isApple || selectedGpuIds.length < 2) return false;
    const picked = detectedGpus.filter((g) => selectedGpuIds.includes(String(g.index)));
    if (picked.length < 2) return false;
    const names = new Set(picked.map((g) => g.name.trim().toLowerCase()));
    const vrams = picked.map((g) => g.vram_total_mib);
    return names.size > 1 || Math.max(...vrams) - Math.min(...vrams) > 512;
  }, [isApple, selectedGpuIds, detectedGpus]);

  const selectedModel = useMemo(
    () => models.find((m) => m.id === modelId) || models[0] || null,
    [models, modelId],
  );

  const tierEngines = useMemo(() => {
    const order = ["cosmic_turbo", "cosmic_compress", "cosmic_universe"];
    const byId = new Map(engines.map((e) => [e.id, e]));
    return order.map((id) => byId.get(id)).filter((e): e is EngineInfo => Boolean(e));
  }, [engines]);

  const baselineEngines = useMemo(() => {
    const order = edition === "macos" ? ["standard"] : ["standard", "vllm"];
    const byId = new Map(engines.map((e) => [e.id, e]));
    return order.map((id) => byId.get(id)).filter((e): e is EngineInfo => Boolean(e));
  }, [engines, edition]);

  const disabledReason = (e: EngineInfo, format: string | undefined = selectedModel?.format) => {
    if (e.install_state?.status === "installing") return "安装中";
    if (!e.available) return e.install_state?.status === "failed" ? "安装失败" : e.status_label || "未安装";
    if (format && e.formats?.length && !e.formats.includes(format)) return "格式不支持";
    return "";
  };
  const eligible = [...tierEngines, ...baselineEngines].filter((e) => !disabledReason(e));
  const canLoadEngine = eligible.some((e) => e.id === selectedEngine);
  const [planError, setPlanError] = useState("");
  const launchError = !canLoadEngine ? "没有可用的兼容引擎，请去「引擎与硬件」检查安装状态。"
    : planError || plan?.launch_error || (plan?.available === false ? "所选配置暂不可用" : "");
  const defaultEngine = (format: string) => {
    const options = [...tierEngines, ...baselineEngines].filter((e) => !disabledReason(e, format));
    const volta = detectedGpus.some((g) => /v100|titan v|gv100/i.test(g.name));
    if (volta && format === "gguf") {
      const primary = options.find((e) => e.id === "standard");
      if (primary) return primary.id;
    }
    return options[0]?.id || "";
  };
  useLayoutEffect(() => {
    if (open && selectedModel && !canLoadEngine) setSelectedEngine(defaultEngine(selectedModel.format));
  }, [open, selectedModel?.id, canLoadEngine, engines]);

  const fmtCtx = (tokens: number): string => {
    if (tokens >= 1_000_000) {
      const m = tokens / 1_048_576;
      return `${Number(m.toFixed(1))}M`;
    }
    return `${Math.max(1, Math.round(tokens / 1024))}K`;
  };

  const contextPresets = useMemo(() => {
    const maxNative = selectedModel?.max_context || 65536;
    const candidates = [
      { value: 4096, label: "4K" },
      { value: 8192, label: "8K" },
      { value: 16384, label: "16K" },
      { value: 32768, label: "32K" },
      { value: 65536, label: "64K" },
      { value: 131072, label: "128K" },
      { value: 262144, label: "256K" },
    ].filter((p) => p.value < maxNative);
    candidates.push({ value: 0, label: `拉满 (${fmtCtx(maxNative)})` });
    return candidates;
  }, [selectedModel?.max_context]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
      if (bodyRef.current) {
        gsap.fromTo(
          bodyRef.current,
          { opacity: 0, y: 14, scale: 0.97 },
          { opacity: 1, y: 0, scale: 1, duration: 0.22, ease: "power2.out", clearProps: "transform,opacity" },
        );
      }
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  // Start with the current inventory. A validated preview can narrow the initial selection.
  useLayoutEffect(() => {
    if (!open) {
      setAppendMode(false);
      setSingleUser(false);
      setDismissErrorPanel(false);
      setGpuTestResult(null);
      return;
    }
    setErr("");
    setManualGpus(false);
    setDismissErrorPanel(false);
    if (!isApple && detectedGpus.length > 0) {
      const allIds = detectedGpus.map((g) => String(g.index));
      setSelectedGpuIds(allIds);
      setVllmTp(String(Math.max(1, allIds.length)));
    } else {
      setSelectedGpuIds([]);
      setVllmTp("1");
    }
    const target = models.find((m) => m.id === initialModelId) || runtime?.model || models[0];
    if (target) {
      initialChoiceFor.current = null;
      setModelId(target.id);
      setSelectedEngine(defaultEngine(target.format));
      const maxC = target.max_context || 65536;
      setContextLength(target.is_hybrid_ssm && maxC >= 65536 ? 65536 : Math.min(32768, maxC));
    }
  }, [open, initialModelId, models.map((m) => m.id).join("|"), runtime?.model?.id, inventoryKey, isApple]);

  const toggleGpu = (id: string) => {
    setManualGpus(true);
    setGpuTestResult(null);
    setSelectedGpuIds((prev) => {
      const exists = prev.includes(id);
      const next = exists ? prev.filter((x) => x !== id) : [...prev, id];
      setVllmTp(String(Math.max(1, next.length)));
      return next;
    });
  };

  const selectAllGpus = () => {
    setManualGpus(true);
    const allIds = detectedGpus.map((g) => String(g.index));
    setSelectedGpuIds(allIds);
    setVllmTp(String(Math.max(1, allIds.length)));
    setGpuTestResult(null);
  };

  const handleTestMultiGpu = async () => {
    setGpuTestBusy(true);
    setGpuTestResult(null);
    try {
      const res = await api.testMultiGpu(gpuPin || undefined, selectedEngine);
      setGpuTestResult(res);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setGpuTestBusy(false);
    }
  };

  const allowSingleUser = edition === "linux" && selectedEngine === "cosmic_turbo" &&
    selectedModel?.format === "gguf" && selectedModel.is_moe === false && !selectedModel.expert_count &&
    !(speculative && selectedModel.has_mtp) && contextLength === 4096 && selectedGpuIds.length === 1 &&
    detectedGpus.some(g => String(g.index) === gpuPin && !/v100|titan v|gv100/i.test(g.name));

  const buildCustomConfig = (): EngineCustomConfig | undefined => {
    if (singleUser && allowSingleUser) return { single_user: true };
    if (selectedEngine === "standard") {
      const cfg: EngineCustomConfig = {
        ctx_size: contextLength,
        kv_cache_type: stdKv,
        n_gpu_layers: Math.max(1, Number(stdNgl) || 99),
        parallel: Math.max(1, Number(stdParallel) || 1),
        batch_size: Math.max(256, Number(stdBatch) || 2048),
        ubatch_size: Math.max(128, Number(stdUbatch) || 512),
      };
      if (stdNcmoe.trim() !== "") cfg.n_cpu_moe = Math.max(0, Number(stdNcmoe) || 0);
      if (stdThreads.trim() !== "") cfg.threads = Math.max(1, Number(stdThreads) || 8);
      if (stdExtra.trim()) cfg.extra_args = stdExtra.trim();
      return cfg;
    }
    if (selectedEngine === "vllm") {
      const cfg: EngineCustomConfig = {
        max_model_len: contextLength,
        gpu_memory_utilization: Math.min(0.98, Math.max(0.3, Number(vllmGpuUtil) || 0.88)),
        dtype: vllmDtype,
        tensor_parallel_size: selectedGpuIds.length > 0 ? selectedGpuIds.length : Math.max(1, Number(vllmTp) || 1),
        pipeline_parallel_size: Math.max(1, Number(vllmPp) || 1),
        kv_cache_dtype: vllmKvDtype,
        enforce_eager: vllmEager,
      };
      if (vllmExtra.trim()) cfg.extra_args = vllmExtra.trim();
      return cfg;
    }
    return undefined;
  };

  useEffect(() => {
    setPlanError("");
    setPlan(null);
    setPlanLoading(false);
    if (!open || !selectedModel || !canLoadEngine || isLocked || isLoading || isErrorState) return;
    if (!isApple && detectedGpus.length > 0 && selectedGpuIds.length === 0) {
      setPlan(null);
      return;
    }
    let cancelled = false;
    setPlanLoading(true);
    const meta = ENGINE_META[selectedEngine] || ENGINE_META.cosmic_turbo;
    const allIds = detectedGpus.map(g => String(g.index));
    const automatic = !manualGpus && !isApple && allIds.length > 1;
    const request = {
        gpu_ids: automatic ? allIds.join(",") : gpuPin || undefined,
        model_id: selectedModel.id,
        mode: meta.mode,
        engine: selectedEngine,
        context_length: contextLength,
        kv_cache: isTierEngine ? "auto" : stdKv,
        engine_config: buildCustomConfig(),
    };
    api.runtimePlan(request)
      .then(async (res) => {
        if (cancelled) return;
        if (initialChoiceFor.current !== selectedModel.id) {
          initialChoiceFor.current = selectedModel.id;
          const next = res.recommended_engine;
          if (next && next !== selectedEngine && eligible.some(e => e.id === next)) {
            setSelectedEngine(next);
            return;
          }
        }
        let ids = allIds;
        let preview = res;
        if (automatic && selectedEngine === "standard" && !stdExtra.trim() &&
            !stdNcmoe.trim() && Number(stdNgl) === 99 && Number(stdParallel) === 1) {
          const card = singleCardCandidate(detectedGpus, res);
          if (card) {
            const single = await api.runtimePlan({ ...request, gpu_ids: String(card.index) });
            if (cancelled) return;
            if (single.available && single.engine_id === res.engine_id &&
                single.offload_mode === "full_gpu" && single.vram_est_gib + 1.5 <= card.vram_free_mib / 1024) {
              ids = [String(card.index)];
              preview = { ...single, summary: "单卡可容纳完整模型，避免跨卡传输 · " + single.summary };
            }
          }
        }
        if (automatic && ids.join(",") !== gpuPin) {
          setSelectedGpuIds(ids);
          setVllmTp(String(ids.length));
          setGpuTestResult(null);
        }
        setPlan(preview);
      })
      .catch((error) => {
        if (!cancelled) setPlanError(error instanceof Error ? error.message : "引擎检查失败，请稍后重试");
      })
      .finally(() => {
        if (!cancelled) setPlanLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, selectedModel?.id, canLoadEngine, selectedEngine, contextLength, stdExtra, vllmExtra, vllmDtype, vllmKvDtype, vllmEager, stdNgl, stdNcmoe, stdKv, stdParallel, stdBatch, stdUbatch, stdThreads, singleUser, allowSingleUser, manualGpus, gpuPin, vllmTp, vllmPp, inventoryKey, isLocked, isLoading, isErrorState]);

  useEffect(() => {
    if (!open || !isLoading) return;
    const poll = () => {
      api.runtimeLogs(35).then((r) => setLoadLogs(r.lines || [])).catch(() => {});
    };
    poll();
    const id = window.setInterval(poll, 1000);
    return () => window.clearInterval(id);
  }, [open, isLoading]);

  const handleClose = () => {
    if (dialogRef.current) dialogRef.current.returnValue = "";
    onClose();
  };

  const handleBackdropClick = (e: React.MouseEvent<HTMLDialogElement>) => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    const rect = dialog.getBoundingClientRect();
    const inside = e.clientX >= rect.left && e.clientX <= rect.right && e.clientY >= rect.top && e.clientY <= rect.bottom;
    if (!inside) handleClose();
  };

  const handleSubmit = async () => {
    if (!selectedModel || !plan || planLoading || launchError) return;
    if (noGpuBlocked) {
      setErr(GPU_BLOCKED_MSG);
      return;
    }
    if (!isApple && detectedGpus.length > 0 && selectedGpuIds.length === 0) {
      setErr("请至少勾选 1 张 GPU（已禁用静默回退至 CPU）。");
      return;
    }
    setBusy(true);
    setErr("");
    setDismissErrorPanel(false);
    try {
      const meta = ENGINE_META[selectedEngine] || ENGINE_META.cosmic_turbo;
      await onLoad({
        model_id: selectedModel.id,
        mode: meta.mode,
        engine: selectedEngine,
        context_length: contextLength,
        kv_cache: isTierEngine ? "auto" : stdKv,
        speculative,
        engine_config: buildCustomConfig(),
        keep_existing: appendMode,
        gpu_ids: gpuPin || undefined,
      });
      setAppendMode(false);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleEjectNow = async (slotId?: string) => {
    setBusy(true);
    setErr("");
    try {
      await onEject(slotId);
      setDismissErrorPanel(true);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleMakePrimary = async (slotId: string) => {
    if (!onSetPrimary) return;
    setBusy(true);
    try {
      await onSetPrimary(slotId);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const loadPct = Math.max(4, Math.min(100, runtime?.load_progress_pct ?? 8));

  const renderEngineButton = (eng: EngineInfo) => {
    const active = selectedEngine === eng.id;
    const meta = ENGINE_META[eng.id] || { label: eng.name, badge: "", desc: eng.role, mode: "balanced" as PerformanceModeId };
    const estimate = plan?.mode_estimates?.[eng.id];
    const reason = disabledReason(eng) || (estimate?.available === false ? "当前配置不支持" : "");
    const backend = backendName(active ? plan?.backend_driver : estimate?.backend_driver);
    const shortChat = edition === "windows" && backend === "Strata" && eng.id === "cosmic_compress" &&
      /qwen3[.]6[-_ ]35b/i.test(selectedModel?.name || "");
    const details = backend === "Strata" && eng.id === "cosmic_universe"
      ? "请求按 512 个 token 分块预填充，实际取决于核心版本"
      : shortChat ? "短问答优先试用，关注首字等待时间"
      : backend === "KTransformers" ? "使用 CPU 与 GPU 分担混合专家模型"
      : backend === "MLX" ? "使用 Apple 芯片与统一内存" : meta.desc;
    const disabled = Boolean(reason);

    return (
      <button
        key={eng.id}
        title={estimate?.launch_error || undefined}
        type="button"
        disabled={disabled}
        onClick={() => {
          initialChoiceFor.current = selectedModel?.id ?? null;
          setSelectedEngine(eng.id);
        }}
        className="glass-card-subtle"
        style={{
          padding: "10px 12px",
          textAlign: "left",
          cursor: disabled ? "not-allowed" : "pointer",
          opacity: disabled ? 0.48 : 1,
          background: active ? "var(--surface-panel)" : "var(--surface-subtle)",
          borderColor: active ? "var(--accent)" : "var(--line)",
          boxShadow: active ? "0 0 0 1px var(--accent)" : undefined,
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
          <span style={{ fontWeight: 700, fontSize: 13, color: "var(--ink)" }}>{meta.label}</span>
          <span className={`tag ${disabled ? "warn" : active ? "cyan" : COSMIC_TIER_ENGINES.has(eng.id) ? "ok" : ""}`} style={{ height: 19, fontSize: 10 }}>
            {reason || (shortChat ? "短问答" : meta.badge)}
          </span>
        </div>
        <div style={{ fontSize: 11.5, color: "var(--ink-secondary)", marginTop: 4 }}>{details}</div>
        {!disabled && (backend || estimate?.estimated_tps_range) && (
          <div style={{ marginTop: 6, fontSize: 11.5, fontFamily: "var(--font-mono)", fontWeight: 700, color: COSMIC_TIER_ENGINES.has(eng.id) ? "var(--ok)" : "var(--ink-secondary)" }}>
            {[backend, estimate?.estimated_tps_range && "估算 " + estimate.estimated_tps_range].filter(Boolean).join(" · ")}
          </div>
        )}
      </button>
    );
  };

  return (
    <dialog
      ref={dialogRef}
      className="cosmic-modal"
      onCancel={(e) => {
        e.preventDefault();
        handleClose();
      }}
      onClick={handleBackdropClick}
      aria-labelledby="load-model-title"
    >
      <div ref={bodyRef} className="modal-card">
        <div className="modal-head">
          <h2 id="load-model-title" className="modal-title">
            {isLoading
              ? "正在加载并校验模型…"
              : isErrorState
                ? "模型加载失败"
                : isLocked
                  ? activeSlots.length > 1
                    ? `运行中（${activeSlots.length} 模型并发）`
                    : "模型运行中"
                  : appendMode
                    ? "追加挂载模型"
                    : "加载本地模型"}
          </h2>
          <button type="button" className="btn btn-sm" onClick={handleClose} aria-label="关闭窗口">
            <IconX size={15} />
          </button>
        </div>

        <div className="modal-body">
          {/* REAL FAILURE DIAGNOSIS STATE */}
          {isErrorState ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div
                className="glass-card"
                style={{
                  padding: "14px 16px",
                  borderColor: "rgba(220, 38, 38, 0.42)",
                  background: "var(--danger-soft)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 10,
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 8, color: "var(--danger)", fontWeight: 700, fontSize: 14 }}>
                  <IconAlertTriangle size={16} />
                  <span>{runtime?.model?.name || "模型"} 启动校验未通过</span>
                </div>
                <div style={{ fontSize: 13, color: "var(--ink)", lineHeight: 1.6 }}>
                  {runtime?.error || "推理进程已退出，模型未成功载入显存。"}
                </div>
                {(runtime?.error_tail?.length || 0) > 0 && (
                  <pre className="code-block scroll-area" style={{ maxHeight: 170, fontSize: 11, margin: 0, whiteSpace: "pre-wrap" }}>
                    {runtime!.error_tail!.join("\n")}
                  </pre>
                )}
              </div>
            </div>
          ) : isLoading ? (
            /* LIVE LOADING PROGRESS STATE */
            <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              <div
                className="glass-card"
                style={{
                  padding: "16px 18px",
                  borderColor: "var(--accent-border)",
                  background: "var(--surface-panel)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 12,
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
                  <ModelAvatar
                    avatarUrl={runtime?.model?.avatar_url}
                    vendor={runtime?.model?.vendor}
                    name={runtime?.model?.name || "Model"}
                    size={46}
                  />
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div style={{ fontWeight: 600, fontSize: 15, color: "var(--ink)", wordBreak: "break-word" }}>
                      {runtime?.model?.name || "正在加载模型"}
                    </div>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 5 }}>
                      <span className="tag cyan">{runtime?.engine_label || formatEngineLabel(runtime?.engine_id)}</span>
                      {runtime?.context_length && <span className="tag">{Math.round(runtime.context_length / 1024)}K</span>}
                    </div>
                  </div>
                  <div style={{ fontSize: 22, fontWeight: 700, fontFamily: "var(--font-mono)", color: "var(--accent)" }}>
                    {loadPct}%
                  </div>
                </div>

                <LoadTiming runtime={runtime} />
                <div className="progress-track" role="progressbar" aria-label="模型加载阶段" aria-valuenow={loadPct} style={{ height: 6 }}>
                  <div className="progress-fill" style={{ width: `${loadPct}%`, background: "var(--accent)", transition: "width 0.35s ease" }} />
                </div>

                <div style={{ fontSize: 13, fontWeight: 500, color: "var(--ink)" }}>
                  {runtime?.load_stage || "正在写入显存并校验 /health 与 /v1/models…"}
                </div>

                {runtime?.plan_summary && (
                  <div style={{ fontSize: 12, color: "var(--ink-secondary)" }}>{runtime.plan_summary}</div>
                )}
              </div>

              <div>
                <button type="button" className="btn btn-sm" onClick={() => setShowLogs((v) => !v)} style={{ marginBottom: showLogs ? 8 : 0 }}>
                  {showLogs ? "收起启动日志" : `实时日志 (${loadLogs.length} 行)`}
                </button>
                {showLogs && (
                  <pre className="code-block scroll-area" style={{ maxHeight: 180, fontSize: 11, margin: 0, whiteSpace: "pre-wrap" }}>
                    {loadLogs.length ? loadLogs.join("\n") : "等待日志输出…"}
                  </pre>
                )}
              </div>
            </div>
          ) : isLocked && runtime?.model ? (
            /* MODEL READY & CONCURRENT MULTI-SLOT POOL VIEW */
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {activeSlots.map((slot) => (
                <div
                  key={slot.slot_id}
                  className="glass-card"
                  style={{
                    padding: "14px 16px",
                    borderColor: slot.is_primary ? "var(--accent-border)" : "var(--line)",
                    background: "var(--surface-panel)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 10,
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                    <ModelAvatar
                      avatarUrl={slot.model?.avatar_url}
                      vendor={slot.model?.vendor}
                      name={slot.model?.name || slot.served_model_id || "Model"}
                      size={44}
                    />
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                        <span style={{ fontWeight: 600, fontSize: 14.5, color: "var(--ink)", wordBreak: "break-word" }}>
                          {slot.model?.name || slot.served_model_id}
                        </span>
                        {slot.is_primary && <span className="tag ok">主模型</span>}
                        {slot.verified_ready && <span className="tag ok">已实测校验</span>}
                      </div>
                      <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 6 }}>
                        <span className="tag cyan">
                          <IconLock size={11} />
                          {slot.engine_label || formatEngineLabel(slot.engine_id)}
                        </span>
                        {slot.context_length && <span className="tag">{Math.round(slot.context_length / 1024)}K</span>}
                        {slot.gpu_ids && <span className="tag indigo">GPU {slot.gpu_ids}</span>}
                        {(slot.vram_allocated_gib ?? 0) > 0 && <span className="tag">显存 {slot.vram_allocated_gib?.toFixed(1)}G</span>}
                        {slot.port && <span className="tag" style={{ fontFamily: "var(--font-mono)" }}>:{slot.port}</span>}
                      </div>
                    </div>
                    <div style={{ display: "flex", gap: 6, flexShrink: 0 }}>
                      {!slot.is_primary && onSetPrimary && (
                        <button type="button" className="btn btn-sm" disabled={busy} onClick={() => void handleMakePrimary(slot.slot_id)}>
                          <IconCheck size={12} /> 设为主
                        </button>
                      )}
                      {activeSlots.length > 1 && (
                        <button type="button" className="btn btn-danger btn-sm" disabled={busy} onClick={() => void handleEjectNow(slot.slot_id)}>
                          <IconStop size={11} /> 卸载
                        </button>
                      )}
                    </div>
                  </div>
                  <LoadTiming runtime={slot} />
                  {slot.plan_summary && <div style={{ fontSize: 12, color: "var(--ink-secondary)" }}>{slot.plan_summary}</div>}
                </div>
              ))}

              <div className="glass-card-subtle" style={{ padding: "10px 14px", display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10 }}>
                <span style={{ fontSize: 12.5, color: "var(--ink-secondary)" }}>支持多模型并发，API 按 model 自动分流</span>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  disabled={busy || models.length === 0}
                  onClick={() => {
                    const other = models.find((m) => !activeSlots.some((s) => s.model?.id === m.id));
                    if (other) setModelId(other.id);
                    setAppendMode(true);
                  }}
                >
                  <IconPlus size={13} /> 追加模型
                </button>
              </div>
            </div>
          ) : models.length === 0 ? (
            <div style={{ textAlign: "center", padding: "32px 12px", color: "var(--ink-muted)" }}>
              <p style={{ fontSize: 14.5, fontWeight: 700, color: "var(--ink)", margin: "0 0 8px" }}>本地模型库为空</p>
              <p style={{ fontSize: 13, margin: 0 }}>请在「模型库」点击「全机扫描」或前往「模型广场」下载。</p>
            </div>
          ) : (
            /* CONFIGURATION FORM */
            <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              {/* Strict GPU-Only Alert */}
              {noGpuBlocked && (
                <div
                  style={{
                    padding: "10px 12px",
                    borderRadius: 10,
                    background: "var(--danger-soft)",
                    border: "1px solid rgba(220,38,38,0.34)",
                    color: "var(--danger)",
                    fontSize: 12.5,
                    fontWeight: 600,
                    display: "flex",
                    alignItems: "center",
                    gap: 8,
                  }}
                >
                  <IconAlertTriangle size={15} />
                  <span>{GPU_BLOCKED_MSG}</span>
                </div>
              )}

              {/* Explicit selection always takes priority over automatic placement. */}
              {!isApple && detectedGpus.length > 0 && (
                <fieldset style={{ margin: 0, padding: "11px 13px", borderRadius: 12, border: "1px solid var(--line)", background: "var(--surface-subtle)", minWidth: 0 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <legend style={{ fontSize: 12, color: "var(--ink)", fontWeight: 700, padding: 0, float: "left" }}>
                      选择显卡（已选 {selectedGpuIds.length}/{detectedGpus.length}）
                    </legend>
                    <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
                      {detectedGpus.length > 1 && selectedEngine === "standard" && (
                        <button type="button" className="btn btn-sm" aria-pressed={!manualGpus}
                          onClick={() => { selectAllGpus(); setManualGpus(false); }}>
                          {manualGpus ? "自动选卡" : "✓ 自动选卡"}
                        </button>
                      )}
                      {isMixedSelectedGpus && <span className="tag cyan">异构混搭</span>}
                      <button type="button" className="btn btn-sm" style={{ minHeight: 24, padding: "0 9px", fontSize: 11.5 }} onClick={selectAllGpus}>
                        全选显卡
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm"
                        style={{ minHeight: 24, padding: "0 9px", fontSize: 11.5 }}
                        disabled={gpuTestBusy || selectedGpuIds.length === 0}
                        onClick={() => void handleTestMultiGpu()}
                      >
                        <IconShield size={12} />
                        {gpuTestBusy ? "测试中…" : "多卡/异构混搭测试"}
                      </button>
                    </div>
                  </div>

                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 7, marginTop: 9 }}>
                    {detectedGpus.map((g) => {
                      const id = String(g.index);
                      const checked = selectedGpuIds.includes(id);
                      const disabled = selectedEngine === "vllm" && Number(vllmPp) > 1;
                      return (
                        <label
                          key={g.index}
                          style={{
                            display: "flex",
                            alignItems: "center",
                            gap: 8,
                            padding: "7px 10px",
                            borderRadius: 9,
                            cursor: disabled ? "not-allowed" : "pointer",
                            border: `1px solid ${checked ? "var(--accent)" : "var(--line)"}`,
                            background: checked ? "var(--surface-panel)" : "transparent",
                            fontSize: 12,
                          }}
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            disabled={disabled}
                            onChange={() => toggleGpu(id)}
                            style={{ accentColor: "var(--accent)" }}
                          />
                          <span style={{ fontFamily: "var(--font-mono)", fontWeight: 700, color: "var(--accent)" }}>GPU {id}</span>
                          <span style={{ flex: 1, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", color: "var(--ink)" }} title={g.name}>
                            {g.name.replace(/^NVIDIA\s+/i, "")}
                          </span>
                          <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--ink-secondary)", flexShrink: 0 }}>
                            {(g.vram_free_mib / 1024).toFixed(1)}/{(g.vram_total_mib / 1024).toFixed(0)}G
                          </span>
                        </label>
                      );
                    })}
                  </div>

                  {gpuTestResult && (
                    <div
                      style={{
                        marginTop: 9,
                        padding: "8px 10px",
                        borderRadius: 9,
                        background: gpuTestResult.ok ? "var(--ok-soft)" : "var(--danger-soft)",
                        border: `1px solid ${gpuTestResult.ok ? "rgba(63,115,84,0.3)" : "rgba(220,38,38,0.3)"}`,
                        fontSize: 11.5,
                        color: gpuTestResult.ok ? "var(--ok)" : "var(--danger)",
                        display: "flex",
                        flexDirection: "column",
                        gap: 4,
                      }}
                    >
                      <div style={{ fontWeight: 700 }}>{gpuTestResult.summary}</div>
                      {gpuTestResult.tensor_split && (
                        <div style={{ fontFamily: "var(--font-mono)", color: "var(--ink-secondary)" }}>
                          --tensor-split {gpuTestResult.tensor_split} · max_memory {JSON.stringify(gpuTestResult.max_memory)}
                        </div>
                      )}
                      {gpuTestResult.warnings.map((w, idx) => (
                        <div key={idx} style={{ color: "var(--warn)" }}>• {w}</div>
                      ))}
                    </div>
                  )}
                </fieldset>
              )}

              {/* Step 1: Select Local Model */}
              <div>
                <label style={{ display: "block", fontSize: 12, fontWeight: 700, color: "var(--ink-muted)", marginBottom: 6 }}>
                  1. 模型
                </label>
                <ApplePillDropdown
                  ariaLabel="选择本地模型"
                  fullWidth
                  value={selectedModel?.id || ""}
                  onChange={(val) => setModelId(val)}
                  options={models.map((m) => ({
                    value: m.id,
                    label: `${m.name}`,
                    subtitle: `${m.size_gib}G · ${m.quant}${m.params ? ` · ${m.params}` : ""}`,
                  }))}
                />
              </div>

              {/* Step 2: 3 Core Modes + 2 Official Native Engines */}
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                <div style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-muted)" }}>2. 三大核心模式</div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 8 }}>
                  {tierEngines.map(renderEngineButton)}
                </div>

                <div style={{ fontSize: 11.5, fontWeight: 700, color: "var(--ink-muted)", marginTop: 2 }}>官方原生推理引擎</div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 8 }}>
                  {baselineEngines.map(renderEngineButton)}
                </div>
              </div>

              {/* Step 3: Context Presets */}
              <div>
                <div style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-muted)", marginBottom: 6 }}>3. 上下文长度</div>
                <div style={{ display: "flex", gap: 7, flexWrap: "wrap" }}>
                  {contextPresets.map((p) => {
                    const active = contextLength === p.value;
                    return (
                      <button
                        key={p.value}
                        type="button"
                        onClick={() => setContextLength(p.value)}
                        className="glass-card-subtle"
                        style={{
                          flex: "1 1 80px",
                          padding: "7px 9px",
                          cursor: "pointer",
                          textAlign: "center",
                          borderColor: active ? "var(--accent)" : "var(--line)",
                          background: active ? "var(--surface-panel)" : "var(--surface-subtle)",
                          boxShadow: active ? "0 0 0 1px var(--accent)" : undefined,
                          fontFamily: "var(--font-mono)",
                          fontWeight: 600,
                          fontSize: 12.5,
                          color: active ? "var(--accent)" : "var(--ink)",
                        }}
                      >
                        {p.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Live Plan Preview (Tier Engines) */}
              {isTierEngine && (
                <div className="glass-card" style={{ padding: "11px 14px", display: "flex", flexDirection: "column", gap: 7 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 12 }}>
                    <span style={{ fontWeight: 600, color: "var(--ok)", display: "inline-flex", alignItems: "center", gap: 5 }}>
                      <IconSparkle size={13} /> {backendName(plan?.backend_driver) ? "推理后端 · " + backendName(plan?.backend_driver) : "自动分配方案"}
                    </span>
                    {planLoading && <span style={{ color: "var(--ink-muted)" }}>计算中…</span>}
                  </div>
                  {plan && !launchError && (
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                      {plan.estimated_tps_range && <span className="tag ok" style={{ fontFamily: "var(--font-mono)" }}>预计 {plan.estimated_tps_range}</span>}
                      <span className="tag cyan">显存 {plan.vram_est_gib.toFixed(1)}/{plan.total_vram_gib.toFixed(0)}G</span>
                      {!isApple && <span className="tag">内存 {plan.ram_est_gib.toFixed(1)}G</span>}
                      <span className="tag">KV {plan.kv_managed_by_engine ? "由引擎管理" : "估算 " + plan.kv_type.toUpperCase()}</span>
                      {plan.tensor_split && <span className="tag indigo">比例 {plan.tensor_split}</span>}
                    </div>
                  )}
                  {plan?.warning && (
                    <div style={{ fontSize: 11.5, color: "var(--warn)", display: "flex", alignItems: "center", gap: 6 }}>
                      <IconAlertTriangle size={13} /> {plan.warning}
                    </div>
                  )}
                  {allowSingleUser && (
                    <label style={{ display: "flex", alignItems: "center", gap: 7, fontSize: 12, cursor: "pointer" }}>
                      <input type="checkbox" checked={singleUser} onChange={e => setSingleUser(e.target.checked)} />
                      <span>单用户省显存 · 4K 上下文，每次处理 1 个请求。旧版引擎可能不支持。</span>
                    </label>
                  )}
                  {(plan?.backend_driver === "compress_core" ||
                    (plan?.backend_driver === "cosmic_apple_mlx" && selectedEngine === "cosmic_turbo") ||
                    (selectedModel?.has_mtp && plan?.backend_driver === "turbo_core")) && (
                    <label style={{ display: "flex", alignItems: "center", gap: 7, fontSize: 12, color: "var(--ink-secondary)", cursor: "pointer" }}>
                      <input type="checkbox" checked={speculative} onChange={(e) => setSpeculative(e.target.checked)} style={{ accentColor: "var(--accent)" }} />
                      <span>{plan?.backend_driver === "compress_core" ? "由 Strata 自动选择投机解码"
                        : plan?.backend_driver === "cosmic_apple_mlx" ? "请求投机解码" : "启用 MTP 多词预测"}</span>
                    </label>
                  )}
                  {plan?.backend_driver === "turbo_core" && selectedModel?.has_mtp && (
                    <span style={{fontSize: 12, color: "var(--ink-secondary)"}}>
                      提前猜测多个词元，再一起核对。生成代码和表格时可能更快，短回答不一定受益。
                    </span>
                  )}
                </div>
              )}

              {selectedEngine === "standard" && plan && !launchError && (
                <div style={{ display: "grid", gap: 6, fontSize: 12, lineHeight: 1.6, color: "var(--ink-secondary)" }}>
                  <span>{plan.summary}</span>
                  {plan.warning && <span role="status" style={{ color: "var(--warn)" }}>{plan.warning}</span>}
                  {plan.manual_layer_limit && (
                    <button type="button" className="btn btn-sm" style={{ justifySelf: "start" }}
                      onClick={() => setStdNgl(String(Math.max(99, plan.block_count + 1)))}>恢复 GPU 层数</button>
                  )}
                </div>
              )}

              {/* Power-user Config (原装 llama.cpp / 原装 vLLM) */}
              {!isTierEngine && (
                <div className="glass-card" style={{ padding: "12px 14px", display: "flex", flexDirection: "column", gap: 9 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, fontWeight: 700 }}>
                    <IconSliders size={13} />
                    <span>{selectedEngine === "vllm" ? "vLLM 官方推理参数" : "llama.cpp 官方推理参数"}</span>
                  </div>

                  {selectedEngine === "standard" ? (
                    <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 8 }}>
                      <label style={{ fontSize: 11, color: "var(--ink-secondary)" }}>
                        GPU 层 (-ngl)
                        <input className="input" style={{ marginTop: 3, height: 32 }} value={stdNgl} onChange={(e) => setStdNgl(e.target.value)} />
                      </label>
                      <label style={{ fontSize: 11, color: "var(--ink-secondary)" }}>
                        MoE 分层 (-ncmoe)
                        <input className="input" style={{ marginTop: 3, height: 32 }} value={stdNcmoe} onChange={(e) => setStdNcmoe(e.target.value)} placeholder="自动" />
                      </label>
                      <div style={{ fontSize: 11, color: "var(--ink-secondary)", display: "flex", flexDirection: "column", gap: 3 }}>
                        <span>KV 压缩</span>
                        <ApplePillDropdown
                          ariaLabel="KV 缓存"
                          fullWidth
                          compact
                          value={stdKv}
                          onChange={setStdKv}
                          options={[
                            { value: "q4_0", label: "Q4_0" },
                            { value: "q8_0", label: "Q8_0" },
                            { value: "f16", label: "FP16" },
                          ]}
                        />
                      </div>
                      <label style={{ fontSize: 11, color: "var(--ink-secondary)" }}>
                        并发 (-np)
                        <input className="input" style={{ marginTop: 3, height: 32 }} value={stdParallel} onChange={(e) => setStdParallel(e.target.value)} />
                      </label>
                      <label style={{ fontSize: 11, color: "var(--ink-secondary)" }}>
                        Batch / uBatch
                        <div style={{ display: "flex", gap: 4, marginTop: 3 }}>
                          <input className="input" style={{ height: 32 }} value={stdBatch} onChange={(e) => setStdBatch(e.target.value)} />
                          <input className="input" style={{ height: 32 }} value={stdUbatch} onChange={(e) => setStdUbatch(e.target.value)} />
                        </div>
                      </label>
                      <label style={{ fontSize: 11, color: "var(--ink-secondary)" }}>
                        线程 (-t)
                        <input className="input" style={{ marginTop: 3, height: 32 }} value={stdThreads} onChange={(e) => setStdThreads(e.target.value)} placeholder="自动" />
                      </label>
                      <label style={{ gridColumn: "1 / -1", fontSize: 11, color: "var(--ink-secondary)" }}>
                        附加参数
                        <input className="input" style={{ marginTop: 3, height: 32, fontFamily: "var(--font-mono)", fontSize: 11.5 }} value={stdExtra} onChange={(e) => setStdExtra(e.target.value)} placeholder="--cache-reuse 256" />
                      </label>
                    </div>
                  ) : (
                    <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 8 }}>
                      <label style={{ fontSize: 11, color: "var(--ink-secondary)" }}>
                        显存占比
                        <input className="input" style={{ marginTop: 3, height: 32 }} value={vllmGpuUtil} onChange={(e) => setVllmGpuUtil(e.target.value)} />
                      </label>
                      <div style={{ fontSize: 11, color: "var(--ink-secondary)", display: "flex", flexDirection: "column", gap: 3 }}>
                        <span>精度 (dtype)</span>
                        <ApplePillDropdown
                          ariaLabel="计算精度"
                          fullWidth
                          compact
                          value={vllmDtype}
                          onChange={setVllmDtype}
                          options={[
                            { value: "float16", label: "float16 (V100 必选)" },
                            { value: "bfloat16", label: "bfloat16" },
                            { value: "auto", label: "auto" },
                          ]}
                        />
                      </div>
                      <label style={{ fontSize: 11, color: "var(--ink-secondary)" }}>
                        TP 并行数
                        <input className="input" style={{ marginTop: 3, height: 32 }} type="number" min={1} max={64} disabled={selectedGpuIds.length > 0} value={vllmTp} onChange={(e) => setVllmTp(e.target.value)} />
                      </label>
                      {edition === "linux" && (
                        <label style={{ fontSize: 11, color: "var(--ink-secondary)" }}>
                          PP 流水线
                          <input className="input" style={{ marginTop: 3, height: 32 }} type="number" min={1} max={64} value={vllmPp} onChange={(e) => setVllmPp(e.target.value)} />
                        </label>
                      )}
                      <div style={{ fontSize: 11, color: "var(--ink-secondary)", display: "flex", flexDirection: "column", gap: 3 }}>
                        <span>KV Dtype</span>
                        <ApplePillDropdown
                          ariaLabel="KV Cache Dtype"
                          fullWidth
                          compact
                          value={vllmKvDtype}
                          onChange={setVllmKvDtype}
                          options={[
                            { value: "auto", label: "auto" },
                            { value: "fp8", label: "fp8" },
                          ]}
                        />
                      </div>
                      <label style={{ gridColumn: "1 / -1", display: "flex", alignItems: "center", gap: 7, fontSize: 12, color: "var(--ink-secondary)", cursor: "pointer" }}>
                        <input type="checkbox" checked={vllmEager} onChange={(e) => setVllmEager(e.target.checked)} />
                        <span>启用 --enforce-eager（V100 / 稳定模式推荐）</span>
                      </label>
                      <label style={{ gridColumn: "1 / -1", fontSize: 11, color: "var(--ink-secondary)" }}>
                        附加参数
                        <input className="input" style={{ marginTop: 3, height: 32, fontFamily: "var(--font-mono)", fontSize: 11.5 }} value={vllmExtra} onChange={(e) => setVllmExtra(e.target.value)} placeholder="留空自动" />
                      </label>
                    </div>
                  )}
                </div>
              )}

              {(launchError || err) && (
                <div style={{ padding: "9px 12px", borderRadius: 10, background: "var(--danger-soft)", border: "1px solid rgba(220,38,38,0.28)", color: "var(--danger)", fontSize: 12.5 }}>
                  {launchError || err}
                </div>
              )}
            </div>
          )}
        </div>

        <div className="modal-foot">
          {isErrorState ? (
            <>
              <button type="button" className="btn" onClick={() => void handleEjectNow()}>清除错误状态</button>
              <button type="button" className="btn btn-primary" onClick={() => setDismissErrorPanel(true)}>调整配置重试</button>
            </>
          ) : isLoading ? (
            <>
              <button type="button" className="btn btn-danger" disabled={busy} onClick={() => void handleEjectNow()}>
                <IconStop size={13} /> 取消加载
              </button>
              <button type="button" className="btn btn-primary" onClick={handleClose}>后台继续</button>
            </>
          ) : isLocked ? (
            <>
              <button type="button" className="btn" onClick={handleClose}>保持运行</button>
              <button type="button" className="btn btn-danger" disabled={busy} onClick={() => void handleEjectNow()}>
                <IconStop size={13} /> {busy ? "卸载中…" : activeSlots.length > 1 ? "卸载全部" : "卸载释放显存"}
              </button>
            </>
          ) : (
            <>
              <button type="button" className="btn" onClick={() => (appendMode ? setAppendMode(false) : handleClose())}>
                {appendMode ? "返回" : "取消"}
              </button>
              <button
                type="button"
                className="btn btn-primary"
                disabled={busy || !selectedModel || !plan || planLoading || Boolean(launchError) || noGpuBlocked || (!isApple && detectedGpus.length > 0 && selectedGpuIds.length === 0)}
                onClick={handleSubmit}
              >
                <IconBolt size={14} />
                {busy ? "拉起引擎…" : appendMode ? "追加挂载" : "立即加载"}
              </button>
            </>
          )}
        </div>
      </div>
    </dialog>
  );
};
