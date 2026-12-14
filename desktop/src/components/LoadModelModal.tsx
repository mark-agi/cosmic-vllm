import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import gsap from "gsap";
import { api, formatEngineLabel } from "../lib/api";
import { gpuInventoryKey } from "../lib/gpuInventory";
import type {
  AppEdition,
  EngineCustomConfig,
  EngineInfo,
  HardwareSnapshot,
  LoadPlanPreview,
  LocalModel,
  PerformanceModeId,
  RuntimeSlot,
  RuntimeStatus,
} from "../types";
import { IconAlertTriangle, IconBolt, IconCheck, IconLock, IconPlus, IconSliders, IconSparkle, IconStop, IconX, ModelAvatar } from "./Icons";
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

const COSMIC_AUTO_ENGINES = new Set(["cosmic_turbo", "cosmic_compress", "cosmic_universe"]);

const ENGINE_META: Record<string, { badge: string; desc: string; autoLabel: string; mode: PerformanceModeId }> = {
  cosmic_turbo: {
    badge: "极速自动",
    desc: "优先降低首字延迟，显存充足时保留高精度缓存",
    autoLabel: "优先响应速度",
    mode: "max_speed",
  },
  cosmic_compress: {
    badge: "长文压缩",
    desc: "压缩缓存，为长上下文和更大的模型留出空间",
    autoLabel: "全自动省显存压缩 · 长上下文加速",
    mode: "balanced",
  },
  cosmic_universe: {
    badge: "Linux 专属",
    desc: "使用主机内存和显存协同加载模型",
    autoLabel: "全自动大内存越级池化",
    mode: "memory_tier",
  },
  standard: {
    badge: "可调参数",
    desc: "Cosmic 通用稳态引擎，兼容各类本地模型，开放完整高级参数调节",
    autoLabel: "",
    mode: "balanced",
  },
  vllm: {
    badge: "可调参数",
    desc: "Cosmic 高并发服务引擎，适合多用户同时访问与高吞吐接口调用",
    autoLabel: "",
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
  const [selectedEngine, setSelectedEngine] = useState<string>("cosmic_turbo");
  const [contextLength, setContextLength] = useState<number>(32768);
  const [speculative, setSpeculative] = useState<boolean>(true);
  const [appendMode, setAppendMode] = useState<boolean>(false);
  const [gpuPin, setGpuPin] = useState<string>("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [plan, setPlan] = useState<LoadPlanPreview | null>(null);
  const [planLoading, setPlanLoading] = useState(false);
  const [showLogs, setShowLogs] = useState(false);
  const [loadLogs, setLoadLogs] = useState<string[]>([]);

  // Power-user Config state for standard (llama.cpp) & vllm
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
  const isCosmicAuto = COSMIC_AUTO_ENGINES.has(selectedEngine);
  const detectedGpus = hardware?.gpus || [];
  const inventoryKey = gpuInventoryKey(edition, hardware);
  const selectionKey = selectedEngine + inventoryKey;
  const previousSelection = useRef(selectionKey);
  const selectionChanged = previousSelection.current !== selectionKey;

  const selectedModel = useMemo(
    () => models.find((m) => m.id === modelId) || models[0] || null,
    [models, modelId],
  );

  const visibleEngines = useMemo(() => {
    const order =
      edition === "macos"
        ? ["cosmic_turbo", "standard"]
        : edition === "linux"
          ? ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard", "vllm"]
          : ["cosmic_turbo", "cosmic_compress", "standard", "vllm"];
    const byId = new Map(engines.map((e) => [e.id, e]));
    return order.map((id) => byId.get(id)).filter((e): e is EngineInfo => Boolean(e));
  }, [engines, edition]);

  const getEngineMeta = (engId: string, fallbackRole: string) => {
    if (edition === "macos") {
      if (engId === "cosmic_turbo") {
        return {
          badge: "默认推荐",
          desc: "苹果生态最佳主力模式，自动省内存 KV 压缩，比通用引擎更快且省 ~35% 内存",
          autoLabel: "苹果生态极速模式 · 自动省内存调度",
          mode: "max_speed" as PerformanceModeId,
        };
      }
      if (engId === "standard") {
        return {
          badge: "全格式兼容",
          desc: "开箱即跑全网任意 GGUF 模型，秒级冷启，开放全部高级参数可手动微调",
          autoLabel: "",
          mode: "balanced" as PerformanceModeId,
        };
      }
    }
    return ENGINE_META[engId] || { badge: "", desc: fallbackRole, autoLabel: "", mode: "balanced" as PerformanceModeId };
  };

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
      { value: 16384, label: "16K", note: "轻量极速" },
      { value: 32768, label: "32K", note: "推荐均衡" },
      { value: 65536, label: "64K", note: "Cosmic Bot 推荐" },
      { value: 131072, label: "128K", note: "超长文档" },
      { value: 262144, label: "256K", note: "长记忆窗口" },
      { value: 524288, label: "512K", note: "超大上下文" },
    ].filter((p) => p.value < maxNative);
    // Final option is ALWAYS dynamic "拉满上下文" matching this model's exact native max (256K / 1M / 10M...)
    candidates.push({
      value: 0,
      label: "拉满上下文",
      note: `原生上限 ${fmtCtx(maxNative)}`,
    });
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
          { opacity: 1, y: 0, scale: 1, duration: 0.24, ease: "power2.out", clearProps: "transform,opacity" },
        );
      }
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  useLayoutEffect(() => {
    if (!open) {
      setAppendMode(false);
      setGpuPin("");
      setVllmPp("1");
      setVllmTp("1");
      return;
    }
    setErr("");
    const target = models.find((m) => m.id === initialModelId) || runtime?.model || models[0];
    if (target) {
      setModelId(target.id);
      const recEng = target.fit?.recommended_engine || "cosmic_turbo";
      const match = visibleEngines.find((e) => e.id === recEng && e.available);
      const fallback = visibleEngines.find((e) => e.available);
      setSelectedEngine(match?.id || fallback?.id || "cosmic_turbo");
      const maxC = target.max_context || 65536;
      setContextLength(target.is_hybrid_ssm && maxC >= 65536 ? 65536 : Math.min(32768, maxC));
    }
  }, [open, initialModelId, models, runtime?.model?.id]);

  useLayoutEffect(() => {
    previousSelection.current = selectionKey;
    setGpuPin("");
    setVllmPp("1");
    setVllmTp("1");
    setPlan(null);
  }, [selectionKey]);

  // Build custom config payload when standard or vllm is selected
  const buildCustomConfig = (): EngineCustomConfig | undefined => {
    if (selectedEngine === "standard") {
      const cfg: EngineCustomConfig = {
        ctx_size: contextLength,
        kv_cache_type: stdKv,
        n_gpu_layers: Number(stdNgl) || 99,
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
        tensor_parallel_size: gpuPin ? gpuPin.split(",").length : Math.max(1, Number(vllmTp) || 1),
        pipeline_parallel_size: Math.max(1, Number(vllmPp) || 1),
        kv_cache_dtype: vllmKvDtype,
        enforce_eager: vllmEager,
      };
      if (vllmExtra.trim()) cfg.extra_args = vllmExtra.trim();
      return cfg;
    }
    return undefined;
  };

  // Live auto-offload plan preview whenever model / engine / context / custom config changes
  useEffect(() => {
    if (!open || !selectedModel || isLocked || isLoading || (selectionChanged && (gpuPin || vllmTp !== "1" || vllmPp !== "1"))) return;
    let cancelled = false;
    setPlanLoading(true);
    const meta = ENGINE_META[selectedEngine] || ENGINE_META.cosmic_turbo;
    api
      .runtimePlan({
        gpu_ids: gpuPin || undefined,
        model_id: selectedModel.id,
        mode: meta.mode,
        engine: selectedEngine,
        context_length: contextLength,
        kv_cache: isCosmicAuto ? "auto" : stdKv,
        engine_config: buildCustomConfig(),
      })
      .then((res) => {
        if (!cancelled) setPlan(res);
      })
      .catch(() => {
        if (!cancelled) setPlan(null);
      })
      .finally(() => {
        if (!cancelled) setPlanLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, selectedModel?.id, selectedEngine, contextLength, stdNgl, stdNcmoe, stdKv, stdParallel, stdBatch, stdUbatch, gpuPin, vllmTp, vllmPp, inventoryKey, isLocked, isLoading]);

  // Poll live logs while loading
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
    const inside =
      e.clientX >= rect.left && e.clientX <= rect.right && e.clientY >= rect.top && e.clientY <= rect.bottom;
    if (!inside) handleClose();
  };

  const handleSubmit = async () => {
    if (!selectedModel) return;
    setBusy(true);
    setErr("");
    try {
      const meta = ENGINE_META[selectedEngine] || ENGINE_META.cosmic_turbo;
      await onLoad({
        model_id: selectedModel.id,
        mode: meta.mode,
        engine: selectedEngine,
        context_length: contextLength,
        kv_cache: isCosmicAuto ? "auto" : stdKv,
        speculative,
        engine_config: buildCustomConfig(),
        keep_existing: appendMode,
        gpu_ids: gpuPin.trim() || undefined,
      });
      setAppendMode(false);
      // Keep modal open during loading so user immediately sees live loading progress bar!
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
              ? "正在加载模型…"
              : isLocked
                ? activeSlots.length > 1
                  ? `模型运行中（${activeSlots.length} 模型并发在线）`
                  : "模型运行中"
                : appendMode
                  ? "并发追加挂载新模型"
                  : "加载本地模型"}
          </h2>
          <button type="button" className="btn btn-sm" onClick={handleClose} aria-label="关闭窗口">
            <IconX size={15} />
          </button>
        </div>

        <div className="modal-body">
          {/* LIVE LOADING PROGRESS STATE */}
          {isLoading ? (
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
                    size={48}
                  />
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div style={{ fontWeight: 600, fontSize: 15, color: "var(--ink)", wordBreak: "break-word" }}>
                      {runtime?.model?.name || "正在加载模型"}
                    </div>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 5 }}>
                      <span className="tag cyan">{runtime?.engine_label || formatEngineLabel(runtime?.engine_id)}</span>
                      {runtime?.context_length && (
                        <span className="tag">{Math.round(runtime.context_length / 1024)}K 上下文</span>
                      )}
                      {runtime?.load_elapsed_s != null && (
                        <span className="tag">已耗时 {runtime.load_elapsed_s.toFixed(1)}s</span>
                      )}
                    </div>
                  </div>
                  <div
                    style={{
                      fontSize: 24,
                      fontWeight: 600,
                      fontFamily: "var(--font-mono)",
                      color: "var(--accent)",
                    }}
                  >
                    {loadPct}%
                  </div>
                </div>

                <div className="progress-track" style={{ height: 6 }}>
                  <div
                    className="progress-fill"
                    style={{
                      width: `${loadPct}%`,
                      background: "var(--accent)",
                      transition: "width 0.35s ease",
                    }}
                  />
                </div>

                <div style={{ fontSize: 13, fontWeight: 500, color: "var(--ink)" }}>
                  {runtime?.load_stage || "正在将权重写入 GPU 显存与系统内存…"}
                </div>

                {runtime?.plan_summary && (
                  <div style={{ fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.55 }}>
                    <strong style={{ color: "var(--ink)" }}>智能分层策略：</strong>
                    {runtime.plan_summary}
                  </div>
                )}
                {runtime?.plan_warning && (
                  <div
                    style={{
                      padding: "8px 11px",
                      borderRadius: 9,
                      background: "var(--warn-soft)",
                      border: "1px solid rgba(168, 100, 29, 0.25)",
                      color: "var(--warn)",
                      fontSize: 12,
                      display: "flex",
                      alignItems: "center",
                      gap: 7,
                    }}
                  >
                    <IconAlertTriangle size={14} />
                    <span>{runtime.plan_warning}</span>
                  </div>
                )}
              </div>

              <div>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setShowLogs((v) => !v)}
                  style={{ marginBottom: showLogs ? 8 : 0 }}
                >
                  {showLogs ? "收起引擎启动日志" : `查看实时启动日志 (${loadLogs.length} 行)`}
                </button>
                {showLogs && (
                  <pre
                    className="code-block scroll-area"
                    style={{ maxHeight: 180, fontSize: 11, margin: 0, whiteSpace: "pre-wrap" }}
                  >
                    {loadLogs.length ? loadLogs.join("\n") : "等待推理核心输出日志…"}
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
                  <div style={{ display: "flex", alignItems: "center", gap: 13 }}>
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
                        {slot.is_primary && <span className="tag ok">默认主模型</span>}
                      </div>
                      <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 6 }}>
                        <span className={`tag ${slot.status === "ready" ? "ok" : "cyan"}`}>
                          {slot.status === "ready" ? "已就绪" : `加载中 ${slot.load_progress_pct ?? 10}%`}
                        </span>
                        <span className="tag cyan">
                          <IconLock size={11} />
                          {slot.engine_label || formatEngineLabel(slot.engine_id)}
                        </span>
                        {slot.model?.quant && <span className="tag">{slot.model.quant}</span>}
                        {slot.context_length && <span className="tag">{Math.round(slot.context_length / 1024)}K 上下文</span>}
                        {slot.gpu_ids && <span className="tag indigo">GPU {slot.gpu_ids}</span>}
                        {slot.port && <span className="tag" style={{ fontFamily: "var(--font-mono)" }}>:{slot.port}</span>}
                        {slot.load_seconds != null && <span className="tag">耗时 {slot.load_seconds}s</span>}
                      </div>
                    </div>
                    <div style={{ display: "flex", gap: 6, flexShrink: 0 }}>
                      {!slot.is_primary && onSetPrimary && (
                        <button
                          type="button"
                          className="btn btn-sm"
                          disabled={busy}
                          onClick={() => void handleMakePrimary(slot.slot_id)}
                        >
                          <IconCheck size={12} /> 设为默认
                        </button>
                      )}
                      {activeSlots.length > 1 && (
                        <button
                          type="button"
                          className="btn btn-danger btn-sm"
                          disabled={busy}
                          onClick={() => void handleEjectNow(slot.slot_id)}
                        >
                          <IconStop size={11} /> 卸载此槽
                        </button>
                      )}
                    </div>
                  </div>
                  {slot.plan_summary && (
                    <div style={{ fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.5 }}>
                      <strong style={{ color: "var(--ink)" }}>
                        {edition === "macos" ? "统一内存分配：" : "显存/内存分层："}
                      </strong>
                      {slot.plan_summary}
                    </div>
                  )}
                </div>
              ))}

              <div
                className="glass-card-subtle"
                style={{
                  padding: "12px 14px",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 12,
                  flexWrap: "wrap",
                }}
              >
                <div style={{ fontSize: 12.5, color: "var(--ink-secondary)", lineHeight: 1.55 }}>
                  <strong style={{ color: "var(--ink)" }}>多模型并发部署：</strong>
                  无需卸载当前模型，可同时挂载第 2、第 3 个模型，API 网关将按请求中的 <code className="md-inline-code">model</code> 名称自动分流。
                </div>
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
                  <IconPlus size={13} />
                  并发追加挂载模型
                </button>
              </div>
            </div>
          ) : models.length === 0 ? (
            <div style={{ textAlign: "center", padding: "32px 12px", color: "var(--ink-muted)" }}>
              <p style={{ fontSize: 14.5, fontWeight: 700, color: "var(--ink)", margin: "0 0 8px" }}>
                本地模型库暂无可用模型
              </p>
              <p style={{ fontSize: 13, margin: 0 }}>
                请先前往「模型广场」一键搜索下载 ModelScope / GitHub / HuggingFace 模型，下载完成后将自动入库。
              </p>
            </div>
          ) : (
            /* CONFIGURATION & AUTO-PLAN FORM */
            <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              {appendMode && (
                <div
                  className="glass-card-subtle"
                  style={{
                    padding: "10px 14px",
                    borderColor: "var(--accent-border)",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 10,
                    flexWrap: "wrap",
                  }}
                >
                  <span style={{ fontSize: 12.5, color: "var(--accent)", fontWeight: 600 }}>
                    并发追加模式：保留当前运行中的 {activeSlots.length} 个模型，分配独立端口同时提供服务
                  </span>
                </div>
              )}

              {edition !== "macos" && detectedGpus.length > 1 && (
                <fieldset style={{ margin: 0, padding: 0, border: 0, minWidth: 0 }}>
                  <legend style={{ fontSize: 12, color: "var(--ink-muted)", fontWeight: 600 }}>计算设备</legend>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 7, marginTop: 8 }}>
                    <button type="button" className={"btn btn-sm" + (!gpuPin ? " btn-primary" : "")}
                      aria-pressed={!gpuPin} onClick={() => { setGpuPin(""); setVllmTp("1"); }}>自动</button>
                    {detectedGpus.map(g => {
                      const id = String(g.index);
                      const ids = gpuPin.split(",").filter(Boolean);
                      const on = ids.includes(id);
                      const multi = ["standard", "vllm", "cosmic_turbo", "cosmic_compress"].includes(selectedEngine);
                      return <button key={g.index} type="button" aria-pressed={on}
                        disabled={selectedEngine === "vllm" && Number(vllmPp) > 1}
                        className={"btn btn-sm" + (on ? " btn-primary" : "")}
                        onClick={() => {
                          const next = on ? ids.filter(x => x !== id) : multi ? [...ids, id] : [id];
                          setGpuPin(next.join(","));
                          setVllmTp(String(Math.max(1, next.length)));
                        }}>GPU {id} · {g.name.replace(/^NVIDIA /, "")} · {(g.vram_free_mib / 1024).toFixed(1)} GiB</button>;
                    })}
                  </div>
                  <div style={{ fontSize: 12, color: "var(--ink-secondary)", marginTop: 7 }}>
                    {selectedEngine === "standard" ? "可多选，按空闲显存分配模型层。" : selectedEngine === "vllm" ?
                      (Number(vllmPp) > 1 ? "集群统一分配计算设备。" : "多选启用张量并行。") :
                      selectedEngine === "cosmic_turbo" ? "可多选，按专核能力使用张量并行或分层。" :
                      selectedEngine === "cosmic_compress" ? "可多选，按模型和运行核心分配显卡。" :
                      "此专核仅开放单卡选择。"}
                  </div>
                </fieldset>
              )}

              {/* Step 1: Select Local Model + Fixed Quant Info */}
              <div>
                <label
                  htmlFor="model-select"
                  style={{ display: "block", fontSize: 12, fontWeight: 700, color: "var(--ink-muted)", marginBottom: 8 }}
                >
                  1. 选择本地模型
                </label>
                <ApplePillDropdown
                  ariaLabel="选择本地模型"
                  fullWidth
                  value={selectedModel?.id || ""}
                  onChange={(val) => setModelId(val)}
                  options={models.map((m) => ({
                    value: m.id,
                    label: `${m.name}`,
                    subtitle: `${m.size_gib} GB · ${m.quant}${m.params ? ` · ${m.params}` : ""}`,
                  }))}
                />

                {selectedModel && (
                  <div
                    className="glass-card-subtle"
                    style={{
                      marginTop: 10,
                      padding: "10px 12px",
                      display: "flex",
                      alignItems: "center",
                      gap: 12,
                    }}
                  >
                    <ModelAvatar
                      avatarUrl={selectedModel.avatar_url}
                      vendor={selectedModel.vendor}
                      name={selectedModel.name}
                      size={50}
                    />
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                        <span className="tag cyan">{selectedModel.quant}</span>
                        <span className="tag">{selectedModel.params}</span>
                        <span className="tag">{selectedModel.size_gib} GB</span>
                        {selectedModel.block_count && (
                          <span className="tag indigo">
                            {selectedModel.block_count} 层
                            {selectedModel.expert_count ? ` · ${selectedModel.expert_count} 专家 MoE` : ""}
                          </span>
                        )}
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* Step 2: Engine / Acceleration Mode */}
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                  <span style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-muted)" }}>
                    2. 选择运行引擎与加速模式
                  </span>
                  <span style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                    {edition === "macos"
                      ? "苹果生态最佳模式默认 · 通用引擎兼容全网 GGUF 并支持自定义参数"
                      : "Cosmic 全自动调度 · 通用/高并发引擎支持手动 Config"}
                  </span>
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 8 }}>
                  {visibleEngines.map((eng) => {
                    const active = selectedEngine === eng.id;
                    const meta = getEngineMeta(eng.id, eng.role);
                    const disabled = !eng.available;
                    const est = plan?.mode_estimates?.[eng.id];
                    return (
                      <button
                        key={eng.id}
                        type="button"
                        disabled={disabled}
                        onClick={() => setSelectedEngine(eng.id)}
                        className="glass-card-subtle"
                        style={{
                          padding: "11px 13px",
                          textAlign: "left",
                          cursor: disabled ? "not-allowed" : "pointer",
                          opacity: disabled ? 0.5 : 1,
                          background: active ? "var(--surface-panel)" : "var(--surface-subtle)",
                          borderColor: active ? "var(--accent)" : "var(--line)",
                          boxShadow: active ? "0 0 0 1px var(--accent)" : undefined,
                          transition: "border-color 0.14s ease, background 0.14s ease",
                        }}
                      >
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                          <span style={{ fontWeight: 750, fontSize: 13.5, color: "var(--ink)" }}>{eng.name}</span>
                          <span className={`tag ${disabled ? "warn" : active ? "cyan" : COSMIC_AUTO_ENGINES.has(eng.id) ? "ok" : ""}`} style={{ height: 20, fontSize: 10.5 }}>
                            {disabled ? "需先部署" : meta.badge}
                          </span>
                        </div>
                        <div style={{ fontSize: 11.5, color: "var(--ink-secondary)", marginTop: 4, lineHeight: 1.45 }}>
                          {meta.desc}
                        </div>
                        {est && (
                          <div
                            style={{
                              marginTop: 7,
                              paddingTop: 6,
                              borderTop: "1px solid var(--line)",
                              display: "flex",
                              flexDirection: "column",
                              gap: 2,
                            }}
                          >
                            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                              <span style={{ fontSize: 11, color: "var(--ink-muted)" }}>本机预估速度</span>
                              <span
                                style={{
                                  fontFamily: "var(--font-mono)",
                                  fontSize: 12,
                                  fontWeight: 750,
                                  color: COSMIC_AUTO_ENGINES.has(eng.id) ? "var(--ok)" : "var(--ink-secondary)",
                                }}
                              >
                                {est.estimated_tps_range}
                              </span>
                            </div>
                            <div style={{ fontSize: 10.5, color: "var(--ink-muted)", lineHeight: 1.35 }}>
                              {est.speed_note}
                            </div>
                          </div>
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Step 3: Context Length Presets */}
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                  <span style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-muted)" }}>
                    3. 上下文长度（Context Window）
                  </span>
                  <span style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                    Cosmic Bot 远程调用建议至少 32K–64K
                  </span>
                </div>
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  {contextPresets.map((p) => {
                    const active = contextLength === p.value;
                    return (
                      <button
                        key={p.value}
                        type="button"
                        onClick={() => setContextLength(p.value)}
                        className="glass-card-subtle"
                        style={{
                          flex: "1 1 92px",
                          padding: "8px 10px",
                          cursor: "pointer",
                          textAlign: "center",
                          borderColor: active ? "var(--accent)" : "var(--line)",
                          background: active ? "var(--surface-panel)" : "var(--surface-subtle)",
                          boxShadow: active ? "0 0 0 1px var(--accent)" : undefined,
                        }}
                      >
                        <div style={{ fontWeight: 600, fontSize: 13.5, fontFamily: "var(--font-mono)", color: active ? "var(--accent)" : "var(--ink)" }}>
                          {p.label}
                        </div>
                        <div style={{ fontSize: 10.5, color: "var(--ink-muted)", marginTop: 2 }}>{p.note}</div>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Step 4A: Cosmic Auto-Plan Live Preview */}
              {isCosmicAuto && (
                <div
                  className="glass-card"
                  style={{
                    padding: "13px 15px",
                    borderColor: "rgba(63, 115, 84, 0.28)",
                    background: "var(--surface-panel)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 8,
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                    <span style={{ fontSize: 12.5, fontWeight: 600, color: "var(--ok)", display: "inline-flex", alignItems: "center", gap: 6 }}>
                      <IconSparkle size={14} />
                      {edition === "macos"
                        ? "Cosmic Apple Silicon 统一内存规划（免手动调参）"
                        : "Cosmic 全自动显存 / 内存规划（免手动调参）"}
                    </span>
                    {planLoading && <span style={{ fontSize: 11, color: "var(--ink-muted)" }}>计算最优方案中…</span>}
                  </div>
                  <div style={{ fontSize: 12.5, color: "var(--ink)", lineHeight: 1.55 }}>
                    {plan?.summary || ENGINE_META[selectedEngine]?.autoLabel}
                  </div>
                  {plan && (
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                      {plan.estimated_tps_range && (
                        <span className="tag ok" style={{ fontFamily: "var(--font-mono)", fontWeight: 600 }}>
                          本机预估 {plan.estimated_tps_range}
                        </span>
                      )}
                      <span className="tag cyan">
                        {edition === "macos"
                          ? `预计统一内存 ${plan.vram_est_gib.toFixed(1)} / ${plan.total_vram_gib.toFixed(0)} GB`
                          : `预计显存 ${plan.vram_est_gib.toFixed(1)} / ${plan.total_vram_gib.toFixed(0)} GB`}
                      </span>
                      {edition !== "macos" && <span className="tag">预计系统内存 {plan.ram_est_gib.toFixed(1)} GB</span>}
                      <span className="tag">KV 缓存 {plan.kv_type.toUpperCase()} ({plan.kv_gib.toFixed(2)} GB)</span>
                      <span className="tag">并发槽 {plan.parallel_slots}</span>
                      {plan.n_cpu_moe != null && plan.n_cpu_moe > 0 && (
                        <span className="tag indigo">MoE 分层 -ncmoe {plan.n_cpu_moe}/{plan.block_count}</span>
                      )}
                    </div>
                  )}
                  {plan?.warning && (
                    <div
                      style={{
                        padding: "8px 11px",
                        borderRadius: 9,
                        background: "var(--warn-soft)",
                        border: "1px solid rgba(168, 100, 29, 0.26)",
                        color: "var(--warn)",
                        fontSize: 12,
                        lineHeight: 1.5,
                        display: "flex",
                        alignItems: "center",
                        gap: 7,
                      }}
                    >
                      <IconAlertTriangle size={14} />
                      <span>{plan.warning}</span>
                    </div>
                  )}
                  {selectedModel?.has_mtp && (
                    <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12, color: "var(--ink-secondary)", cursor: "pointer", marginTop: 2 }}>
                      <input type="checkbox" checked={speculative} onChange={(e) => setSpeculative(e.target.checked)} style={{ accentColor: "var(--accent)" }} />
                      <span>启用 MTP 投机解码加速（该模型自带 MTP 预测头）</span>
                    </label>
                  )}
                </div>
              )}

              {/* Step 4B: Power-User Engine Config (Cosmic Standard or High-Concurrency ONLY) */}
              {!isCosmicAuto && (
                <div
                  className="glass-card"
                  style={{
                    padding: "14px 16px",
                    borderColor: "var(--line-strong)",
                    background: "var(--surface-panel)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 10,
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12.5, fontWeight: 600, color: "var(--ink)" }}>
                    <IconSliders size={14} />
                    <span>
                      {selectedEngine === "vllm" ? "Cosmic 高并发引擎高级 Config 配置" : "Cosmic 通用引擎高级 Config 配置"}
                    </span>
                  </div>

                  {selectedEngine === "standard" ? (
                    <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 8 }}>
                      <label style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
                        GPU 卸载层 (-ngl)
                        <input className="input" style={{ marginTop: 4, height: 34 }} value={stdNgl} onChange={(e) => setStdNgl(e.target.value)} placeholder="99" />
                      </label>
                      <label style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
                        CPU MoE 分层 (-ncmoe)
                        <input className="input" style={{ marginTop: 4, height: 34 }} value={stdNcmoe} onChange={(e) => setStdNcmoe(e.target.value)} placeholder="留空自动计算" />
                      </label>
                      <div style={{ fontSize: 11.5, color: "var(--ink-secondary)", display: "flex", flexDirection: "column", gap: 4 }}>
                        <span>KV 缓存压缩（非权重）</span>
                        <ApplePillDropdown
                          ariaLabel="KV 缓存压缩"
                          fullWidth
                          compact
                          value={stdKv}
                          onChange={setStdKv}
                          options={[
                            { value: "q4_0", label: "Q4_0（最省显存）" },
                            { value: "q8_0", label: "Q8_0（均衡精度）" },
                            { value: "f16", label: "FP16（原生无压缩）" },
                          ]}
                        />
                      </div>
                      <label style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
                        并发槽数 (-np)
                        <input className="input" style={{ marginTop: 4, height: 34 }} value={stdParallel} onChange={(e) => setStdParallel(e.target.value)} placeholder="1" />
                      </label>
                      <label style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
                        Batch / uBatch (-b/-ub)
                        <div style={{ display: "flex", gap: 4, marginTop: 4 }}>
                          <input className="input" style={{ height: 34 }} value={stdBatch} onChange={(e) => setStdBatch(e.target.value)} placeholder="2048" />
                          <input className="input" style={{ height: 34 }} value={stdUbatch} onChange={(e) => setStdUbatch(e.target.value)} placeholder="512" />
                        </div>
                      </label>
                      <label style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
                        CPU 线程 (-t)
                        <input className="input" style={{ marginTop: 4, height: 34 }} value={stdThreads} onChange={(e) => setStdThreads(e.target.value)} placeholder="留空自动" />
                      </label>
                      <label style={{ gridColumn: "1 / -1", fontSize: 11.5, color: "var(--ink-secondary)" }}>
                        附加启动参数 (extra CLI flags)
                        <input
                          className="input"
                          style={{ marginTop: 4, height: 34, fontFamily: "var(--font-mono)", fontSize: 12 }}
                          value={stdExtra}
                          onChange={(e) => setStdExtra(e.target.value)}
                          placeholder="例如：--cache-reuse 256 --seed 42"
                        />
                      </label>
                    </div>
                  ) : (
                    <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 8 }}>
                      <label style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
                        显存占比 (gpu_memory_utilization)
                        <input className="input" style={{ marginTop: 4, height: 34 }} value={vllmGpuUtil} onChange={(e) => setVllmGpuUtil(e.target.value)} placeholder="0.88" />
                      </label>
                      <div style={{ fontSize: 11.5, color: "var(--ink-secondary)", display: "flex", flexDirection: "column", gap: 4 }}>
                        <span>计算精度 (dtype)</span>
                        <ApplePillDropdown
                          ariaLabel="计算精度"
                          fullWidth
                          compact
                          value={vllmDtype}
                          onChange={setVllmDtype}
                          options={[
                            { value: "float16", label: "float16" },
                            { value: "bfloat16", label: "bfloat16" },
                            { value: "auto", label: "auto" },
                          ]}
                        />
                      </div>
                      <label style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
                        每节点显卡数 · TP
                        <input className="input" style={{ marginTop: 4, height: 34 }} type="number" min={1} max={64} disabled={!!gpuPin} value={vllmTp} onChange={(e) => setVllmTp(e.target.value)} placeholder="1" />
                      </label>
                      {edition === "linux" && <label style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
                        流水线阶段数 · PP
                        <input className="input" style={{ marginTop: 4, height: 34 }} type="number" min={1} max={64}
                          value={vllmPp} onChange={(e) => { setVllmPp(e.target.value); if (Number(e.target.value) > 1) setGpuPin(""); }} />
                        {Number(vllmPp) > 1 && <span>使用已有私网 Ray 集群，各节点需有相同的模型路径和运行环境。</span>}
                      </label>}
                      <div style={{ fontSize: 11.5, color: "var(--ink-secondary)", display: "flex", flexDirection: "column", gap: 4 }}>
                        <span>KV Cache Dtype</span>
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
                      <label style={{ gridColumn: "1 / -1", display: "flex", alignItems: "center", gap: 8, fontSize: 12, color: "var(--ink-secondary)", cursor: "pointer" }}>
                        <input type="checkbox" checked={vllmEager} onChange={(e) => setVllmEager(e.target.checked)} />
                        <span>省显存快速启动模式（降低启动耗时与显存峰值，默认关闭以获得更高速度）</span>
                      </label>
                      <label style={{ gridColumn: "1 / -1", fontSize: 11.5, color: "var(--ink-secondary)" }}>
                        附加高级参数 (extra_args)
                        <input
                          className="input"
                          style={{ marginTop: 4, height: 34, fontFamily: "var(--font-mono)", fontSize: 12 }}
                          value={vllmExtra}
                          onChange={(e) => setVllmExtra(e.target.value)}
                          placeholder="留空由系统全自动加速"
                        />
                      </label>
                    </div>
                  )}

                  {plan && (
                    <div style={{ fontSize: 11.5, color: "var(--ink-muted)", borderTop: "1px dashed var(--line-soft)", paddingTop: 6 }}>
                      {edition === "macos"
                        ? `预计统一内存占用：${plan.vram_est_gib.toFixed(1)} GB`
                        : `预计占用：显存 ${plan.vram_est_gib.toFixed(1)} GB · 内存 ${plan.ram_est_gib.toFixed(1)} GB`}
                    </div>
                  )}
                </div>
              )}

              {err && (
                <div
                  style={{
                    padding: "10px 12px",
                    borderRadius: 10,
                    background: "rgba(220,38,38,0.08)",
                    border: "1px solid rgba(220,38,38,0.22)",
                    color: "var(--danger)",
                    fontSize: 12.5,
                  }}
                >
                  {err}
                </div>
              )}
            </div>
          )}
        </div>

        <div className="modal-foot">
          {isLoading ? (
            <>
              <button type="button" className="btn btn-danger" disabled={busy} onClick={() => void handleEjectNow()}>
                <IconStop size={13} />
                取消加载
              </button>
              <button type="button" className="btn btn-primary" onClick={handleClose}>
                后台继续加载
              </button>
            </>
          ) : isLocked ? (
            <>
              <button type="button" className="btn" onClick={handleClose}>
                保持运行
              </button>
              <button type="button" className="btn btn-danger" disabled={busy} onClick={() => void handleEjectNow()}>
                <IconStop size={13} />
                {busy
                  ? edition === "macos"
                    ? "正在卸载释放内存..."
                    : "正在卸载释放显存..."
                  : activeSlots.length > 1
                    ? "卸载全部模型"
                    : edition === "macos"
                      ? "卸载模型并释放内存"
                      : "卸载模型并释放显存"}
              </button>
            </>
          ) : (
            <>
              <button type="button" className="btn" onClick={() => (appendMode ? setAppendMode(false) : handleClose())}>
                {appendMode ? "返回运行列表" : "取消"}
              </button>
              <button
                type="button"
                className="btn btn-primary"
                disabled={busy || !selectedModel}
                onClick={handleSubmit}
              >
                <IconBolt size={14} />
                {busy ? "正在拉起推理引擎..." : appendMode ? "并发挂载此模型" : "立即加载模型"}
              </button>
            </>
          )}
        </div>
      </div>
    </dialog>
  );
};
