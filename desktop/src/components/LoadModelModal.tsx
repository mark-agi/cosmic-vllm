import React, { useEffect, useRef, useState } from "react";
import { formatEngineLabel } from "../lib/api";
import type { EngineInfo, LocalModel, PerformanceModeId, RuntimeStatus } from "../types";
import { CosmicLogo, IconLock, IconPlay, IconStop, IconX } from "./Icons";

interface Props {
  open: boolean;
  onClose: () => void;
  models: LocalModel[];
  engines: EngineInfo[];
  runtime: RuntimeStatus | null;
  edition: "windows" | "linux";
  initialModelId?: string | null;
  onLoad: (opts: {
    model_id: string;
    mode: PerformanceModeId;
    engine?: string;
    context_length: number;
    kv_cache: string;
    speculative: boolean;
  }) => Promise<void>;
  onEject: () => Promise<void>;
}

const KV_TIERS = [
  { id: "q4_0", label: "Q4 高压缩", desc: "省显存 · 支持更长上下文" },
  { id: "q8_0", label: "Q8 均衡", desc: "速度与精度平衡" },
  { id: "fp16", label: "FP16 原生", desc: "无损精度输出" },
] as const;

function modeForEngine(engineId: string): PerformanceModeId {
  if (engineId === "cosmic_turbo") return "max_speed";
  if (engineId === "cosmic_universe") return "memory_tier";
  return "balanced";
}

function fmtCtx(tokens: number): string {
  if (tokens >= 1024) return `${Math.round(tokens / 1024)}K`;
  return String(tokens);
}

export const LoadModelModal: React.FC<Props> = ({
  open,
  onClose,
  models,
  engines,
  runtime,
  edition,
  initialModelId,
  onLoad,
  onEject,
}) => {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>("");
  const [selectedEngine, setSelectedEngine] = useState<string>("cosmic_turbo");
  const [kvCache, setKvCache] = useState<string>("q8_0");
  const [contextLength, setContextLength] = useState<number>(16384);
  const [busy, setBusy] = useState<boolean>(false);
  const [error, setError] = useState<string>("");

  const isLocked = runtime?.status === "ready" && Boolean(runtime.model);
  const activeModel = models.find((m) => m.id === selectedModelId) || null;
  const maxCtx = Math.max(8192, activeModel?.max_context || 131072);
  const minCtx = 2048;

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open) {
      const targetId = initialModelId || runtime?.model?.id || models[0]?.id || "";
      setSelectedModelId(targetId);
      const m = models.find((x) => x.id === targetId);
      const mMax = Math.max(8192, m?.max_context || 131072);
      setContextLength((prev) => Math.min(Math.max(prev, minCtx), mMax));
      if (runtime?.engine_id) {
        setSelectedEngine(runtime.engine_id);
      } else {
        const fmt = m?.format || "gguf";
        const firstCompat = engines.find((e) => e.available && (!e.formats.length || e.formats.includes(fmt)));
        const firstAvail = firstCompat || engines.find((e) => e.available);
        setSelectedEngine(firstAvail?.id || "cosmic_turbo");
      }
      setError("");
      if (!dialog.open) {
        dialog.showModal();
      }
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open, initialModelId, models, engines, runtime]);

  // Native <dialog> close + light-dismiss fallback (modern-web-guidance: dialog)
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    const handleClose = () => {
      dialog.returnValue = "";
      onClose();
    };
    dialog.addEventListener("close", handleClose);

    let pressedOutside = false;
    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    const onDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (!("closedBy" in HTMLDialogElement.prototype) && pressedOutside && isOutside(e)) {
        dialog.close();
      }
    };
    dialog.addEventListener("pointerdown", onDown);
    dialog.addEventListener("pointerup", onUp);
    return () => {
      dialog.removeEventListener("close", handleClose);
      dialog.removeEventListener("pointerdown", onDown);
      dialog.removeEventListener("pointerup", onUp);
    };
  }, [onClose]);

  const handleModelChange = (nextId: string) => {
    setSelectedModelId(nextId);
    const m = models.find((x) => x.id === nextId);
    if (m?.max_context) {
      setContextLength((prev) => Math.min(prev, m.max_context!));
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (isLocked) return;
    if (!selectedModelId) {
      setError("请先选择一个本地模型，或前往模型广场下载。");
      return;
    }
    setBusy(true);
    setError("");
    try {
      await onLoad({
        model_id: selectedModelId,
        mode: modeForEngine(selectedEngine),
        engine: selectedEngine,
        context_length: contextLength,
        kv_cache: kvCache,
        speculative: selectedEngine !== "standard",
      });
      dialogRef.current?.close("loaded");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleEjectInModal = async () => {
    setBusy(true);
    try {
      await onEject();
    } finally {
      setBusy(false);
    }
  };

  const modeCards: { id: string; name: string; role: string; available: boolean; formats: string[]; status_label?: string }[] = engines.length
    ? engines
    : [
        { id: "cosmic_turbo", name: "Cosmic 极速狂飙", role: "极速出字", available: true, formats: ["gguf"] },
        { id: "cosmic_compress", name: "Cosmic 超级压缩", role: "显存+内存压缩", available: true, formats: ["gguf"] },
        ...(edition === "linux" ? [{ id: "cosmic_universe", name: "压缩宇宙", role: "Linux 专属超巨模型", available: true, formats: ["gguf"] }] : []),
        { id: "vllm", name: "vLLM 官方", role: "高并发批处理", available: false, formats: ["safetensors"] },
        { id: "standard", name: "普通模式", role: "通用 GGUF 核心", available: true, formats: ["gguf"] },
      ];

  return (
    <dialog
      ref={dialogRef}
      className="cosmic-modal"
      aria-labelledby="load-model-dialog-title"
      {...({ closedby: "any" } as Record<string, string>)}
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "16px 22px",
          borderBottom: "1px solid var(--line)",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <CosmicLogo size={18} />
          <h1 id="load-model-dialog-title" style={{ margin: 0, fontSize: 16, fontWeight: 800 }}>
            选择模型与运行模式
          </h1>
        </div>
        <form method="dialog">
          <button type="submit" value="cancel" className="btn btn-sm" aria-label="关闭对话框">
            <IconX size={15} />
          </button>
        </form>
      </div>

      <form onSubmit={handleSubmit} className="scroll-area" style={{ padding: "18px 22px", display: "flex", flexDirection: "column", gap: 18 }}>
        {isLocked && runtime?.model && (
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 12,
              padding: "12px 15px",
              borderRadius: 14,
              background: "var(--warn-soft)",
              border: "1px solid rgba(217,119,6,0.28)",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
              <IconLock size={17} />
              <div>
                <div style={{ fontWeight: 700, fontSize: 13, color: "var(--ink)" }}>
                  当前已加载 {runtime.model.name} · 模式已锁定为「{formatEngineLabel(runtime.engine_id)}」
                </div>
                <div style={{ fontSize: 12, color: "var(--ink-secondary)" }}>
                  需先卸载当前模型释放显存，才能重新选择其他模式或切换模型。
                </div>
              </div>
            </div>
            <button type="button" className="btn btn-danger btn-sm" onClick={handleEjectInModal} disabled={busy}>
              <IconStop size={12} />
              立即卸载
            </button>
          </div>
        )}

        {/* 1. Clean Model Selector (NO tag spam!) */}
        <div>
          <label htmlFor="modal-model-select" style={{ display: "block", fontSize: 12.5, fontWeight: 700, color: "var(--ink-secondary)", marginBottom: 7 }}>
            本地模型 ({models.length} 个可用)
          </label>
          <select
            id="modal-model-select"
            className="select"
            value={selectedModelId}
            onChange={(e) => handleModelChange(e.target.value)}
            disabled={isLocked}
            autoFocus={!isLocked}
          >
            {models.length === 0 && <option value="">暂无本地模型，请先前往「广场」下载</option>}
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}  ·  {m.size_gib.toFixed(1)} GiB  ·  {m.quant}
              </option>
            ))}
          </select>
        </div>

        {/* 2. Unified Clean Mode Picker (NO blue tok/s clutter, locked once loaded) */}
        <div>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 8 }}>
            <span style={{ fontSize: 12.5, fontWeight: 700, color: "var(--ink-secondary)" }}>
              运行模式（加载后自动锁定，卸载后可切换）
            </span>
            {isLocked && (
              <span className="tag warn">
                <IconLock size={11} /> 已锁定
              </span>
            )}
          </div>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(132px, 1fr))",
              gap: 10,
            }}
          >
            {modeCards.map((eng) => {
              const selected = selectedEngine === eng.id;
              const modelFmt = activeModel?.format || "gguf";
              const formatMismatch = Boolean(activeModel && eng.formats?.length && !eng.formats.includes(modelFmt));
              const disabled = isLocked || !eng.available || formatMismatch;
              const subHint = formatMismatch
                ? `仅支持 ${eng.formats.map((f) => f.toUpperCase()).join("/")}`
                : !eng.available
                  ? "未安装组件"
                  : ("status_label" in eng && eng.status_label) || eng.role;
              return (
                <button
                  key={eng.id}
                  type="button"
                  disabled={disabled}
                  onClick={() => setSelectedEngine(eng.id)}
                  style={{
                    textAlign: "left",
                    padding: "12px 13px",
                    borderRadius: 14,
                    cursor: disabled ? "not-allowed" : "pointer",
                    opacity: disabled && !selected ? 0.52 : 1,
                    border: selected ? "1.5px solid var(--cyan-500)" : "1px solid var(--line)",
                    background: selected
                      ? "var(--cyan-soft)"
                      : "var(--surface-elevated)",
                    boxShadow: selected ? "0 8px 22px rgba(2,132,199,0.16)" : "none",
                    transition: "all 0.16s ease",
                  }}
                >
                  <div style={{ fontWeight: 800, fontSize: 13.5, color: selected ? "var(--cyan-600)" : "var(--ink)" }}>
                    {eng.name}
                  </div>
                  <div style={{ fontSize: 11.5, color: formatMismatch ? "var(--warn)" : "var(--ink-muted)", marginTop: 4 }}>
                    {subHint}
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* 3. 3-Tier Precision / Compression Selector (Q4 / Q8 / FP16 原生) */}
        <div>
          <div style={{ fontSize: 12.5, fontWeight: 700, color: "var(--ink-secondary)", marginBottom: 8 }}>
            压缩与精度档位
          </div>
          <div className="grid-3" style={{ gap: 10 }}>
            {KV_TIERS.map((tier) => {
              const active = kvCache === tier.id;
              return (
                <button
                  key={tier.id}
                  type="button"
                  disabled={isLocked}
                  onClick={() => setKvCache(tier.id)}
                  style={{
                    textAlign: "left",
                    padding: "11px 13px",
                    borderRadius: 13,
                    cursor: isLocked ? "not-allowed" : "pointer",
                    border: active ? "1.5px solid var(--cyan-500)" : "1px solid var(--line)",
                    background: active ? "var(--cyan-soft)" : "var(--surface-elevated)",
                    transition: "all 0.16s ease",
                  }}
                >
                  <div style={{ fontWeight: 800, fontSize: 13, color: active ? "var(--cyan-600)" : "var(--ink)" }}>
                    {tier.label}
                  </div>
                  <div style={{ fontSize: 11.5, color: "var(--ink-muted)", marginTop: 2 }}>{tier.desc}</div>
                </button>
              );
            })}
          </div>
        </div>

        {/* 4. Smooth Context Length Slider (from 2K all the way up to 100% Max Context!) */}
        <div
          style={{
            padding: "14px 16px",
            borderRadius: 16,
            background: "var(--surface-subtle)",
            border: "1px solid var(--line)",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, marginBottom: 6 }}>
            <label htmlFor="modal-ctx-slider" style={{ fontSize: 12.5, fontWeight: 700, color: "var(--ink-secondary)" }}>
              上下文长度滑动调节（最高可拉满该模型全部上下文）
            </label>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span style={{ fontFamily: "var(--font-mono)", fontWeight: 800, fontSize: 14, color: "var(--cyan-600)" }}>
                {fmtCtx(contextLength)} tokens ({contextLength.toLocaleString()})
              </span>
              <button
                type="button"
                className="btn btn-sm"
                disabled={isLocked}
                onClick={() => setContextLength(maxCtx)}
              >
                拉满 {fmtCtx(maxCtx)}
              </button>
            </div>
          </div>

          <input
            id="modal-ctx-slider"
            type="range"
            className="cosmic-slider"
            min={minCtx}
            max={maxCtx}
            step={2048}
            value={contextLength}
            disabled={isLocked}
            aria-valuetext={`${fmtCtx(contextLength)} tokens (${contextLength.toLocaleString()})`}
            style={
              {
                "--attr-min": String(minCtx),
                "--attr-max": String(maxCtx),
                "--control-value": String(contextLength),
              } as React.CSSProperties
            }
            onChange={(e) => setContextLength(Number(e.target.value))}
          />

          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, fontFamily: "var(--font-mono)", color: "var(--ink-muted)" }}>
            <span>{fmtCtx(minCtx)}</span>
            <span>{fmtCtx(Math.round(maxCtx * 0.25))}</span>
            <span>{fmtCtx(Math.round(maxCtx * 0.5))}</span>
            <span>{fmtCtx(Math.round(maxCtx * 0.75))}</span>
            <span style={{ color: "var(--cyan-600)", fontWeight: 700 }}>满上下文 {fmtCtx(maxCtx)}</span>
          </div>
        </div>

        {error && (
          <div
            style={{
              padding: "10px 14px",
              borderRadius: 12,
              background: "var(--danger-soft)",
              border: "1px solid rgba(220,38,38,0.28)",
              color: "var(--danger)",
              fontSize: 12.5,
              fontWeight: 600,
            }}
          >
            {error}
          </div>
        )}

        <div style={{ display: "flex", justifyContent: "flex-end", gap: 10, paddingTop: 10, borderTop: "1px solid var(--line)" }}>
          <button type="button" className="btn" onClick={() => dialogRef.current?.close("cancel")} disabled={busy}>
            关闭
          </button>
          <button type="submit" className="btn btn-primary" disabled={busy || isLocked || !selectedModelId}>
            <IconPlay size={14} />
            {busy ? "正在加载模型并锁定模式..." : "加载模型并锁定模式"}
          </button>
        </div>
      </form>
    </dialog>
  );
};
