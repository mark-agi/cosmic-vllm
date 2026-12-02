import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api, getApiBase } from "../lib/api";
import type { AppEdition, AppleFinetuneLossPoint, FinetuneStatus, LocalModel, RuntimeStatus } from "../types";
import {
  IconAlertTriangle,
  IconArrowUpRight,
  IconBarChart,
  IconBolt,
  IconCheck,
  IconDatabase,
  IconDownload,
  IconFileText,
  IconFinetune,
  IconPlay,
  IconRefresh,
  IconSparkle,
  IconStop,
} from "../components/Icons";

interface Props {
  edition: AppEdition;
  runtime: RuntimeStatus | null;
  models: LocalModel[];
  onEject: () => Promise<void>;
  onRefreshLibrary?: () => void;
}

const WIN_LINUX_CAPABILITIES: {
  icon: React.FC<{ size?: number }>;
  title: string;
  desc: string;
  badge: string;
}[] = [
  { icon: IconDatabase, title: "零代码数据集管理", desc: "支持 SFT / DPO / GRPO 数据集配置、样本预览与自动切分验证。", badge: "Dataset" },
  { icon: IconFinetune, title: "LoRA / QLoRA / 全参微调", desc: "兼容 Qwen3 / DeepSeek / Llama 等主流大模型，消费级显存稳跑低显存微调。", badge: "Training" },
  { icon: IconBarChart, title: "实时 Loss 曲线与断点续训", desc: "内置训练可视化看板，随时保存检查点并评估训练效果。", badge: "Monitor" },
  { icon: IconBolt, title: "一键导出送入本地推理", desc: "微调完毕自动合并 LoRA 权重并导出模型目录，直接在 Cosmic vLLM 测速对话。", badge: "Export" },
];

const APPLE_CAPABILITIES: {
  icon: React.FC<{ size?: number }>;
  title: string;
  desc: string;
  badge: string;
}[] = [
  { icon: IconSparkle, title: "Apple Silicon 原生 Metal 加速", desc: "直连 M1–M4 统一内存零拷贝训练，无需 CUDA 与 NVIDIA 显卡即可本地微调。", badge: "Metal" },
  { icon: IconFinetune, title: "LoRA / DoRA 轻量化微调", desc: "内置梯度检查点保护，16 GB 统一内存也能稳定微调 0.5B–8B 4-bit 权重。", badge: "LoRA / DoRA" },
  { icon: IconBarChart, title: "实时 Train / Val Loss 曲线", desc: "自动追踪每步训练与验证损失，支持一键生成标准中文对话示例数据集。", badge: "Monitor" },
  { icon: IconBolt, title: "一键合并权重入库", desc: "微调完成后直接将 LoRA 适配器融合成完整模型目录，立刻在对话工作台测速。", badge: "Fuse" },
];

const LossCurveChart: React.FC<{ points: AppleFinetuneLossPoint[] }> = ({ points }) => {
  const trainPts = points.filter((p) => typeof p.train_loss === "number" && Number.isFinite(p.train_loss));
  const valPts = points.filter((p) => typeof p.val_loss === "number" && Number.isFinite(p.val_loss));
  const allVals = [
    ...trainPts.map((p) => p.train_loss as number),
    ...valPts.map((p) => p.val_loss as number),
  ];

  if (allVals.length === 0) {
    return (
      <div
        style={{
          height: 150,
          borderRadius: 10,
          border: "1px dashed var(--line)",
          background: "var(--surface-subtle)",
          display: "grid",
          placeItems: "center",
          fontSize: 12.5,
          color: "var(--ink-muted)",
        }}
      >
        开始微调后，实时 Train / Val Loss 曲线将在此自动绘制
      </div>
    );
  }

  const width = 560;
  const height = 152;
  const padL = 44;
  const padR = 16;
  const padT = 14;
  const padB = 24;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const minIter = Math.min(...points.map((p) => p.iter));
  const maxIter = Math.max(...points.map((p) => p.iter), minIter + 1);
  const rawMinY = Math.min(...allVals);
  const rawMaxY = Math.max(...allVals);
  const spanY = Math.max(rawMaxY - rawMinY, 0.08);
  const minY = Math.max(0, rawMinY - spanY * 0.12);
  const maxY = rawMaxY + spanY * 0.12;

  const sx = (iter: number) => padL + ((iter - minIter) / Math.max(1, maxIter - minIter)) * innerW;
  const sy = (val: number) => padT + (1 - (val - minY) / Math.max(0.0001, maxY - minY)) * innerH;

  const trainPolyline = trainPts.map((p) => `${sx(p.iter).toFixed(1)},${sy(p.train_loss as number).toFixed(1)}`).join(" ");
  const valPolyline = valPts.map((p) => `${sx(p.iter).toFixed(1)},${sy(p.val_loss as number).toFixed(1)}`).join(" ");
  const ticks = [0, 0.5, 1];

  return (
    <div style={{ width: "100%", overflowX: "auto" }}>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: "100%", height: 156, display: "block", background: "var(--surface-subtle)", borderRadius: 10, border: "1px solid var(--line)" }}
        role="img"
        aria-label="微调 Loss 实时曲线"
      >
        {ticks.map((t) => {
          const y = padT + t * innerH;
          const v = maxY - t * (maxY - minY);
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="var(--line)" strokeDasharray="3 4" strokeWidth="1" />
              <text x={padL - 6} y={y + 3.5} textAnchor="end" fontSize="10" fill="var(--ink-muted)" fontFamily="var(--font-mono)">
                {v.toFixed(2)}
              </text>
            </g>
          );
        })}

        {trainPts.length > 1 && (
          <polyline fill="none" stroke="var(--accent)" strokeWidth="2.2" strokeLinejoin="round" strokeLinecap="round" points={trainPolyline} />
        )}
        {trainPts.map((p) => (
          <circle key={`tr-${p.iter}`} cx={sx(p.iter)} cy={sy(p.train_loss as number)} r="2.8" fill="var(--accent)" />
        ))}

        {valPts.length > 1 && (
          <polyline fill="none" stroke="var(--ok)" strokeWidth="2" strokeDasharray="5 3" strokeLinejoin="round" strokeLinecap="round" points={valPolyline} />
        )}
        {valPts.map((p) => (
          <circle key={`va-${p.iter}`} cx={sx(p.iter)} cy={sy(p.val_loss as number)} r="3.2" fill="var(--ok)" />
        ))}

        <text x={padL} y={height - 7} fontSize="10" fill="var(--ink-muted)" fontFamily="var(--font-mono)">
          Iter {minIter}
        </text>
        <text x={width - padR} y={height - 7} textAnchor="end" fontSize="10" fill="var(--ink-muted)" fontFamily="var(--font-mono)">
          Iter {maxIter}
        </text>
      </svg>
    </div>
  );
};

export const FinetuneView: React.FC<Props> = ({ edition, runtime, models, onEject, onRefreshLibrary }) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [status, setStatus] = useState<FinetuneStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [toast, setToast] = useState<{ ok: boolean; message: string } | null>(null);
  const [iframeTick, setIframeTick] = useState(0);

  // Apple Silicon native LoRA / DoRA controls
  const appleEligibleModels = useMemo(
    () => models.filter((m) => m.format === "mlx" || m.format === "safetensors"),
    [models],
  );
  const [selectedModelPath, setSelectedModelPath] = useState("");
  const [customModelPath, setCustomModelPath] = useState("");
  const [dataDir, setDataDir] = useState("");
  const [fineTuneType, setFineTuneType] = useState<"lora" | "dora" | "full">("lora");
  const [iters, setIters] = useState(60);
  const [batchSize, setBatchSize] = useState(1);
  const [learningRate, setLearningRate] = useState("0.0001");
  const [numLayers, setNumLayers] = useState(8);
  const [maxSeqLength, setMaxSeqLength] = useState(1024);
  const [gradCheckpoint, setGradCheckpoint] = useState(true);
  const [autoEject, setAutoEject] = useState(true);
  const [fuseName, setFuseName] = useState("");

  const isAppleMode = edition === "macos" || status?.backend === "apple_mlx";

  useEffect(() => {
    if (!selectedModelPath && appleEligibleModels.length > 0) {
      setSelectedModelPath(appleEligibleModels[0].path);
    }
  }, [appleEligibleModels, selectedModelPath]);

  useEffect(() => {
    if (!dataDir && status?.apple_job?.data_dir) {
      setDataDir(status.apple_job.data_dir);
    }
  }, [dataDir, status?.apple_job?.data_dir]);

  const fetchStatus = useCallback(() => {
    api
      .finetuneStatus(edition)
      .then((res) => setStatus(res))
      .catch(() => {});
  }, [edition]);

  useEffect(() => {
    fetchStatus();
  }, [fetchStatus]);

  useEffect(() => {
    const fast =
      status?.installing ||
      status?.running ||
      status?.fusing ||
      status?.status === "starting" ||
      status?.status === "fusing";
    const t = window.setInterval(fetchStatus, fast ? 1500 : 5000);
    return () => window.clearInterval(t);
  }, [status?.installing, status?.running, status?.fusing, status?.status, fetchStatus]);

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.from(".ft-card", {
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

  const handleInstall = async () => {
    setBusy(true);
    setErr("");
    setToast(null);
    try {
      const res = await api.finetuneInstall(edition);
      setStatus(res.status);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleStartWebUi = async () => {
    setBusy(true);
    setErr("");
    try {
      const st = await api.finetuneStart(7860);
      setStatus(st);
      setIframeTick((x) => x + 1);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    setErr("");
    setToast(null);
    try {
      const st = await api.finetuneStop(edition);
      setStatus(st);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleCreateSampleDataset = async () => {
    setBusy(true);
    setErr("");
    setToast(null);
    try {
      const res = await api.finetuneAppleSampleDataset();
      setDataDir(res.data_dir);
      setToast({ ok: true, message: `${res.message}（${res.train_samples} 条训练 / ${res.valid_samples} 条验证）` });
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleStartAppleTrain = async () => {
    const resolvedModelPath = (customModelPath.trim() || selectedModelPath).trim();
    if (!resolvedModelPath) {
      setErr("请先选择一个 Apple 4-bit / SafeTensors 本地模型目录（可在「模型广场」一键下载）");
      return;
    }
    if (!dataDir.trim()) {
      setErr("请先填写数据集目录，或点击「生成中文示例数据集」一键创建");
      return;
    }
    const matched = appleEligibleModels.find((m) => m.path === resolvedModelPath);
    const parsedLr = Number(learningRate);
    setBusy(true);
    setErr("");
    setToast(null);
    try {
      const st = await api.finetuneAppleTrain({
        model_path: resolvedModelPath,
        model_name: matched?.name || "",
        data_dir: dataDir.trim(),
        fine_tune_type: fineTuneType,
        iters: Math.max(5, Math.min(5000, Math.round(iters || 60))),
        batch_size: Math.max(1, Math.min(16, Math.round(batchSize || 1))),
        learning_rate: Number.isFinite(parsedLr) && parsedLr > 0 ? parsedLr : 0.0001,
        num_layers: Math.max(1, Math.min(64, Math.round(numLayers || 8))),
        max_seq_length: Math.max(256, Math.min(8192, Math.round(maxSeqLength || 1024))),
        grad_checkpoint: gradCheckpoint,
        auto_eject_runtime: autoEject,
      });
      setStatus(st);
      setToast({ ok: true, message: "Apple Silicon 原生 LoRA 微调已启动，Loss 曲线实时刷新中" });
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleFuseAppleModel = async () => {
    setBusy(true);
    setErr("");
    setToast(null);
    try {
      const res = await api.finetuneAppleFuse(fuseName.trim());
      setStatus(res.status);
      onRefreshLibrary?.();
      setToast({ ok: true, message: `已合并并导入本地模型库：「${res.model_name}」` });
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const webuiUrl = `${getApiBase()}/finetune-ui/`;
  const isModelLoaded = runtime?.status === "ready" && Boolean(runtime.model);
  const logs = (status?.installing ? status.install_logs : status?.runtime_logs) || status?.install_logs || [];
  const appleJob = status?.apple_job;

  if (isAppleMode) {
    const canTrain = Boolean(status?.installed) && !status?.running && !status?.fusing && !status?.installing;
    return (
      <div ref={rootRef} className="page-scroll scroll-area" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
        {/* Header */}
        <div className="page-header">
          <div>
            <p className="page-eyebrow">COSMIC APPLE SILICON FINETUNE STUDIO</p>
            <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <h1 className="page-title">Cosmic 苹果模型微调工坊</h1>
              <span
                className={`tag ${
                  status?.running
                    ? "ok"
                    : status?.installing || status?.fusing || status?.status === "starting"
                      ? "cyan"
                      : status?.status === "completed"
                        ? "ok"
                        : status?.installed
                          ? "indigo"
                          : ""
                }`}
              >
                {status?.running
                  ? `LoRA 训练中 · ${appleJob?.current_iter ?? 0}/${appleJob?.total_iters ?? iters}`
                  : status?.fusing
                    ? "正在合并权重…"
                    : status?.installing
                      ? `环境初始化 ${status.install_progress}%`
                      : status?.status === "completed"
                        ? "本轮微调完成"
                        : status?.installed
                          ? "Apple Metal 微调就绪"
                          : "待初始化苹果微调环境"}
              </span>
            </div>
            <p className="page-sub">
              Apple Silicon 统一内存原生 LoRA / DoRA 微调引擎 · 无需 CUDA · 微调完成一键融合入库
            </p>
          </div>

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            {!status?.installed && (
              <button type="button" className="btn btn-primary" disabled={busy || status?.installing} onClick={handleInstall}>
                <IconDownload size={14} />
                {status?.installing ? `正在初始化 ${status.install_progress}%…` : "一键初始化苹果微调环境"}
              </button>
            )}
            {status?.installed && !status.running && (
              <button type="button" className="btn btn-primary" disabled={busy || !canTrain} onClick={handleStartAppleTrain}>
                <IconPlay size={14} />
                开始本地 LoRA 微调
              </button>
            )}
            {status?.running && (
              <button type="button" className="btn btn-danger" disabled={busy} onClick={handleStop}>
                <IconStop size={14} />
                停止训练释放内存
              </button>
            )}
            <button type="button" className="btn" onClick={fetchStatus} title="刷新状态">
              <IconRefresh size={14} />
            </button>
          </div>
        </div>

        {/* Unified Memory Notice */}
        {isModelLoaded && runtime?.model && (
          <div
            className="glass-card"
            style={{
              padding: "12px 16px",
              borderColor: "rgba(168, 100, 29, 0.3)",
              background: "var(--warn-soft)",
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              gap: 12,
              flexWrap: "wrap",
            }}
          >
            <span style={{ fontSize: 12.5, color: "var(--warn)", fontWeight: 500, display: "inline-flex", alignItems: "center", gap: 8 }}>
              <IconAlertTriangle size={15} />
              当前推理模型「{runtime.model.name}」正在占用 Apple 统一内存，开启下方自动卸载或手动释放后再训练更稳。
            </span>
            <button type="button" className="btn btn-danger btn-sm" onClick={() => void onEject()}>
              <IconStop size={12} />
              卸载推理模型释放内存
            </button>
          </div>
        )}

        {(err || status?.error) && (
          <div className="tag danger" style={{ alignSelf: "flex-start" }}>
            <IconAlertTriangle size={13} />
            {err || status?.error}
          </div>
        )}

        {toast && (
          <div className={`tag ${toast.ok ? "ok" : "danger"}`} style={{ alignSelf: "flex-start" }}>
            {toast.ok ? <IconCheck size={13} /> : <IconAlertTriangle size={13} />}
            {toast.message}
          </div>
        )}

        {/* Main Apple Fine-Tuning Workbench */}
        <div className="grid-2" style={{ alignItems: "stretch" }}>
          {/* Left: Model + Dataset + LoRA Config */}
          <section className="glass-card ft-card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span style={{ fontWeight: 600, fontSize: 14.5, display: "inline-flex", alignItems: "center", gap: 7 }}>
                <IconFinetune size={15} />
                1. 基座模型与训练配置
              </span>
              <span className="tag cyan">Apple 4-bit / SafeTensors</span>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <label htmlFor="apple-ft-model" style={{ fontSize: 12, fontWeight: 600, color: "var(--ink-secondary)" }}>
                选择本地基座模型（需 Apple 4-bit 或 SafeTensors 目录）
              </label>
              <select
                id="apple-ft-model"
                className="select"
                value={selectedModelPath}
                onChange={(e) => {
                  setSelectedModelPath(e.target.value);
                  setCustomModelPath("");
                }}
                disabled={status?.running}
              >
                {appleEligibleModels.length === 0 ? (
                  <option value="">本地暂无 Apple 4-bit / SafeTensors 目录（可下方手填路径）</option>
                ) : (
                  appleEligibleModels.map((m) => (
                    <option key={m.id} value={m.path}>
                      {m.name} · {m.size_gib} GB · {m.quant}
                    </option>
                  ))
                )}
              </select>
              <input
                type="text"
                className="input"
                placeholder="或手动粘贴本地 Apple 4-bit 模型目录绝对路径…"
                value={customModelPath}
                onChange={(e) => setCustomModelPath(e.target.value)}
                disabled={status?.running}
              />
              <span style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                提示：GGUF 单文件适合推理；本地微调请优先在「模型广场」点选「Apple 4-bit」模型目录。
              </span>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <label htmlFor="apple-ft-data" style={{ fontSize: 12, fontWeight: 600, color: "var(--ink-secondary)" }}>
                  数据集目录（含 train.jsonl / valid.jsonl）
                </label>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={busy || status?.running}
                  onClick={handleCreateSampleDataset}
                >
                  <IconDatabase size={12} />
                  生成中文示例数据集
                </button>
              </div>
              <input
                id="apple-ft-data"
                type="text"
                className="input"
                placeholder="例如 ~/.cosmicvllm/apple-finetune/sample-dataset"
                value={dataDir}
                onChange={(e) => setDataDir(e.target.value)}
                disabled={status?.running}
              />
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 10 }}>
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                微调方式
                <select
                  className="select"
                  value={fineTuneType}
                  onChange={(e) => setFineTuneType(e.target.value as "lora" | "dora" | "full")}
                  disabled={status?.running}
                >
                  <option value="lora">LoRA（推荐）</option>
                  <option value="dora">DoRA（高精度）</option>
                  <option value="full">全参（大内存）</option>
                </select>
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                迭代步数 (Iters)
                <input
                  type="number"
                  className="input"
                  min={5}
                  max={5000}
                  value={iters}
                  onChange={(e) => setIters(Number(e.target.value))}
                  disabled={status?.running}
                />
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                微调层数 (Layers)
                <input
                  type="number"
                  className="input"
                  min={1}
                  max={64}
                  value={numLayers}
                  onChange={(e) => setNumLayers(Number(e.target.value))}
                  disabled={status?.running}
                />
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                Batch Size
                <input
                  type="number"
                  className="input"
                  min={1}
                  max={16}
                  value={batchSize}
                  onChange={(e) => setBatchSize(Number(e.target.value))}
                  disabled={status?.running}
                />
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                学习率 (LR)
                <input
                  type="text"
                  className="input"
                  value={learningRate}
                  onChange={(e) => setLearningRate(e.target.value)}
                  disabled={status?.running}
                />
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                最大序列长度
                <input
                  type="number"
                  className="input"
                  min={256}
                  max={8192}
                  step={256}
                  value={maxSeqLength}
                  onChange={(e) => setMaxSeqLength(Number(e.target.value))}
                  disabled={status?.running}
                />
              </label>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 8, paddingTop: 2 }}>
              <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5, color: "var(--ink)", cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={gradCheckpoint}
                  onChange={(e) => setGradCheckpoint(e.target.checked)}
                  disabled={status?.running}
                  style={{ accentColor: "var(--accent)" }}
                />
                <span>开启梯度检查点（16 GB 统一内存推荐开启，显著省内存防 OOM）</span>
              </label>
              <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5, color: "var(--ink-secondary)", cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={autoEject}
                  onChange={(e) => setAutoEject(e.target.checked)}
                  disabled={status?.running}
                  style={{ accentColor: "var(--accent)" }}
                />
                <span>开始训练前自动卸载正在运行的推理模型</span>
              </label>
            </div>
          </section>

          {/* Right: Live Monitor + Loss Curve + 1-Click Fuse */}
          <section className="glass-card ft-card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <span style={{ fontWeight: 600, fontSize: 14.5, display: "inline-flex", alignItems: "center", gap: 7 }}>
                <IconBarChart size={15} />
                2. 实时训练监控与权重融合
              </span>
              <div style={{ display: "flex", gap: 8, alignItems: "center", fontSize: 11.5 }}>
                <span style={{ display: "inline-flex", alignItems: "center", gap: 4, color: "var(--accent)", fontWeight: 600 }}>
                  ● Train {appleJob?.train_loss != null ? appleJob.train_loss.toFixed(3) : "--"}
                </span>
                <span style={{ display: "inline-flex", alignItems: "center", gap: 4, color: "var(--ok)", fontWeight: 600 }}>
                  ● Val {appleJob?.val_loss != null ? appleJob.val_loss.toFixed(3) : "--"}
                </span>
              </div>
            </div>

            {/* Progress Bar */}
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, color: "var(--ink-secondary)" }}>
                <span>
                  {appleJob?.model_name ? `当前任务：${appleJob.model_name}` : "等待启动 Apple Silicon 微调任务"}
                </span>
                <span style={{ fontFamily: "var(--font-mono)", fontWeight: 600, color: "var(--ink)" }}>
                  {appleJob?.current_iter ?? 0} / {appleJob?.total_iters ?? iters} ({(appleJob?.progress_pct ?? 0).toFixed(0)}%)
                </span>
              </div>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${Math.min(100, Math.max(0, appleJob?.progress_pct ?? 0))}%` }} />
              </div>
            </div>

            <LossCurveChart points={appleJob?.loss_history || []} />

            {/* 1-Click Fuse Box */}
            <div
              style={{
                padding: "12px 14px",
                borderRadius: 11,
                background: appleJob?.can_fuse ? "var(--ok-soft)" : "var(--surface-subtle)",
                border: appleJob?.can_fuse ? "1px solid rgba(63, 115, 84, 0.28)" : "1px solid var(--line)",
                display: "flex",
                flexDirection: "column",
                gap: 9,
                marginTop: "auto",
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <span style={{ fontSize: 12.5, fontWeight: 600, color: appleJob?.can_fuse ? "var(--ok)" : "var(--ink)" }}>
                  合并 LoRA 适配器并导入本地模型库
                </span>
                {appleJob?.fused_path && <span className="tag ok">已导出入库</span>}
              </div>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                <input
                  type="text"
                  className="input"
                  style={{ flex: 1, minWidth: 160 }}
                  placeholder="导出模型名称（留空自动命名为 xxx-cosmic-lora）"
                  value={fuseName}
                  onChange={(e) => setFuseName(e.target.value)}
                  disabled={!appleJob?.can_fuse || status?.running || status?.fusing}
                />
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={busy || !appleJob?.can_fuse || status?.running || status?.fusing}
                  onClick={handleFuseAppleModel}
                >
                  <IconBolt size={14} />
                  {status?.fusing ? "正在融合权重…" : "一键融合并入库"}
                </button>
              </div>
              {appleJob?.fused_path && (
                <div style={{ fontSize: 11.5, color: "var(--ink-secondary)", fontFamily: "var(--font-mono)", wordBreak: "break-all" }}>
                  已保存至：{appleJob.fused_path}
                </div>
              )}
            </div>
          </section>
        </div>

        {/* Live Sanitized Logs */}
        {logs.length > 0 && (
          <section className="glass-card ft-card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span style={{ fontSize: 13, fontWeight: 600, display: "inline-flex", alignItems: "center", gap: 7 }}>
                <IconFileText size={14} />
                Cosmic 苹果微调实时日志
              </span>
              {status?.installing && <span className="tag cyan">{status.install_progress}%</span>}
            </div>
            <pre className="code-block scroll-area" style={{ maxHeight: 210, fontSize: 11.5 }}>
              {logs.join("\n")}
            </pre>
          </section>
        )}

        {/* Capability Highlights */}
        <div className="grid-4">
          {APPLE_CAPABILITIES.map((m) => {
            const Icon = m.icon;
            return (
              <article key={m.title} className="glass-card ft-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span
                    style={{
                      width: 36,
                      height: 36,
                      borderRadius: 10,
                      background: "var(--surface-subtle)",
                      border: "1px solid var(--line)",
                      color: "var(--ink)",
                      display: "grid",
                      placeItems: "center",
                    }}
                  >
                    <Icon size={17} />
                  </span>
                  <span className="tag">{m.badge}</span>
                </div>
                <div style={{ fontWeight: 600, fontSize: 14.5, color: "var(--ink)" }}>{m.title}</div>
                <p style={{ margin: 0, fontSize: 12.5, color: "var(--ink-secondary)", lineHeight: 1.6 }}>{m.desc}</p>
              </article>
            );
          })}
        </div>
      </div>
    );
  }

  return (
    <div ref={rootRef} className="page-scroll scroll-area" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Page Header */}
      <div className="page-header">
        <div>
          <p className="page-eyebrow">COSMIC FINETUNE STUDIO</p>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <h1 className="page-title">Cosmic 模型微调工坊</h1>
            <span
              className={`tag ${
                status?.running ? "ok" : status?.installing || status?.status === "starting" ? "cyan" : status?.installed ? "indigo" : ""
              }`}
            >
              {status?.running
                ? "微调工坊运行中"
                : status?.installing
                  ? `安装中 ${status.install_progress}%`
                  : status?.status === "starting"
                    ? "正在启动微调工坊…"
                    : status?.installed
                      ? "已安装就绪"
                      : "待初始化环境"}
            </span>
          </div>
          <p className="page-sub">
            内嵌 Cosmic 模型微调工坊 · 支持 LoRA / QLoRA 与远程微调
          </p>
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          {!status?.installed && (
            <button type="button" className="btn btn-primary" disabled={busy || status?.installing} onClick={handleInstall}>
              <IconDownload size={14} />
              {status?.installing ? `正在安装 ${status.install_progress}%…` : "一键安装微调工坊"}
            </button>
          )}
          {status?.installed && !status.running && (
            <button type="button" className="btn btn-primary" disabled={busy || status.status === "starting"} onClick={handleStartWebUi}>
              <IconPlay size={14} />
              {status.status === "starting" ? "正在启动微调界面…" : "启动微调工坊"}
            </button>
          )}
          {status?.running && (
            <>
              <button type="button" className="btn btn-danger" disabled={busy} onClick={handleStop}>
                <IconStop size={14} />
                停止微调释放显存
              </button>
              <a href={webuiUrl} target="_blank" rel="noopener noreferrer" className="btn" style={{ textDecoration: "none" }}>
                新标签页打开
                <IconArrowUpRight size={14} />
              </a>
            </>
          )}
          <button type="button" className="btn" onClick={fetchStatus} title="刷新状态">
            <IconRefresh size={14} />
          </button>
        </div>
      </div>

      {/* VRAM Warning if Inference Model Currently Occupies GPU */}
      {isModelLoaded && runtime?.model && (
        <div
          className="glass-card"
          style={{
            padding: "12px 16px",
            borderColor: "rgba(168, 100, 29, 0.3)",
            background: "var(--warn-soft)",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 12,
            flexWrap: "wrap",
          }}
        >
          <span style={{ fontSize: 12.5, color: "var(--warn)", fontWeight: 500, display: "inline-flex", alignItems: "center", gap: 8 }}>
            <IconAlertTriangle size={15} />
            当前推理模型「{runtime.model.name}」正在占用显存，开始训练微调前建议先卸载以腾出完整 VRAM。
          </span>
          <button type="button" className="btn btn-danger btn-sm" onClick={() => void onEject()}>
            <IconStop size={12} />
            卸载推理模型释放显存
          </button>
        </div>
      )}

      {(err || status?.error) && (
        <div className="tag danger" style={{ alignSelf: "flex-start" }}>
          <IconAlertTriangle size={13} />
          {err || status?.error}
        </div>
      )}

      {/* Embedded Live Cosmic Fine-Tune Studio */}
      {status?.running ? (
        <div
          className="glass-card"
          style={{
            padding: 0,
            overflow: "hidden",
            flex: 1,
            minHeight: "min(76dvh, 780px)",
            display: "flex",
            flexDirection: "column",
          }}
        >
          <iframe
            key={iframeTick}
            src={webuiUrl}
            title="Cosmic 模型微调工坊"
            style={{ width: "100%", height: "100%", minHeight: "min(76dvh, 780px)", border: "none", background: "var(--surface-panel)" }}
          />
        </div>
      ) : (
        <>
          {logs.length > 0 && (
            <section className="glass-card ft-card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontSize: 13, fontWeight: 600, display: "inline-flex", alignItems: "center", gap: 7 }}>
                  <IconFileText size={14} />
                  安装与运行实时日志
                </span>
                {status?.installing && <span className="tag cyan">{status.install_progress}%</span>}
              </div>
              <pre className="code-block scroll-area" style={{ maxHeight: 220, fontSize: 11.5 }}>
                {logs.join("\n")}
              </pre>
            </section>
          )}

          <div className="grid-4">
            {WIN_LINUX_CAPABILITIES.map((m) => {
              const Icon = m.icon;
              return (
                <article key={m.title} className="glass-card ft-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <span
                      style={{
                        width: 36,
                        height: 36,
                        borderRadius: 10,
                        background: "var(--surface-subtle)",
                        border: "1px solid var(--line)",
                        color: "var(--ink)",
                        display: "grid",
                        placeItems: "center",
                      }}
                    >
                      <Icon size={17} />
                    </span>
                    <span className="tag">{m.badge}</span>
                  </div>
                  <div style={{ fontWeight: 600, fontSize: 14.5, color: "var(--ink)" }}>{m.title}</div>
                  <p style={{ margin: 0, fontSize: 12.5, color: "var(--ink-secondary)", lineHeight: 1.6 }}>{m.desc}</p>
                </article>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
};
