import { inTrainingGroup, trainingSelection, type TrainingGroup } from "../lib/trainingGroup";
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api } from "../lib/api";
import type {
  AppEdition,
  FinetuneParadigmItem,
  FinetuneRewardOption,
  FinetuneStatus,
  LocalModel,
  RuntimeStatus,
} from "../types";
import {
  IconAlertTriangle,
  IconBarChart,
  IconBolt,
  IconCheck,
  IconDatabase,
  IconDownload,
  IconFileText,
  IconFinetune,
  IconPlay,
  IconRefresh,
  IconSliders,
  IconSparkle,
  IconStop,
  IconUpload,
} from "../components/Icons";
import { ApplePillDropdown } from "../components/ApplePillDropdown";

interface Props {
  edition: AppEdition;
  runtime: RuntimeStatus | null;
  models: LocalModel[];
  onEject: () => Promise<void>;
  onRefreshLibrary?: () => void;
}

const DEFAULT_WIN_LINUX_PARADIGMS: FinetuneParadigmItem[] = [
  { id: "sft", group: "sft", label: "SFT 指令微调", short: "SFT", desc: "通用对话、行业知识、企业话术与结构化输出微调" },
  { id: "pt", group: "sft", label: "PT 继续预训练", short: "PT", desc: "注入大规模领域纯文本语料与专业文档知识" },
  { id: "vlm", group: "vlm", label: "VLM 多模态微调", short: "VLM", desc: "图文理解、OCR、质检与视觉问答多模态微调" },
  { id: "grpo", group: "rl_online", label: "GRPO 强化学习", short: "GRPO", desc: "群体相对策略优化，低显存训出深度推理链" },
  { id: "dapo", group: "rl_online", label: "DAPO 动态采样强化", short: "DAPO", desc: "非对称裁剪 + 动态采样强化，长思考链收敛更稳" },
  { id: "gspo", group: "rl_online", label: "GSPO 序列级强化", short: "GSPO", desc: "序列级重要性采样优化，适配 MoE 与大型推理模型" },
  { id: "rloo", group: "rl_online", label: "RLOO 留一基线强化", short: "RLOO", desc: "低方差留一基线策略梯度，小样本强化更稳定" },
  { id: "reinforce_plus_plus", group: "rl_online", label: "Reinforce++", short: "R++", desc: "带 KL 裁剪与奖励归一化的高效策略梯度强化" },
  { id: "ppo", group: "rl_online", label: "PPO 近端策略优化", short: "PPO", desc: "经典 Actor-Critic 在线强化，支持接入奖励模型" },
  { id: "chord", group: "rl_online", label: "CHORD 混合微调+RL", short: "CHORD", desc: "SFT 监督信号与 GRPO 在线强化联合优化" },
  { id: "dpo", group: "rl_offline", label: "DPO 偏好对齐", short: "DPO", desc: "基于好回答/差回答成对样本直接对齐风格与偏好" },
  { id: "orpo", group: "rl_offline", label: "ORPO 一步偏好对齐", short: "ORPO", desc: "无需参考模型的单阶段监督+偏好联合优化" },
  { id: "simpo", group: "rl_offline", label: "SimPO 简洁偏好优化", short: "SimPO", desc: "长度归一化边际偏好优化，抑制模型冗长废话" },
  { id: "kto", group: "rl_offline", label: "KTO 反馈对齐", short: "KTO", desc: "只需点赞/点踩单边反馈数据即可完成对齐训练" },
  { id: "cpo", group: "rl_offline", label: "CPO 对比偏好优化", short: "CPO", desc: "结合序列对比损失的轻量偏好对齐算法" },
  { id: "rm", group: "rl_offline", label: "RM 奖励模型训练", short: "RM", desc: "训练专属打分裁判模型，供在线强化阶段调用" },
];

const DEFAULT_APPLE_PARADIGMS: FinetuneParadigmItem[] = [
  { id: "sft", group: "sft", label: "SFT 指令微调", short: "SFT", desc: "Apple 芯片原生 LoRA / DoRA / 全参指令微调" },
  { id: "vlm", group: "vlm", label: "VLM 视觉多模态", short: "VLM", desc: "Apple 统一内存原生图文多模态看图微调" },
  { id: "grpo", group: "rl_online", label: "GRPO 强化学习", short: "GRPO", desc: "Apple 芯片原生群体相对策略强化，本地训推理链" },
  { id: "gspo", group: "rl_online", label: "GSPO 序列强化", short: "GSPO", desc: "Apple 芯片序列级强化学习，适配长思考与 MoE" },
  { id: "dpo", group: "rl_offline", label: "DPO 偏好对齐", short: "DPO", desc: "好/差回答成对偏好对齐，统一内存原生加速" },
  { id: "orpo", group: "rl_offline", label: "ORPO 一步对齐", short: "ORPO", desc: "无参考模型极省内存对齐，16G–32G Mac 友好" },
  { id: "cpo", group: "rl_offline", label: "CPO 对比对齐", short: "CPO", desc: "轻量序列对比偏好微调，快速规范语气与格式" },
];

const DEFAULT_REWARD_OPTIONS: FinetuneRewardOption[] = [
  { id: "accuracy", label: "答案准确性 (Accuracy)", desc: "校验数学表达式与最终标准答案" },
  { id: "format", label: "思考链格式 (Format)", desc: "要求输出规范 <think>...</think> 推理过程" },
  { id: "cosmic_json", label: "严格 JSON 校验", desc: "输出可解析合法 JSON 即得满额奖励" },
  { id: "cosine", label: "余弦长度控制", desc: "平衡思考深度与输出长度防敷衍" },
  { id: "repetition", label: "反重复惩罚", desc: "抑制复读循环提升生成质量" },
];

const DEFAULT_REWARD_CODE = `# 自定义奖励函数（每条生成返回 0.0 ~ 1.0 分数）
def custom_reward(completions, solution=None, **kwargs):
    scores = []
    sols = solution or [""] * len(completions)
    for text, gold in zip(completions, sols):
        s = 0.0
        if "<think>" in text and "</think>" in text:
            s += 0.3
        if gold and str(gold).strip() in text:
            s += 0.7
        scores.append(round(min(1.0, s), 4))
    return scores
`;

const ONLINE_RL_SET = new Set(["grpo", "dapo", "gspo", "rloo", "reinforce_plus_plus", "ppo", "chord"]);
const OFFLINE_RL_SET = new Set(["dpo", "orpo", "simpo", "kto", "cpo", "rm"]);

interface MetricPoint {
  x: number;
  train_loss: number | null;
  val_loss: number | null;
  reward?: number | null;
}

const DualMetricChart: React.FC<{ points: MetricPoint[]; isRl: boolean }> = ({ points, isRl }) => {
  const trainPts = points.filter((p) => typeof p.train_loss === "number" && Number.isFinite(p.train_loss));
  const valPts = points.filter((p) => typeof p.val_loss === "number" && Number.isFinite(p.val_loss));
  const rewPts = points.filter((p) => typeof p.reward === "number" && Number.isFinite(p.reward));
  const lossVals = [
    ...trainPts.map((p) => p.train_loss as number),
    ...valPts.map((p) => p.val_loss as number),
  ];

  if (lossVals.length === 0 && rewPts.length === 0) {
    return (
      <div
        style={{
          height: 158,
          borderRadius: 12,
          border: "1px dashed var(--line)",
          background: "var(--surface-subtle)",
          display: "grid",
          placeItems: "center",
          fontSize: 12.5,
          color: "var(--ink-muted)",
          padding: "0 16px",
          textAlign: "center",
        }}
      >
        {isRl
          ? "开始强化学习后，实时 Loss 与 Reward 奖励上升曲线将在此同步绘制"
          : "开始微调后，实时 Train / Val Loss 曲线将在此自动绘制"}
      </div>
    );
  }

  const width = 560;
  const height = 160;
  const padL = 44;
  const padR = rewPts.length > 0 ? 44 : 16;
  const padT = 14;
  const padB = 24;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const minX = Math.min(...points.map((p) => p.x));
  const maxX = Math.max(...points.map((p) => p.x), minX + 1);
  const sx = (x: number) => padL + ((x - minX) / Math.max(1, maxX - minX)) * innerW;

  const rawMinY = lossVals.length ? Math.min(...lossVals) : 0;
  const rawMaxY = lossVals.length ? Math.max(...lossVals) : 1;
  const spanY = Math.max(rawMaxY - rawMinY, 0.08);
  const minY = Math.max(0, rawMinY - spanY * 0.12);
  const maxY = rawMaxY + spanY * 0.12;
  const sy = (val: number) => padT + (1 - (val - minY) / Math.max(0.0001, maxY - minY)) * innerH;

  const rewVals = rewPts.map((p) => p.reward as number);
  const rMin = rewVals.length ? Math.min(...rewVals) - 0.1 : 0;
  const rMax = rewVals.length ? Math.max(...rewVals) + 0.1 : 1;
  const sRew = (val: number) => padT + (1 - (val - rMin) / Math.max(0.05, rMax - rMin)) * innerH;

  const trainPolyline = trainPts.map((p) => `${sx(p.x).toFixed(1)},${sy(p.train_loss as number).toFixed(1)}`).join(" ");
  const valPolyline = valPts.map((p) => `${sx(p.x).toFixed(1)},${sy(p.val_loss as number).toFixed(1)}`).join(" ");
  const rewPolyline = rewPts.map((p) => `${sx(p.x).toFixed(1)},${sRew(p.reward as number).toFixed(1)}`).join(" ");
  const ticks = [0, 0.5, 1];

  return (
    <div style={{ width: "100%", overflowX: "auto" }}>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: "100%", height: 162, display: "block", background: "var(--surface-subtle)", borderRadius: 12, border: "1px solid var(--line)" }}
        role="img"
        aria-label="训练 Loss 与强化学习 Reward 实时曲线"
      >
        {ticks.map((t) => {
          const y = padT + t * innerH;
          const v = maxY - t * (maxY - minY);
          const rv = rMax - t * (rMax - rMin);
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="var(--line)" strokeDasharray="3 4" strokeWidth="1" />
              <text x={padL - 6} y={y + 3.5} textAnchor="end" fontSize="10" fill="var(--ink-muted)" fontFamily="var(--font-mono)">
                {v.toFixed(2)}
              </text>
              {rewPts.length > 0 && (
                <text x={width - padR + 6} y={y + 3.5} textAnchor="start" fontSize="10" fill="#5856D6" fontFamily="var(--font-mono)">
                  {rv.toFixed(2)}
                </text>
              )}
            </g>
          );
        })}

        {trainPts.length > 1 && (
          <polyline fill="none" stroke="var(--accent)" strokeWidth="2.2" strokeLinejoin="round" strokeLinecap="round" points={trainPolyline} />
        )}
        {trainPts.map((p) => (
          <circle key={`tr-${p.x}`} cx={sx(p.x)} cy={sy(p.train_loss as number)} r="2.6" fill="var(--accent)" />
        ))}

        {valPts.length > 1 && (
          <polyline fill="none" stroke="var(--ok)" strokeWidth="2" strokeDasharray="5 3" strokeLinejoin="round" strokeLinecap="round" points={valPolyline} />
        )}
        {valPts.map((p) => (
          <circle key={`va-${p.x}`} cx={sx(p.x)} cy={sy(p.val_loss as number)} r="3" fill="var(--ok)" />
        ))}

        {rewPts.length > 1 && (
          <polyline fill="none" stroke="#5856D6" strokeWidth="2.3" strokeLinejoin="round" strokeLinecap="round" points={rewPolyline} />
        )}
        {rewPts.map((p) => (
          <circle key={`rw-${p.x}`} cx={sx(p.x)} cy={sRew(p.reward as number)} r="3" fill="#5856D6" />
        ))}

        <text x={padL} y={height - 7} fontSize="10" fill="var(--ink-muted)" fontFamily="var(--font-mono)">
          Step {minX}
        </text>
        <text x={width - padR} y={height - 7} textAnchor="end" fontSize="10" fill="var(--ink-muted)" fontFamily="var(--font-mono)">
          Step {maxX}
        </text>
      </svg>
    </div>
  );
};

function readFileBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result || ""));
    r.onerror = () => reject(new Error(`读取文件失败: ${file.name}`));
    r.readAsDataURL(file);
  });
}

export const FinetuneView: React.FC<Props> = ({ edition, runtime, models, onEject, onRefreshLibrary }) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const dsInputRef = useRef<HTMLInputElement | null>(null);

  const [status, setStatus] = useState<FinetuneStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [dsBusy, setDsBusy] = useState(false);
  const [err, setErr] = useState("");
  const [toast, setToast] = useState<{ ok: boolean; message: string } | null>(null);

  const isAppleMode = edition === "macos" || status?.backend === "apple_mlx";

  // Paradigm selection (ZERO simplification — all RL/alignment/SFT/VLM modes exposed)
  const [paradigmGroup, setParadigmGroup] = useState<TrainingGroup>("all");
  const [paradigm, setParadigm] = useState<string>("sft");

  // Eligible local models
  const eligibleModels = useMemo(
    () => models.filter((m) => m.format === "mlx" || m.format === "safetensors"),
    [models],
  );
  const [selectedModelPath, setSelectedModelPath] = useState("");
  const [customModelPath, setCustomModelPath] = useState("");
  const [dataDir, setDataDir] = useState("");

  // Shared & Win/Linux full hyperparameters
  const [trainType, setTrainType] = useState<string>("lora");
  const [distributed, setDistributed] = useState<string>("auto");
  const [gpuIds, setGpuIds] = useState<string>("");
  const [precision, setPrecision] = useState<string>("bf16");
  const [epochs, setEpochs] = useState<number>(2);
  const [maxSteps, setMaxSteps] = useState<number>(-1);
  const [batchSize, setBatchSize] = useState<number>(1);
  const [gradAccum, setGradAccum] = useState<number>(8);
  const [learningRate, setLearningRate] = useState<string>("0.0001");
  const [maxLength, setMaxLength] = useState<number>(2048);
  const [loraRank, setLoraRank] = useState<number>(16);
  const [loraAlpha, setLoraAlpha] = useState<number>(32);
  const [targetModules, setTargetModules] = useState<string>("all-linear");
  const [warmupRatio, setWarmupRatio] = useState<number>(0.05);
  const [saveSteps, setSaveSteps] = useState<number>(50);
  const [evalSteps, setEvalSteps] = useState<number>(50);
  const [gradCheckpoint, setGradCheckpoint] = useState<boolean>(true);
  const [useFastKernel, setUseFastKernel] = useState<boolean>(true);
  const [freezeVit, setFreezeVit] = useState<boolean>(true);
  const [extraArgs, setExtraArgs] = useState<string>("");
  const [autoEject, setAutoEject] = useState<boolean>(true);

  // Mac-specific hyperparameters
  const [appleIters, setAppleIters] = useState<number>(60);
  const [appleLayers, setAppleLayers] = useState<number>(8);
  const [appleMaxSeq, setAppleMaxSeq] = useState<number>(1024);

  // RL / GRPO specialized parameters
  const [selectedRewards, setSelectedRewards] = useState<string[]>(["format", "accuracy"]);
  const [customRewardOpen, setCustomRewardOpen] = useState<boolean>(false);
  const [customRewardCode, setCustomRewardCode] = useState<string>(DEFAULT_REWARD_CODE);
  const [numGenerations, setNumGenerations] = useState<number>(4);
  const [beta, setBeta] = useState<number>(0.04);
  const [temperature, setTemperature] = useState<number>(0.9);
  const [maxCompletionLen, setMaxCompletionLen] = useState<number>(1024);
  const [useVllmRollout, setUseVllmRollout] = useState<boolean>(false);

  // Fuse export name
  const [fuseName, setFuseName] = useState<string>("");

  const paradigms = useMemo<FinetuneParadigmItem[]>(() => {
    if (status?.paradigms && status.paradigms.length > 0) return status.paradigms;
    return isAppleMode ? DEFAULT_APPLE_PARADIGMS : DEFAULT_WIN_LINUX_PARADIGMS;
  }, [status?.paradigms, isAppleMode]);

  const rewardOptions = useMemo<FinetuneRewardOption[]>(
    () => (status?.reward_options && status.reward_options.length > 0 ? status.reward_options : DEFAULT_REWARD_OPTIONS),
    [status?.reward_options],
  );

  useEffect(() => {
    if (!selectedModelPath && eligibleModels.length > 0) {
      setSelectedModelPath(eligibleModels[0].path);
    }
  }, [eligibleModels, selectedModelPath]);

  useEffect(() => {
    const activeDataDir = isAppleMode ? status?.apple_job?.data_dir : status?.job?.data_dir;
    if (!dataDir && activeDataDir) setDataDir(activeDataDir);
  }, [dataDir, isAppleMode, status?.apple_job?.data_dir, status?.job?.data_dir]);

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
    const t = window.setInterval(() => {
      if (!document.hidden) void fetchStatus();
    }, fast ? 2000 : 8000);
    return () => window.clearInterval(t);
  }, [status?.installing, status?.running, status?.fusing, status?.status, fetchStatus]);

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.from(".ft-card", {
          y: 10,
          opacity: 0,
          duration: 0.28,
          stagger: 0.04,
          ease: "power2.out",
          clearProps: "transform,opacity",
        });
      });
    },
    { scope: rootRef, dependencies: [edition] },
  );

  const isOnlineRl = ONLINE_RL_SET.has(paradigm);
  const isOfflineRl = OFFLINE_RL_SET.has(paradigm);
  const isVlm = paradigm === "vlm";
  const activeParadigm = paradigms.find((p) => p.id === paradigm) || paradigms[0];

  const visibleParadigms = inTrainingGroup(paradigms, paradigmGroup);
  const selectionValid = visibleParadigms.some(p => p.id === paradigm);

  const handleSelectParadigm = useCallback((nextId: string) => {
    setParadigm(nextId);
    if (ONLINE_RL_SET.has(nextId)) {
      setLearningRate("0.000005");
      setBeta(0.04);
    } else if (OFFLINE_RL_SET.has(nextId)) {
      setLearningRate("0.00001");
      setBeta(0.1);
    } else {
      setLearningRate("0.0001");
    }
  }, []);

  const selectGroup = (group: TrainingGroup) => {
    const next = trainingSelection(paradigms, group, paradigm);
    if (!next || status?.running || busy) return;
    setParadigmGroup(group);
    if (next !== paradigm) handleSelectParadigm(next);
  };

  useEffect(() => {
    if (selectionValid || status?.running || busy) return;
    const next = trainingSelection(paradigms, paradigmGroup, paradigm);
    if (next) handleSelectParadigm(next);
    else setParadigmGroup("all");
  }, [busy, handleSelectParadigm, paradigm, paradigmGroup, paradigms, selectionValid, status?.running]);

  const handleInstall = async (upgradeExtras = false) => {
    setBusy(true);
    setErr("");
    setToast(null);
    try {
      const res = await api.finetuneInstall(edition, upgradeExtras);
      setStatus(res.status);
      setToast({
        ok: true,
        message: upgradeExtras ? "正在自动补齐强化学习与多模态微调组件…" : "已开始安装，可在下方查看日志",
      });
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleAutoPreset = async () => {
    setBusy(true);
    setErr("");
    try {
      const matched = eligibleModels.find((m) => m.path === (customModelPath.trim() || selectedModelPath));
      const p = await api.finetunePreset(edition, paradigm, matched?.size_gib || 8);
      if (p.train_type) setTrainType(p.train_type);
      if (p.distributed) setDistributed(p.distributed);
      if (p.gpu_ids !== undefined) setGpuIds(p.gpu_ids);
      if (p.batch_size) setBatchSize(p.batch_size);
      if (p.grad_accum) setGradAccum(p.grad_accum);
      if (p.lora_rank) setLoraRank(p.lora_rank);
      if (p.lora_alpha) setLoraAlpha(p.lora_alpha);
      if (p.max_length) setMaxLength(p.max_length);
      if (p.max_seq_length) setAppleMaxSeq(p.max_seq_length);
      if (p.num_layers) setAppleLayers(p.num_layers);
      if (p.iters) setAppleIters(p.iters);
      if (p.learning_rate) setLearningRate(String(p.learning_rate));
      if (p.epochs) setEpochs(p.epochs);
      if (p.max_steps !== undefined) setMaxSteps(p.max_steps);
      if (p.num_generations) setNumGenerations(p.num_generations);
      if (p.beta !== undefined) setBeta(p.beta);
      if (p.max_completion_length) setMaxCompletionLen(p.max_completion_length);
      if (typeof p.grad_checkpoint === "boolean") setGradCheckpoint(p.grad_checkpoint);
      if (p.precision) setPrecision(p.precision);
      setToast({ ok: true, message: p.note || "已按本机硬件自动填充防 OOM 最优参数" });
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleCreateSampleDataset = async () => {
    setDsBusy(true);
    setErr("");
    setToast(null);
    try {
      const res = isAppleMode
        ? await api.finetuneAppleSampleDataset(paradigm)
        : await api.finetuneSampleDataset(paradigm, edition);
      setDataDir(res.data_dir);
      setToast({ ok: true, message: res.message || `已生成示例数据集（${res.train_samples} 条训练）` });
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setDsBusy(false);
    }
  };

  const handleDatasetFileUpload = async (file: File) => {
    setDsBusy(true);
    setErr("");
    setToast(null);
    try {
      const b64 = await readFileBase64(file);
      const res = await api.finetuneUploadDataset({
        filename: file.name,
        content_base64: b64,
        paradigm,
        edition,
      });
      setDataDir(res.data_dir);
      setToast({ ok: true, message: res.message });
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setDsBusy(false);
    }
  };

  const handleStartTrain = async () => {
    if (!selectionValid) return;
    const resolvedModelPath = (customModelPath.trim() || selectedModelPath).trim();
    if (!resolvedModelPath) {
      setErr(
        isAppleMode
          ? "请先选择一个本地 Apple 4-bit / SafeTensors 模型目录"
          : "请先选择本地 SafeTensors 模型目录，或直接填写魔搭模型 ID（例如 Qwen/Qwen3-8B）",
      );
      return;
    }
    if (!dataDir.trim()) {
      setErr("请先拖拽/上传数据集（Excel/CSV/JSONL），或点击「生成中文示例数据集」一键创建");
      return;
    }
    const matched = eligibleModels.find((m) => m.path === resolvedModelPath);
    const parsedLr = Number(learningRate);
    setBusy(true);
    setErr("");
    setToast(null);
    try {
      if (isAppleMode) {
        const st = await api.finetuneAppleTrain({
          model_path: resolvedModelPath,
          model_name: matched?.name || "",
          data_dir: dataDir.trim(),
          paradigm,
          fine_tune_type: trainType === "dora" || trainType === "full" ? trainType : "lora",
          iters: Math.max(5, Math.min(5000, Math.round(appleIters || 60))),
          batch_size: Math.max(1, Math.min(16, Math.round(batchSize || 1))),
          learning_rate: Number.isFinite(parsedLr) && parsedLr > 0 ? parsedLr : 0.0001,
          num_layers: Math.max(1, Math.min(64, Math.round(appleLayers || 8))),
          max_seq_length: Math.max(256, Math.min(16384, Math.round(appleMaxSeq || 1024))),
          grad_checkpoint: gradCheckpoint,
          beta,
          num_generations: numGenerations,
          temperature,
          max_completion_length: maxCompletionLen,
          auto_eject_runtime: autoEject,
        });
        setStatus(st);
        setToast({ ok: true, message: `Apple Silicon ${activeParadigm?.short || paradigm.toUpperCase()} 训练已启动！` });
      } else {
        const st = await api.finetuneTrain({
          paradigm,
          model_path: resolvedModelPath,
          model_name: matched?.name || "",
          data_dir: dataDir.trim(),
          train_type: trainType,
          distributed,
          gpu_ids: gpuIds.trim(),
          epochs,
          max_steps: maxSteps,
          batch_size: batchSize,
          grad_accum: gradAccum,
          learning_rate: Number.isFinite(parsedLr) && parsedLr > 0 ? parsedLr : 0.0001,
          max_length: maxLength,
          lora_rank: loraRank,
          lora_alpha: loraAlpha,
          target_modules: targetModules,
          warmup_ratio: warmupRatio,
          save_steps: saveSteps,
          eval_steps: evalSteps,
          precision,
          grad_checkpoint: gradCheckpoint,
          use_fast_kernel: useFastKernel,
          reward_funcs: selectedRewards,
          custom_reward_code: customRewardOpen ? customRewardCode : "",
          num_generations: numGenerations,
          beta,
          temperature,
          max_completion_length: maxCompletionLen,
          use_vllm_rollout: useVllmRollout,
          freeze_vit: freezeVit,
          extra_args: extraArgs,
          auto_eject_runtime: autoEject,
        });
        setStatus(st);
        setToast({ ok: true, message: `Cosmic ${activeParadigm?.short || paradigm.toUpperCase()} 训练任务已启动，实时监控已开启` });
      }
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

  const handleFuseModel = async () => {
    setBusy(true);
    setErr("");
    setToast(null);
    try {
      const res = isAppleMode
        ? await api.finetuneAppleFuse(fuseName.trim())
        : await api.finetuneFuse(fuseName.trim(), edition);
      setStatus(res.status);
      onRefreshLibrary?.();
      setToast({ ok: true, message: `权重融合成功！模型「${res.model_name}」已自动入库，可直接前往对话或并发部署` });
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const toggleReward = (rid: string) => {
    setSelectedRewards((prev) =>
      prev.includes(rid) ? (prev.length > 1 ? prev.filter((x) => x !== rid) : prev) : [...prev, rid],
    );
  };

  // Unified live job telemetry
  const appleJob = status?.apple_job;
  const winJob = status?.job;
  const isModelLoaded = runtime?.status === "ready" && Boolean(runtime.model);
  const canTrain = selectionValid && Boolean(status?.installed) && !status?.running && !status?.fusing && !status?.installing;
  const logs = (status?.installing ? status.install_logs : status?.runtime_logs) || status?.install_logs || [];

  const chartPoints: MetricPoint[] = useMemo(() => {
    if (isAppleMode) {
      return (appleJob?.loss_history || []).map((pt) => ({
        x: pt.iter,
        train_loss: pt.train_loss,
        val_loss: pt.val_loss,
        reward: pt.reward ?? null,
      }));
    }
    return (winJob?.history || []).map((pt) => ({
      x: pt.step,
      train_loss: pt.train_loss,
      val_loss: pt.val_loss,
      reward: pt.reward ?? null,
    }));
  }, [isAppleMode, appleJob?.loss_history, winJob?.history]);

  const curStep = isAppleMode ? (appleJob?.current_iter ?? 0) : (winJob?.current_step ?? 0);
  const totStep = isAppleMode ? (appleJob?.total_iters ?? appleIters) : (winJob?.total_steps || (maxSteps > 0 ? maxSteps : 0));
  const progressPct = isAppleMode ? (appleJob?.progress_pct ?? 0) : (winJob?.progress_pct ?? 0);
  const trainLoss = isAppleMode ? appleJob?.train_loss : winJob?.train_loss;
  const valLoss = isAppleMode ? appleJob?.val_loss : winJob?.eval_loss;
  const liveReward = isAppleMode ? appleJob?.reward : winJob?.reward;
  const canFuse = isAppleMode ? Boolean(appleJob?.can_fuse) : Boolean(winJob?.can_fuse);
  const fusedPath = isAppleMode ? appleJob?.fused_path : winJob?.fused_path;
  const activeJobName = isAppleMode ? appleJob?.model_name : winJob?.model_name;
  const missingAppleExtras =
    isAppleMode && Boolean(status?.installed) && (!status?.capabilities?.rl_grpo || !status?.capabilities?.vlm);

  return (
    <div ref={rootRef} className="page-scroll scroll-area" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Page Header */}
      <div className="page-header">
        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <h1 className="page-title">模型微调</h1>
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
              ? `训练中 ${curStep}${totStep ? `/${totStep}` : ""}`
              : status?.fusing
                ? "融合权重…"
                : status?.installing
                  ? `一键安装中 ${status.install_progress}%`
                  : status?.status === "completed"
                    ? "训练完成"
                    : status?.installed
                      ? isAppleMode
                        ? "Apple Metal 全能就绪"
                        : "全能微调 · 强化学习就绪"
                      : "待一键安装"}
          </span>
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          {!status?.installed && (
            <button type="button" className="btn btn-primary" disabled={busy || status?.installing} onClick={() => void handleInstall(false)}>
              <IconDownload size={14} />
              {status?.installing
                ? `一键安装中 ${status.install_progress}%…`
                : isAppleMode
                  ? "安装 Apple 微调环境"
                  : "安装微调与强化学习环境"}
            </button>
          )}
          {missingAppleExtras && !status?.installing && (
            <button type="button" className="btn" disabled={busy} onClick={() => void handleInstall(true)}>
              <IconSparkle size={14} />
              补齐 RL / 多模态组件
            </button>
          )}
          {status?.installed && !status.running && (
            <>
              <button type="button" className="btn" disabled={busy} onClick={() => void handleAutoPreset()} title="按当前显存/统一内存自动填入防 OOM 最优超参">
                <IconSliders size={14} />
                按硬件自动配参
              </button>
              <button type="button" className="btn btn-primary" disabled={busy || !canTrain} onClick={() => void handleStartTrain()}>
                <IconPlay size={14} />
                开始 {activeParadigm?.short || "SFT"} 训练
              </button>
            </>
          )}
          {status?.running && (
            <button type="button" className="btn btn-danger" disabled={busy} onClick={() => void handleStop()}>
              <IconStop size={14} />
              {isAppleMode ? "停止训练释放内存" : "停止训练释放显存"}
            </button>
          )}
          <button type="button" className="btn" onClick={fetchStatus} title="刷新状态">
            <IconRefresh size={14} />
          </button>
        </div>
      </div>

      {/* VRAM / Unified Memory Guard */}
      {isModelLoaded && runtime?.model && (
        <div
          className="glass-card"
          style={{
            padding: "11px 16px",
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
            当前推理模型「{runtime.model.name}」正在占用{isAppleMode ? "统一内存" : "显存"}，开启自动卸载或手动释放后再训练更稳。
          </span>
          <button type="button" className="btn btn-danger btn-sm" onClick={() => void onEject()}>
            <IconStop size={12} />
            卸载推理模型释放{isAppleMode ? "内存" : "显存"}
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

      {/* Full Paradigm Selector (ALL SFT / VLM / Online RL / Offline RL Algorithms — Zero Simplification!) */}
      <section className="glass-card ft-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span style={{ fontWeight: 600, fontSize: 14.5, display: "inline-flex", alignItems: "center", gap: 7 }}>
              <IconSparkle size={15} />
              训练范式与强化学习算法（共 {paradigms.length} 种）
            </span>
          </div>
          <div className="seg-control" role="tablist" aria-label="训练范式分组">
            {[
              { id: "all", label: "全部" },
              { id: "sft", label: "微调与多模态" },
              { id: "rl_online", label: "在线强化 (GRPO)" },
              { id: "rl_offline", label: "偏好对齐 (DPO)" },
            ].map((g) => (
              <button
                key={g.id}
                type="button"
                role="tab"
                aria-selected={paradigmGroup === g.id}
                className={`seg-btn ${paradigmGroup === g.id ? "active" : ""}`}
                disabled={busy || Boolean(status?.running) || !inTrainingGroup(paradigms, g.id as TrainingGroup).length}
                onClick={() => selectGroup(g.id as TrainingGroup)}
              >
                {g.label}
              </button>
            ))}
          </div>
        </div>

        <div style={{ display: "flex", flexWrap: "wrap", gap: 7 }}>
          {visibleParadigms.map((p) => {
            const active = paradigm === p.id;
            const isRlTag = p.group === "rl_online" || p.group === "rl_offline";
            return (
              <button
                key={p.id}
                type="button"
                disabled={busy || Boolean(status?.running)}
                aria-pressed={active}
                onClick={() => handleSelectParadigm(p.id)}
                className="btn btn-sm"
                style={{
                  minHeight: 33,
                  padding: "0 12px",
                  borderRadius: 11,
                  background: active ? "var(--accent)" : "var(--surface-subtle)",
                  color: active ? "#FFFFFF" : "var(--ink)",
                  borderColor: active ? "var(--accent)" : "var(--line)",
                  fontWeight: active ? 600 : 500,
                }}
                title={p.desc}
              >
                <span>{p.label}</span>
                {isRlTag && !active && (
                  <span style={{ fontSize: 10, opacity: 0.72, fontFamily: "var(--font-mono)" }}>RL</span>
                )}
              </button>
            );
          })}
        </div>

        {activeParadigm && (
          <div
            style={{
              fontSize: 12.5,
              color: "var(--ink-secondary)",
              padding: "8px 12px",
              borderRadius: 10,
              background: "var(--surface-subtle)",
              border: "1px solid var(--line)",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 10,
              flexWrap: "wrap",
            }}
          >
            <span>
              <strong style={{ color: "var(--ink)" }}>{activeParadigm.label}：</strong>
              {activeParadigm.desc}
            </span>
            <span className="tag" style={{ fontFamily: "var(--font-mono)" }}>
              {isOnlineRl ? "在线强化学习" : isOfflineRl ? "离线偏好对齐" : isVlm ? "多模态视觉训练" : "监督微调"}
            </span>
          </div>
        )}
      </section>

      {/* Main Two-Column Apple Liquid Glass Workbench */}
      <div className="grid-2" style={{ alignItems: "stretch" }}>
        {/* Left: Model, Dataset, Full Hyperparameters & RL Reward Studio */}
        <section className="glass-card ft-card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
            <span style={{ fontWeight: 600, fontSize: 14.5, display: "inline-flex", alignItems: "center", gap: 7 }}>
              <IconFinetune size={15} />
              1. 基座模型、数据集与完整超参
            </span>
            <span className="tag cyan">{isAppleMode ? "Apple 4-bit / SafeTensors" : "SafeTensors / 模型 ID"}</span>
          </div>

          {/* Model picker */}
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <label style={{ fontSize: 12, fontWeight: 600, color: "var(--ink-secondary)" }}>
              基座模型（本地目录{isAppleMode ? "" : "或直接填魔搭模型 ID"}）
            </label>
            <ApplePillDropdown
              ariaLabel="选择本地基座模型"
              fullWidth
              disabled={Boolean(status?.running)}
              value={selectedModelPath}
              onChange={(val) => {
                setSelectedModelPath(val);
                setCustomModelPath("");
              }}
              options={
                eligibleModels.length === 0
                  ? [{ value: "", label: "本地暂无目录格式基座模型（可在下方直接填写路径或模型 ID）" }]
                  : eligibleModels.map((m) => ({
                      value: m.path,
                      label: m.name,
                      subtitle: `${m.size_gib} GB · ${m.quant}`,
                    }))
              }
            />
            <input
              type="text"
              className="input"
              placeholder={
                isAppleMode
                  ? "或粘贴本地 Apple 4-bit / SafeTensors 模型目录绝对路径…"
                  : "或直接输入本地目录路径 / 魔搭模型 ID（如 Qwen/Qwen3-8B、Qwen/Qwen3-VL-8B-Instruct）…"
              }
              value={customModelPath}
              onChange={(e) => setCustomModelPath(e.target.value)}
              disabled={status?.running}
            />
          </div>

          {/* Dataset Drag-Drop Converter + Sample Generator */}
          <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <label htmlFor="ft-dataset-path" style={{ fontSize: 12, fontWeight: 600, color: "var(--ink-secondary)" }}>
                训练数据集（支持拖拽 Excel / CSV / JSONL 自动转换）
              </label>
              <div style={{ display: "flex", gap: 6 }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={dsBusy || status?.running}
                  onClick={() => dsInputRef.current?.click()}
                >
                  <IconUpload size={12} />
                  {dsBusy ? "转换中…" : "上传表格/JSONL"}
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={dsBusy || status?.running}
                  onClick={() => void handleCreateSampleDataset()}
                >
                  <IconDatabase size={12} />
                  生成中文示例数据集
                </button>
              </div>
            </div>
            <input
              ref={dsInputRef}
              type="file"
              accept=".jsonl,.json,.csv,.tsv,.xlsx,.txt"
              style={{ display: "none" }}
              aria-label="上传微调数据集文件"
              onChange={(e) => {
                const f = e.target.files?.[0];
                e.target.value = "";
                if (f) void handleDatasetFileUpload(f);
              }}
            />
            <input
              id="ft-dataset-path"
              type="text"
              className="input"
              placeholder="点击上方「上传表格/JSONL」或「生成中文示例数据集」，也可手填本地目录/文件路径…"
              value={dataDir}
              onChange={(e) => setDataDir(e.target.value)}
              disabled={status?.running}
            />
          </div>

          {/* Core Hyperparameters Grid */}
          {isAppleMode ? (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 10 }}>
              <div style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                <span>微调方式</span>
                <ApplePillDropdown
                  ariaLabel="微调方式"
                  fullWidth
                  disabled={Boolean(status?.running)}
                  value={trainType === "dora" || trainType === "full" ? trainType : "lora"}
                  onChange={setTrainType}
                  options={[
                    { value: "lora", label: "LoRA（推荐）", subtitle: "低内存高效适配器" },
                    { value: "dora", label: "DoRA（高精度）", subtitle: "权重分解微调" },
                    { value: "full", label: "全参（大内存）", subtitle: "全量权重更新" },
                  ]}
                />
              </div>

              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                迭代步数 (Iters)
                <input type="number" className="input" min={5} max={5000} value={appleIters} onChange={(e) => setAppleIters(Number(e.target.value))} disabled={status?.running} />
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                微调层数 (Layers)
                <input type="number" className="input" min={1} max={64} value={appleLayers} onChange={(e) => setAppleLayers(Number(e.target.value))} disabled={status?.running} />
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                Batch Size
                <input type="number" className="input" min={1} max={16} value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} disabled={status?.running} />
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                学习率 (LR)
                <input type="text" className="input" value={learningRate} onChange={(e) => setLearningRate(e.target.value)} disabled={status?.running} />
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                最大序列长度
                <input type="number" className="input" min={256} max={16384} step={256} value={appleMaxSeq} onChange={(e) => setAppleMaxSeq(Number(e.target.value))} disabled={status?.running} />
              </label>
            </div>
          ) : (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 10 }}>
              <div style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                <span>微调方式</span>
                <ApplePillDropdown
                  ariaLabel="微调方式"
                  fullWidth
                  compact
                  disabled={Boolean(status?.running)}
                  value={trainType}
                  onChange={setTrainType}
                  options={[
                    { value: "lora", label: "LoRA（推荐）", subtitle: "高效低秩适配" },
                    { value: "qlora4", label: "QLoRA 4-bit", subtitle: "极限省显存" },
                    { value: "qlora8", label: "QLoRA 8-bit", subtitle: "高精度低显存" },
                    { value: "dora", label: "DoRA（高精度）", subtitle: "权重分解微调" },
                    { value: "full", label: "全参 (Full)", subtitle: "多卡全量参数" },
                  ]}
                />
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                <span>多卡与分布式策略</span>
                <ApplePillDropdown
                  ariaLabel="多卡与分布式策略"
                  fullWidth
                  compact
                  disabled={Boolean(status?.running)}
                  value={distributed}
                  onChange={setDistributed}
                  options={[
                    { value: "auto", label: "自动规划" },
                    { value: "single", label: "单卡训练" },
                    { value: "zero2", label: "多卡分片 (ZeRO-2)" },
                    { value: "zero3", label: "全量切分 (ZeRO-3)" },
                    { value: "fsdp", label: "参数分片 (FSDP)" },
                  ]}
                />
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                <span>计算精度</span>
                <ApplePillDropdown
                  ariaLabel="计算精度"
                  fullWidth
                  compact
                  disabled={Boolean(status?.running)}
                  value={precision}
                  onChange={setPrecision}
                  options={[
                    { value: "bf16", label: "BF16（推荐）" },
                    { value: "fp16", label: "FP16" },
                    { value: "fp32", label: "FP32" },
                  ]}
                />
              </div>

              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                指定 GPU 卡号
                <input type="text" className="input" placeholder="留空自动，如 0,1" value={gpuIds} onChange={(e) => setGpuIds(e.target.value)} disabled={status?.running} />
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                训练轮数 (Epochs)
                <input type="number" className="input" min={0.1} max={100} step={0.5} value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} disabled={status?.running} />
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                Max Steps (-1按轮)
                <input type="number" className="input" min={-1} max={100000} value={maxSteps} onChange={(e) => setMaxSteps(Number(e.target.value))} disabled={status?.running} />
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                Batch / 梯度累积
                <div style={{ display: "flex", gap: 5 }}>
                  <input type="number" className="input" min={1} max={64} value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} disabled={status?.running} title="单步 Batch Size" />
                  <input type="number" className="input" min={1} max={128} value={gradAccum} onChange={(e) => setGradAccum(Number(e.target.value))} disabled={status?.running} title="梯度累积步数" />
                </div>
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                学习率 (LR)
                <input type="text" className="input" value={learningRate} onChange={(e) => setLearningRate(e.target.value)} disabled={status?.running} />
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                最大序列长度
                <input type="number" className="input" min={256} max={32768} step={256} value={maxLength} onChange={(e) => setMaxLength(Number(e.target.value))} disabled={status?.running} />
              </label>

              {trainType !== "full" && (
                <>
                  <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                    LoRA Rank / Alpha
                    <div style={{ display: "flex", gap: 5 }}>
                      <input type="number" className="input" min={2} max={256} value={loraRank} onChange={(e) => setLoraRank(Number(e.target.value))} disabled={status?.running} />
                      <input type="number" className="input" min={4} max={512} value={loraAlpha} onChange={(e) => setLoraAlpha(Number(e.target.value))} disabled={status?.running} />
                    </div>
                  </label>
                  <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                    目标层 (Target)
                    <input type="text" className="input" value={targetModules} onChange={(e) => setTargetModules(e.target.value)} disabled={status?.running} />
                  </label>
                </>
              )}

              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                Warmup / Save步数
                <div style={{ display: "flex", gap: 5 }}>
                  <input type="number" className="input" min={0} max={0.5} step={0.01} value={warmupRatio} onChange={(e) => setWarmupRatio(Number(e.target.value))} disabled={status?.running} />
                  <input type="number" className="input" min={5} max={5000} value={saveSteps} onChange={(e) => { setSaveSteps(Number(e.target.value)); setEvalSteps(Number(e.target.value)); }} disabled={status?.running} />
                </div>
              </label>
            </div>
          )}

          {/* RL / GRPO / DPO Specialized Control Panel (Full Unabridged Parameters) */}
          {(isOnlineRl || isOfflineRl) && (
            <div
              className="glass-card-subtle"
              style={{
                padding: "12px 14px",
                display: "flex",
                flexDirection: "column",
                gap: 10,
                borderColor: "var(--accent-border)",
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <span style={{ fontSize: 12.5, fontWeight: 600, color: "var(--accent)" }}>
                  {isOnlineRl ? `${activeParadigm?.short} 在线强化学习与奖励函数配置` : `${activeParadigm?.short} 偏好对齐参数`}
                </span>
                {isOnlineRl && !isAppleMode && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    style={{ minHeight: 26, fontSize: 11 }}
                    onClick={() => setCustomRewardOpen((v) => !v)}
                  >
                    {customRewardOpen ? "收起自定义奖励脚本" : "编写自定义 Python 奖励函数"}
                  </button>
                )}
              </div>

              {isOnlineRl && (
                <>
                  {!isAppleMode && (
                    <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                      <span style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>内置可验证奖励函数（可多选叠加）</span>
                      <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                        {rewardOptions.map((rw) => {
                          const on = selectedRewards.includes(rw.id);
                          return (
                            <button
                              key={rw.id}
                              type="button"
                              className="btn btn-sm"
                              style={{
                                minHeight: 28,
                                padding: "0 10px",
                                fontSize: 11.5,
                                borderColor: on ? "var(--accent)" : "var(--line)",
                                background: on ? "var(--accent-soft)" : "var(--surface-panel)",
                                color: on ? "var(--accent)" : "var(--ink-secondary)",
                                fontWeight: on ? 600 : 500,
                              }}
                              title={rw.desc}
                              onClick={() => toggleReward(rw.id)}
                            >
                              {on ? <IconCheck size={11} /> : null}
                              {rw.label}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: 8 }}>
                    <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11, color: "var(--ink-secondary)" }}>
                      组采样数 (G)
                      <input type="number" className="input" min={2} max={32} value={numGenerations} onChange={(e) => setNumGenerations(Number(e.target.value))} disabled={status?.running} />
                    </label>
                    <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11, color: "var(--ink-secondary)" }}>
                      KL 惩罚 (Beta)
                      <input type="number" className="input" min={0} max={2} step={0.01} value={beta} onChange={(e) => setBeta(Number(e.target.value))} disabled={status?.running} />
                    </label>
                    <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11, color: "var(--ink-secondary)" }}>
                      采样温度
                      <input type="number" className="input" min={0.1} max={2} step={0.05} value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} disabled={status?.running} />
                    </label>
                    <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11, color: "var(--ink-secondary)" }}>
                      最大生成长度
                      <input type="number" className="input" min={64} max={16384} step={64} value={maxCompletionLen} onChange={(e) => setMaxCompletionLen(Number(e.target.value))} disabled={status?.running} />
                    </label>
                  </div>

                  {!isAppleMode && edition === "linux" && (
                    <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12, color: "var(--ink-secondary)", cursor: "pointer" }}>
                      <input type="checkbox" checked={useVllmRollout} onChange={(e) => setUseVllmRollout(e.target.checked)} disabled={status?.running} style={{ accentColor: "var(--accent)" }} />
                      <span>启用高吞吐推理引擎协同 Rollout 加速（Linux 大显存推荐，采样提速 3–5×）</span>
                    </label>
                  )}

                  {customRewardOpen && !isAppleMode && (
                    <textarea
                      className="textarea"
                      rows={7}
                      style={{ fontFamily: "var(--font-mono)", fontSize: 11.5, lineHeight: 1.5 }}
                      value={customRewardCode}
                      onChange={(e) => setCustomRewardCode(e.target.value)}
                      disabled={status?.running}
                    />
                  )}
                </>
              )}

              {isOfflineRl && paradigm !== "rm" && (
                <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 8 }}>
                  <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11.5, color: "var(--ink-secondary)" }}>
                    偏好温度 / KL 系数 (Beta)
                    <input type="number" className="input" min={0.01} max={2} step={0.01} value={beta} onChange={(e) => setBeta(Number(e.target.value))} disabled={status?.running} />
                  </label>
                </div>
              )}
            </div>
          )}

          {/* Safety switches + extra flags */}
          <div style={{ display: "flex", flexDirection: "column", gap: 7, paddingTop: 2 }}>
            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5, color: "var(--ink)", cursor: "pointer" }}>
              <input type="checkbox" checked={gradCheckpoint} onChange={(e) => setGradCheckpoint(e.target.checked)} disabled={status?.running} style={{ accentColor: "var(--accent)" }} />
              <span>开启梯度检查点（显著降低显存/内存峰值，防止 OOM 中断）</span>
            </label>
            {!isAppleMode && edition === "linux" && (
              <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5, color: "var(--ink-secondary)", cursor: "pointer" }}>
                <input type="checkbox" checked={useFastKernel} onChange={(e) => setUseFastKernel(e.target.checked)} disabled={status?.running} style={{ accentColor: "var(--accent)" }} />
                <span>启用低显存融合加速内核（长上下文训练省显存提速）</span>
              </label>
            )}
            {isVlm && !isAppleMode && (
              <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5, color: "var(--ink-secondary)", cursor: "pointer" }}>
                <input type="checkbox" checked={freezeVit} onChange={(e) => setFreezeVit(e.target.checked)} disabled={status?.running} style={{ accentColor: "var(--accent)" }} />
                <span>冻结视觉编码器（ViT），仅微调多模态对齐与语言层</span>
              </label>
            )}
            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5, color: "var(--ink-secondary)", cursor: "pointer" }}>
              <input type="checkbox" checked={autoEject} onChange={(e) => setAutoEject(e.target.checked)} disabled={status?.running} style={{ accentColor: "var(--accent)" }} />
              <span>开始训练前自动卸载正在运行的推理模型</span>
            </label>
            {!isAppleMode && (
              <input
                type="text"
                className="input"
                style={{ fontFamily: "var(--font-mono)", fontSize: 11.5 }}
                placeholder="附加高级训练参数（可选，例如 --neftune_noise_alpha 5）…"
                value={extraArgs}
                onChange={(e) => setExtraArgs(e.target.value)}
                disabled={status?.running}
              />
            )}
          </div>
        </section>

        {/* Right: Dual Live Telemetry Curves + 1-Click Fuse to Local Library */}
        <section className="glass-card ft-card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <span style={{ fontWeight: 600, fontSize: 14.5, display: "inline-flex", alignItems: "center", gap: 7 }}>
              <IconBarChart size={15} />
              2. 实时训练监控与权重融合入库
            </span>
            <div style={{ display: "flex", gap: 10, alignItems: "center", fontSize: 11.5, fontFamily: "var(--font-mono)" }}>
              <span style={{ color: "var(--accent)", fontWeight: 600 }}>
                ● Loss {trainLoss != null ? trainLoss.toFixed(3) : "--"}
              </span>
              <span style={{ color: "var(--ok)", fontWeight: 600 }}>
                ● Val {valLoss != null ? valLoss.toFixed(3) : "--"}
              </span>
              {(isOnlineRl || liveReward != null) && (
                <span style={{ color: "#5856D6", fontWeight: 600 }}>
                  ● Reward {liveReward != null ? liveReward.toFixed(3) : "--"}
                </span>
              )}
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, color: "var(--ink-secondary)" }}>
              <span>
                {activeJobName ? `当前任务：${activeJobName}` : `等待启动 ${activeParadigm?.short || "SFT"} 训练任务`}
              </span>
              <span style={{ fontFamily: "var(--font-mono)", fontWeight: 600, color: "var(--ink)" }}>
                {curStep}{totStep ? ` / ${totStep}` : ""} ({progressPct.toFixed(0)}%)
              </span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${Math.min(100, Math.max(0, progressPct))}%` }} />
            </div>
          </div>

          <DualMetricChart points={chartPoints} isRl={isOnlineRl} />

          {/* Capability Readiness Strip */}
          {status?.capabilities && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
              <span className={`tag ${status.capabilities.sft ? "ok" : ""}`}>SFT / LoRA {status.capabilities.sft ? "✓" : "待装"}</span>
              <span className={`tag ${status.capabilities.rl_grpo || status.capabilities.rl_online ? "ok" : ""}`}>
                GRPO 强化学习 {status.capabilities.rl_grpo || status.capabilities.rl_online ? "✓" : "待补齐"}
              </span>
              <span className={`tag ${status.capabilities.rl_dpo || status.capabilities.rl_offline ? "ok" : ""}`}>
                DPO 偏好对齐 {status.capabilities.rl_dpo || status.capabilities.rl_offline ? "✓" : "待补齐"}
              </span>
              <span className={`tag ${status.capabilities.vlm ? "ok" : ""}`}>
                VLM 多模态 {status.capabilities.vlm ? "✓" : "待补齐"}
              </span>
              {!isAppleMode && (
                <span className={`tag ${status.capabilities.qlora ? "ok" : ""}`}>
                  4-bit QLoRA {status.capabilities.qlora ? "✓" : "待装"}
                </span>
              )}
            </div>
          )}

          {/* 1-Click Fuse & Auto-Import Box */}
          <div
            style={{
              padding: "13px 15px",
              borderRadius: 14,
              background: canFuse ? "var(--ok-soft)" : "var(--surface-subtle)",
              border: canFuse ? "1px solid rgba(63, 115, 84, 0.28)" : "1px solid var(--line)",
              display: "flex",
              flexDirection: "column",
              gap: 9,
              marginTop: "auto",
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span style={{ fontSize: 12.5, fontWeight: 600, color: canFuse ? "var(--ok)" : "var(--ink)" }}>
                一键合并微调权重并导入本地模型库
              </span>
              {fusedPath && <span className="tag ok">已导出入库</span>}
            </div>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              <input
                type="text"
                className="input"
                style={{ flex: 1, minWidth: 160 }}
                placeholder={`导出模型名称（留空自动命名 xxx-${paradigm}）`}
                value={fuseName}
                onChange={(e) => setFuseName(e.target.value)}
                disabled={!canFuse || status?.running || status?.fusing}
              />
              <button
                type="button"
                className="btn btn-primary"
                disabled={busy || !canFuse || status?.running || status?.fusing}
                onClick={() => void handleFuseModel()}
              >
                <IconBolt size={14} />
                {status?.fusing ? "正在融合权重…" : "一键融合并入库"}
              </button>
            </div>
            {fusedPath && (
              <div style={{ fontSize: 11.5, color: "var(--ink-secondary)", fontFamily: "var(--font-mono)", wordBreak: "break-all" }}>
                已保存至：{fusedPath}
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
              Cosmic 训练与安装实时日志
            </span>
            {status?.installing && <span className="tag cyan">{status.install_progress}%</span>}
          </div>
          <pre className="code-block scroll-area" style={{ maxHeight: 220, fontSize: 11.5 }}>
            {logs.join("\n")}
          </pre>
        </section>
      )}
    </div>
  );
};
