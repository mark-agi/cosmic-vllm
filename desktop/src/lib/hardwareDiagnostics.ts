export const targets = {
  all: "整机", gpu: "显卡", psu: "电源压测", cpu: "CPU", memory: "内存", disk: "硬盘", board: "主板",
} as const;
export type Scope = keyof typeof targets;
export const gpuTargets = { gpu_burn: "GPU Burn", dcgm: "NVIDIA DCGM" } as const;
export type GpuTest = keyof typeof gpuTargets;
export type GpuToolChoice = "auto" | "dcgm" | "gpu_burn" | "both";
export const volumes = { data: "应用数据盘", models: "模型下载盘" } as const;
export type Volume = keyof typeof volumes;
export const steps = {
  gpu_burn: "显卡短测", dcgm: "显存与核心", psu: "电源压测",
  cpu: "CPU 计算", memory: "内存读写", health: "硬盘状态", disk: "硬盘读写", board: "主板状态",
} as const;
export type Step = keyof typeof steps;

export const coreFiveStages: readonly Step[] = ["dcgm", "gpu_burn", "memory", "cpu", "psu"];

export const stageTitles: Record<Step, string> = {
  dcgm: "DCGM 显卡诊断",
  gpu_burn: "GPU Burn 压力测试",
  memory: "系统内存校验",
  cpu: "CPU 算力压力",
  psu: "整机电源 / PSU 压测",
  health: "硬盘状态",
  disk: "硬盘读写",
  board: "主板状态",
};
export const labels = {
  passed: "通过", limited: "信息有限", warning: "需复查", failed: "异常", skipped: "未测",
} as const;
export interface DiagnosticItem {
  key: Step;
  status: keyof typeof labels;
  summary: string;
  detail: string;
  metrics: { label: string; value: string }[];
  elapsed_ms: number;
}
export interface DiagnosticTelemetrySnapshot {
  job_id: string;
  scope: string;
  state: string;
  started_at: number;
  finished_at: number;
  elapsed_ms: number;
  platform: string;
  gpu_burn_duration_s?: number;
  gpu_burn_isolated?: boolean;
  prior_model_id?: string | null;
  prior_slot_config?: Record<string, unknown> | null;
  stages?: Record<string, { status?: string; summary?: string; elapsed_ms?: number; metrics?: { label: string; value: string }[] }>;
  gpus?: Record<string, unknown>[];
  psu?: Record<string, unknown>;
  memory?: Record<string, unknown>;
  cpu?: Record<string, unknown>;
  errors?: Record<string, unknown>;
}

export interface DiagnosticReportResult {
  ok: boolean;
  job_id: string;
  model_id: string;
  engine_label: string;
  report_markdown: string;
  local_only: boolean;
  generated_at: number;
  prior_model_id?: string | null;
}

export interface DiagnosticConflictData {
  code?: string;
  detail?: string;
  occupied_mib?: number;
  colliding_pids?: { pid: number; process_name: string; used_mib: number; gpu_uuid: string; cosmic_slot_id?: string | null }[];
  colliding_slots?: { slot_id: string; model_id?: string | null; served_model_id?: string | null; status?: string; gpu_ids?: string }[];
  prior_model_id?: string | null;
}

export interface DiagnosticJob {
  state: "running" | "stopping" | "completed" | "cancelled" | "error";
  id: string;
  scope: Scope | GpuTest;
  gpu_index?: number;
  gpu_indices?: number[];
  gpu_burn_duration_s?: number;
  gpu_burn_isolated?: boolean;
  prior_model_id?: string | null;
  telemetry?: DiagnosticTelemetrySnapshot;
  volume: Volume;
  started_at: number;
  elapsed_ms: number;
  current: Step | null;
  steps: Step[];
  results: DiagnosticItem[];
}
export type DiagnosticSnapshot = { state: "idle" } | DiagnosticJob;

export function isBusy(job: DiagnosticSnapshot) {
  return job.state === "running" || job.state === "stopping";
}
export function runLabel(job: DiagnosticJob) {
  if (job.state === "stopping") return "正在停止，等待当前操作结束";
  if (job.state === "running") return job.current ? "正在检测" + steps[job.current] : "正在检测";
  if (job.state === "error") return "检测意外中断";
  const count = job.results.length;
  if (job.state === "cancelled") return `已停止 · 完成 ${count}/${job.steps.length} 项`;
  if (count !== job.steps.length || !count) return "结果不完整";
  const pass = job.results.filter(r => r.status === "passed").length;
  const warn = job.results.filter(r => r.status === "warning" || r.status === "failed").length;
  return [`${pass} 项通过`, warn ? `${warn} 项需复查` : "", count > pass + warn ?
    `${count - pass - warn} 项未确认` : ""].filter(Boolean).join(" · ");
}
export function description(job: DiagnosticJob) {
  // Some offline machines boot before the real-time clock is synchronized.
  const stamp = new Date(job.started_at * 1000);
  const when = stamp.getFullYear() >= 2020 ? stamp.toLocaleString("zh-CN", { hour12: false }) : "系统时间未同步";
  const gpuTag = job.gpu_indices && job.gpu_indices.length > 0
    ? "GPU " + job.gpu_indices.join(", ")
    : job.gpu_index != null ? "GPU " + job.gpu_index : "";
  return [when,
    ({ ...targets, ...gpuTargets })[job.scope] + "自检", gpuTag, job.steps.includes("disk") ? volumes[job.volume] + "读写" : "",
    !isBusy(job) ? (job.elapsed_ms / 1000).toFixed(2) + " 秒" : ""].filter(Boolean).join(" · ");
}
export function reportText(job: DiagnosticJob) {
  return ["奇点工厂 · 硬件自检", description(job), runLabel(job), ...job.steps.map(key => {
    const r = job.results.find(row => row.key === key);
    if (!r) return steps[key] + "　未完成";
    return [
      `${steps[key]}　${labels[r.status]}　${r.summary}`,
      r.metrics.map(m => m.label + " " + m.value).join("　"), r.detail,
    ].filter(Boolean).join("\n");
  })].join("\n\n");
}
