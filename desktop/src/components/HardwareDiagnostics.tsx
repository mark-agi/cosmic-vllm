import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../lib/api";
import type { AddonItem, GpuInfo } from "../types";
import {
  coreFiveStages, description, isBusy, labels, reportText, runLabel, stageTitles, steps, targets, volumes, gpuTargets,
  type DiagnosticConflictData, type DiagnosticJob, type DiagnosticReportResult, type DiagnosticSnapshot,
  type DiagnosticTelemetrySnapshot, type GpuTest, type GpuToolChoice, type Scope, type Step, type Volume,
} from "../lib/hardwareDiagnostics";
import { IconCheck, IconChevronDown, IconCopy, IconDownload, IconRefresh, IconShield, IconStop, IconAlertTriangle } from "./Icons";
import "./HardwareDiagnostics.css";

const icons: Record<Step | "scan", string> = {
  dcgm: "M2 5h20v12H2z M5 17v3m4-3v3m4-3v3m4-3v3 M5 8h5v6H5z M14 8h5v6h-5z",
  gpu_burn: "M13 2 4 14h7l-1 8L20 9h-8z",
  psu: "M7 2v4m10-4v4M5 6h14v5a7 7 0 0 1-14 0V6zm7 12v4m-3 0h6",
  cpu: "M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3",
  memory: "M2 6h20v10H2z M5 9v4m4-4v4m6-4v4m4-4v4 M5 16v3m4-3v3m6-3v3m4-3v3",
  health: "M3 12h4l3-8 4 16 3-8h4",
  disk: "M3 14l3-9h12l3 9v5H3z M3 14h18M16 16.5h2M6 16.5h.2",
  board: "M3 3h18v18H3z M6 6h7v7H6z M17 6v7 M6 17h7m4 0h.1",
  scan: "M3 8V5q0-2 2-2h3m8 0h3q2 0 2 2v3m0 8v3q0 2-2 2h-3m-8 0H5q-2 0-2-2v-3M3 12h5l2-4 4 8 2-4h5",
};

function SymbolIcon({ name }: { name: Step | "scan" }) {
  return <svg viewBox="0 0 24 24" width={19} height={19} fill="none" stroke="currentColor"
    strokeWidth={1.65} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={icons[name]} /></svg>;
}

function Results({ job }: { job: DiagnosticJob }) {
  const [copy, setCopy] = useState<"ok" | "manual" | null>(null);
  const [open, setOpen] = useState(true);
  const busy = isBusy(job);
  const progress = job.results.length;
  const copyReport = async () => {
    try {
      await navigator.clipboard.writeText(reportText(job));
      setCopy("ok");
    } catch {
      setCopy("manual");
    }
  };
  return <div className="hd-report">
    <div className="hd-run">
      <button type="button" className="hd-summary" aria-expanded={open} onClick={() => setOpen(!open)}>
        <IconChevronDown size={15} /><strong role="status">{runLabel(job)}</strong>
      </button>
      <span className="hd-date">{description(job)}</span>
      {!busy && <button className="hd-text-action" type="button" onClick={copyReport}>
        <IconCopy size={14} />{copy === "ok" ? "已复制" : "复制报告"}</button>}
    </div>
    {copy === "manual" && <textarea autoFocus readOnly aria-label="请手动复制自检报告"
      onFocus={e => e.currentTarget.select()} value={reportText(job)} />}
    {open && <>
      <div className="hd-progress" role="progressbar" aria-label="自检进度" aria-valuenow={progress}
        aria-valuemin={0} aria-valuemax={job.steps.length}>
        {job.steps.map(key => <i key={key} data-state={job.results.find(r => r.key === key)?.status ||
          (job.current === key ? "active" : "waiting")} />)}
      </div>
      {job.steps.map(key => {
        const item = job.results.find(r => r.key === key);
        const active = job.current === key;
        const state = item?.status ?? (active ? "active" : "waiting");
        const tag = item ? labels[item.status] : !busy ? "未完成" : active ? "进行中" : "等待";
        const metrics = item?.metrics ?? [];
        const line = <>
          <span className="hd-part"><SymbolIcon name={key} />{stageTitles[key] || steps[key]}</span>
          <span className="hd-readout">
            {item && !["failed", "warning", "skipped"].includes(item.status) && metrics.length
              ? metrics.map(m => <span key={m.label}>{m.label} <b>{m.value}</b></span>)
              : item?.summary || (active ? "正在读取与压测本机硬件…" : "")}
          </span>
          <span className="hd-right"><span className="hd-badge">{tag}</span>
            {item && <IconChevronDown size={14} />}</span>
        </>;
        return item ? <details className="hd-row" key={key} data-state={state} open={item.status === "failed" || item.status === "warning"}>
          <summary>{line}</summary>
          <div className="hd-detail">
            <strong>{item.summary}</strong>
            {item.status !== "passed" && metrics.length > 0 && <span>{metrics.map(m => m.label + " " + m.value).join("　")}</span>}
            <span>{item.detail}</span>
          </div>
        </details> : <div key={key} className="hd-row hd-pending" data-state={state}>{line}</div>;
      })}
    </>}
  </div>;
}

export function HardwareDiagnostics({
  gpuTest,
  cards = [],
  dismissGpu,
  edition = "linux",
  gpuTools = [],
  addonBusy = false,
  installingAddonId = null,
  onInstallAddon,
  onRepairDcgm,
}: {
  gpuTest?: GpuTest | null;
  cards?: GpuInfo[];
  dismissGpu?: () => void;
  edition?: "windows" | "linux" | "macos";
  gpuTools?: AddonItem[];
  addonBusy?: boolean;
  installingAddonId?: string | null;
  onInstallAddon?: (addon: AddonItem, planId?: string) => void;
  onRepairDcgm?: () => void;
}) {
  const panel = useRef<HTMLElement>(null);
  const available = useMemo(
    () => cards.filter(card => card.compute_available !== false &&
      /^GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(card.gpu_uuid || "")),
    [cards],
  );
  const availKey = available.map(c => c.gpu_uuid).join(",");
  const [selectedUuids, setSelectedUuids] = useState<string[]>([]);
  const [device, setDevice] = useState("");
  const [gpuToolChoice, setGpuToolChoice] = useState<GpuToolChoice>("auto");
  const [psuDuration, setPsuDuration] = useState<number>(35);
  const [gpuBurnDuration, setGpuBurnDuration] = useState<number>(30);
  const [gpuBurnIsolated, setGpuBurnIsolated] = useState<boolean>(false);
  const [isolationConflict, setIsolationConflict] = useState<DiagnosticConflictData | null>(null);
  const [latestSnapshot, setLatestSnapshot] = useState<DiagnosticTelemetrySnapshot | null>(null);
  const [aiReport, setAiReport] = useState<DiagnosticReportResult | null>(null);
  const [aiReportBusy, setAiReportBusy] = useState<boolean>(false);
  const [aiReportError, setAiReportError] = useState<string>("");
  const [modelRequiredInfo, setModelRequiredInfo] = useState<{
    message: string;
    prior_model_id?: string | null;
    reload_available?: boolean;
  } | null>(null);
  const [aiCopy, setAiCopy] = useState<"ok" | "fail" | null>(null);

  useEffect(() => {
    const valid = available.map(c => c.gpu_uuid!).filter(Boolean);
    setSelectedUuids(prev => {
      const kept = prev.filter(u => valid.includes(u));
      return kept.length > 0 ? kept : valid;
    });
  }, [availKey]);

  const selected = available.find(card => card.gpu_uuid === device);
  useEffect(() => {
    setDevice("");
    if (gpuTest) panel.current?.scrollIntoView({ block: "nearest" });
  }, [gpuTest]);

  const [job, setJob] = useState<DiagnosticSnapshot>({ state: "idle" });
  const [action, setAction] = useState<"loading" | "start" | "stop" | null>("loading");
  const [error, setError] = useState("");
  const [scope, setScope] = useState<Scope>("all");
  const [volume, setVolume] = useState<Volume>("data");
  const request = useRef<AbortController | null>(null);
  const timer = useRef<number | undefined>(undefined);
  const busy = isBusy(job);

  const visibleScopes = useMemo(() => {
    const all = Object.keys(targets) as Scope[];
    return edition === "linux" ? all : all.filter(k => k !== "gpu");
  }, [edition]);

  const dcgmAddon = gpuTools.find(a => a.id === "dcgm");
  const burnAddon = gpuTools.find(a => a.id === "gpu_burn");
  const showGpuPicker = !gpuTest && available.length > 0 && (scope === "all" || scope === "gpu" || scope === "psu");
  const showGpuToolbox = !gpuTest && edition === "linux" && gpuTools.length > 0 && (scope === "all" || scope === "gpu" || scope === "psu");

  const toggleGpuUuid = (uuid: string) => {
    setSelectedUuids(prev => (prev.includes(uuid) ? prev.filter(x => x !== uuid) : [...prev, uuid]));
  };

  async function refreshLatestTelemetry() {
    try {
      const snap = await api.diagnosticLatest();
      if (snap?.telemetry?.job_id) {
        setLatestSnapshot(snap.telemetry);
      }
    } catch {
      /* ignore when no persisted telemetry exists yet */
    }
  }

  async function sync(intent: "start" | "stop" | "status" = "status", forceIsolate = false) {
    window.clearTimeout(timer.current);
    request.current?.abort();
    const control = new AbortController();
    request.current = control;
    const timeout = window.setTimeout(() => control.abort(), 8000);
    if (intent !== "status") setAction(intent);
    if (intent === "start") {
      setJob({ state: "idle" });
      setIsolationConflict(null);
      setAiReportError("");
      setModelRequiredInfo(null);
    }
    const clampedBurn = Math.max(5, Math.min(600, Math.round(Number(gpuBurnDuration) || 30)));
    try {
      const snap = intent === "start" && gpuTest && selected?.gpu_uuid
        ? await api.startGpuDiagnostic(gpuTest, selected.gpu_uuid, control.signal, {
            gpu_burn_duration_s: clampedBurn,
            gpu_burn_isolated: gpuBurnIsolated,
            force_isolate: forceIsolate,
          })
        : intent === "start" && !gpuTest
          ? await api.startDiagnostic(scope, volume, control.signal, {
              gpu_uuids: (scope === "all" || scope === "gpu" || scope === "psu") ? selectedUuids : undefined,
              gpu_tool: (scope === "all" || scope === "gpu") ? gpuToolChoice : undefined,
              psu_duration_s: scope === "psu" ? psuDuration : undefined,
              gpu_burn_duration_s: (scope === "all" || scope === "gpu" || scope === "psu") ? clampedBurn : undefined,
              gpu_burn_isolated: (scope === "all" || scope === "gpu" || scope === "psu") ? gpuBurnIsolated : undefined,
              force_isolate: forceIsolate,
            })
        : intent === "stop" && job.state !== "idle" ? await api.stopDiagnostic(job.id, control.signal)
        : await api.diagnosticStatus(control.signal);
      if (request.current !== control) return;
      if (!snap || !["idle", "running", "stopping", "cancelled", "completed", "error"].includes(snap.state)) {
        throw new Error("Invalid response");
      }
      if (intent === "start") dismissGpu?.();
      setJob(snap);
      setError("");
      if (isBusy(snap) && snap.state !== "idle") {
        if (snap.scope !== "dcgm" && snap.scope !== "gpu_burn") setScope(snap.scope);
        setVolume(snap.volume);
        timer.current = window.setTimeout(() => sync(), 450);
      } else if (snap.state === "completed" || snap.state === "cancelled") {
        void refreshLatestTelemetry();
      }
    } catch (reason) {
      if (request.current !== control) return;
      const errObj = reason as { status?: number; code?: string; data?: Record<string, unknown> };
      const status = errObj?.status;
      if (status === 401 || status === 403) setJob({ state: "idle" });
      if (intent === "start" && status === 409 && (errObj?.code === "GPU_ISOLATION_CONFLICT" || errObj?.data?.colliding_pids || errObj?.data?.colliding_slots)) {
        setIsolationConflict((errObj.data || { detail: reason instanceof Error ? reason.message : "检测到 GPU 显存占用冲突" }) as DiagnosticConflictData);
        setError("");
      } else if (intent === "start" && status === 409 && reason instanceof Error && reason.message.includes("显卡清单")) {
        setError("显卡清单已变化。请刷新页面，重新选择显卡。");
      } else if (status === 400 && reason instanceof Error && reason.message) {
        setError(reason.message);
      } else if (status === 409 || (intent === "stop" && status === 404)) {
        setError("正在核对本机任务…");
        timer.current = window.setTimeout(() => sync(), 200);
      } else {
        setError(intent === "start" ? "未确认启动结果，请刷新状态。" :
          intent === "stop" ? "未确认是否停止，请刷新状态。" : "未能读取本机状态，请刷新后重试。");
      }
    } finally {
      window.clearTimeout(timeout);
      if (request.current === control) setAction(null);
    }
  }

  async function handleGenerateAiReport(autoLoadModelId?: string | null) {
    setAiReportBusy(true);
    setAiReportError("");
    setModelRequiredInfo(null);
    setAiCopy(null);
    try {
      const targetJobId = job.state !== "idle" ? job.id : latestSnapshot?.job_id;
      const res = await api.diagnosticReport({
        ...(targetJobId ? { job_id: targetJobId } : {}),
        ...(autoLoadModelId ? { auto_load_model_id: autoLoadModelId } : {}),
      });
      setAiReport(res);
    } catch (reason) {
      const errObj = reason as { status?: number; code?: string; data?: Record<string, unknown> };
      if (errObj?.status === 503 || errObj?.code === "LOCAL_MODEL_REQUIRED") {
        const d = errObj.data || {};
        setModelRequiredInfo({
          message: reason instanceof Error ? reason.message : String(d.message || "未检测到就绪的本地推理模型。"),
          prior_model_id: typeof d.prior_model_id === "string" ? d.prior_model_id : null,
          reload_available: Boolean(d.reload_available ?? d.prior_model_id),
        });
      } else {
        setAiReportError(reason instanceof Error ? reason.message : "生成本地 AI 诊断报告失败。");
      }
    } finally {
      setAiReportBusy(false);
    }
  }

  useEffect(() => {
    void sync();
    void refreshLatestTelemetry();
    return () => {
      window.clearTimeout(timer.current);
      request.current?.abort();
      request.current = null;
    };
  }, []);

  const startDisabled = Boolean(action) || (scope === "gpu" && selectedUuids.length === 0);

  return <section ref={panel} className="glass-card hd" aria-label="硬件自检">
    <div className="hd-toolbar">
      <div className="hd-title"><span><SymbolIcon name="scan" /></span><h2>整机与显卡自检</h2></div>
      {!gpuTest && <div className="hd-modes" aria-label="检测范围" role="group">
        {visibleScopes.map(key => <button type="button" key={key}
          aria-pressed={key === scope} disabled={busy || Boolean(action)}
          onClick={() => { setError(""); setScope(key); }}>{targets[key]}</button>)}
      </div>}
      {error ? <button className="btn" onClick={() => void sync()} type="button">刷新状态</button>
        : busy ? <button className="btn" type="button" onClick={() => void sync("stop")}
          disabled={Boolean(action) || job.state === "stopping"}><IconStop size={14} />
          {job.state === "stopping" || action === "stop" ? "停止中…" : "停止检测"}</button>
        : gpuTest ? <strong>{gpuTargets[gpuTest]} · 单卡测试</strong>
        : <button className="btn btn-primary" type="button" disabled={startDisabled}
          onClick={() => void sync("start")}>{action === "start" ? "启动中…" :
            scope === "all" ? "一键整机自检" : scope === "psu" ? "开始电源压测" : "检测" + targets[scope]}</button>}
    </div>

    <div className="hd-stages-strip" aria-label="五大硬件压测核心阶段">
      {coreFiveStages.map((stageKey, idx) => {
        const resultItem = job.state !== "idle" ? job.results.find(r => r.key === stageKey) : undefined;
        const active = job.state !== "idle" && isBusy(job) && job.current === stageKey;
        const stageState = resultItem?.status ?? (active ? "active" : "waiting");
        return (
          <div key={stageKey} className="hd-stage-pill" data-state={stageState}>
            <span className="hd-stage-idx">0{idx + 1}</span>
            <span>{stageTitles[stageKey]}</span>
          </div>
        );
      })}
    </div>

    {showGpuPicker && (
      <div className="hd-gpu-bar" aria-label="勾选参与检测的显卡">
        <span className="hd-gpu-label">目标显卡（可多选）：</span>
        <div className="hd-gpu-chips">
          {available.map(c => {
            const uuid = c.gpu_uuid!;
            const checked = selectedUuids.includes(uuid);
            const vramGb = Math.round((c.vram_total_mib || 0) / 1024);
            return (
              <label key={uuid} className={`hd-gpu-chip ${checked ? "active" : ""}`}>
                <input type="checkbox" checked={checked} disabled={busy || Boolean(action)}
                  onChange={() => toggleGpuUuid(uuid)} />
                <strong>GPU {c.index}</strong>
                <span>{c.name.replace(/^NVIDIA\s+/i, "")}</span>
                <em>{vramGb}G</em>
              </label>
            );
          })}
          {available.length > 1 && (
            <button type="button" className="hd-chip-btn" disabled={busy || Boolean(action)}
              onClick={() => setSelectedUuids(selectedUuids.length === available.length ? [] : available.map(c => c.gpu_uuid!))}>
              {selectedUuids.length === available.length ? "取消全选" : "全选显卡"}
            </button>
          )}
        </div>
      </div>
    )}

    {showGpuToolbox && (
      <div className="hd-tools-strip" aria-label="显卡检测引擎状态">
        {dcgmAddon && (
          <div className="hd-tool-pill">
            <strong>NVIDIA DCGM（核心+显存）</strong>
            <span className={`tag ${dcgmAddon.installed ? "ok" : ""}`}>
              {dcgmAddon.installed ? <><IconCheck size={11} /> 已安装</> : "未安装"}
            </span>
            {dcgmAddon.installed ? (
              <>
                {onRepairDcgm && (
                  <button type="button" className="btn btn-xs" disabled={addonBusy || busy}
                    onClick={onRepairDcgm}>
                    <IconShield size={12} /> {installingAddonId === "dcgm_repair" ? "修复中…" : "一键修复（服务+持久模式）"}
                  </button>
                )}
                {dcgmAddon.check_plan_id && onInstallAddon && (
                  <button type="button" className="btn btn-xs" disabled={addonBusy || busy}
                    onClick={() => onInstallAddon(dcgmAddon, dcgmAddon.check_plan_id)}>
                    <IconRefresh size={12} /> 检查
                  </button>
                )}
              </>
            ) : dcgmAddon.can_install && dcgmAddon.plan_id && onInstallAddon ? (
              <button type="button" className="btn btn-xs btn-primary" disabled={addonBusy || busy}
                onClick={() => onInstallAddon(dcgmAddon, dcgmAddon.plan_id)}>
                <IconDownload size={12} /> {installingAddonId === "dcgm" ? "安装中…" : "一键安装"}
              </button>
            ) : <span className="hd-tool-note">{dcgmAddon.summary}</span>}
          </div>
        )}
        {burnAddon && (
          <div className="hd-tool-pill">
            <strong>GPU Burn（满载/电源压测）</strong>
            <span className={`tag ${burnAddon.installed ? "ok" : ""}`}>
              {burnAddon.installed ? <><IconCheck size={11} /> 已安装</> : "未安装"}
            </span>
            {burnAddon.installed ? (
              burnAddon.check_plan_id && onInstallAddon && (
                <button type="button" className="btn btn-xs" disabled={addonBusy || busy}
                  onClick={() => onInstallAddon(burnAddon, burnAddon.check_plan_id)}>
                  <IconRefresh size={12} /> 检查
                </button>
              )
            ) : burnAddon.can_install && burnAddon.plan_id && onInstallAddon ? (
              <button type="button" className="btn btn-xs btn-primary" disabled={addonBusy || busy}
                onClick={() => onInstallAddon(burnAddon, burnAddon.plan_id)}>
                <IconDownload size={12} /> {installingAddonId === "gpu_burn" ? "编译安装中…" : burnAddon.action_label || "一键安装"}
              </button>
            ) : <span className="hd-tool-note">{burnAddon.summary}</span>}
          </div>
        )}
      </div>
    )}

    {gpuTest && !busy ? <div className="gpu-run">
      <p>{gpuTest === "gpu_burn"
        ? "持续高负载约 10 秒。矩阵占用约 1.25 GiB，CUDA 另需显存。"
        : "数据中心卡测试显存和核心，可能占用大部分显存。核心负载约 30 秒，诊断限时 120 秒。GeForce 仅做软件预检。"}
        请先暂停该卡上的推理和训练，确认散热正常。</p>
      {!available.length && <span role="status">未识别到可单独定位的显卡，请检查驱动并刷新。</span>}
      <div>
        <select className="select" aria-label="目标显卡" value={selected?.gpu_uuid || ""}
          disabled={!!action} onChange={e => setDevice(e.target.value)}>
          <option value="">选择一张空闲显卡</option>
          {available.map(c => <option key={c.gpu_uuid} value={c.gpu_uuid}>
            GPU {c.index} · {c.name} · {Math.floor((c.vram_free_mib || 0) / 1024)} GiB 可用
          </option>)}
        </select>
        {gpuTest === "gpu_burn" && (
          <label className="hd-inline-ctrl">
            <span>压测时长(秒)</span>
            <input
              type="number"
              min={5}
              max={600}
              value={gpuBurnDuration}
              disabled={!!action}
              onChange={(e) => setGpuBurnDuration(Math.max(5, Math.min(600, Number(e.target.value) || 30)))}
            />
          </label>
        )}
        <label className="hd-inline-check">
          <input
            type="checkbox"
            checked={gpuBurnIsolated}
            disabled={!!action}
            onChange={(e) => setGpuBurnIsolated(e.target.checked)}
          />
          <span>独立隔离压测</span>
        </label>
        <button className="btn" type="button" disabled={!!action} onClick={dismissGpu}>取消</button>
        <button className="btn btn-primary" type="button" disabled={!selected || !!action || !!error}
          onClick={() => void sync("start")}>{action === "start" ? "启动中…" : "确认并开始"}</button>
      </div>
    </div> : <div className="hd-hint">
      {scope === "cpu" && "校验单线程整数与浮点运算。"}
      {scope === "board" && "读取主板固件、传感器告警及 Linux 内存控制器 ECC 硬件错误计数。"}
      {scope === "gpu" && <>
        <label>显卡检测项
          <select aria-label="显卡检测项" value={gpuToolChoice} disabled={busy || Boolean(action)}
            onChange={e => setGpuToolChoice(e.target.value as GpuToolChoice)}>
            <option value="auto">全部已装工具（自动）</option>
            <option value="dcgm">仅 NVIDIA DCGM（显存+核心）</option>
            <option value="gpu_burn">仅 GPU Burn（算力校验）</option>
            <option value="both">DCGM + GPU Burn 全套</option>
          </select>
        </label>
        <span>将逐卡完成显存与核心校验（请先暂停目标卡上的模型推理）。</span>
      </>}
      {(scope === "all" || scope === "gpu" || scope === "psu") && (
        <div className="hd-burn-controls">
          <label className="hd-inline-ctrl">
            <span>GPU Burn 时长 (5–600s)</span>
            <input
              type="number"
              aria-label="GPU Burn 压测时长"
              min={5}
              max={600}
              value={gpuBurnDuration}
              disabled={busy || Boolean(action)}
              onChange={e => setGpuBurnDuration(Math.max(5, Math.min(600, Number(e.target.value) || 30)))}
            />
          </label>
          {[10, 30, 60, 180].map((sec) => (
            <button
              key={sec}
              type="button"
              className={`hd-chip-btn ${gpuBurnDuration === sec ? "active" : ""}`}
              disabled={busy || Boolean(action)}
              onClick={() => setGpuBurnDuration(sec)}
            >
              {sec}s
            </button>
          ))}
          <label className="hd-inline-check" title="开启后先校验无冲突显存占用，或确认自动卸载运行中的本地模型再独占压测">
            <input
              type="checkbox"
              checked={gpuBurnIsolated}
              disabled={busy || Boolean(action)}
              onChange={e => setGpuBurnIsolated(e.target.checked)}
            />
            <span>独立隔离 GPU Burn（独占显存校验）</span>
          </label>
        </div>
      )}
      {scope === "psu" && <>
        <label>压测时长
          <select aria-label="压测时长" value={psuDuration} disabled={busy || Boolean(action)}
            onChange={e => setPsuDuration(Number(e.target.value))}>
            <option value={35}>快速出货检测（35 秒）</option>
            <option value={60}>标准烤机脉冲（60 秒）</option>
            <option value={120}>深度稳定压测（120 秒）</option>
          </select>
        </label>
        <span>同步满载所选显卡 + 多核 CPU，执行持续峰值与瞬态功耗脉冲，实时监控 +12V/+5V 压降、供电降频、温度和 ECC（核心≥82°C/显存≥88°C/+12V&lt;11.4V 自动熔断）。</span>
      </>}
      {(scope === "all" || scope === "memory") && <span>内存抽测最多 64 MiB</span>}
      {(scope === "all" || scope === "disk") && <>
        <label>读写位置<select aria-label="读写位置" value={volume} disabled={busy || Boolean(action)}
          onChange={e => setVolume(e.target.value as Volume)}>
          {Object.entries(volumes).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
        </select></label>
        <span>使用 32 MiB 临时文件，结束后自动清理</span>
      </>}
      {scope === "all" && edition === "linux" && available.length > 0 && (
        <span>已勾选 {selectedUuids.length}/{available.length} 张显卡随整机一同检测</span>
      )}
    </div>}
    {isolationConflict && (
      <div className="hd-conflict-box" role="alert">
        <div className="hd-conflict-head">
          <IconAlertTriangle size={16} />
          <strong>检测到显存或运行中模型冲突（需要隔离确认）</strong>
        </div>
        <p>{isolationConflict.detail || "独立隔离压测需要独占显卡显存，当前仍有活跃推理槽位或高显存进程正在运行。"}</p>
        <div className="hd-conflict-meta">
          {Boolean(isolationConflict.colliding_slots?.length) && (
            <span>运行中模型槽位: {isolationConflict.colliding_slots!.map((s) => `${s.served_model_id || s.model_id || s.slot_id}`).join("、")}</span>
          )}
          {Boolean(isolationConflict.colliding_pids?.length) && (
            <span>占用显存进程: {isolationConflict.colliding_pids!.map((p) => `PID ${p.pid}${p.process_name ? `(${p.process_name})` : ""} ${p.used_mib}MiB`).join("、")}</span>
          )}
          {typeof isolationConflict.occupied_mib === "number" && (
            <span>已占用显存: {isolationConflict.occupied_mib} MiB</span>
          )}
        </div>
        <div className="hd-conflict-actions">
          <button
            type="button"
            className="btn btn-primary btn-sm"
            disabled={Boolean(action)}
            onClick={() => void sync("start", true)}
          >
            卸载模型并强制隔离压测
          </button>
          <button type="button" className="btn btn-sm" onClick={() => setIsolationConflict(null)}>
            取消
          </button>
        </div>
      </div>
    )}
    {error && <div className="hd-error" role="alert">{error}</div>}
    {job.state !== "idle" && !error && (!gpuTest || busy) && <Results key={job.id} job={job} />}

    <div className="hd-ai-panel">
      <div className="hd-ai-header">
        <div className="hd-ai-title-wrap">
          <strong>本地 AI 诊断报告</strong>
          <span className="hd-local-badge">仅本地推理引擎生成 · 零外部云端调用</span>
        </div>
        <div className="hd-ai-actions">
          {aiReport?.report_markdown && (
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                navigator.clipboard
                  .writeText(aiReport.report_markdown)
                  .then(() => setAiCopy("ok"))
                  .catch(() => setAiCopy("fail"));
              }}
            >
              <IconCopy size={13} /> {aiCopy === "ok" ? "已复制" : "复制 AI 报告"}
            </button>
          )}
          <button
            type="button"
            className="btn btn-primary btn-sm"
            disabled={aiReportBusy || busy}
            onClick={() => void handleGenerateAiReport()}
          >
            <IconRefresh size={13} />
            {aiReportBusy ? "本地模型生成中…" : "生成本地 AI 诊断报告"}
          </button>
        </div>
      </div>

      {!aiReport && !modelRequiredInfo && !aiReportError && (
        <p className="hd-ai-hint">
          {latestSnapshot?.job_id
            ? `已记录最近一次脱敏压测遥测（任务 ${latestSnapshot.job_id.slice(0, 8)}），可直接点击「生成本地 AI 诊断报告」进行离线深度分析。`
            : "完成一次硬件自检或 GPU Burn 后，系统会保留脱敏硬件遥测，点击即可由本地推理引擎生成诊断建议。"}
        </p>
      )}

      {modelRequiredInfo && (
        <div className="hd-model-required" role="status">
          <p>
            {modelRequiredInfo.message}
            {modelRequiredInfo.prior_model_id && `（检测到压测前已加载模型：${modelRequiredInfo.prior_model_id}）`}
          </p>
          {modelRequiredInfo.prior_model_id && (
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={aiReportBusy}
              onClick={() => void handleGenerateAiReport(modelRequiredInfo.prior_model_id)}
            >
              重新加载本地模型并生成 AI 报告
            </button>
          )}
        </div>
      )}

      {aiReportError && <div className="hd-error" role="alert">{aiReportError}</div>}

      {aiReport && (
        <div className="hd-ai-output">
          <div className="hd-ai-meta">
            <span>本地模型: <b>{aiReport.model_id}</b></span>
            {aiReport.engine_label && <span>推理引擎: <code>{aiReport.engine_label}</code></span>}
            {typeof aiReport.generated_at === "number" && (
              <span>生成时间: <b>{new Date(aiReport.generated_at * 1000).toLocaleTimeString("zh-CN", { hour12: false })}</b></span>
            )}
            <span>隐私模式: {aiReport.local_only ? "完全离线" : "本地"}</span>
          </div>
          <pre className="hd-ai-markdown">{aiReport.report_markdown}</pre>
        </div>
      )}
    </div>
  </section>;
}
