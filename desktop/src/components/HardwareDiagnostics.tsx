import { useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import type { GpuInfo } from "../types";
import {
  description, isBusy, labels, reportText, runLabel, steps, targets, volumes, gpuTargets, type GpuTest,
  type DiagnosticJob, type DiagnosticSnapshot, type Scope, type Step, type Volume,
} from "../lib/hardwareDiagnostics";
import { IconChevronDown, IconCopy, IconStop } from "./Icons";
import "./HardwareDiagnostics.css";

const icons = {
  dcgm: "M2 5h20v12H2z M5 17v3m4-3v3m4-3v3m4-3v3 M5 8h5v6H5z M14 8h5v6h-5z",
  gpu_burn: "M13 2 4 14h7l-1 8L20 9h-8z",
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
          <span className="hd-part"><SymbolIcon name={key} />{steps[key]}</span>
          <span className="hd-readout">
            {item && !["failed", "warning", "skipped"].includes(item.status) && metrics.length
              ? metrics.map(m => <span key={m.label}>{m.label} <b>{m.value}</b></span>)
              : item?.summary || (active ? "正在读取本机数据…" : "")}
          </span>
          <span className="hd-right"><span className="hd-badge">{tag}</span>
            {item && <IconChevronDown size={14} />}</span>
        </>;
        return item ? <details className="hd-row" key={key} data-state={state}>
          <summary>{line}</summary>
          <div className="hd-detail">
            <strong>{item.summary}</strong>
            {item.status !== "passed" && <span>{metrics.map(m => m.label + " " + m.value).join("　")}</span>}
            <span>{item.detail}</span>
          </div>
        </details> : <div key={key} className="hd-row hd-pending" data-state={state}>{line}</div>;
      })}
    </>}
  </div>;
}

export function HardwareDiagnostics({ gpuTest, cards = [], dismissGpu }: {
  gpuTest?: GpuTest | null; cards?: GpuInfo[]; dismissGpu?: () => void;
}) {
  const panel = useRef<HTMLElement>(null);
  const [device, setDevice] = useState("");
  const available = cards.filter(card => card.compute_available !== false &&
    /^GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(card.gpu_uuid || ""));
  const selected = available.find(card => card.gpu_uuid === device);
  useEffect(() => {
    setDevice("");
    if (gpuTest) panel.current?.scrollIntoView({block: "nearest"});
  }, [gpuTest]);
  const [job, setJob] = useState<DiagnosticSnapshot>({state: "idle"});
  const [action, setAction] = useState<"loading" | "start" | "stop" | null>("loading");
  const [error, setError] = useState("");
  const [scope, setScope] = useState<Scope>("all");
  const [volume, setVolume] = useState<Volume>("data");
  const request = useRef<AbortController | null>(null);
  const timer = useRef<number | undefined>(undefined);
  const busy = isBusy(job);

  async function sync(intent: "start" | "stop" | "status" = "status") {
    window.clearTimeout(timer.current);
    request.current?.abort();
    const control = new AbortController();
    request.current = control;
    const timeout = window.setTimeout(() => control.abort(), 8000);
    if (intent !== "status") setAction(intent);
    // Do not present the previous success as the result of an unconfirmed launch.
    if (intent === "start") setJob({ state: "idle" });
    try {
      const snap = intent === "start" && gpuTest && selected?.gpu_uuid
        ? await api.startGpuDiagnostic(gpuTest, selected.gpu_uuid, control.signal)
        : intent === "start" && !gpuTest ? await api.startDiagnostic(scope, volume, control.signal)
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
        timer.current = window.setTimeout(() => sync(), 350);
      }
    } catch (reason) {
      if (request.current !== control) return;
      // A dropped POST may have already started the test. Refresh status only.
      const status = (reason as {status?: number})?.status;
      if (status === 401 || status === 403) setJob({state: "idle"});
      if (intent === "start" && gpuTest && status === 409 && reason instanceof Error && reason.message.includes("显卡清单")) {
        setError("显卡清单已变化。请刷新页面，重新选择显卡。");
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
  useEffect(() => {
    void sync();
    return () => {
      window.clearTimeout(timer.current);
      request.current?.abort();
      request.current = null;
    };
  }, []);

  return <section ref={panel} className="glass-card hd" aria-label="硬件自检">
    <div className="hd-toolbar">
      <div className="hd-title"><span><SymbolIcon name="scan" /></span><h2>硬件自检</h2></div>
      {!gpuTest && <div className="hd-modes" aria-label="检测范围" role="group">
        {(Object.keys(targets) as Scope[]).map(key => <button type="button" key={key}
          aria-pressed={key === scope} disabled={busy || Boolean(action)}
          onClick={() => setScope(key)}>{targets[key]}</button>)}
      </div>}
      {error ? <button className="btn" onClick={() => void sync()} type="button">刷新状态</button>
        : busy ? <button className="btn" type="button" onClick={() => void sync("stop")}
          disabled={Boolean(action) || job.state === "stopping"}><IconStop size={14} />
          {job.state === "stopping" || action === "stop" ? "停止中…" : "停止检测"}</button>
        : gpuTest ? <strong>{gpuTargets[gpuTest]} · 单卡测试</strong>
        : <button className="btn btn-primary" type="button" disabled={Boolean(action)}
          onClick={() => void sync("start")}>{action === "start" ? "启动中…" :
            scope === "all" ? "一键自检" : "检测" + targets[scope]}</button>}
    </div>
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
        <button className="btn" type="button" disabled={!!action} onClick={dismissGpu}>取消</button>
        <button className="btn btn-primary" type="button" disabled={!selected || !!action || !!error}
          onClick={() => void sync("start")}>{action === "start" ? "启动中…" : "确认并开始"}</button>
      </div>
    </div> : <div className="hd-hint">
      {scope === "cpu" && "校验单线程整数与浮点运算。"}
      {scope === "board" && "只读取主板状态、固件信息和可用的传感器信号。"}
      {(scope === "all" || scope === "memory") && <span>内存抽测最多 64 MiB</span>}
      {(scope === "all" || scope === "disk") && <>
        <label>读写位置<select aria-label="读写位置" value={volume} disabled={busy || Boolean(action)}
          onChange={e => setVolume(e.target.value as Volume)}>
          {Object.entries(volumes).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
        </select></label>
        <span>使用 32 MiB 临时文件，结束后自动清理</span>
      </>}
    </div>}
    {error && <div className="hd-error" role="alert">{error}</div>}
    {job.state !== "idle" && !error && (!gpuTest || busy) && <Results key={job.id} job={job} />}
  </section>;
}
