import { useEffect, useRef, useState } from "react";
import type { AppEdition, EngineInfo, EngineInstallState } from "../types";
import { api } from "../lib/api";
import { IconBolt, IconCheck, IconDownload, IconRefresh, IconSliders, IconSparkle } from "./Icons";
import "./InferenceTiers.css";

const modes = [
  { id: "cosmic_turbo", name: "速度模式", Icon: IconBolt, hint: "Cosmic 极速引擎 · 优先提升连续生成速度" },
  { id: "cosmic_compress", name: "适中模式", Icon: IconSliders, hint: "Cosmic 均衡引擎 · 兼顾响应速度和模型规模" },
  { id: "cosmic_universe", name: "压缩模式", Icon: IconSparkle, hint: "Cosmic 压缩引擎 · 节省显存，容纳更大的模型" },
];

type State = EngineInstallState & { started_at?: number };
type Job = { state: State; since: number; pending?: boolean; missing?: number };
type Jobs = Record<string, Job>;

function sharedKey(edition: AppEdition, id: string) {
  if (edition === "macos") return "cosmic_turbo";
  return id === "cosmic_universe" ? "cosmic_compress" : id;
}

function latest(edition: AppEdition, key: string, states: State[]) {
  return states.filter(s => s.status !== "idle" && modes.some(m => m.id === s.engine_id) &&
      sharedKey(edition, s.engine_id) === key)
    .sort((a, b) => (b.updated_at ?? 0) - (a.updated_at ?? 0) ||
      Number(b.status === "installing") - Number(a.status === "installing") || b.progress - a.progress)[0];
}

function elapsed(start: number, now: number) {
  const seconds = Math.max(0, Math.floor(now / 1000 - start));
  return seconds < 60 ? seconds + " 秒" : Math.floor(seconds / 60) + " 分 " + (seconds % 60) + " 秒";
}

// A dropped status request must not strand every other install on this screen.
function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
  let timer: number;
  return Promise.race([promise, new Promise<never>((_, reject) => {
    timer = window.setTimeout(() => reject(new Error("等待本机服务超时")), ms);
  })]).finally(() => window.clearTimeout(timer));
}

function useInstallJobs(edition: AppEdition, engines: EngineInfo[], onRefresh: () => void) {
  const [jobs, setJobs] = useState<Jobs>({});
  const live = useRef<Jobs>({});
  const mounted = useRef(false);
  const refresh = useRef(onRefresh);
  refresh.current = onRefresh;
  const [delayed, setDelayed] = useState(false);
  const [now, setNow] = useState(Date.now);
  const put = (key: string, job: Job) => {
    live.current = { ...live.current, [key]: job };
    setJobs(live.current);
  };
  const busy = Object.values(jobs).some(j => j.state.status === "installing");
  useEffect(() => {
    mounted.current = true;
    let cancelled = false;
    // The parent inventory can predate an install that started on an earlier visit.
    void withTimeout(api.enginesInstallStatus(), 8000).then(({ tasks }) => {
      if (cancelled || !tasks) return;
      for (const key of new Set(modes.map(m => sharedKey(edition, m.id)))) {
        const state = latest(edition, key, Object.values(tasks));
        if (!live.current[key] && state?.status === "installing") {
          put(key, { state, since: state.started_at || Date.now() / 1000 });
        }
      }
    }).catch(() => { /* The engine inventory also carries active jobs. */ });
    return () => { mounted.current = false; cancelled = true; };
  }, [edition]);

  // Restore active jobs after switching tabs. Do not replay old completed installations.
  useEffect(() => {
    const states = engines.flatMap(e => e.install_state ? [e.install_state] : []);
    for (const key of new Set(modes.map(m => sharedKey(edition, m.id)))) {
      const s = latest(edition, key, states);
      const old = live.current[key];
      if (!s || s.status === "completed" || old?.pending || old?.state.status === "installing") continue;
      if (old && (!s.updated_at || s.updated_at <= (old.state.updated_at || 0))) continue;
      put(key, { state: s, since: s.started_at || Date.now() / 1000 });
    }
  }, [edition, engines]);

  useEffect(() => {
    if (!busy) return;
    let stopped = false;
    let timer: number;
    const tick = window.setInterval(() => setNow(Date.now()), 1000);
    const poll = async () => {
      const snapshot = Object.entries(live.current).filter(([, j]) => !j.pending && j.state.status === "installing");
      let finished = false;
      try {
        if (snapshot.length) {
          const { tasks } = await withTimeout(api.enginesInstallStatus(), 8000);
          if (stopped) return;
          if (!tasks) throw new Error("安装状态暂不可用");
          setDelayed(false);
          for (const [key, job] of snapshot) {
            if (live.current[key] !== job) continue;
            const s = latest(edition, key, Object.values(tasks));
            if (!s) {
              const missing = (job.missing || 0) + 1;
              if (missing < 5) {
                put(key, { ...job, missing });
                continue;
              }
              put(key, { ...job, state: { ...job.state, status: "failed", message: "本机没有返回安装任务，请刷新后重试。" } });
              finished = true;
              continue;
            }
            if (s.updated_at && job.state.updated_at && s.updated_at < job.state.updated_at) continue;
            put(key, { state: s, since: s.started_at || job.since });
            if (s.status !== "installing") finished = true;
          }
        }
      } catch {
        if (!stopped) setDelayed(true);
      }
      if (stopped) return;
      if (finished) refresh.current();
      timer = window.setTimeout(poll, 900);
    };
    timer = window.setTimeout(poll, 350);
    return () => { stopped = true; window.clearInterval(tick); window.clearTimeout(timer); };
  }, [busy, edition]);

  const start = async (id: string) => {
    const key = sharedKey(edition, id);
    if (live.current[key]?.state.status === "installing") return;
    const state: State = { engine_id: id, status: "installing", progress: 0, message: "正在启动安装…", logs: [] };
    const since = Date.now() / 1000;
    setNow(Date.now());
    setDelayed(false);
    put(key, { state, since, pending: true });
    try {
      const result = await withTimeout(api.enginesInstall(id), 30000);
      if (!mounted.current) return;
      if (!result.ok) throw new Error(result.message || result.state?.message || "安装未启动，请重试。");
      const next: State = result.state ?? { ...state, message: "正在读取安装进度…" };
      put(key, { state: next, since: next.started_at || since });
      if (next.status !== "installing") refresh.current();
    } catch (error) {
      if (!mounted.current) return;
      put(key, { state: { ...state, status: "failed", message: error instanceof Error ? error.message : "安装未启动，请重试。",
        updated_at: Date.now() / 1000 }, since });
      refresh.current();
    }
  };
  return { jobs, start, now, delayed: delayed && busy };
}

interface Props { edition: AppEdition; engines: EngineInfo[]; onRefresh: () => void }

export function InferenceTiers({ edition, engines, onRefresh }: Props) {
  const { jobs, start, now, delayed } = useInstallJobs(edition, engines, onRefresh);
  const [details, setDetails] = useState("");
  const recommended = edition === "windows" ? "cosmic_compress" : "cosmic_turbo";
  const independent = engines.some(e => e.id === "cosmic_universe" && e.available && e.status_label?.includes("巨模专核"));
  const note = edition === "macos" ? "三档共用 Apple 引擎，安装一次即可" :
    independent ? "" : "适中与压缩模式共用基础组件，按需自动补齐";
  if (!engines.some(e => modes.some(mode => mode.id === e.id))) return null;
  return (
    <section className="tier-install" aria-label="推理模式">
      <div className="section-heading">
        <h2 className="section-title">推理模式</h2>
        <span className="tier-note">{note}</span>
      </div>
      {delayed && <p role="status" className="tier-warning">进度更新延迟，正在自动重连。请勿重复安装。</p>}
      <div className="glass-card tier-deck">
        {modes.map(({ id, name, hint, Icon }) => {
          const engine = engines.find(e => e.id === id);
          if (!engine) return null;
          const job = independent && id === "cosmic_universe" && !engine.update?.update_available
            ? undefined : jobs[sharedKey(edition, id)];
          const state = job?.state;
          const installing = state?.status === "installing";
          const failed = state?.status === "failed";
          const completed = state?.status === "completed";
          const update = engine.update?.update_available;
          const unavailable = edition === "windows" && id === "cosmic_turbo" && !engine.available;
          const ready = completed || (engine.available && !update && !failed && !installing);
          const percent = Math.max(0, Math.min(100, Math.round(state?.progress || 0)));
          const primary = id === recommended;
          const sinceChange = state?.updated_at || job?.since || 0;
          const stalled = installing && !delayed && now / 1000 - sinceChange >= 45;
          const explanation = unavailable ? "Windows 暂无原生速度模式安装包，请选中适中模式。" :
            engine.status_label?.includes("nvcc") ? engine.status_label :
            update && engine.update?.target_version ? "可更新至 " + engine.update.target_version : hint;
          const label = failed ? "重试" : update ? "更新" : "安装";
          return (
            <article key={id} className="tier-panel" aria-label={name} aria-busy={installing}>
              <div className="tier-title">
                <Icon size={19} /><h3>{name}</h3>
                {primary && !ready && !installing && !failed && <span className="tier-rec">推荐</span>}
              </div>
              <p className="tier-text">{explanation}</p>
              {installing && (
                <div className="tier-stage" role="status">
                  <div className="progress-track" role="progressbar" aria-label={name + "安装进度"}
                    aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent}>
                    <div className="progress-fill" style={{ width: percent + "%" }} />
                  </div>
                  <p>{state.message || "等待组件响应…"}</p>
                  {stalled && <p className="tier-warning">此步骤已持续 {elapsed(sinceChange, now)}，正在查询本机状态。</p>}
                  {details === id && <p>{state.updated_at
                    ? "上次更新 " + new Date(state.updated_at * 1000).toLocaleTimeString("zh-CN", { hour12: false })
                    : "等待本机确认任务"} · 可切换页面</p>}
                </div>
              )}
              {failed && !unavailable && <p role="alert" className="tier-error">{state.message || "请检查网络后重试。"}</p>}
              <div className="tier-bottom">
                {installing && job ? (
                  <button type="button" className="tier-progress-action" aria-expanded={details === id}
                    aria-label={name + "安装详情"} onClick={() => setDetails(d => d === id ? "" : id)}>
                    <strong>{percent}%</strong>
                    <span>已用 {elapsed(job.since, now)}</span>
                    <span>{details === id ? "收起" : "详情"}</span>
                  </button>
                ) : unavailable ? <span className="tier-unavailable">需手动配置</span> :
                  ready ? <span className="tier-done"><IconCheck size={15} />{completed ? "安装完成 · 100%" : "已就绪"}</span> :
                  engine.installable || update || failed ? (
                    <button className={"btn btn-sm" + (primary ? " btn-primary" : "")} type="button"
                      aria-label={label + name} onClick={() => void start(id)}>
                      {failed ? <IconRefresh size={14} /> : <IconDownload size={14} />}{label}
                    </button>
                  ) : <span className="tier-unavailable">{engine.status_label || "当前环境暂不支持"}</span>}
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
