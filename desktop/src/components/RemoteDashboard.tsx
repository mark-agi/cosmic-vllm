import { ClockStatus } from "./ClockStatus";
import React, { useCallback, useEffect, useRef, useState } from "react";
import { api, formatRunMode } from "../lib/api";
import type { DashboardSummary, RemoteSlot } from "../lib/remoteDashboard";
import { remainingLabel } from "../lib/loadTiming";
import { CosmicLogo, IconCheck, IconLock, IconRefresh } from "./Icons";
import { PresetPicker } from "./PresetPicker";
import { RemoteChat } from "./RemoteChat";
import "./RemoteDashboard.css";

const clamp = (n?: number | null) => Math.min(100, Math.max(0, n ?? 0));
const pct = (n?: number | null) => n != null && Number.isFinite(n) ? Math.round(clamp(n)) + "%" : "—";
const gib = (n?: number | null) => n != null && Number.isFinite(n) ? (n / 1024).toFixed(1) : "—";
const errText = (e: unknown) => e instanceof Error ? e.message : "主机未响应。";
function Meter({ label, value, status }: { label: string; value?: number | null; status?: string }) {
  return <div className="rd-meter">
    <div><span>{label}</span><b>{status ?? pct(value)}</b></div>
    <div aria-hidden="true"><i style={{ width: pct(value ?? 0) }} /></div>
  </div>;
}
export function RemoteDashboard({ onExpired }: { onExpired: () => void }) {
  const [data, setData] = useState<DashboardSummary>();
  const [unreachable, setUnreachable] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [confirm, setConfirm] = useState("");
  const [current, setCurrent] = useState("");
  const [updated, setUpdated] = useState("");
  const pending = useRef<AbortController | null>(null);
  const action = useRef(false);
  const userActivity = useRef(false);
  const alive = useRef(true);
  const refresh = useCallback(async (interactive = false) => {
    if (!interactive && pending.current) return;
    pending.current?.abort();
    const request = new AbortController();
    pending.current = request;
    const timeout = window.setTimeout(() => request.abort(), 12000);
    try {
      const next = await api.dashboardSummary(request.signal, interactive || userActivity.current);
      if (next.schema !== 1 || !Array.isArray(next.runtime?.slots)) throw new Error("不兼容的控制台版本");
      if (!alive.current || request !== pending.current) return;
      userActivity.current = false;
      setUnreachable(false);
      setData(next);
      setUpdated(new Date().toLocaleTimeString("zh-CN", { hour12: false }));
    } catch {
      if (alive.current && request === pending.current) setUnreachable(true);
    } finally {
      window.clearTimeout(timeout);
      if (request === pending.current) pending.current = null;
    }
  }, []);
  useEffect(() => {
    alive.current = true;
    const mark = () => { userActivity.current = true; };
    const visible = () => { if (!document.hidden) void refresh(); };
    void refresh();
    const handle = window.setInterval(visible, 3500);
    document.addEventListener("visibilitychange", visible);
    window.addEventListener("pointerdown", mark);
    window.addEventListener("keydown", mark);
    return () => {
      alive.current = false;
      window.clearInterval(handle);
      pending.current?.abort();
      pending.current = null;
      document.removeEventListener("visibilitychange", visible);
      window.removeEventListener("pointerdown", mark);
      window.removeEventListener("keydown", mark);
    };
  }, [refresh]);

  const run = async (fn: () => Promise<unknown>) => {
    if (action.current) return;
    action.current = true;
    setBusy(true);
    setError("");
    try {
      await fn();
      setConfirm("");
      if (alive.current) await refresh(true);
    } catch (e) {
      setError(errText(e));
    } finally {
      action.current = false;
      setBusy(false);
    }
  };
  const lock = () => run(async () => {
    await api.accountRemoteLock();
    alive.current = false;
    setData(undefined);
    onExpired();
  });
  const host = data?.host;
  const services = data?.runtime.slots ?? [];
  const slot = services.find(s => s.slot_id === current) ?? services.find(s => s.is_primary) ?? services[0];
  const waiting = slot?.status === "loading";
  const label = (s: RemoteSlot) => s.model?.name || s.served_model_id || "本地模型";
  const valid = !!data && !unreachable;
  const ram = host?.ram;
  const times = data?.runtime.in_flight ?? 0;
  return <main className="rd-screen">
    <div className="rd-wrap">
      <header className="rd-brand">
        <CosmicLogo size={33} /><b>奇点工厂</b><span>远程控制台</span>
        <button type="button" onClick={lock} disabled={busy}><IconLock size={15} />锁定</button>
      </header>
      <div className="rd-title">
        <div><h1>{host?.name || (unreachable ? "主机未响应" : "正在连接…")}</h1>
          {host && <div className="rd-meta">
            <span className={valid ? "ok" : ""}>{valid ? "在线" : "已断开"}</span>
            {host.platform} · {host.arch} · {updated} 更新
          </div>}
        </div>
        <button onClick={() => void refresh(true)} aria-label="刷新主机状态" type="button"><IconRefresh size={16} /></button>
      </div>
      {unreachable && <p className="rd-error" role="alert">暂时无法连接主机。{data && "显示的是上次读数。"}请检查主机或网络后刷新。</p>}
      {error && <p className="rd-error" role="alert">{error}</p>}
      {host && data && <div className="rd-layout">
        <section className="rd-model">
          <div className="rd-heading"><h2>推理服务</h2><small>{data.runtime.ready_count} 个就绪 · {times} 个请求</small></div>
          {services.length > 1 && <nav className="rd-tabs" aria-label="运行中的模型">
            {services.map(s => <button key={s.slot_id} type="button" aria-pressed={slot?.slot_id === s.slot_id}
              onClick={() => {setConfirm(""); setCurrent(s.slot_id);}}>{s.is_primary && <IconCheck size={12}/>}{label(s)}</button>)}
          </nav>}
          {!slot && valid && <div className="rd-pick">
            <h3>选择启动档位</h3>
            <PresetPicker runtime={null} onStarted={() => void refresh(true)} />
          </div>}
          {slot && <>
            <div className="rd-selected">
              <span>{formatRunMode(slot.mode)}{slot.is_primary && " · 默认模型"}</span>
              <h3>{label(slot)}</h3>
              <div>{slot.context_length ? slot.context_length.toLocaleString() + " 上下文" : ""}
                {slot.gpu_ids && <span> · GPU {slot.gpu_ids}</span>}</div>
            </div>
            {waiting && <div role="status" className="rd-starting">
              <Meter label={remainingLabel(slot)} value={slot.load_progress_pct} />
            </div>}
            {slot.status === "error" && <p role="alert" className="rd-error">{slot.error || "模型启动失败。"}</p>}
            {slot.status === "ready" && valid && <RemoteChat key={slot.slot_id} slot={slot} />}
            <div className="rd-model-actions">
              {!slot.is_primary && slot.status === "ready" && <button disabled={busy || !valid}
                type="button" onClick={() => run(() => api.setPrimarySlot(slot.slot_id))}>设为默认</button>}
              {confirm === slot.slot_id ? <>
                <span>停止这个模型并释放内存？</span>
                <button type="button" onClick={() => setConfirm("")}>取消</button>
                <button type="button" className="danger" disabled={busy || !valid || times > 0}
                  onClick={() => run(() => api.ejectModel(slot.slot_id))}>确认卸载</button>
              </> : <button type="button" disabled={busy || !valid || times > 0}
                onClick={() => setConfirm(slot.slot_id)}>{waiting ? "停止加载" : "卸载模型"}</button>}
            </div>
          </>}
        </section>
        <aside className="rd-hardware">
          <div className="rd-heading"><h2>主机资源</h2><small>{host.gpus.length} 张可用显卡</small></div>
          <Meter label="CPU" value={host.cpu_used_pct} />
          <Meter label="内存" value={ram?.used_pct} status={ram?.total_gib && ram.available_gib != null
            ? `${(ram.total_gib - ram.available_gib).toFixed(1)} / ${ram.total_gib.toFixed(1)} GiB` : undefined} />
          {(host.degraded || !host.gpu_inventory_complete) && <p role="status" className="rd-error">
            {host.unavailable.length ? "未就绪 · " + host.unavailable.map(g => g.name).join("、") : "显卡信息不完整，请在主机检查驱动。"}
          </p>}
          {host.gpus.map(g => <div className="rd-card" key={g.index}>
            <div className="rd-card-title"><small>GPU {g.index}</small><strong>{g.name}</strong></div>
            <Meter label={g.unified_memory ? "统一内存" : "显存"} value={g.vram_total_mib ? 100*g.vram_used_mib/g.vram_total_mib : null}
              status={`${gib(g.vram_used_mib)} / ${gib(g.vram_total_mib)} GiB`} />
            <div className="rd-stats">
              <div>负载<b>{pct(g.utilization_pct)}</b></div>
              <div>温度<b>{g.temperature_c > 0 ? Math.round(g.temperature_c) + "°C" : "—"}</b></div>
              <div>功耗<b>{g.power_draw_w > 0 ? Math.round(g.power_draw_w) + " W" : "—"}</b></div>
            </div>
            <ClockStatus gpu={g} />
          </div>)}
          {host.driver && <small className="rd-driver">驱动 {host.driver}</small>}
        </aside>
      </div>}
    </div>
  </main>;
}
