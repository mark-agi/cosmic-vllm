import React, { useEffect, useMemo, useRef, useState } from "react";
import type { PerformanceModeId, QuickChoice, RuntimeStatus } from "../types";
import { api } from "../lib/api";
import { IconBolt, IconCpu, IconPlay, IconRefresh, IconSparkle } from "./Icons";
import "./PresetPicker.css";

const modes = [
  ["max_speed", "速度", IconBolt],
  ["balanced", "适中", IconCpu],
  ["memory_tier", "压缩", IconSparkle],
] as const;

interface Props {
  runtime: RuntimeStatus | null;
  onStarted: (status: RuntimeStatus, mode: PerformanceModeId) => void;
  onManual?: () => void;
  onDiscover?: () => void;
}

/** A choice always belongs to a server-rendered model + physical card snapshot.
 * Opening or switching the selector does not download or launch anything. */
export function PresetPicker({ runtime, onStarted, onManual, onDiscover }: Props) {
  const [hint, setHint] = useState("");
  const [recheck, setRecheck] = useState(false);
  const [list, setList] = useState<QuickChoice[]>([]);
  const [tier, setTier] = useState<PerformanceModeId>("balanced");
  const [staleNotice, setStaleNotice] = useState(false);
  const [revision, setRevision] = useState(0);
  const [checking, setChecking] = useState(true);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const gate = useRef(false);
  const [failed, setFailed] = useState("");
  const [confirm, setConfirm] = useState("");
  const choice = list.find(p => p.mode === tier && !p.compatibility);
  const fallback = useMemo(() => list.find(p => p.mode === tier && p.compatibility
    && p.model_id === choice?.model_id), [list, tier, choice]);
  const failedCurrent = !!choice && (failed === choice.choice_id || (runtime?.status === "error"
    && runtime.model?.id === choice.model_id && runtime.mode === tier));
  const active = !!runtime?.active_count;
  useEffect(() => {
    let live = true;
    setChecking(true);
    setList([]);
    setHint("");
    setRecheck(false);
    setConfirm("");
    setError("");
    setFailed("");
    let timer: number | undefined;
    const read = async (attempt: number) => {
      try {
        const { choices, hint, retry_memory } = await api.runtimePresets();
        if (!live) return;
        setList(choices);
        setHint(hint ?? "");
        setRecheck(Boolean(!choices.length && retry_memory && attempt < 2));
        if (choices.length) {
          setTier(prev => choices.some(p => p.mode === prev) ? prev : choices[0].mode);
        } else if (retry_memory && attempt < 2) {
          timer = window.setTimeout(() => void read(attempt + 1), attempt === 0 ? 2200 : 6000);
        }
      } catch (err) {
        if (live) {
          setRecheck(false);
          setError(err instanceof Error ? err.message : "暂时无法读取模型");
        }
      } finally {
        if (live) setChecking(false);
      }
    };
    void read(0);
    return () => { live = false; window.clearTimeout(timer); };
  }, [revision]);

  async function start(preset: QuickChoice) {
    if (gate.current || active || pending || checking) return;
    if (preset.cpu && confirm !== preset.choice_id) {
      setConfirm(preset.choice_id);
      return;
    }
    gate.current = true;
    setStaleNotice(false);
    setPending(true);
    setError("");
    try {
      const result = await api.startPreset(preset.choice_id, preset.cpu);
      onStarted(result, preset.mode);
    } catch (e) {
      if (e instanceof Error && "status" in e && e.status === 409 && e.message.includes("刷新推荐")) {
        setStaleNotice(true);
        setRevision(n => n + 1);
        return;
      }
      setFailed(preset.choice_id);
      setError(e instanceof Error ? e.message : "启动失败，请检查本机资源");
    } finally {
      gate.current = false;
      setPending(false);
      setConfirm("");
    }
  }

  return <div className="quick-model" aria-busy={pending || checking}>
    {!checking && (choice || hint) && (
      <div className="quick-tiers" role="group" aria-label="推理档位">
        {modes.map(([id, label, Icon]) =>
          <button key={id} type="button" aria-pressed={Boolean(choice && tier === id)}
            disabled={pending || checking || !list.some(p => p.mode === id && !p.compatibility)}
            onClick={() => { setTier(id); setError(""); setConfirm(""); }}>
            <Icon size={16}/>{label}
          </button>)}
      </div>
    )}
    {checking ? <div className="quick-hint" role="status">正在检查本机模型和可用内存…</div>
      : choice ? <>
        <div aria-live="polite" className="quick-info">
          <strong title={choice.name}>{choice.name}</strong>
          <span>{choice.runtime_label === "Cosmic 原生推理核" || choice.runtime_label === "llama.cpp" ? "仅有手动兼容方案 · Cosmic 原生推理核" : [choice.runtime_label, choice.note].filter(Boolean).join(" · ")}</span>
          <span className="quick-machine">{choice.device}{!choice.cpu && choice.device !== choice.placement ? " · " + choice.placement : ""}
            {" · "}{choice.size_gib.toLocaleString("zh-CN", {maximumFractionDigits: 1})} GiB
            {" · "}{choice.context_length.toLocaleString("zh-CN")} 上下文</span>
        </div>
        {confirm && <div className="quick-warning" role="alert">这次将使用 CPU 和系统内存，生成可能较慢。</div>}
        <div className="quick-actions">
          <button className="btn btn-primary" type="button" disabled={pending || active}
            onClick={() => void start(choice)}>
            <IconPlay size={13}/>{pending ? "正在启动…" : confirm === choice.choice_id ? "确认用 CPU 启动" : (choice.runtime_label === "Cosmic 原生推理核" || choice.runtime_label === "llama.cpp") ? "手动使用兼容模式" : "启动模型"}
          </button>
          {onManual && <button className="btn btn-ghost" type="button" disabled={pending} onClick={onManual}>手动选择</button>}
          <button className="btn btn-ghost" type="button" disabled={pending} title="刷新推荐" aria-label="刷新推荐"
            onClick={() => setRevision(n => n + 1)}><IconRefresh size={15}/></button>
        </div>
        {failedCurrent && fallback && <button type="button" className="btn btn-sm"
          disabled={pending || active} onClick={() => void start(fallback)}>
          手动使用 {fallback.runtime_label || "兼容引擎"} 重试 · {fallback.context_length.toLocaleString("zh-CN")} 上下文
        </button>}
      </> : <div className="quick-info">
        {!error && <span role="status">{hint || "本机暂时没有可直接启动的模型"}</span>}
        {recheck && <span className="quick-machine">即将自动重新检查内存</span>}
        <div className="quick-actions">
          {onDiscover && <button type="button" className="btn btn-primary" onClick={onDiscover}>浏览模型</button>}
          {onManual && <button type="button" className="btn" onClick={onManual}>手动选择</button>}
          <button type="button" className="btn btn-ghost" onClick={() => setRevision(n => n + 1)}>刷新</button>
        </div>
      </div>}
    {staleNotice && !checking && choice && !error &&
      <div className="quick-hint" role="status">已按当前资源重新推荐，请核对后启动。</div>}
    {(error || failedCurrent) && <div className="quick-warning" role="alert">
      {error || "上次启动失败，可检查日志或重试。"}
    </div>}
  </div>;
}
