import { ClockStatus } from "./ClockStatus";
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../lib/api";
import type { AppEdition, GatewayLogEntry, GpuProcessItem, HardwareSnapshot, SystemProcessesPayload } from "../types";
import { IconAlertTriangle, IconBolt, IconCheck, IconCpu, IconRefresh, IconSearch, IconStop, IconTrash } from "./Icons";

interface Props {
  hardware: HardwareSnapshot | null;
  edition: AppEdition;
  onAfterAction?: () => void;
}

interface GpuSample {
  index: number;
  name: string;
  vramUsedGib: number;
  vramTotalGib: number;
  vramPct: number;
  utilPct: number;
  tempC: number;
  powerW: number;
}

interface TelemetrySample {
  id: number;
  ts: string;
  cpuPct: number;
  ramUsedGib: number;
  ramTotalGib: number;
  ramPct: number;
  totalProcVramMib: number | null;
  procCount: number | null;
  gpus: GpuSample[];
}

interface LogRow {
  id: string;
  source: "ENGINE" | "GATEWAY";
  level: "INFO" | "WARN" | "ERR" | "HTTP";
  ts: string;
  text: string;
}

const MAX_HISTORY = 60;

function nowTimeStr(): string {
  const d = new Date();
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function levelFromLine(line: string): "INFO" | "WARN" | "ERR" {
  const low = line.toLowerCase();
  if (low.includes("error") || low.includes("traceback") || low.includes("oom") || low.includes("failed") || low.includes("fatal")) {
    return "ERR";
  }
  if (low.includes("warn") || low.includes("timeout") || low.includes("retry") || low.includes("fallback")) {
    return "WARN";
  }
  return "INFO";
}

function pctTone(pct: number): string {
  if (pct >= 90) return "var(--danger)";
  if (pct >= 72) return "var(--warn)";
  return "var(--ok)";
}

function tempTone(c: number): string {
  if (c >= 82) return "var(--danger)";
  if (c >= 68) return "var(--warn)";
  return "var(--ok)";
}

const MiniSparkline: React.FC<{ values: number[]; max?: number; color?: string }> = ({
  values,
  max = 100,
  color = "var(--accent)",
}) => {
  const pts = values.length > 1 ? values : [values[0] ?? 0, values[0] ?? 0];
  const w = 84;
  const h = 24;
  const step = w / Math.max(1, pts.length - 1);
  const poly = pts
    .map((v, i) => {
      const clamped = Math.max(0, Math.min(max, v));
      const x = (i * step).toFixed(1);
      const y = (h - 2 - (clamped / Math.max(1, max)) * (h - 4)).toFixed(1);
      return `${x},${y}`;
    })
    .join(" ");
  const area = `0,${h} ${poly} ${w},${h}`;
  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-hidden="true" style={{ display: "block", flexShrink: 0 }}>
      <polygon points={area} fill={color} fillOpacity={0.12} />
      <polyline points={poly} fill="none" stroke={color} strokeWidth={1.6} strokeLinejoin="round" strokeLinecap="round" />
    </svg>
  );
};

export const SystemTelemetryMonitor: React.FC<Props> = ({ hardware, edition, onAfterAction }) => {
  const [procData, setProcData] = useState<SystemProcessesPayload | null>(null);
  const [history, setHistory] = useState<TelemetrySample[]>([]);
  const [paused, setPaused] = useState(false);
  const [activeTab, setActiveTab] = useState<"history" | "logs" | "processes">("history");
  const [runtimeLogLines, setRuntimeLogLines] = useState<string[]>([]);
  const [gatewayEntries, setGatewayEntries] = useState<GatewayLogEntry[]>([]);
  const [logFilter, setLogFilter] = useState("");
  const [logLevelFilter, setLogLevelFilter] = useState<"all" | "warn_err" | "gateway">("all");
  const [busyClear, setBusyClear] = useState(false);
  const [busyKillPid, setBusyKillPid] = useState<number | null>(null);
  const [busyUninstall, setBusyUninstall] = useState<string | null>(null);
  const [uninstallTarget, setUninstallTarget] = useState<string>("");
  const [notice, setNotice] = useState<{ ok: boolean; text: string } | null>(null);
  const [showMaintenance, setShowMaintenance] = useState(false);
  const seqRef = useRef(0);
  const procRef = useRef<SystemProcessesPayload | null>(null);
  procRef.current = procData;

  const isApple = Boolean(hardware?.is_apple_silicon || edition === "macos");

  const processGeneration = useRef(0);
  const pollProcesses = useCallback(() => {
    const id = ++processGeneration.current;
    api.systemProcesses().then(
      (result) => { if (processGeneration.current === id) setProcData(result); },
      () => { if (processGeneration.current === id) setProcData(null); },
    );
  }, []);

  const pollLogs = useCallback(() => {
    api.runtimeLogs(120).then((r) => setRuntimeLogLines(r.lines || [])).catch(() => {});
    api.gatewayLogs().then((r) => setGatewayEntries(r.entries || [])).catch(() => {});
  }, []);

  const pollProcessesAndLogs = useCallback(() => {
    pollProcesses();
    pollLogs();
  }, [pollProcesses, pollLogs]);

  // Fetch lightweight process summary once on mount, then only poll what the active tab actually displays (paused when hidden).
  useEffect(() => {
    pollProcesses();
  }, [pollProcesses]);

  useEffect(() => {
    if (paused) return;
    if (activeTab === "processes") {
      pollProcesses();
      const t = window.setInterval(() => {
        if (!document.hidden) pollProcesses();
      }, 8000);
      return () => window.clearInterval(t);
    }
    if (activeTab === "logs") {
      pollLogs();
      const t = window.setInterval(() => {
        if (!document.hidden) pollLogs();
      }, 5000);
      return () => window.clearInterval(t);
    }
  }, [paused, activeTab, pollProcesses, pollLogs]);

  // Append a timestamped history sample whenever live hardware telemetry refreshes
  const pushSample = useCallback(
    (hw: HardwareSnapshot | null, proc: SystemProcessesPayload | null) => {
      if (!hw) return;
      const gpusNow: GpuSample[] = (hw.gpus || []).map((g) => {
        const appleCard = Boolean(hw.is_apple_silicon || edition === "macos" || g.unified_memory);
        const usedG = appleCard ? (hw.ram?.used_gib ?? 0) : (g.vram_used_mib ?? 0) / 1024;
        const totG = appleCard ? (hw.ram?.total_gib ?? 0) : (g.vram_total_mib ?? 0) / 1024;
        const vPct = totG > 0 ? Math.min(100, Math.round((usedG / totG) * 100)) : 0;
        return {
          index: g.index,
          name: g.name.replace(/^NVIDIA\s+/i, ""),
          vramUsedGib: Number(usedG.toFixed(1)),
          vramTotalGib: Number(totG.toFixed(1)),
          vramPct: vPct,
          utilPct: Math.round(g.utilization_pct || 0),
          tempC: Math.round(g.temperature_c || 0),
          powerW: Math.round(g.power_draw_w || 0),
        };
      });
      seqRef.current += 1;
      const sample: TelemetrySample = {
        id: seqRef.current,
        ts: nowTimeStr(),
        cpuPct: Math.max(0, Math.min(100, Math.round(hw.cpu_usage_pct ?? 0))),
        ramUsedGib: Number((hw.ram?.used_gib ?? 0).toFixed(1)),
        ramTotalGib: Number((hw.ram?.total_gib ?? 0).toFixed(0)),
        ramPct: Math.max(0, Math.min(100, Math.round(hw.ram?.used_pct ?? 0))),
        totalProcVramMib: proc ? Math.round(proc.total_vram_mib) : null,
        procCount: proc?.processes?.length ?? null,
        gpus: gpusNow,
      };
      setHistory((prev) => [sample, ...prev].slice(0, MAX_HISTORY));
    },
    [edition],
  );

  // Record a sample reactively only when a fresh hardware snapshot arrives (no redundant 2.5s repaint timer)
  const lastSampleTsRef = useRef<number>(0);

  useEffect(() => {
    if (!hardware || paused) return;
    const ts = Number(hardware.timestamp || 0);
    if (ts > 0 && ts === lastSampleTsRef.current) return;
    lastSampleTsRef.current = ts || Date.now();
    pushSample(hardware, procRef.current);
  }, [hardware, paused, pushSample]);

  const handleClearVram = async (item?: GpuProcessItem) => {
    if (item && (!item.killable || !item.slot_id)) return;
    const prompt = item
      ? `停止工厂进程「${item.name}」（PID ${item.pid}）？当前推理会中断。`
      : "停止本机奇点工厂加载的所有模型？当前推理会中断，其他应用将保持运行。";
    if (!window.confirm(prompt)) return;
    if (item) setBusyKillPid(item.pid);
    else setBusyClear(true);
    setNotice(null);
    try {
      const res = await api.clearVram(item ? [item.pid] : undefined, item?.slot_id ?? undefined);
      setNotice({ ok: res.ok, text: res.message });
      pollProcessesAndLogs();
      onAfterAction?.();
    } catch (e) {
      setNotice({ ok: false, text: e instanceof Error ? e.message : String(e) });
    } finally {
      setBusyClear(false);
      setBusyKillPid(null);
    }
  };

  const handleUninstallRuntime = async (target: string) => {
    const label =
      target === "all"
        ? "全部托管的推理运行时"
        : procData?.runtimes.find((r) => r.id === target)?.name || target;
    if (!window.confirm(`确认停止相关工厂模型并从磁盘卸载「${label}」吗？\n模型文件不会被删除。`)) {
      return;
    }
    setBusyUninstall(target);
    setNotice(null);
    try {
      const res = await api.uninstallRuntime(target, true);
      setNotice({ ok: res.ok, text: res.message });
      pollProcessesAndLogs();
      onAfterAction?.();
    } catch (e) {
      setNotice({ ok: false, text: e instanceof Error ? e.message : String(e) });
    } finally {
      setBusyUninstall(null);
    }
  };

  const gpus = hardware?.gpus || [];
  const offline = hardware?.unavailable_gpus || [];
  const cpuPct = Math.max(0, Math.min(100, Math.round(hardware?.cpu_usage_pct ?? 0)));
  const ramPct = Math.max(0, Math.min(100, Math.round(hardware?.ram?.used_pct ?? 0)));
  const processes = procData?.processes || [];
  const runtimes = procData?.runtimes || [];

  const cpuSeries = useMemo(() => [...history].reverse().map((s) => s.cpuPct), [history]);
  const ramSeries = useMemo(() => [...history].reverse().map((s) => s.ramPct), [history]);

  const combinedLogs: LogRow[] = useMemo(() => {
    const rows: LogRow[] = [];
    gatewayEntries.slice(-40).forEach((g, idx) => {
      const st = g.status ?? 200;
      const d = g.ts ? new Date(g.ts * 1000) : null;
      const tsStr = d && !Number.isNaN(d.getTime())
        ? `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}:${String(d.getSeconds()).padStart(2, "0")}`
        : "—";
      const speedPart = g.tps && g.tps > 0 ? `${g.tps.toFixed(1)} tok/s` : `${Math.round(g.latency_ms || 0)}ms`;
      rows.push({
        id: `gw-${g.id || idx}`,
        source: "GATEWAY",
        level: st >= 400 ? "ERR" : "HTTP",
        ts: tsStr,
        text: `${g.path || "/v1/chat/completions"} [${g.engine || "local"}] · ${st} · ${g.model || "local"} · ${speedPart}${g.error ? ` · ${g.error}` : ""}`,
      });
    });
    runtimeLogLines.slice(-80).forEach((line, idx) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      rows.push({
        id: `rt-${idx}`,
        source: "ENGINE",
        level: levelFromLine(trimmed),
        ts: `#${idx + 1}`,
        text: trimmed,
      });
    });
    const rev = rows.reverse();
    const q = logFilter.trim().toLowerCase();
    return rev.filter((r) => {
      if (logLevelFilter === "warn_err" && r.level !== "WARN" && r.level !== "ERR") return false;
      if (logLevelFilter === "gateway" && r.source !== "GATEWAY") return false;
      if (q && !r.text.toLowerCase().includes(q) && !r.source.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [runtimeLogLines, gatewayEntries, logFilter, logLevelFilter]);

  const levelBadgeStyle = (lvl: LogRow["level"]): React.CSSProperties => {
    if (lvl === "ERR") return { background: "var(--danger-soft)", color: "var(--danger)", border: "1px solid rgba(192,57,43,0.22)" };
    if (lvl === "WARN") return { background: "var(--warn-soft)", color: "var(--warn)", border: "1px solid rgba(154,85,52,0.22)" };
    if (lvl === "HTTP") return { background: "var(--accent-soft)", color: "var(--accent)", border: "1px solid var(--accent-border)" };
    return { background: "var(--surface-pill)", color: "var(--ink-secondary)", border: "1px solid var(--line)" };
  };

  return (
    <section
      className="glass-card"
      style={{
        padding: 18,
        display: "flex",
        flexDirection: "column",
        gap: 14,
      }}
    >
      {/* Top Geek Workstation Telemetry Header (Theme-Native, Zero Forced Dark Box) */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 9, flexWrap: "wrap" }}>
          <span
            style={{
              width: 8,
              height: 8,
              borderRadius: "50%",
              background: paused ? "var(--warn)" : "var(--ok)",
              boxShadow: paused ? "none" : "0 0 0 4px var(--ok-soft)",
              flexShrink: 0,
            }}
          />
          <span style={{ fontWeight: 800, fontSize: 15.5, letterSpacing: "-0.02em", color: "var(--ink)" }}>
            硬件监控
          </span>
          <span
            style={{
              fontSize: 11,
              fontFamily: "var(--font-mono)",
              padding: "2px 8px",
              borderRadius: 99,
              background: "var(--surface-pill)",
              color: "var(--ink-secondary)",
              border: "1px solid var(--line)",
            }}
          >
            {hardware?.hostname || "LOCAL"} · {edition.toUpperCase()}
          </span>
          <span
            style={{
              fontSize: 11,
              fontFamily: "var(--font-mono)",
              padding: "2px 8px",
              borderRadius: 99,
              background: paused ? "var(--warn-soft)" : "var(--ok-soft)",
              color: paused ? "var(--warn)" : "var(--ok)",
              fontWeight: 700,
            }}
          >
            {paused ? "已暂停记录" : "采样中"}
          </span>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 7, flexWrap: "wrap" }}>
          <button
            type="button"
            className="btn"
            style={{ height: 31, padding: "0 10px", fontSize: 12, fontFamily: "var(--font-mono)" }}
            onClick={() => setPaused((p) => !p)}
          >
            {paused ? "继续记录" : "暂停记录"}
          </button>

          <button
            type="button"
            aria-expanded={showMaintenance}
            aria-controls="factory-maintenance"
            onClick={() => setShowMaintenance((v) => !v)}
            className="btn"
            style={{ height: 31, fontSize: 12 }}
          >
            {showMaintenance ? "收起维护" : "运行维护"}
          </button>

          <button
            type="button"
            className="btn"
            onClick={() => {
              pollProcessesAndLogs();
              pushSample(hardware, procRef.current);
              onAfterAction?.();
            }}
            style={{ height: 31, width: 31, padding: 0, display: "grid", placeItems: "center" }}
            title="立即采样刷新" aria-label="立即采样刷新"
          >
            <IconRefresh size={13} />
          </button>
        </div>
      </div>

      <div id="factory-maintenance" hidden={!showMaintenance}>
        <div className="factory-maintenance">
          <div>
            <strong>释放显存</strong>
            <span>停止工厂加载的模型，保留模型文件。</span>
          </div>
          <button className="btn" type="button" disabled={busyClear || busyUninstall !== null || busyKillPid !== null} onClick={() => void handleClearVram()}>
            <IconBolt size={13} />
            {busyClear ? "停止中…" : "停止全部工厂模型"}
          </button>
        </div>
        <div className="factory-maintenance">
          <div>
            <strong>卸载运行时</strong>
            <span>仅移除工厂管理的文件。正在使用它的模型会停止。</span>
          </div>
          <div className="factory-maintenance-actions">
            <select
              aria-label="选择要卸载的运行时"
              value={uninstallTarget}
              onChange={(e) => setUninstallTarget(e.target.value)}
              className="input"
            >
              <option value="" disabled>选择运行时</option>
              {runtimes.filter(r => r.managed).map(r => (
                <option key={r.id} value={r.id}>{r.name}{r.size_mb > 0 ? ` · ${r.size_mb} MiB` : ""}</option>
              ))}
              {runtimes.some(r => r.managed) && <option value="all">全部托管运行时</option>}
            </select>
            <button
              className="btn"
              type="button"
              disabled={busyClear || busyKillPid !== null || busyUninstall !== null || !runtimes.some(r => r.managed && (uninstallTarget === "all" || r.id === uninstallTarget))}
              onClick={() => void handleUninstallRuntime(uninstallTarget)}
              style={{ color: "var(--danger)" }}
            >
              <IconTrash size={12} /> {busyUninstall ? "卸载中…" : "卸载"}
            </button>
          </div>
        </div>
      </div>

      {/* Compact Beszel/nvitop-Inspired Live Metric Strip with Inline Mini Sparklines */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 230px), 1fr))", gap: 10 }}>
        {/* CPU Card */}
        <div
          style={{
            padding: "11px 13px",
            borderRadius: 12,
            background: "var(--surface-tile)",
            border: "1px solid var(--line)",
            display: "flex",
            flexDirection: "column",
            gap: 7,
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
            <div>
              <div style={{ fontSize: 11, fontWeight: 700, color: "var(--ink-muted)", display: "inline-flex", alignItems: "center", gap: 4 }}>
                <IconCpu size={12} /> CPU 负载
              </div>
              <div style={{ fontFamily: "var(--font-mono)", fontSize: 18, fontWeight: 800, color: pctTone(cpuPct), marginTop: 1 }}>
                {cpuPct}%
              </div>
            </div>
            <MiniSparkline values={cpuSeries} color="var(--cyan-600)" />
          </div>
          <div style={{ height: 4, borderRadius: 99, background: "var(--surface-pill)", overflow: "hidden" }}>
            <div style={{ width: `${cpuPct}%`, height: "100%", background: pctTone(cpuPct), transition: "width 0.3s ease" }} />
          </div>
          <div
            style={{ fontSize: 11, color: "var(--ink-muted)", fontFamily: "var(--font-mono)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
            title={hardware?.cpu_model}
          >
            {hardware?.cpu_model || "CPU"} · {hardware?.cpu_count || 0}T
          </div>
        </div>

        {/* RAM Card */}
        <div
          style={{
            padding: "11px 13px",
            borderRadius: 12,
            background: "var(--surface-tile)",
            border: "1px solid var(--line)",
            display: "flex",
            flexDirection: "column",
            gap: 7,
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
            <div>
              <div style={{ fontSize: 11, fontWeight: 700, color: "var(--ink-muted)" }}>系统内存 RAM</div>
              <div style={{ fontFamily: "var(--font-mono)", fontSize: 16.5, fontWeight: 800, color: "var(--ink)", marginTop: 1 }}>
                {hardware?.ram ? `${(hardware.ram.used_gib ?? 0).toFixed(1)}/${(hardware.ram.total_gib ?? 0).toFixed(0)}G` : "—"}
                <span style={{ fontSize: 12, color: pctTone(ramPct), marginLeft: 5 }}>{ramPct}%</span>
              </div>
            </div>
            <MiniSparkline values={ramSeries} color="var(--indigo-500)" />
          </div>
          <div style={{ height: 4, borderRadius: 99, background: "var(--surface-pill)", overflow: "hidden" }}>
            <div style={{ width: `${ramPct}%`, height: "100%", background: "var(--indigo-500)", transition: "width 0.3s ease" }} />
          </div>
          <div style={{ fontSize: 11, color: "var(--ink-muted)", fontFamily: "var(--font-mono)" }}>
            可用 {hardware?.ram?.available_gib?.toFixed(1) ?? "0"} GiB
          </div>
        </div>

        {/* Per-GPU Cards with Live VRAM Sparklines */}
        {gpus.length === 0 && offline.length === 0 ? (
          <div
            style={{
              padding: "11px 13px",
              borderRadius: 12,
              background: "var(--danger-soft)",
              border: "1px solid rgba(192, 57, 43, 0.25)",
              color: "var(--danger)",
              fontSize: 12,
              display: "flex",
              alignItems: "center",
              gap: 8,
            }}
          >
            <IconAlertTriangle size={15} />
            <span>未检测到可用 GPU 加速设备，已禁用 CPU 静默回退。</span>
          </div>
        ) : (
          gpus.map((gpu) => {
            const appleCard = isApple || Boolean(gpu.unified_memory);
            const usedG = appleCard ? hardware?.ram.used_gib ?? 0 : gpu.vram_used_mib / 1024;
            const totG = appleCard ? hardware?.ram.total_gib ?? 0 : gpu.vram_total_mib / 1024;
            const vPct = totG > 0 ? Math.min(100, Math.round((usedG / totG) * 100)) : 0;
            const gpuSeries = [...history]
              .reverse()
              .map((s) => s.gpus.find((x) => x.index === gpu.index)?.vramPct ?? vPct);
            return (
              <div
                key={gpu.pci_bus_id || gpu.index}
                style={{
                  padding: "11px 13px",
                  borderRadius: 12,
                  background: "var(--surface-tile)",
                  border: "1px solid var(--line)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
                    <span
                      style={{
                        fontFamily: "var(--font-mono)",
                        fontSize: 10.5,
                        fontWeight: 800,
                        padding: "1px 6px",
                        borderRadius: 5,
                        background: "var(--ok-soft)",
                        color: "var(--ok)",
                        whiteSpace: "nowrap",
                        flexShrink: 0,
                      }}
                    >
                      {appleCard ? "METAL" : `GPU ${gpu.index}`}
                    </span>
                    <span
                      style={{ fontWeight: 700, fontSize: 12.5, color: "var(--ink)", overflowWrap: "anywhere" }}
                      title={gpu.volta_revive_supported ? `${gpu.name} · sm_70` : gpu.name}
                    >
                      {gpu.name.replace(/^NVIDIA\s+/i, "")}
                    </span>
                  </div>
                </div>

                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                  <div style={{ fontFamily: "var(--font-mono)", fontSize: 13.5, fontWeight: 800, color: "var(--ink)" }}>
                    {usedG.toFixed(1)}/{totG.toFixed(1)}G
                    <span style={{ fontSize: 11.5, color: pctTone(vPct), marginLeft: 5 }}>{vPct}%</span>
                  </div>
                  <MiniSparkline values={gpuSeries} color="var(--accent)" />
                </div>

                <div style={{ height: 4, borderRadius: 99, background: "var(--surface-pill)", overflow: "hidden" }}>
                  <div style={{ width: `${vPct}%`, height: "100%", background: pctTone(vPct), transition: "width 0.3s ease" }} />
                </div>

                {!appleCard && (
                  <div style={{ display: "flex", justifyContent: "space-between", gap: 6, fontSize: 11, fontFamily: "var(--font-mono)", color: "var(--ink-secondary)" }}>
                    <span>算力 {Number.isFinite(gpu.utilization_pct) ? `${Math.round(gpu.utilization_pct)}%` : "—"}</span>
                    <span style={{ color: tempTone(gpu.temperature_c ?? 0), fontWeight: 700 }}>{(gpu.temperature_c ?? 0) > 0 ? Math.round(gpu.temperature_c) + "°C" : "—"}</span>
                    <span>{(gpu.power_draw_w ?? 0) > 0 ? Math.round(gpu.power_draw_w) + "W" : "—"}</span>
                    {(gpu.pcie_width ?? 0) > 0 && <span style={{ color: "var(--ink-muted)" }}>PCIe{gpu.pcie_gen}×{gpu.pcie_width}</span>}
                  </div>
                )}
                {!appleCard && <ClockStatus gpu={gpu} />}
              </div>
            );
          })
        )}

        {offline.map((gpu) => (
          <div
            key={`off-${gpu.pci_bus_id || gpu.index}`}
            style={{
              padding: "11px 13px",
              borderRadius: 12,
              background: "var(--warn-soft)",
              border: "1px solid rgba(154, 85, 52, 0.25)",
              fontSize: 12,
            }}
          >
            <div style={{ fontWeight: 700, color: "var(--warn)" }}>{gpu.name} · 驱动未就绪</div>
            <div style={{ color: "var(--ink-secondary)", marginTop: 4 }}>{gpu.reason || "驱动未提供计算接口"}</div>
          </div>
        ))}
      </div>

      {/* Action Feedback Toast */}
      {notice && (
        <div
          style={{
            padding: "9px 12px",
            borderRadius: 10,
            background: notice.ok ? "var(--ok-soft)" : "var(--danger-soft)",
            border: `1px solid ${notice.ok ? "rgba(31, 138, 76, 0.28)" : "rgba(192, 57, 43, 0.28)"}`,
            color: notice.ok ? "var(--ok)" : "var(--danger)",
            fontSize: 12,
            fontWeight: 600,
            display: "flex",
            alignItems: "center",
            gap: 7,
          }}
        >
          {notice.ok ? <IconCheck size={14} /> : <IconAlertTriangle size={14} />}
          <span>{notice.text}</span>
        </div>
      )}

      {/* Geek Sub-Tabs: Live Telemetry History Table | Live Engine Logs | Active GPU Processes */}
      <div
        style={{
          borderRadius: 12,
          background: "var(--surface-table-wrap)",
          border: "1px solid var(--line)",
          overflow: "hidden",
          display: "flex",
          flexDirection: "column",
        }}
      >
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 8,
            padding: "8px 12px",
            background: "var(--surface-table-head)",
            borderBottom: "1px solid var(--line)",
            flexWrap: "wrap",
          }}
        >
          <div className="seg-pills factory-monitor-tabs">
            <button
              type="button"
              className={`seg-btn ${activeTab === "history" ? "active" : ""}`}
              aria-pressed={activeTab === "history"}
              onClick={() => setActiveTab("history")}
            >
              历史
            </button>
            <button
              type="button"
              className={`seg-btn ${activeTab === "logs" ? "active" : ""}`}
              aria-pressed={activeTab === "logs"}
              onClick={() => setActiveTab("logs")}
            >
              日志
            </button>
            <button
              type="button"
              className={`seg-btn ${activeTab === "processes" ? "active" : ""}`}
              aria-pressed={activeTab === "processes"}
              onClick={() => setActiveTab("processes")}
            >
              进程
            </button>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            {activeTab === "history" && (
              <button
                type="button"
                className="btn"
                style={{ height: 26, padding: "0 9px", fontSize: 11 }}
                onClick={() => setHistory([])}
              >
                清空记录
              </button>
            )}
            <span
              style={{
                fontFamily: "var(--font-mono)",
                fontSize: 11.5,
                fontWeight: 700,
                color: (procData?.total_vram_mib ?? 0) > 0 ? "var(--warn)" : "var(--ok)",
              }}
            >
              进程显存 {procData ? `${procData.total_vram_mib.toFixed(0)} MiB` : "—"}
            </span>
          </div>
        </div>

        {/* TAB 1: Geek Rolling Telemetry History Table */}
        {activeTab === "history" && (
          <div style={{ overflowX: "auto", maxHeight: 230, overflowY: "auto" }}>
            <table
              style={{
                width: "100%",
                borderCollapse: "collapse",
                fontFamily: "var(--font-mono)",
                fontSize: 11.5,
                textAlign: "left",
              }}
            >
              <thead>
                <tr style={{ background: "var(--surface-table-head)", color: "var(--ink-muted)", borderBottom: "1px solid var(--line)" }}>
                  <th style={{ padding: "7px 10px", fontWeight: 700, whiteSpace: "nowrap" }}>时间</th>
                  <th style={{ padding: "7px 10px", fontWeight: 700, whiteSpace: "nowrap" }}>CPU</th>
                  <th style={{ padding: "7px 10px", fontWeight: 700, whiteSpace: "nowrap" }}>内存 RAM</th>
                  {gpus.map((g) => (
                    <th key={g.index} style={{ padding: "7px 10px", fontWeight: 700, whiteSpace: "nowrap" }}>
                      {isApple || g.unified_memory ? "Apple Metal" : `GPU ${g.index} · 显存 / 算力 / 温度 / 功耗`}
                    </th>
                  ))}
                  <th style={{ padding: "7px 10px", fontWeight: 700, whiteSpace: "nowrap" }}>GPU 进程</th>
                </tr>
              </thead>
              <tbody>
                {history.length === 0 ? (
                  <tr>
                    <td colSpan={4 + gpus.length} style={{ padding: "14px 12px", color: "var(--ink-muted)", textAlign: "center" }}>
                      正在采集首条系统遥测样本…
                    </td>
                  </tr>
                ) : (
                  history.map((row, idx) => (
                    <tr
                      key={row.id}
                      style={{
                        borderBottom: "1px solid var(--line-soft)",
                        background: idx === 0 ? "var(--accent-soft)" : "transparent",
                      }}
                    >
                      <td style={{ padding: "6px 10px", color: "var(--ink-secondary)", whiteSpace: "nowrap" }}>
                        {idx === 0 && <span style={{ color: "var(--ok)", marginRight: 5 }}>●</span>}
                        {row.ts}
                      </td>
                      <td style={{ padding: "6px 10px", fontWeight: 700, color: pctTone(row.cpuPct), whiteSpace: "nowrap" }}>
                        {row.cpuPct}%
                      </td>
                      <td style={{ padding: "6px 10px", color: "var(--ink)", whiteSpace: "nowrap" }}>
                        {row.ramUsedGib}/{row.ramTotalGib}G <span style={{ color: "var(--ink-muted)" }}>({row.ramPct}%)</span>
                      </td>
                      {gpus.map((g) => {
                        const gs = row.gpus.find((x) => x.index === g.index);
                        if (!gs) {
                          return (
                            <td key={g.index} style={{ padding: "6px 10px", color: "var(--ink-muted)" }}>
                              —
                            </td>
                          );
                        }
                        if (isApple || g.unified_memory) {
                          return (
                            <td key={g.index} style={{ padding: "6px 10px", color: "var(--ink)", whiteSpace: "nowrap" }}>
                              {gs.vramUsedGib}/{gs.vramTotalGib}G ({gs.vramPct}%)
                            </td>
                          );
                        }
                        return (
                          <td key={g.index} style={{ padding: "6px 10px", whiteSpace: "nowrap" }}>
                            <span style={{ fontWeight: 700, color: pctTone(gs.vramPct) }}>
                              {gs.vramUsedGib}/{gs.vramTotalGib}G
                            </span>
                            <span style={{ color: "var(--ink-muted)" }}> · </span>
                            <span style={{ color: "var(--ink)" }}>{gs.utilPct}%</span>
                            <span style={{ color: "var(--ink-muted)" }}> · </span>
                            <span style={{ color: tempTone(gs.tempC), fontWeight: 700 }}>{gs.tempC}°C</span>
                            <span style={{ color: "var(--ink-muted)" }}> · </span>
                            <span style={{ color: "var(--ink-secondary)" }}>{gs.powerW}W</span>
                          </td>
                        );
                      })}
                      <td style={{ padding: "6px 10px", whiteSpace: "nowrap", color: (row.totalProcVramMib ?? 0) > 0 ? "var(--warn)" : "var(--ink-muted)" }}>
                        {row.procCount === null ? "—" : `${row.procCount} 个 · ${row.totalProcVramMib} MiB`}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        )}

        {/* TAB 2: Live Streaming Engine & Gateway Log Table */}
        {activeTab === "logs" && (
          <div style={{ display: "flex", flexDirection: "column" }}>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: 8,
                padding: "8px 10px",
                borderBottom: "1px solid var(--line-soft)",
                flexWrap: "wrap",
              }}
            >
              <div style={{ position: "relative", flex: "1 1 220px", maxWidth: 340 }}>
                <span style={{ position: "absolute", left: 9, top: "50%", transform: "translateY(-50%)", color: "var(--ink-muted)", display: "grid", placeItems: "center" }}>
                  <IconSearch size={12} />
                </span>
                <input
                  type="text"
                  className="input"
                  value={logFilter}
                  onChange={(e) => setLogFilter(e.target.value)}
                  placeholder="过滤日志关键词（如 CUDA / V100 / error / tok/s）..."
                  style={{ height: 28, paddingLeft: 28, fontSize: 11.5 }}
                />
              </div>
              <div className="seg-pills factory-monitor-tabs">
                <button
                  type="button"
                  className={`seg-btn ${logLevelFilter === "all" ? "active" : ""}`}
                  style={{ fontSize: 11 }}
                  onClick={() => setLogLevelFilter("all")}
                >
                  全部日志
                </button>
                <button
                  type="button"
                  className={`seg-btn ${logLevelFilter === "warn_err" ? "active" : ""}`}
                  style={{ fontSize: 11 }}
                  onClick={() => setLogLevelFilter("warn_err")}
                >
                  仅警告/报错
                </button>
                <button
                  type="button"
                  className={`seg-btn ${logLevelFilter === "gateway" ? "active" : ""}`}
                  style={{ fontSize: 11 }}
                  onClick={() => setLogLevelFilter("gateway")}
                >
                  API 推理记录
                </button>
              </div>
            </div>

            <div style={{ maxHeight: 220, overflowY: "auto", background: "var(--surface-code)" }}>
              {combinedLogs.length === 0 ? (
                <div style={{ padding: "16px 12px", fontSize: 12, color: "var(--ink-muted)", textAlign: "center", fontFamily: "var(--font-mono)" }}>
                  暂无引擎运行日志（加载模型或调用接口后将自动在此实时滚动展示）
                </div>
              ) : (
                <table style={{ width: "100%", borderCollapse: "collapse", fontFamily: "var(--font-mono)", fontSize: 11 }}>
                  <tbody>
                    {combinedLogs.map((row) => (
                      <tr key={row.id} style={{ borderBottom: "1px solid var(--line-soft)" }}>
                        <td style={{ padding: "4px 8px", color: "var(--ink-muted)", whiteSpace: "nowrap", width: 64 }}>
                          {row.ts}
                        </td>
                        <td style={{ padding: "4px 6px", whiteSpace: "nowrap", width: 62 }}>
                          <span style={{ ...levelBadgeStyle(row.level), fontSize: 10, fontWeight: 700, padding: "1px 5px", borderRadius: 4 }}>
                            {row.level}
                          </span>
                        </td>
                        <td style={{ padding: "4px 8px", color: "var(--surface-code-ink)", wordBreak: "break-all" }}>
                          {row.text}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        )}

        {/* TAB 3: Structured GPU / AI Process Table */}
        {activeTab === "processes" && (
          <div style={{ overflowX: "auto", maxHeight: 230, overflowY: "auto" }}>
            {processes.length === 0 ? (
              <div style={{ padding: "16px 12px", fontSize: 12, color: "var(--ink-muted)", textAlign: "center" }}>
                当前无残留 本地推理服务 / Ollama / GPU 计算进程
              </div>
            ) : (
              <table
                style={{
                  width: "100%",
                  borderCollapse: "collapse",
                  fontFamily: "var(--font-mono)",
                  fontSize: 11.5,
                  textAlign: "left",
                }}
              >
                <thead>
                  <tr style={{ background: "var(--surface-table-head)", color: "var(--ink-muted)", borderBottom: "1px solid var(--line)" }}>
                    <th style={{ padding: "7px 10px", fontWeight: 700 }}>PID</th>
                    <th style={{ padding: "7px 10px", fontWeight: 700 }}>分类</th>
                    <th style={{ padding: "7px 10px", fontWeight: 700 }}>进程</th>
                    <th style={{ padding: "7px 10px", fontWeight: 700 }}>显存 / 内存</th>
                    <th style={{ padding: "7px 10px", fontWeight: 700, textAlign: "right" }}>操作</th>
                  </tr>
                </thead>
                <tbody>
                  {processes.map((p) => (
                    <tr key={p.pid} style={{ borderBottom: "1px solid var(--line-soft)" }}>
                      <td style={{ padding: "6px 10px", color: "var(--ink-secondary)", whiteSpace: "nowrap" }}>{p.pid}</td>
                      <td style={{ padding: "6px 10px", whiteSpace: "nowrap" }}>
                        <span className="tag cyan" style={{ fontSize: 10.5, padding: "1px 6px" }}>
                          {p.category}
                        </span>
                      </td>
                      <td
                        style={{ padding: "6px 10px", color: "var(--ink)", maxWidth: 360, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
                        title={p.name}
                      >
                        {p.name}
                      </td>
                      <td style={{ padding: "6px 10px", fontWeight: 700, color: p.vram_mib > 0 ? "var(--warn)" : "var(--ink-muted)", whiteSpace: "nowrap" }}>
                        {p.vram_mib > 0 ? `${p.vram_mib.toFixed(0)} MiB VRAM` : `${p.ram_mib.toFixed(0)} MiB RAM`}
                      </td>
                      <td style={{ padding: "6px 10px", textAlign: "right", whiteSpace: "nowrap" }}>
                        {p.killable && p.slot_id ? (
                          <button
                            type="button"
                            disabled={busyClear || busyUninstall !== null || busyKillPid !== null}
                            onClick={() => void handleClearVram(p)}
                            style={{
                              height: 24,
                              padding: "0 8px",
                              borderRadius: 6,
                              border: "1px solid rgba(192, 57, 43, 0.28)",
                              background: "var(--danger-soft)",
                              color: "var(--danger)",
                              fontSize: 11,
                              fontWeight: 700,
                              cursor: "pointer",
                              display: "inline-flex",
                              alignItems: "center",
                              gap: 4,
                            }}
                          >
                            <IconStop size={9} /> 停止
                          </button>
                        ) : (
                          <span style={{ fontSize: 11, color: "var(--ink-muted)" }}>只读</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}

        </div>
    </section>
  );
};
