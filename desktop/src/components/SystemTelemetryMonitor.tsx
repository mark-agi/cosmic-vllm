import React, { useCallback, useEffect, useState } from "react";
import { api } from "../lib/api";
import type { AppEdition, HardwareSnapshot, SystemProcessesPayload } from "../types";
import { IconAlertTriangle, IconBolt, IconCheck, IconCpu, IconRefresh, IconStop, IconTrash } from "./Icons";

interface Props {
  hardware: HardwareSnapshot | null;
  edition: AppEdition;
  onAfterAction?: () => void;
}

function tempColor(c: number): string {
  if (c >= 82) return "#f87171";
  if (c >= 68) return "#fbbf24";
  return "#34d399";
}

function pctColor(pct: number): string {
  if (pct >= 90) return "#f87171";
  if (pct >= 72) return "#fbbf24";
  return "#38bdf8";
}

export const SystemTelemetryMonitor: React.FC<Props> = ({ hardware, edition, onAfterAction }) => {
  const [procData, setProcData] = useState<SystemProcessesPayload | null>(null);
  const [busyClear, setBusyClear] = useState(false);
  const [busyKillPid, setBusyKillPid] = useState<number | null>(null);
  const [busyUninstall, setBusyUninstall] = useState<string | null>(null);
  const [uninstallTarget, setUninstallTarget] = useState<string>("all");
  const [notice, setNotice] = useState<{ ok: boolean; text: string } | null>(null);
  const [showUninstallPanel, setShowUninstallPanel] = useState(false);

  const pollProcesses = useCallback(() => {
    api.systemProcesses().then(setProcData).catch(() => {});
  }, []);

  useEffect(() => {
    pollProcesses();
    const t = window.setInterval(pollProcesses, 3200);
    return () => window.clearInterval(t);
  }, [pollProcesses]);

  const handleClearVram = async (pids?: number[]) => {
    if (!pids && !window.confirm("确认安全终止所有后台 GPU/AI 计算进程并清空显存？（不会关闭系统桌面或 Cosmic vLLM 界面）")) {
      return;
    }
    if (pids?.length) {
      setBusyKillPid(pids[0]);
    } else {
      setBusyClear(true);
    }
    setNotice(null);
    try {
      const res = await api.clearVram(pids);
      setNotice({ ok: res.ok, text: res.message });
      pollProcesses();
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
        ? "全部托管推理运行时（含原装 vLLM / llama.cpp 及残留后台进程）"
        : procData?.runtimes.find((r) => r.id === target)?.name || target;
    if (!window.confirm(`确认停止相关后台进程并从磁盘彻底卸载「${label}」吗？\n模型文件不会被删除。`)) {
      return;
    }
    setBusyUninstall(target);
    setNotice(null);
    try {
      const res = await api.uninstallRuntime(target, true);
      setNotice({ ok: res.ok, text: res.message });
      pollProcesses();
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
  const isApple = Boolean(hardware?.is_apple_silicon || edition === "macos");

  return (
    <section
      style={{
        borderRadius: 18,
        padding: 18,
        background: "linear-gradient(155deg, #0b101b 0%, #11192a 60%, #0d1422 100%)",
        border: "1px solid rgba(148, 163, 184, 0.22)",
        boxShadow: "0 16px 38px rgba(2, 6, 23, 0.34)",
        color: "#e2e8f0",
        display: "flex",
        flexDirection: "column",
        gap: 14,
      }}
    >
      {/* Top HUD Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 9 }}>
          <span
            style={{
              width: 8,
              height: 8,
              borderRadius: "50%",
              background: "#34d399",
              boxShadow: "0 0 10px #34d399",
              flexShrink: 0,
            }}
          />
          <span style={{ fontWeight: 700, fontSize: 15, letterSpacing: "-0.01em", color: "#f8fafc" }}>
            实时系统遥测 · 显存与进程管理
          </span>
          <span
            style={{
              fontSize: 11,
              fontFamily: "var(--font-mono)",
              padding: "2px 8px",
              borderRadius: 99,
              background: "rgba(56, 189, 248, 0.14)",
              color: "#7dd3fc",
              border: "1px solid rgba(56, 189, 248, 0.28)",
            }}
          >
            {hardware?.hostname || "LOCAL"} · {edition.toUpperCase()}
          </span>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <button
            type="button"
            disabled={busyClear}
            onClick={() => void handleClearVram()}
            style={{
              height: 32,
              padding: "0 12px",
              borderRadius: 9,
              border: "1px solid rgba(251, 191, 36, 0.45)",
              background: "rgba(245, 158, 11, 0.16)",
              color: "#fde68a",
              fontSize: 12,
              fontWeight: 600,
              cursor: busyClear ? "wait" : "pointer",
              display: "inline-flex",
              alignItems: "center",
              gap: 6,
            }}
          >
            <IconBolt size={13} />
            {busyClear ? "清理中…" : "一键清空显存"}
          </button>

          <button
            type="button"
            onClick={() => setShowUninstallPanel((v) => !v)}
            style={{
              height: 32,
              padding: "0 12px",
              borderRadius: 9,
              border: "1px solid rgba(248, 113, 113, 0.42)",
              background: showUninstallPanel ? "rgba(239, 68, 68, 0.24)" : "rgba(239, 68, 68, 0.12)",
              color: "#fecaca",
              fontSize: 12,
              fontWeight: 600,
              cursor: "pointer",
              display: "inline-flex",
              alignItems: "center",
              gap: 6,
            }}
          >
            <IconTrash size={13} />
            一键卸载程序
          </button>

          <button
            type="button"
            onClick={() => {
              pollProcesses();
              onAfterAction?.();
            }}
            style={{
              height: 32,
              width: 32,
              borderRadius: 9,
              border: "1px solid rgba(148, 163, 184, 0.25)",
              background: "rgba(30, 41, 59, 0.7)",
              color: "#cbd5e1",
              cursor: "pointer",
              display: "grid",
              placeItems: "center",
            }}
            title="刷新遥测"
          >
            <IconRefresh size={13} />
          </button>
        </div>
      </div>

      {/* Live CPU + RAM Row */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 10 }}>
        <div
          style={{
            padding: "12px 14px",
            borderRadius: 12,
            background: "rgba(15, 23, 42, 0.82)",
            border: "1px solid rgba(148, 163, 184, 0.16)",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 8 }}>
            <span style={{ fontSize: 11.5, color: "#94a3b8", display: "inline-flex", alignItems: "center", gap: 5 }}>
              <IconCpu size={13} /> CPU 占用
            </span>
            <span style={{ fontFamily: "var(--font-mono)", fontSize: 18, fontWeight: 700, color: pctColor(cpuPct) }}>
              {cpuPct}%
            </span>
          </div>
          <div style={{ height: 5, borderRadius: 99, background: "rgba(148,163,184,0.16)", marginTop: 8, overflow: "hidden" }}>
            <div
              style={{
                width: `${cpuPct}%`,
                height: "100%",
                background: `linear-gradient(90deg, #38bdf8, ${pctColor(cpuPct)})`,
                transition: "width 0.35s ease",
              }}
            />
          </div>
          <div
            style={{
              marginTop: 6,
              fontSize: 11,
              color: "#94a3b8",
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
            }}
            title={hardware?.cpu_model}
          >
            {hardware?.cpu_model || "CPU"} · {hardware?.cpu_count || 0} 线程
          </div>
        </div>

        <div
          style={{
            padding: "12px 14px",
            borderRadius: 12,
            background: "rgba(15, 23, 42, 0.82)",
            border: "1px solid rgba(148, 163, 184, 0.16)",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 8 }}>
            <span style={{ fontSize: 11.5, color: "#94a3b8" }}>RAM 内存</span>
            <span style={{ fontFamily: "var(--font-mono)", fontSize: 16, fontWeight: 700, color: "#f8fafc" }}>
              {hardware ? `${hardware.ram.used_gib.toFixed(1)} / ${hardware.ram.total_gib.toFixed(0)}G` : "—"}
              <span style={{ fontSize: 12, color: pctColor(ramPct), marginLeft: 6 }}>{ramPct}%</span>
            </span>
          </div>
          <div style={{ height: 5, borderRadius: 99, background: "rgba(148,163,184,0.16)", marginTop: 8, overflow: "hidden" }}>
            <div
              style={{
                width: `${ramPct}%`,
                height: "100%",
                background: "linear-gradient(90deg, #818cf8, #38bdf8)",
                transition: "width 0.35s ease",
              }}
            />
          </div>
          <div style={{ marginTop: 6, fontSize: 11, color: "#94a3b8", fontFamily: "var(--font-mono)" }}>
            可用 {hardware?.ram?.available_gib?.toFixed(1) ?? "0"} GiB
          </div>
        </div>
      </div>

      {/* Per-GPU Live Cards (VRAM bar / GPU util % / Temperature) */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 10 }}>
        {gpus.length === 0 && offline.length === 0 ? (
          <div
            style={{
              padding: "12px 14px",
              borderRadius: 12,
              background: "rgba(127, 29, 29, 0.25)",
              border: "1px solid rgba(248, 113, 113, 0.35)",
              color: "#fecaca",
              fontSize: 12.5,
              display: "flex",
              alignItems: "center",
              gap: 8,
            }}
          >
            <IconAlertTriangle size={15} />
            <span>未检测到可用 GPU 加速设备，推理已禁用 CPU 静默回退。</span>
          </div>
        ) : (
          <>
            {gpus.map((gpu) => {
              const appleCard = isApple || Boolean(gpu.unified_memory);
              const usedG = appleCard ? hardware?.ram.used_gib ?? 0 : gpu.vram_used_mib / 1024;
              const totG = appleCard ? hardware?.ram.total_gib ?? 0 : gpu.vram_total_mib / 1024;
              const vPct = totG > 0 ? Math.min(100, Math.round((usedG / totG) * 100)) : 0;
              return (
                <div
                  key={gpu.pci_bus_id || gpu.index}
                  style={{
                    padding: "12px 14px",
                    borderRadius: 12,
                    background: "rgba(15, 23, 42, 0.88)",
                    border: "1px solid rgba(56, 189, 248, 0.22)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 8,
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
                      <span
                        style={{
                          fontFamily: "var(--font-mono)",
                          fontSize: 11,
                          fontWeight: 700,
                          padding: "2px 6px",
                          borderRadius: 6,
                          background: "rgba(52, 211, 153, 0.16)",
                          color: "#34d399",
                        }}
                      >
                        {appleCard ? "METAL" : `GPU ${gpu.index}`}
                      </span>
                      <span
                        style={{
                          fontWeight: 600,
                          fontSize: 13,
                          color: "#f8fafc",
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                          whiteSpace: "nowrap",
                        }}
                        title={gpu.name}
                      >
                        {gpu.name.replace(/^NVIDIA\s+/i, "")}
                      </span>
                    </div>
                    {gpu.volta_revive_supported && (
                      <span
                        style={{
                          fontSize: 10,
                          padding: "1px 6px",
                          borderRadius: 99,
                          background: "rgba(251, 191, 36, 0.18)",
                          color: "#fde68a",
                          fontFamily: "var(--font-mono)",
                        }}
                      >
                        V100 sm_70
                      </span>
                    )}
                  </div>

                  <div>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, fontFamily: "var(--font-mono)" }}>
                      <span style={{ color: "#94a3b8" }}>{appleCard ? "统一内存" : "VRAM"}</span>
                      <span style={{ color: "#f1f5f9", fontWeight: 600 }}>
                        {usedG.toFixed(1)} / {totG.toFixed(1)} GiB ({vPct}%)
                      </span>
                    </div>
                    <div style={{ height: 6, borderRadius: 99, background: "rgba(148,163,184,0.16)", marginTop: 5, overflow: "hidden" }}>
                      <div
                        style={{
                          width: `${vPct}%`,
                          height: "100%",
                          background: `linear-gradient(90deg, #22d3ee, ${pctColor(vPct)})`,
                          transition: "width 0.35s ease",
                        }}
                      />
                    </div>
                  </div>

                  {!appleCard && (
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        gap: 8,
                        fontSize: 11.5,
                        fontFamily: "var(--font-mono)",
                        color: "#cbd5e1",
                      }}
                    >
                      <span>算力 {Math.round(gpu.utilization_pct)}%</span>
                      <span style={{ color: tempColor(gpu.temperature_c) }}>{Math.round(gpu.temperature_c)}°C</span>
                      <span>{Math.round(gpu.power_draw_w)}W</span>
                      {gpu.pcie_width > 0 && <span style={{ color: "#94a3b8" }}>PCIe{gpu.pcie_gen}×{gpu.pcie_width}</span>}
                    </div>
                  )}
                </div>
              );
            })}
            {offline.map((gpu) => (
              <div
                key={`off-${gpu.pci_bus_id || gpu.index}`}
                style={{
                  padding: "12px 14px",
                  borderRadius: 12,
                  background: "rgba(120, 53, 15, 0.25)",
                  border: "1px solid rgba(251, 191, 36, 0.35)",
                  fontSize: 12,
                }}
              >
                <div style={{ fontWeight: 600, color: "#fde68a" }}>{gpu.name} · 驱动未就绪</div>
                <div style={{ color: "#fed7aa", marginTop: 4 }}>{gpu.reason || "驱动未提供计算接口"}</div>
              </div>
            ))}
          </>
        )}
      </div>

      {/* Action Feedback Toast */}
      {notice && (
        <div
          style={{
            padding: "9px 12px",
            borderRadius: 10,
            background: notice.ok ? "rgba(16, 185, 129, 0.14)" : "rgba(239, 68, 68, 0.16)",
            border: `1px solid ${notice.ok ? "rgba(52, 211, 153, 0.35)" : "rgba(248, 113, 113, 0.35)"}`,
            color: notice.ok ? "#a7f3d0" : "#fecaca",
            fontSize: 12,
            display: "flex",
            alignItems: "center",
            gap: 7,
          }}
        >
          {notice.ok ? <IconCheck size={14} /> : <IconAlertTriangle size={14} />}
          <span>{notice.text}</span>
        </div>
      )}

      {/* One-Click Runtime Uninstaller Drawer */}
      {showUninstallPanel && (
        <div
          style={{
            padding: "12px 14px",
            borderRadius: 12,
            background: "rgba(127, 29, 29, 0.18)",
            border: "1px solid rgba(248, 113, 113, 0.3)",
            display: "flex",
            flexDirection: "column",
            gap: 10,
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <span style={{ fontSize: 12.5, fontWeight: 700, color: "#fecaca" }}>
              一键卸载程序（停止残留后台 vLLM / llama.cpp 并清理磁盘）
            </span>
            <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
              <select
                value={uninstallTarget}
                onChange={(e) => setUninstallTarget(e.target.value)}
                style={{
                  height: 30,
                  borderRadius: 8,
                  background: "#0f172a",
                  color: "#f8fafc",
                  border: "1px solid rgba(148,163,184,0.3)",
                  padding: "0 8px",
                  fontSize: 12,
                }}
              >
                <option value="all">全部托管推理运行时</option>
                {runtimes.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.name} {r.size_mb > 0 ? `(${r.size_mb} MB)` : r.installed ? "(已装)" : "(未装)"}
                  </option>
                ))}
              </select>
              <button
                type="button"
                disabled={busyUninstall !== null}
                onClick={() => void handleUninstallRuntime(uninstallTarget)}
                style={{
                  height: 30,
                  padding: "0 12px",
                  borderRadius: 8,
                  border: "1px solid rgba(248, 113, 113, 0.5)",
                  background: "#dc2626",
                  color: "#fff",
                  fontSize: 12,
                  fontWeight: 600,
                  cursor: "pointer",
                }}
              >
                {busyUninstall ? "卸载中…" : "确认卸载"}
              </button>
            </div>
          </div>

          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            {runtimes.filter((r) => r.installed || r.size_mb > 0).map((r) => (
              <span
                key={r.id}
                style={{
                  fontSize: 11,
                  fontFamily: "var(--font-mono)",
                  padding: "3px 8px",
                  borderRadius: 7,
                  background: "rgba(15, 23, 42, 0.85)",
                  border: "1px solid rgba(148,163,184,0.2)",
                  color: "#e2e8f0",
                }}
              >
                {r.name} · {r.size_mb > 0 ? `${r.size_mb} MB` : "外部"}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Active Background GPU / AI Processes */}
      <div
        style={{
          padding: "10px 12px",
          borderRadius: 12,
          background: "rgba(15, 23, 42, 0.72)",
          border: "1px solid rgba(148, 163, 184, 0.14)",
          display: "flex",
          flexDirection: "column",
          gap: 8,
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 12 }}>
          <span style={{ color: "#cbd5e1", fontWeight: 600 }}>
            后台 AI / GPU 进程 ({processes.length})
          </span>
          <span style={{ fontFamily: "var(--font-mono)", fontSize: 11.5, color: "#7dd3fc" }}>
            占用显存 {(procData?.total_vram_mib ?? 0).toFixed(0)} MB
          </span>
        </div>

        {processes.length === 0 ? (
          <div style={{ fontSize: 11.5, color: "#64748b", padding: "4px 0" }}>
            当前无残留 vLLM / llama-server / Ollama / GPU 计算进程
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 5, maxHeight: 150, overflowY: "auto" }}>
            {processes.map((p) => (
              <div
                key={p.pid}
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 8,
                  padding: "6px 8px",
                  borderRadius: 8,
                  background: "rgba(30, 41, 59, 0.65)",
                  fontSize: 11.5,
                  fontFamily: "var(--font-mono)",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0, flex: 1 }}>
                  <span style={{ color: "#94a3b8", flexShrink: 0 }}>PID {p.pid}</span>
                  <span
                    style={{
                      padding: "1px 6px",
                      borderRadius: 5,
                      background: "rgba(56, 189, 248, 0.16)",
                      color: "#7dd3fc",
                      fontSize: 10.5,
                      flexShrink: 0,
                    }}
                  >
                    {p.category}
                  </span>
                  <span
                    style={{ color: "#f1f5f9", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
                    title={p.cmdline}
                  >
                    {p.name}
                  </span>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 10, flexShrink: 0 }}>
                  <span style={{ color: p.vram_mib > 0 ? "#fbbf24" : "#94a3b8" }}>
                    {p.vram_mib > 0 ? `${p.vram_mib.toFixed(0)} MB VRAM` : `${p.ram_mib.toFixed(0)} MB RAM`}
                  </span>
                  {p.killable ? (
                    <button
                      type="button"
                      disabled={busyKillPid === p.pid}
                      onClick={() => void handleClearVram([p.pid])}
                      style={{
                        height: 22,
                        padding: "0 7px",
                        borderRadius: 6,
                        border: "1px solid rgba(248, 113, 113, 0.45)",
                        background: "rgba(239, 68, 68, 0.16)",
                        color: "#fecaca",
                        fontSize: 10.5,
                        cursor: "pointer",
                        display: "inline-flex",
                        alignItems: "center",
                        gap: 3,
                      }}
                    >
                      <IconStop size={9} /> 结束
                    </button>
                  ) : (
                    <span style={{ fontSize: 10.5, color: "#64748b" }}>受保护</span>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
};
