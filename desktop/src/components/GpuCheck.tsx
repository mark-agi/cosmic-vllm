import React, { useLayoutEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import { sameCheckedCards } from "../lib/gpuInventory";
import type { GpuInfo, MultiGpuTestResult } from "../types";

/** A check belongs to the selection and inventory visible when the user requested it. */
export function useGpuCheck(identity: string, cards: GpuInfo[], selection: string, engine: string) {
  const epoch = useRef(0);
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState<MultiGpuTestResult | null>(null);
  const [error, setError] = useState("");
  useLayoutEffect(() => {
    setBusy(false);
    setReport(null);
    setError("");
    return () => { epoch.current++; };
  }, [identity, selection, engine]);

  const run = async () => {
    if (!identity || !selection || busy) return;
    const requested = ++epoch.current;
    setBusy(true);
    setReport(null);
    setError("");
    try {
      const result = await api.testMultiGpu(selection, engine);
      if (requested !== epoch.current) return;
      if (result.ok && !sameCheckedCards(cards, selection, result)) {
        setError("显卡列表发生变化，请刷新后重新检查。");
        return;
      }
      setReport(result);
    } catch {
      if (requested === epoch.current) setError("没有收到检查结果，请刷新硬件状态后重试。");
    } finally {
      if (requested === epoch.current) setBusy(false);
    }
  };
  return { busy, report, error, run };
}

export function GpuCheck({ report, error }: Pick<ReturnType<typeof useGpuCheck>, "report" | "error">) {
  if (!report && !error) return null;
  const ok = report?.ok && !error;
  const items = ok ? report?.selected_gpus ?? [] : [];
  const percents = report?.tensor_split_percent ?? report?.tensor_split_ratios?.map(w => Math.round(w*100)) ?? [];
  const notices = new Set(report?.warnings.filter(w => !report.summary.includes(w)) ?? []);
  return (
    <div role="status" aria-live="polite" style={{
      padding: "11px 13px", borderRadius: 10, fontSize: 12, lineHeight: 1.55,
      display: "grid", gap: 6, overflowWrap: "anywhere", marginTop: 8,
      color: "var(--ink)", background: ok ? "var(--ok-soft)" : "var(--danger-soft)",
    }}>
      <strong style={{ color: ok ? "var(--ok)" : "var(--danger)" }}>
        {error || (ok ? `已核对 ${items.length} 张显卡 · 空闲 ${report!.free_vram_gib.toFixed(1)} GiB` : report?.summary)}
      </strong>
      {items.map((card,i) => (
        <div key={card.index} style={{ display: "flex", flexWrap: "wrap", gap: "2px 12px", justifyContent: "space-between" }}>
          <span>GPU {card.index} · {card.name.replace(/^NVIDIA\s+/i, "")}</span>
          <span style={{ fontVariantNumeric: "tabular-nums" }}>
            空闲 {card.vram_free_gib.toFixed(1)} / {card.vram_total_gib.toFixed(1)} GiB
            {items.length > 1 && percents.length === items.length && Number.isFinite(percents[i])
              ? ` · 预计分配 ${percents[i]}%` : ""}
          </span>
        </div>
      ))}
      {items.length > 1 && <span>按两次检查中较低的可用显存估算，实际分配以加载结果为准。</span>}
      {[...notices].map(w => <span key={w} style={{ color: "var(--ink-secondary)" }}>{w}</span>)}
    </div>
  );
}
