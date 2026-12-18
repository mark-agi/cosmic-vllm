import React from "react";
import type { RuntimeSlot, RuntimeStatus } from "../types";
import { remainingLabel, timingDetail } from "../lib/loadTiming";

export function LoadTiming({ runtime }: { runtime?: RuntimeSlot | RuntimeStatus | null }) {
  if (runtime?.status !== "loading") return null;
  const late = ["overdue", "beyond_timeout"].includes(runtime.load_eta_source || "");
  return (
    <div style={{ display: "flex", alignItems: "baseline", flexWrap: "wrap", gap: "4px 12px", fontVariantNumeric: "tabular-nums" }}>
      <strong style={{ fontSize: 14, fontWeight: 650, color: late ? "var(--warn)" : "var(--ink)" }}>
        {remainingLabel(runtime)}
      </strong>
      <span style={{ fontSize: 12, color: "var(--ink-secondary)" }}>{timingDetail(runtime)}</span>
    </div>
  );
}
