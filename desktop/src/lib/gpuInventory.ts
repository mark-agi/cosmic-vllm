import type { AppEdition, GpuInfo, LoadPlanPreview, DriverCheckResult, GpuIdentity, HardwareSnapshot } from "../types";

// Local comparison only. Utilization, memory pressure, clocks and temperature change every poll.
function boardKeys(cards?: GpuIdentity[]): string[] {
  return (cards ?? []).map(card => JSON.stringify([
    card.index, card.name, card.pci_bus_id, card.gpu_uuid, card.device_hex,
    card.pci_device_id, card.compute_available, card.driver_version,
  ])).sort();
}

export function gpuInventoryKey(edition: AppEdition, hw?: HardwareSnapshot | null): string {
  if (!hw) return "";
  return JSON.stringify([
    edition, hw.driver_version, hw.nvidia_kernel_flavor, hw.driver_installed,
    hw.gpu_inventory_complete, hw.gpu_driver_degraded, hw.gpu_count, hw.compute_gpu_count,
    boardKeys(hw.gpus), boardKeys(hw.unavailable_gpus), boardKeys(hw.bare_gpus),
  ]);
}

export function driverPlan(edition: AppEdition, hw: HardwareSnapshot | null, report: DriverCheckResult | null) {
  if (edition !== "linux" || !hw?.gpu_inventory_complete || report?.status !== "available" ||
      report.can_install !== true || !report.plan_id?.trim() ||
      !report.recommended_package?.trim() || !report.recommended_version?.trim()) return null;
  // check-driver forces a fresh PCI scan, which can be newer than the last UI poll.
  if (hw.bare_gpus?.length && report.gpus?.length &&
      JSON.stringify(boardKeys(hw.bare_gpus)) !== JSON.stringify(boardKeys(report.gpus))) return null;
  return {
    id: report.plan_id,
    spec: report.recommended_package + "=" + report.recommended_version,
    changes: report.changes ?? [],
  };
}

// Only suggest a single card if weights, KV, scratch and headroom fit.
// No narrowing of a user selection, multi-worker runtime or partial offload.
export function singleCardCandidate(cards: GpuInfo[], plan: LoadPlanPreview): GpuInfo | undefined {
  if (cards.length < 2 || !plan.available || plan.engine_id !== "standard" ||
      plan.offload_mode !== "full_gpu" || plan.parallel_slots !== 1 ||
      !Number.isFinite(plan.vram_est_gib) || plan.vram_est_gib <= 0) return;
  const fits = cards.filter(g => g.compute_available !== false && g.gpu_uuid &&
    g.utilization_pct < 50 && g.vram_free_mib >= 1024 * (plan.vram_est_gib + 1.5) &&
    plan.vram_est_gib * 1024 <= g.vram_total_mib * 0.85);
  // On the validated 4070 / V100 pair the 4070 won for small GGUFs.
  // Keep capacity first for unknown combinations. Respect current GPU load.
  const measuredPair = fits.length === 2 && fits.some(g => /\bV100\b/i.test(g.name)) &&
    fits.some(g => /RTX 4070\b/i.test(g.name)) && plan.vram_est_gib < 4;
  const priority = (g: GpuInfo) => measuredPair && /RTX 4070\b/i.test(g.name) ? 1 : 0;
  return fits.sort((a, b) => Math.floor(a.utilization_pct / 10) - Math.floor(b.utilization_pct / 10) ||
    priority(b) - priority(a) || b.vram_free_mib - a.vram_free_mib || a.index - b.index)[0];
}
