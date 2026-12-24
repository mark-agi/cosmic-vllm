import type { AddonItem, MultiGpuTestResult, AppEdition, GpuInfo, LoadPlanPreview, DriverCheckResult, GpuIdentity, HardwareSnapshot } from "../types";

// Local comparison only. Utilization, memory pressure, clocks and temperature change every poll.
function boardKeys(cards?: GpuIdentity[]): string[] {
  return (cards ?? []).map(card => JSON.stringify([
    card.index, card.name, card.pci_bus_id, card.gpu_uuid, card.device_hex,
    card.pci_device_id, card.compute_available, card.driver_version,
  ])).sort();
}

/** Hardware telemetry and permission to launch a process are distinct. */
export function inferenceCards(hw?: HardwareSnapshot | null): GpuInfo[] {
  const cards = (hw?.gpus ?? []).filter(g => g.compute_available !== false);
  if (!hw?.launch_gpu_indices || hw.is_apple_silicon) return cards;
  const byId = new Map(cards.map(g => [g.index, g]));
  return Array.from(new Set(hw.launch_gpu_indices))
    .map(index => byId.get(index)).filter((g): g is GpuInfo => g !== undefined);
}

/** Capacity available for model placement, before dynamic memory pressure. */
export function assignedVramGiB(hw: HardwareSnapshot): number {
  if (hw.launch_gpu_indices === undefined || hw.is_apple_silicon) return hw.total_vram_gib ?? 0;
  return inferenceCards(hw).reduce((sum, g) => sum + (g.vram_total_mib || 0) / 1024, 0);
}

export function gpuInventoryKey(edition: AppEdition, hw?: HardwareSnapshot | null): string {
  if (!hw) return "";
  return JSON.stringify([
    edition, hw.driver_version, hw.nvidia_kernel_flavor, hw.driver_installed,
    hw.gpu_inventory_complete, hw.gpu_driver_degraded, hw.gpu_count, hw.compute_gpu_count,
    hw.launch_gpu_indices, boardKeys(hw.gpus), boardKeys(hw.unavailable_gpus), boardKeys(hw.bare_gpus),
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

/** Only offer optimizations for assigned hardware. Rollback is host-wide. */
export function gpuTools(edition: AppEdition, hw: HardwareSnapshot | null, hyperSupported: boolean,
                         unlock?: {active?: boolean; installed_pending_reboot?: boolean; hardware_supported?: boolean},
                         rollback = false) {
  const assigned = edition === "macos" || hw?.is_apple_silicon ? [] : inferenceCards(hw).filter(g => !g.unified_memory);
  const linux = edition === "linux" && !hw?.is_apple_silicon;
  const volta = assigned.some(g => g.volta_revive_supported);
  const hyper = linux && hyperSupported && hw?.gpu_inventory_complete !== false && assigned.length > 0;
  const showUnlock = linux && Boolean(rollback || unlock?.active || unlock?.installed_pending_reboot ||
    (unlock?.hardware_supported && assigned.some(g => g.gpu_unlock_supported)));
  return {
    volta, hyper, showUnlock,
    unlockLabel: unlock?.active ? "模块已加载" : unlock?.installed_pending_reboot ? "已安装，未加载" : "未加载",
  };
}

/** Compare physical identity and order, not only the number of boards. */
export function sameCheckedCards(cards: GpuInfo[], requested: string, result: MultiGpuTestResult): boolean {
  if (!requested || !result.ok || !Number.isFinite(result.free_vram_gib) || result.free_vram_gib <= 0) return false;
  const ordered = requested.split(",").map(Number);
  if (new Set(ordered).size !== ordered.length || ordered.length !== result.gpu_count ||
      result.selected_gpus?.length !== ordered.length) return false;
  return ordered.every((id, i) => {
    const before = cards.find(g => g.index === id);
    const after = result.selected_gpus[i];
    if (!before || !after || after.index !== id || !Number.isFinite(after.vram_total_gib) ||
        !Number.isFinite(after.vram_free_gib) || after.vram_free_gib <= 0 ||
        after.vram_total_gib < after.vram_free_gib) return false;
    return before.name === after.name && (before.gpu_uuid || "").toLowerCase() === (after.gpu_uuid || "").toLowerCase();
  });
}

/** Display only current, usable suggestions. A boot module affects all physical cards. */
export function hardwareOffer(edition: AppEdition, hw: HardwareSnapshot | null, addons?: AddonItem[]) {
  if (edition !== "linux" || !hw?.gpu_inventory_complete || hw.gpu_driver_degraded ||
      hw.is_apple_silicon || hw.unavailable_gpus?.length) return;
  const cards = inferenceCards(hw);
  return addons?.find(a => {
    if (!a.available_on_edition || a.installed || !a.recommendation || !a.gpu_name) return false;
    if (a.id === "volta_revive")
      return a.recommendation === "recommended" && a.can_install && a.plan_id &&
        hw.nvidia_kernel_flavor === "proprietary" && /^580(?:\.|$)/.test(hw.driver_version || "") &&
        cards.some(g => g.volta_revive_supported && g.name === a.gpu_name);
    return a.id === "gpu_unlock" && hw.nvidia_kernel_flavor === "open" &&
      cards.length === (hw.bare_gpus?.length || hw.gpus.length) && cards.some(g => g.name === a.gpu_name) &&
      cards.every(g => g.gpu_unlock_supported && !g.volta_revive_supported &&
        (a.recommendation === "experimental" || g.gpu_unlock_status === "Stable"));
  });
}
