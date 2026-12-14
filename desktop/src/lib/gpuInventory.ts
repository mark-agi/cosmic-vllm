import type { AppEdition, DriverCheckResult, GpuIdentity, HardwareSnapshot } from "../types";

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
