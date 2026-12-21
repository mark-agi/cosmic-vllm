import type { GpuInfo } from "../types";

function matchHardwareGpuId(gpuName: string, totalVramGib: number): string {
  const n = gpuName.toLowerCase();
  if (n.includes("apple")) {
    // The renderer receives the Metal working set separately from physical RAM.
    const chip = /\bapple\s+(m[1-4])(?:\s+(pro|max|ultra))?\b/.exec(n);
    if (!chip) return "";
    const supported: Record<string, number[]> = {
      m1: [8, 16], m2: [8, 16, 24], m3: [8, 16, 24], m4: [16, 24, 32],
      m3_ultra: [256, 512], m4_pro: [48], m4_max: [64, 128],
    };
    const family = chip[2] ? `${chip[1]}_${chip[2]}` : chip[1];
    const size = Math.round(totalVramGib);
    return supported[family]?.includes(size) ? `apple_${family}_${size}g` : "";
  }
  if (n.includes("b200")) return "b200_192g";
  if (n.includes("h200")) return "h200_141g";
  if (n.includes("h800")) return "h800_80g";
  if (n.includes("h100")) return "h100_80g";
  if (n.includes("h20")) return totalVramGib >= 120 ? "h20_141g" : "h20_96g";
  if (n.includes("a100")) return totalVramGib >= 60 ? "a100_80g" : "a100_40g";
  if (n.includes("6000 ada")) return "rtx_6000_ada_48g";
  if (n.includes("l40s")) return "l40s_48g";
  if (n.includes("l40")) return "l40_48g";
  if (n.includes("l20")) return "l20_48g";
  if (n.includes("l4")) return "l4_24g";
  if (n.includes("a10")) return "a10_24g";
  if (n.includes("v100") && n.includes("sxm2")) return totalVramGib >= 24 ? "v100_sxm2_32g" : "v100_sxm2_16g";
  if (n.includes("v100")) return totalVramGib >= 24 ? "v100_32g" : "v100_16g";
  if (n.includes("p40")) return "tesla_p40_24g";
  if (n.includes("p100")) return "tesla_p100_16g";
  if (n.includes("t4")) return "tesla_t4_16g";
  if (n.includes("5090d")) return "rtx_5090dv2_24g";
  if (n.includes("5090")) return "rtx_5090_32g";
  if (n.includes("5080")) return "rtx_5080_16g";
  if (n.includes("5070 ti")) return "rtx_5070ti_16g";
  if (n.includes("5060 ti")) return "rtx_5060ti_16g";
  if (n.includes("4090d")) return totalVramGib >= 36 ? "rtx_4090d_48g" : "rtx_4090d_24g";
  if (n.includes("4090")) return totalVramGib >= 36 ? "rtx_4090_48g" : "rtx_4090_24g";
  if (n.includes("4080 super")) return totalVramGib >= 24 ? "rtx_4080s_32g" : "rtx_4080s_16g";
  if (n.includes("4080")) return totalVramGib >= 24 ? "rtx_4080_32g" : "rtx_4080_16g";
  if (n.includes("4070 ti")) return "rtx_4070ti_16g";
  if (n.includes("4070")) return "rtx_4070_12g";
  if (n.includes("4060 ti")) return "rtx_4060ti_16g";
  if (n.includes("3090")) return "rtx_3090_24g";
  if (n.includes("3080 ti")) return "";
  if (n.includes("3080")) return totalVramGib >= 16 ? "rtx_3080_20g" : "rtx_3080_10g";
  if (n.includes("3070")) return "rtx_3070_8g";
  if (n.includes("3060")) return "rtx_3060_12g";
  if (n.includes("2080 ti")) return totalVramGib >= 16 ? "rtx_2080ti_22g" : "rtx_2080ti_11g";
  return "";
}

export function calculatorCards(cards: Pick<GpuInfo, "name" | "vram_total_mib" | "compute_available" | "unified_memory">[], unifiedRamGib?: number) {
  const groups = new Map<string, number>();
  const skipped: string[] = [];
  for (const card of cards) {
    const apple = card.unified_memory || /\bapple\s+m\d/i.test(card.name);
    const size = apple && unifiedRamGib !== undefined ? unifiedRamGib : card.vram_total_mib / 1024;
    const key = matchHardwareGpuId(card.name, size);
    const nominal = Number(key.match(/_(\d+)g$/)?.[1]);
    if (!key || card.compute_available === false || !Number.isFinite(size) ||
        Math.abs(size - nominal) > Math.max(0.5, nominal * 0.03)) {
      skipped.push(card.name);
      continue;
    }
    groups.set(key, (groups.get(key) || 0) + 1);
  }
  const [primary, ...extra] = Array.from(groups, ([gpu_model, gpu_count]) => ({gpu_model, gpu_count}));
  return {primary, extra, skipped};
}
