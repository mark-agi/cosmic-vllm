import React, { useEffect, useMemo, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api } from "../lib/api";
import type { AppEdition, HardwareCalcPayload, HardwareSnapshot } from "../types";
import { IconBolt, IconDownload, IconRefresh, IconSearch } from "../components/Icons";
import { ApplePillDropdown } from "../components/ApplePillDropdown";

interface Props {
  hardware: HardwareSnapshot | null;
  edition: AppEdition;
  onRefreshDownloads?: () => void;
  onNavigateToDiscover?: () => void;
}

function parseIntStrict(raw: string, fallback: number, min: number, max: number): number {
  const digits = raw.replace(/[^0-9]/g, "");
  if (!digits) return fallback;
  const n = Number.parseInt(digits, 10);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

function matchHardwareGpuId(gpuName: string, totalVramGib: number): string {
  const n = gpuName.toLowerCase();
  if (n.includes("apple")) {
    if (n.includes("ultra")) return totalVramGib >= 400 ? "apple_m3_ultra_512g" : "apple_m3_ultra_256g";
    if (n.includes("max")) return totalVramGib >= 96 ? "apple_m4_max_128g" : "apple_m4_max_64g";
    if (n.includes("pro")) return "apple_m4_pro_48g";
    if (n.includes("m4") || n.includes("m5")) return totalVramGib >= 20 ? "apple_m4_24g" : "apple_m4_16g";
    if (n.includes("m3")) return "apple_m3_24g";
    if (n.includes("m2")) return "apple_m2_24g";
    return "apple_m1_16g";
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
  if (n.includes("3080")) return totalVramGib >= 16 ? "rtx_3080_20g" : "rtx_3080_10g";
  if (n.includes("3070")) return "rtx_3070_8g";
  if (n.includes("3060")) return "rtx_3060_12g";
  if (n.includes("2080 ti")) return totalVramGib >= 16 ? "rtx_2080ti_22g" : "rtx_2080ti_11g";
  return "rtx_3080_20g";
}

export const CalculatorView: React.FC<Props> = ({ hardware, edition, onRefreshDownloads, onNavigateToDiscover }) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const autoSyncedRef = useRef(false);

  const [gpuModel, setGpuModel] = useState("rtx_4090_48g");
  const [gpuFilter, setGpuFilter] = useState("");
  const [gpuCountStr, setGpuCountStr] = useState("1");
  const [ramGbStr, setRamGbStr] = useState("128");
  const [ramType, setRamType] = useState<"ddr4" | "ddr5">("ddr5");
  const [ramChannelsStr, setRamChannelsStr] = useState("4");
  const [pcieGen, setPcieGen] = useState<number>(4);
  const [ssdGbStr, setSsdGbStr] = useState("1000");
  const [hddGbStr, setHddGbStr] = useState("4000");
  const [concurrencyStr, setConcurrencyStr] = useState("1");
  const [contextTier, setContextTier] = useState<"min" | "mid" | "max">("mid");
  const [quantLevel, setQuantLevel] = useState<"q4" | "q8" | "fp16">("q4");
  const [archFilter, setArchFilter] = useState<"all" | "dense" | "moe">("moe");
  const [inferenceMode, setInferenceMode] = useState<
    "auto" | "cosmic_turbo" | "cosmic_compress" | "cosmic_hyper" | "cosmic_universe" | "standard" | "vllm"
  >("auto");
  const [customParamsStr, setCustomParamsStr] = useState("35");
  const [customIsMoe, setCustomIsMoe] = useState(true);
  const [customActiveStr, setCustomActiveStr] = useState("3");
  const [gpuUnlock, setGpuUnlock] = useState<boolean>(edition === "linux");
  const [onlyRunnable, setOnlyRunnable] = useState<boolean>(false);

  const [data, setData] = useState<HardwareCalcPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [dlBusyId, setDlBusyId] = useState<string | null>(null);
  const [dlToast, setDlToast] = useState<{ ok: boolean; msg: string } | null>(null);

  const gpuCount = parseIntStrict(gpuCountStr, 1, 1, 64);
  const ramGb = parseIntStrict(ramGbStr, 128, 8, 16384);
  const ramChannels = parseIntStrict(ramChannelsStr, 4, 1, 24);
  const ssdGb = parseIntStrict(ssdGbStr, 1000, 0, 65536);
  const hddGb = parseIntStrict(hddGbStr, 4000, 0, 131072);
  const concurrency = parseIntStrict(concurrencyStr, 1, 1, 256);
  const parsedCustomB = (() => {
    const n = Number.parseFloat(customParamsStr);
    return Number.isFinite(n) && n > 0 ? Math.max(0.1, Math.min(5000, n)) : null;
  })();
  const parsedCustomActiveB = (() => {
    if (!customIsMoe || !customActiveStr.trim()) return null;
    const n = Number.parseFloat(customActiveStr);
    return Number.isFinite(n) && n > 0 ? n : null;
  })();

  const syncFromLocalHardware = () => {
    if (!hardware) return;
    const g0 = hardware.gpus?.[0];
    if (g0) {
      const perCardVram = g0.vram_total_mib / 1024;
      setGpuModel(matchHardwareGpuId(g0.name, perCardVram));
      setGpuCountStr(String(Math.max(1, hardware.gpus.length)));
      setPcieGen(Math.max(3, Math.min(5, g0.pcie_gen || 4)));
    }
    setRamGbStr(String(Math.max(8, Math.round(hardware.ram.total_gib))));
    const totalDiskGb = hardware.disks.reduce((acc, d) => acc + d.total_gib, 0);
    if (totalDiskGb > 0) {
      setSsdGbStr(String(Math.min(8000, Math.round(totalDiskGb))));
    }
  };

  // Auto-detect local host hardware once when telemetry arrives (zero fake default!)
  useEffect(() => {
    if (!hardware || autoSyncedRef.current) return;
    autoSyncedRef.current = true;
    syncFromLocalHardware();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hardware]);

  useEffect(() => {
    let alive = true;
    const timer = window.setTimeout(() => {
      setLoading(true);
      api
        .estimateHardware({
          gpu_model: gpuModel,
          gpu_count: gpuCount,
          ram_gb: ramGb,
          pcie_gen: pcieGen,
          ram_type: ramType,
          ram_channels: ramChannels,
          ssd_gb: ssdGb,
          hdd_gb: hddGb,
          quant_level: quantLevel,
          concurrency,
          context_k: contextTier === "min" ? 8 : contextTier === "mid" ? 32 : 256,
          context_tier: contextTier,
          linux_gpu_unlock: gpuUnlock,
          edition,
          arch_filter: archFilter,
          inference_mode: inferenceMode,
          custom_params_b: parsedCustomB,
          custom_is_moe: customIsMoe,
          custom_active_b: parsedCustomActiveB,
        })
        .then((res) => {
          if (alive) setData(res);
        })
        .catch(() => {})
        .finally(() => {
          if (alive) setLoading(false);
        });
    }, 100);
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [
    gpuModel,
    gpuCount,
    ramGb,
    pcieGen,
    ramType,
    ramChannels,
    ssdGb,
    hddGb,
    quantLevel,
    concurrency,
    contextTier,
    gpuUnlock,
    edition,
    archFilter,
    inferenceMode,
    parsedCustomB,
    customIsMoe,
    parsedCustomActiveB,
  ]);

  const handleQuickDownloadModel = async (rowId: string, repoId: string, modelLabel: string) => {
    if (!repoId) return;
    setDlBusyId(rowId);
    setDlToast(null);
    try {
      const res = await api.hubQuickDownload("modelscope", repoId);
      const selected = res.selected_files || [];
      setDlToast({
        ok: true,
        msg:
          selected.length > 1
            ? `已为「${modelLabel}」开始下载（共 ${selected.length} 个文件），完成后自动入库`
            : `已为「${modelLabel}」加入下载队列：${selected[0]?.name || repoId}`,
      });
      onRefreshDownloads?.();
    } catch (e) {
      setDlToast({
        ok: false,
        msg: `一键下载失败 (${repoId})：${e instanceof Error ? e.message : String(e)}`,
      });
    } finally {
      setDlBusyId(null);
    }
  };

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.from(".calc-kpi", {
          y: 12,
          opacity: 0,
          duration: 0.34,
          stagger: 0.05,
          ease: "power2.out",
          clearProps: "transform,opacity",
        });
      });
    },
    { scope: rootRef },
  );

  const groupedGpus = useMemo(() => {
    const list = data?.catalog?.gpus || [];
    const q = gpuFilter.trim().toLowerCase();
    const filtered = q ? list.filter((g) => g.name.toLowerCase().includes(q) || g.id.toLowerCase().includes(q)) : list;
    const map = new Map<string, typeof list>();
    for (const item of filtered) {
      if (!map.has(item.group)) map.set(item.group, []);
      map.get(item.group)!.push(item);
    }
    return Array.from(map.entries());
  }, [data?.catalog?.gpus, gpuFilter]);

  const rows = useMemo(() => {
    const all = data?.models || [];
    return onlyRunnable ? all.filter((r) => r.status !== "insufficient") : all;
  }, [data?.models, onlyRunnable]);

  const intInputProps = (val: string, setter: (v: string) => void) => ({
    type: "text" as const,
    inputMode: "numeric" as const,
    pattern: "[0-9]*",
    className: "input input-num",
    value: val,
    onChange: (e: React.ChangeEvent<HTMLInputElement>) => setter(e.target.value.replace(/[^0-9]/g, "")),
  });

  const formatParams = (p: number) => (p >= 1000 ? `${(p / 1000).toFixed(p % 1000 === 0 ? 0 : 1)}T (${p}B)` : `${p}B`);
  const gpuSupportsUnlock = data?.inputs?.gpu_supports_unlock ?? true;
  const isAppleSelected = gpuModel.startsWith("apple_");

  // Keep inferenceMode clean when switching between Apple Silicon (2 modes) and NVIDIA GPUs
  useEffect(() => {
    if (isAppleSelected && !["auto", "cosmic_turbo", "standard"].includes(inferenceMode)) {
      setInferenceMode("auto");
    }
  }, [isAppleSelected, inferenceMode]);

  return (
    <div ref={rootRef} className="page-scroll scroll-area">
      <div className="page-header">
        <h1 className="page-title">算力计算器</h1>

        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          <button type="button" className="btn" onClick={syncFromLocalHardware} disabled={!hardware}>
            <IconRefresh size={14} />
            读取本机硬件
          </button>
          {edition !== "macos" && !isAppleSelected && (
            <button
              type="button"
              className={`btn ${gpuUnlock && gpuSupportsUnlock ? "btn-primary" : ""}`}
              onClick={() => setGpuUnlock((v) => !v)}
              title={data?.summary?.unlock_effect_note || "切换是否激活 GPU Unlock Prefill 首字算力解封"}
            >
              <IconBolt size={14} />
              {!gpuSupportsUnlock
                ? "GPU Unlock: 企业/50系免解封"
                : gpuUnlock
                  ? "GPU Unlock: 已开启 (Prefill +38%)"
                  : "GPU Unlock: 未开启"}
            </button>
          )}
        </div>
      </div>

      {/* Hardware Parameter Matrix */}
      <section className="glass-card hud-card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 14 }}>
          <div style={{ gridColumn: "span 2", minWidth: 260, display: "flex", flexDirection: "column", gap: 6 }}>
            <label style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>
              GPU 显卡型号
            </label>
            <div style={{ display: "grid", gridTemplateColumns: "150px minmax(0, 1fr)", gap: 8 }}>
              <div style={{ position: "relative" }}>
                <span
                  style={{
                    position: "absolute",
                    left: 10,
                    top: "50%",
                    transform: "translateY(-50%)",
                    color: "var(--ink-muted)",
                    display: "grid",
                    placeItems: "center",
                  }}
                >
                  <IconSearch size={13} />
                </span>
                <input
                  type="text"
                  className="input"
                  style={{ paddingLeft: 30, fontSize: 12 }}
                  placeholder="快速筛卡..."
                  value={gpuFilter}
                  onChange={(e) => setGpuFilter(e.target.value)}
                />
              </div>
              <ApplePillDropdown
                ariaLabel="选择 GPU 显卡型号"
                fullWidth
                maxMenuHeight={360}
                value={gpuModel}
                onChange={setGpuModel}
                options={groupedGpus.flatMap(([groupName, gpus]) =>
                  gpus.map((g) => ({
                    value: g.id,
                    label: `${g.name} · ${g.vram_gib}G`,
                    subtitle: `${g.bw_gbs} GB/s 显存带宽`,
                    group: groupName,
                  })),
                )}
              />
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <label style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>显卡数量 (张)</label>
            <input {...intInputProps(gpuCountStr, setGpuCountStr)} placeholder="1" />
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <label style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>系统内存 RAM (GB)</label>
            <input {...intInputProps(ramGbStr, setRamGbStr)} placeholder="128" />
          </div>

          <div style={{ gridColumn: "span 2", minWidth: 260, display: "flex", flexDirection: "column", gap: 6 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
              <label style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>
                内存代数与通道
              </label>
              <span style={{ fontSize: 11.5, fontFamily: "var(--font-mono)", fontWeight: 700, color: "var(--cyan-600)" }}>
                {data?.summary?.ram_bw_gbs || "—"} GB/s
              </span>
            </div>
            <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
              <div className="seg-pills">
                <button
                  type="button"
                  className={`seg-btn ${ramType === "ddr4" ? "active" : ""}`}
                  onClick={() => setRamType("ddr4")}
                >
                  DDR4
                </button>
                <button
                  type="button"
                  className={`seg-btn ${ramType === "ddr5" ? "active" : ""}`}
                  onClick={() => setRamType("ddr5")}
                >
                  DDR5
                </button>
              </div>
              <div className="seg-pills">
                {[2, 4, 8, 12].map((ch) => (
                  <button
                    key={ch}
                    type="button"
                    className={`seg-btn ${ramChannels === ch ? "active" : ""}`}
                    onClick={() => setRamChannelsStr(String(ch))}
                  >
                    {ch}通道
                  </button>
                ))}
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 5, minWidth: 84, flex: "0 0 88px" }}>
                <input {...intInputProps(ramChannelsStr, setRamChannelsStr)} placeholder="4" title="自定义内存通道数（整数）" />
                <span style={{ fontSize: 11.5, color: "var(--ink-muted)", whiteSpace: "nowrap" }}>通道</span>
              </div>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <label style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>PCIe 总线代数</label>
            <div className="seg-pills" style={{ width: "100%", justifyContent: "space-between" }}>
              {[3, 4, 5].map((g) => (
                <button
                  key={g}
                  type="button"
                  style={{ flex: 1 }}
                  className={`seg-btn ${pcieGen === g ? "active" : ""}`}
                  onClick={() => setPcieGen(g)}
                >
                  PCIe {g}.0
                </button>
              ))}
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <label style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>NVMe 固态 SSD (GB)</label>
            <input {...intInputProps(ssdGbStr, setSsdGbStr)} placeholder="1000" />
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <label style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>机械硬盘 HDD (GB)</label>
            <input {...intInputProps(hddGbStr, setHddGbStr)} placeholder="4000" />
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <label style={{ fontSize: 12, fontWeight: 700, color: "var(--cyan-600)" }}>并发用户数</label>
            <input {...intInputProps(concurrencyStr, setConcurrencyStr)} placeholder="1" />
          </div>

          <div style={{ gridColumn: "span 2", minWidth: 260, display: "flex", flexDirection: "column", gap: 6 }}>
            <label style={{ fontSize: 12, fontWeight: 700, color: "var(--cyan-600)" }}>
              上下文档位
            </label>
            <div className="seg-pills" style={{ width: "100%" }}>
              {(
                [
                  { id: "min", label: "最小可用 (4K–8K)" },
                  { id: "mid", label: "中等均衡 (32K–64K)" },
                  { id: "max", label: "拉满原生 (各模型满血)" },
                ] as const
              ).map((tier) => (
                <button
                  key={tier.id}
                  type="button"
                  style={{ flex: 1 }}
                  className={`seg-btn ${contextTier === tier.id ? "active" : ""}`}
                  onClick={() => setContextTier(tier.id)}
                >
                  {tier.label}
                </button>
              ))}
            </div>
          </div>

          <div style={{ gridColumn: "span 2", minWidth: 260, display: "flex", flexDirection: "column", gap: 6 }}>
            <label style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>模型量化压缩档位</label>
            <div className="seg-pills" style={{ width: "100%" }}>
              {(
                [
                  { id: "q4", label: "Q4 高压缩 (4-bit)" },
                  { id: "q8", label: "Q8 均衡 (8-bit)" },
                  { id: "fp16", label: "FP16 原生 (16-bit)" },
                ] as const
              ).map((q) => (
                <button
                  key={q.id}
                  type="button"
                  style={{ flex: 1 }}
                  className={`seg-btn ${quantLevel === q.id ? "active" : ""}`}
                  onClick={() => setQuantLevel(q.id)}
                >
                  {q.label}
                </button>
              ))}
            </div>
          </div>

          <div style={{ gridColumn: "span 2", minWidth: 260, display: "flex", flexDirection: "column", gap: 6 }}>
            <label style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>
              模型架构对比（稠密 Dense vs 稀疏 MoE）
            </label>
            <div className="seg-pills" style={{ width: "100%" }}>
              {(
                [
                  { id: "moe", label: "稀疏 MoE（推荐默认）" },
                  { id: "all", label: "全部对比 (MoE + 稠密)" },
                  { id: "dense", label: "仅看稠密 Dense" },
                ] as const
              ).map((a) => (
                <button
                  key={a.id}
                  type="button"
                  style={{ flex: 1 }}
                  className={`seg-btn ${archFilter === a.id ? "active" : ""}`}
                  onClick={() => setArchFilter(a.id)}
                >
                  {a.label}
                </button>
              ))}
            </div>
          </div>

          <div style={{ gridColumn: "1 / -1", display: "flex", flexDirection: "column", gap: 6 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <label style={{ fontSize: 12, fontWeight: 700, color: "var(--cyan-600)" }}>
                推理引擎模式
              </label>
              {data?.summary?.mode_note && (
                <span style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>{data.summary.mode_note}</span>
              )}
            </div>
            <div className="seg-pills" style={{ width: "100%", flexWrap: "wrap" }}>
              {(isAppleSelected
                ? ([
                    { id: "auto", label: "智能推荐" },
                    { id: "cosmic_turbo", label: "超极速模式" },
                    { id: "cosmic_compress", label: "适中模式" },
                    { id: "cosmic_universe", label: "超级压缩模式" },
                    { id: "standard", label: "llama.cpp 官方推理" },
                  ] as const)
                : ([
                    { id: "auto", label: "智能推荐" },
                    { id: "cosmic_turbo", label: "超极速模式" },
                    { id: "cosmic_compress", label: "适中模式" },
                    { id: "cosmic_universe", label: "超级压缩模式" },
                    { id: "standard", label: "llama.cpp 官方推理" },
                    { id: "vllm", label: "vLLM 官方推理" },
                  ] as const)
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  style={{ flex: "1 1 130px" }}
                  className={`seg-btn ${inferenceMode === m.id ? "active" : ""}`}
                  onClick={() => setInferenceMode(m.id)}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {(data?.inputs?.gpu_note || data?.summary?.unlock_effect_note || data?.summary?.pcie_effect_note) && (
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", paddingTop: 8, borderTop: "1px solid var(--line)" }}>
            {data?.inputs?.gpu_note && <span className="tag cyan">{data.inputs.gpu_note}</span>}
            {data?.summary?.pcie_effect_note && <span className="tag">{data.summary.pcie_effect_note}</span>}
            {data?.summary?.unlock_effect_note && <span className="tag">{data.summary.unlock_effect_note}</span>}
          </div>
        )}
      </section>

      {/* 4 Live Computed KPI Tiles */}
      <div className="grid-4">
        <div className="kpi-tile calc-kpi">
          <div className="kpi-label">统一可用算力池 (显存 + 内存)</div>
          <div className="kpi-value">{data ? `${data.summary.unified_pool_gib} GiB` : "—"}</div>
          <div className="kpi-sub">
            VRAM {data?.inputs.total_vram_gib || 0}G ({data?.summary.vram_bw_gbs || 0} GB/s) · {ramType.toUpperCase()} {ramChannels}通道{" "}
            {data?.summary.ram_bw_gbs || 0} GB/s · PCIe {data?.summary.pcie_bw_gbs || 0} GB/s
          </div>
        </div>
        <div className="kpi-tile calc-kpi">
          <div className="kpi-label">最高可流畅部署参数量</div>
          <div className="kpi-value" style={{ color: "var(--cyan-600)" }}>
            {data ? (data.summary.max_deployable_b > 0 ? formatParams(data.summary.max_deployable_b) : "不足") : "—"}
          </div>
          <div className="kpi-sub">
            {data?.summary.max_vram_only_b !== undefined && data?.summary.max_pool_b !== undefined
              ? `全显存最高 ~${formatParams(data.summary.max_vram_only_b)} · 显存+内存混跑 ~${formatParams(data.summary.max_pool_b)}`
              : `${data?.inputs.gpu_count || 1} × ${data?.inputs.gpu_name || "GPU"} · ${quantLevel.toUpperCase()}`}
          </div>
        </div>
        <div className="kpi-tile calc-kpi">
          <div className="kpi-label">单人独享峰值速度</div>
          <div className="kpi-value" style={{ color: "var(--ok)" }}>
            {data ? `${data.summary.peak_tps} tok/s` : "—"}
          </div>
          <div className="kpi-sub">
            全显存驻留 · {data?.inputs.linux_gpu_unlock ? "GPU Unlock Prefill +38%" : "标准计算内核"}
          </div>
        </div>
        <div className="kpi-tile calc-kpi">
          <div className="kpi-label">{concurrency} 路并发合计总吞吐</div>
          <div className="kpi-value" style={{ color: "var(--indigo-500)" }}>
            {data ? `${data.summary.peak_total_tps} tok/s` : "—"}
          </div>
          <div className="kpi-sub">
            {concurrency} 人全部总和（非单人速度）· {contextTier === "min" ? "最小档" : contextTier === "mid" ? "中等档" : "满血档"}
          </div>
        </div>
      </div>

      {/* Custom Arbitrary-B Model Simulator */}
      {(() => {
        const cm = data?.custom_model;
        const statusTone =
          cm?.status === "ready"
            ? { color: "var(--ok)", border: "rgba(31, 138, 76, 0.28)", bg: "var(--ok-soft)", tag: "ok" }
            : cm?.status === "playable"
              ? { color: "var(--accent)", border: "var(--accent-border)", bg: "var(--accent-soft)", tag: "cyan" }
              : cm?.status === "slow"
                ? { color: "var(--warn)", border: "rgba(154, 85, 52, 0.28)", bg: "var(--warn-soft)", tag: "warn" }
                : { color: "var(--danger)", border: "rgba(192, 57, 43, 0.28)", bg: "var(--danger-soft)", tag: "danger" };
        const quickSizes: { label: string; b: string; moe: boolean; active?: string }[] = [
          { label: "35B MoE", b: "35", moe: true, active: "3" },
          { label: "80B MoE", b: "80", moe: true, active: "6" },
          { label: "125B MoE", b: "125", moe: true, active: "10" },
          { label: "235B MoE", b: "235", moe: true, active: "22" },
          { label: "671B MoE", b: "671", moe: true, active: "37" },
          { label: "27B 稠密", b: "27", moe: false },
        ];
        return (
          <section className="glass-card" style={{ padding: "18px 20px", display: "flex", flexDirection: "column", gap: 14 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <div>
                <h2 style={{ margin: 0, fontSize: 15.5, fontWeight: 800 }}>自定义任意参数量模型测算器</h2>
                <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 2 }}>
                  输入任意模型参数规模（如 5B、27B、42B、500B），实时按当前硬件算力池计算单人独享速度与是否内存不足
                </div>
              </div>
              {data?.summary && (
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  <span className="tag ok">
                    全显存上限 ~{formatParams(data.summary.max_vram_only_b ?? data.summary.max_deployable_b)}
                  </span>
                  <span className="tag cyan">
                    显存+内存混跑上限 ~{formatParams(data.summary.max_pool_b ?? data.summary.max_deployable_b)}
                  </span>
                </div>
              )}
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(185px, 1fr))", gap: 10, alignItems: "end" }}>
              <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                <label style={{ fontSize: 11.5, fontWeight: 700, color: "var(--ink-secondary)" }}>模型总参数量 (B)</label>
                <div style={{ position: "relative" }}>
                  <input
                    className="input"
                    type="number"
                    min={0.1}
                    max={5000}
                    step={0.5}
                    value={customParamsStr}
                    onChange={(e) => setCustomParamsStr(e.target.value)}
                    placeholder="如 27 / 5 / 500"
                    style={{ width: "100%", paddingRight: 30, fontFamily: "var(--font-mono)", fontWeight: 700 }}
                  />
                  <span
                    style={{
                      position: "absolute",
                      right: 10,
                      top: "50%",
                      transform: "translateY(-50%)",
                      fontSize: 12,
                      fontWeight: 700,
                      color: "var(--ink-muted)",
                      pointerEvents: "none",
                    }}
                  >
                    B
                  </span>
                </div>
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                <label style={{ fontSize: 11.5, fontWeight: 700, color: "var(--ink-secondary)" }}>模型架构</label>
                <div className="seg-pills" style={{ width: "100%" }}>
                  <button
                    type="button"
                    style={{ flex: 1 }}
                    className={`seg-btn ${!customIsMoe ? "active" : ""}`}
                    onClick={() => setCustomIsMoe(false)}
                  >
                    稠密 Dense
                  </button>
                  <button
                    type="button"
                    style={{ flex: 1 }}
                    className={`seg-btn ${customIsMoe ? "active" : ""}`}
                    onClick={() => setCustomIsMoe(true)}
                  >
                    稀疏 MoE
                  </button>
                </div>
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                <label style={{ fontSize: 11.5, fontWeight: 700, color: "var(--ink-secondary)" }}>
                  激活参数 B {customIsMoe ? "(可留空自动推算)" : "(稠密即总参)"}
                </label>
                <input
                  className="input"
                  type="number"
                  min={0.1}
                  max={5000}
                  step={0.5}
                  disabled={!customIsMoe}
                  value={customIsMoe ? customActiveStr : ""}
                  onChange={(e) => setCustomActiveStr(e.target.value)}
                  placeholder={customIsMoe && cm ? `自动约 ${cm.active_b}B` : "同总参数量"}
                  style={{ width: "100%", fontFamily: "var(--font-mono)", opacity: customIsMoe ? 1 : 0.55 }}
                />
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                <label style={{ fontSize: 11.5, fontWeight: 700, color: "var(--ink-secondary)" }}>常用非标准档位速试</label>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  {quickSizes.map((q) => {
                    const active = customParamsStr === q.b && customIsMoe === q.moe;
                    return (
                      <button
                        key={q.label}
                        type="button"
                        className={`btn btn-sm ${active ? "btn-primary" : "btn-ghost"}`}
                        style={{ height: 32, padding: "0 10px", fontSize: 12 }}
                        onClick={() => {
                          setCustomParamsStr(q.b);
                          setCustomIsMoe(q.moe);
                          setCustomActiveStr(q.active || "");
                        }}
                      >
                        {q.label}
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            {cm && (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div
                  style={{
                    padding: "10px 14px",
                    borderRadius: 12,
                    border: `1px solid ${statusTone.border}`,
                    background: statusTone.bg,
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 10,
                    flexWrap: "wrap",
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <span className={`tag ${statusTone.tag}`} style={{ fontWeight: 800 }}>
                      {cm.tier_label}
                    </span>
                    <span style={{ fontSize: 13, fontWeight: 700, color: statusTone.color }}>{cm.verdict}</span>
                  </div>
                  <span style={{ fontSize: 11.5, color: "var(--ink-muted)", fontFamily: "var(--font-mono)" }}>
                    {formatParams(cm.params_b)} {cm.is_moe ? `MoE (激活 ${cm.active_b}B)` : "Dense"} · {quantLevel.toUpperCase()} · {cm.mode_label}
                  </span>
                </div>

                <div className="grid-4">
                  <div className="kpi-tile" style={{ padding: "12px 14px" }}>
                    <div className="kpi-label">单人独享生成速度</div>
                    <div className="kpi-value" style={{ fontSize: 22, color: cm.status === "insufficient" ? "var(--danger)" : statusTone.color }}>
                      {cm.status === "insufficient" ? "内存不足" : `${cm.decode_tps} tok/s`}
                    </div>
                    <div className="kpi-sub" style={{ fontFamily: "var(--font-mono)" }}>
                      {cm.status === "insufficient"
                        ? `约差 ${cm.shortfall_gib} GiB 统一算力池`
                        : `小 ${cm.context_tiers.min.decode_tps} / 中 ${cm.context_tiers.mid.decode_tps} / 满 ${cm.context_tiers.max.decode_tps}`}
                    </div>
                  </div>
                  <div className="kpi-tile" style={{ padding: "12px 14px" }}>
                    <div className="kpi-label">模型权重 / KV 占用</div>
                    <div className="kpi-value" style={{ fontSize: 22 }}>
                      {cm.size_gib} GiB
                    </div>
                    <div className="kpi-sub">
                      KV {cm.kv_cache_gib}G ({cm.applied_ctx_k}K 上下文) · 显存命中 {cm.vram_hit_pct}%
                    </div>
                  </div>
                  <div className="kpi-tile" style={{ padding: "12px 14px" }}>
                    <div className="kpi-label">首字 Prefill / 最大并发</div>
                    <div className="kpi-value" style={{ fontSize: 22 }}>
                      {cm.status === "insufficient" ? "—" : `${cm.prefill_tps} tok/s`}
                    </div>
                    <div className="kpi-sub">
                      {cm.status === "insufficient"
                        ? `需至少 ${(cm.size_gib + cm.kv_cache_gib + 1.5).toFixed(1)} GiB 显存+内存`
                        : `最高可承接 ${cm.max_concurrency} 路并发 · 原生 ${cm.native_max_ctx_k}K`}
                    </div>
                  </div>
                  <div className="kpi-tile" style={{ padding: "12px 14px" }}>
                    <div className="kpi-label">{concurrency} 路并发总吞吐 / 加载</div>
                    <div className="kpi-value" style={{ fontSize: 22, color: "var(--indigo-500)" }}>
                      {cm.status === "insufficient" ? "—" : `${cm.total_concurrent_tps} tok/s`}
                    </div>
                    <div className="kpi-sub">
                      {cm.status === "insufficient"
                        ? cm.storage_note
                        : `单人 ${cm.concurrent_per_user_tps} tok/s · 冷加载约 ${cm.load_seconds}s`}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </section>
        );
      })()}

      {dlToast && (
        <div
          className="glass-card"
          style={{
            padding: "11px 15px",
            borderColor: dlToast.ok ? "rgba(5,150,105,0.36)" : "rgba(220,38,38,0.36)",
            color: dlToast.ok ? "var(--ok)" : "var(--danger)",
            fontSize: 13,
            fontWeight: 600,
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 10,
            flexWrap: "wrap",
          }}
        >
          <span>{dlToast.msg}</span>
          {dlToast.ok && onNavigateToDiscover && (
            <button type="button" className="btn btn-primary btn-sm" onClick={onNavigateToDiscover}>
              前往模型广场查看进度 →
            </button>
          )}
        </div>
      )}

      {/* Reference Benchmark Table 0.5B -> 3000B */}
      <section style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <h2 style={{ margin: 0, fontSize: 16, fontWeight: 800 }}>常见模型参数量参考对照表 (0.5B → 3000B)</h2>
            <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>代表模型参考，任意非标准参数量请在上方自定义测算</span>
            {loading && <span className="tag cyan">测算中...</span>}
          </div>
          <div className="seg-pills">
            <button
              type="button"
              className={`seg-btn ${!onlyRunnable ? "active" : ""}`}
              onClick={() => setOnlyRunnable(false)}
            >
              全部 {data?.models.length || 19} 档
            </button>
            <button
              type="button"
              className={`seg-btn ${onlyRunnable ? "active" : ""}`}
              onClick={() => setOnlyRunnable(true)}
            >
              仅看可部署
            </button>
          </div>
        </div>

        <div className="glass-table-wrap">
          <table className="glass-table">
            <thead>
              <tr>
                <th>参数规模 & 代表模型</th>
                <th>权重 / KV</th>
                <th>状态 / 模式</th>
                <th>三档上下文单人速度</th>
                <th>首字 / 并发上限</th>
                <th>{concurrency}路总吞吐</th>
                <th>加载耗时</th>
                <th style={{ textAlign: "right" }}>一键下载</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const badgeCls =
                  r.status === "ready"
                    ? "ok"
                    : r.status === "playable"
                      ? "cyan"
                      : r.status === "slow"
                        ? "warn"
                        : "danger";
                const speedBarPct = Math.min(100, Math.round((Math.log10(Math.max(1, r.decode_tps)) / 2.7) * 100));
                const tiers = r.context_tiers;
                return (
                  <tr key={r.id} style={{ opacity: r.status === "insufficient" ? 0.56 : 1 }}>
                    <td>
                      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <span style={{ fontWeight: 800, fontFamily: "var(--font-mono)" }}>
                          {r.params_b >= 1000 ? `${r.params_b / 1000}T` : `${r.params_b}B`}
                        </span>
                        <span className={`tag ${r.is_moe ? "indigo" : ""}`} style={{ height: 20, fontSize: 10.5 }}>
                          {r.is_moe ? `MoE ${r.active_b}B` : "稠密"}
                        </span>
                      </div>
                      <div style={{ fontSize: 11.5, color: "var(--ink-muted)", marginTop: 2 }}>{r.example}</div>
                    </td>
                    <td style={{ fontFamily: "var(--font-mono)", fontWeight: 700, whiteSpace: "nowrap" }}>
                      <div>{r.size_gib} GiB</div>
                      <div style={{ fontSize: 10.5, fontWeight: 500, color: "var(--ink-muted)" }}>
                        KV {r.kv_cache_gib ?? "—"}G
                      </div>
                    </td>
                    <td>
                      <div style={{ display: "flex", flexDirection: "column", gap: 3, alignItems: "flex-start" }}>
                        <span className={`tag ${badgeCls}`} style={{ height: 21, fontSize: 11 }}>
                          {r.tier_label}
                        </span>
                        <span style={{ fontSize: 11, color: "var(--ink-muted)" }}>{r.mode_label}</span>
                      </div>
                    </td>
                    <td>
                      {r.status === "insufficient" ? (
                        <span style={{ color: "var(--ink-muted)" }}>—</span>
                      ) : (
                        <div style={{ minWidth: 164 }}>
                          <div style={{ fontFamily: "var(--font-mono)", fontWeight: 800, color: "var(--cyan-600)" }}>
                            {r.decode_tps} tok/s{" "}
                            <span style={{ fontSize: 10.5, fontWeight: 600, color: "var(--ink-muted)" }}>
                              ({r.applied_ctx_k ?? r.max_context_k}K / 原生{r.native_max_ctx_k || r.max_context_k}K)
                            </span>
                          </div>
                          <div className="progress-track" style={{ height: 4, marginTop: 4 }}>
                            <div className="progress-fill" style={{ width: `${speedBarPct}%` }} />
                          </div>
                          {tiers && (
                            <div style={{ fontSize: 10.5, fontFamily: "var(--font-mono)", color: "var(--ink-muted)", marginTop: 4, whiteSpace: "nowrap" }}>
                              低{tiers.min.ctx_k}K:{tiers.min.decode_tps} · 中{tiers.mid.ctx_k}K:{tiers.mid.decode_tps} · 满{tiers.max.ctx_k}K:{tiers.max.decode_tps}
                            </div>
                          )}
                        </div>
                      )}
                    </td>
                    <td style={{ fontFamily: "var(--font-mono)", fontWeight: 700, whiteSpace: "nowrap" }}>
                      {r.prefill_tps > 0 ? (
                        <div>
                          <span>首字 {r.prefill_tps} t/s</span>
                          <div style={{ fontSize: 10.5, color: r.unlock_applied ? "var(--ok)" : "var(--ink-muted)", fontWeight: 600 }}>
                            上限 {r.max_concurrency} 路{r.unlock_applied ? " · Unlock +38%" : ""}
                          </div>
                        </div>
                      ) : (
                        "—"
                      )}
                    </td>
                    <td style={{ fontFamily: "var(--font-mono)", fontWeight: 800, color: "var(--indigo-500)", whiteSpace: "nowrap" }}>
                      {r.total_concurrent_tps > 0 ? (
                        <div>
                          <div>{r.total_concurrent_tps} tok/s</div>
                          {concurrency > 1 && (
                            <div style={{ fontSize: 10.5, fontWeight: 600, color: "var(--ink-muted)" }}>
                              每人 {r.concurrent_per_user_tps} t/s
                            </div>
                          )}
                        </div>
                      ) : (
                        "—"
                      )}
                    </td>
                    <td style={{ whiteSpace: "nowrap" }}>
                      <div style={{ fontFamily: "var(--font-mono)", fontSize: 12 }}>
                        {r.load_seconds >= 60 ? `${(r.load_seconds / 60).toFixed(1)} 分钟` : `${r.load_seconds} 秒`}
                      </div>
                      <div style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>{r.storage_note}</div>
                    </td>
                    <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                      {r.repo_id && r.status !== "insufficient" ? (
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          disabled={dlBusyId === r.id}
                          onClick={() => void handleQuickDownloadModel(r.id, r.repo_id!, r.example)}
                          title={`一键从魔搭匹配最优量化并下载 ${r.repo_id}`}
                          style={{ whiteSpace: "nowrap" }}
                        >
                          <IconDownload size={12} />
                          {dlBusyId === r.id ? "匹配中..." : "一键下载"}
                        </button>
                      ) : (
                        <span style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                          {r.status === "insufficient" ? "算力不足" : "—"}
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
