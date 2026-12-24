import { inferenceCards } from "../lib/gpuInventory";
import { calculatorCards } from "../lib/calculatorHardware";
import React, { useEffect, useMemo, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api } from "../lib/api";
import type { AppEdition, HardwareCalcPayload, HardwareSnapshot } from "../types";
import { IconDownload, IconRefresh, IconSearch } from "../components/Icons";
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
  const [contextTier, setContextTier] = useState<"4k" | "8k" | "min" | "mid" | "max">("8k");
  const [quantLevel, setQuantLevel] = useState<"q2" | "q4" | "q8" | "fp16">("q4");
  const [archFilter, setArchFilter] = useState<"all" | "dense" | "moe">("all");
  const [inferenceMode, setInferenceMode] = useState<
    "auto" | "cosmic_turbo" | "cosmic_compress" | "cosmic_hyper" | "cosmic_universe" | "standard" | "vllm"
  >("auto");
  const [customParamsStr, setCustomParamsStr] = useState("35");
  const [customIsMoe, setCustomIsMoe] = useState(true);
  const [customActiveStr, setCustomActiveStr] = useState("3");
  const [extra, setExtra] = useState<{gpu_model: string; gpu_count: number}[]>([]);
  const [hardwareNote, setHardwareNote] = useState("");
  const [calcError, setCalcError] = useState("");
  const [weight, setWeight] = useState("");
  const manualWeight = Number(weight) > 0 && Number.isFinite(Number(weight)) ? Number(weight) : null;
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
    const allowed = inferenceCards(hardware);
    const ramTotalGib = hardware.ram?.total_gib ?? 0;
    const {primary, extra, skipped} = calculatorCards(allowed, ramTotalGib);
    setExtra(extra);
    if (primary) {
      setGpuModel(primary.gpu_model);
      setGpuCountStr(String(primary.gpu_count));
      const links = allowed.map(c => c.pcie_gen).filter(gen => gen > 0);
      if (links.length) setPcieGen(Math.max(3, Math.min(5, ...links)));
    }
    const space = Math.floor(Math.max(0, ...(hardware.disks || []).map(d => d.free_gib)));
    if (hardware.disks?.length) {
      setSsdGbStr(String(space));
      setHddGbStr("0");
    }
    setHardwareNote([
      !primary ? "未匹配本机 GPU，当前为手动示例" : "",
      allowed.length < hardware.gpus.length ? `未分配的 ${hardware.gpus.length - allowed.length} 张显卡未计入${allowed.length ? "，仅使用 " + allowed.map(g => g.name).join("、") : ""}` : "",
      skipped.length ? "未计入 " + skipped.join("、") : "",
      (primary?.gpu_model.startsWith("apple_") ? "统一内存仅计一次" : "内存通道和盘型需核对")
        + (hardware.disks?.length ? "，按单盘最大空闲空间估算" : ""),
    ].filter(Boolean).join(" · "));
    setRamGbStr(String(Math.max(8, Math.round(ramTotalGib))));
  };

  // Keep manual edits when telemetry refreshes.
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
          extra_gpus: extra,
          custom_weight_gib: manualWeight,
          ram_gb: ramGb,
          pcie_gen: pcieGen,
          ram_type: ramType,
          ram_channels: ramChannels,
          ssd_gb: ssdGb,
          hdd_gb: hddGb,
          quant_level: quantLevel,
          concurrency,
          context_k: contextTier === "4k" ? 4 : 8,
          context_tier: contextTier === "4k" || contextTier === "8k" ? "custom" : contextTier,
          linux_gpu_unlock: false,
          edition,
          arch_filter: archFilter,
          inference_mode: inferenceMode,
          custom_params_b: parsedCustomB,
          custom_is_moe: customIsMoe,
          custom_active_b: parsedCustomActiveB,
        })
        .then((res) => {
          if (alive) { setData(res); setCalcError(""); }
        })
        .catch(() => { if (alive) { setData(null); setCalcError("本次测算失败，请检查输入和本地服务。"); } })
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
    extra, manualWeight,
    edition,
    archFilter,
    inferenceMode,
    parsedCustomB,
    customIsMoe,
    parsedCustomActiveB,
  ]);

  const handleQuickDownloadModel = async (rowId: string, repoId: string, modelLabel: string, referenceBytes?: number | null) => {
    if (!repoId) return;
    setDlBusyId(rowId);
    setDlToast(null);
    try {
      const res = await api.hubQuickDownload("modelscope", repoId, "", "", referenceBytes);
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
    return onlyRunnable ? all.filter((r) => r.status !== "insufficient" && r.fits_storage !== false && r.fits_concurrency !== false) : all;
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

  const isAppleSelected = gpuModel.startsWith("apple_");

  // Keep inferenceMode clean when switching between Apple Silicon (2 modes) and NVIDIA GPUs
  useEffect(() => {
    if (isAppleSelected && !["auto", "cosmic_turbo", "cosmic_compress", "cosmic_universe", "standard"].includes(inferenceMode)) {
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
        </div>
      </div>
      {calcError && <div role="alert">{calcError}</div>}
      {hardwareNote && <div style={{fontSize:12, color:"var(--ink-secondary)"}}>{hardwareNote}</div>}
      {extra.length > 0 && (
        <div className="glass-card" style={{padding:"10px 14px",display:"flex",alignItems:"center",justifyContent:"space-between"}}>
          <strong>{data?.inputs.gpu_name} · 合计 {data?.inputs.total_vram_gib} GiB</strong>
          <button type="button" className="btn btn-sm" onClick={() => setExtra([])}>仅计算主卡组</button>
        </div>
      )}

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
                onChange={val => {setGpuModel(val); setExtra([]); setHardwareNote("已切换为手动配置");}}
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

          {isAppleSelected ? (
            <div style={{ gridColumn: "span 2", alignSelf: "center", minWidth: 0 }}>
              <strong>Apple 统一内存</strong>
              <div style={{ fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.6, marginTop: 6 }}>
                CPU 和 GPU 共用内存。下方容量已预留系统空间，启动时会再检查实时余量。
              </div>
            </div>
          ) : <>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <label style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>主卡组数量 (张)</label>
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

          </>}

          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <label style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>固态盘可用空间 (GiB)</label>
            <input {...intInputProps(ssdGbStr, setSsdGbStr)} placeholder="1000" />
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <label style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>机械盘可用空间 (GiB)</label>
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
                  { id: "4k", label: "4K" },
                  { id: "8k", label: "8K" },
                  { id: "mid", label: "中档" },
                  { id: "max", label: "容量上限" },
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
                  { id: "q2", label: "Q2" },
                  { id: "q4", label: "Q4" },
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
                  { id: "moe", label: "稀疏 MoE" },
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
                    { id: "cosmic_turbo", label: "速度模式 · Cosmic 极速引擎" },
                    { id: "cosmic_compress", label: "适中模式 · Cosmic 均衡引擎" },
                    { id: "cosmic_universe", label: "压缩模式 · Cosmic 压缩引擎" },
                    { id: "standard", label: "兼容模式 · Cosmic 原生推理核" },
                  ] as const)
                : ([
                    { id: "auto", label: "智能推荐" },
                    { id: "cosmic_turbo", label: "速度模式 · Cosmic 极速引擎" },
                    { id: "cosmic_compress", label: "适中模式 · Cosmic 均衡引擎" },
                    { id: "cosmic_universe", label: "压缩模式 · Cosmic 压缩引擎" },
                    { id: "cosmic_hyper", label: "极致模式 · Cosmic 专核引擎" },
                    { id: "standard", label: "兼容模式 · Cosmic 原生推理核" },
                    { id: "vllm", label: "并发模式 · Cosmic 并发推理核" },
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
          <div className="kpi-label">可用容量估算 (显存 + 内存)</div>
          <div className="kpi-value">{data ? `${data.summary.unified_pool_gib} GiB` : "—"}</div>
          <div className="kpi-sub">
            {isAppleSelected
              ? `统一内存 ${data?.inputs.total_vram_gib ?? "—"} GiB · ${data?.summary.vram_bw_gbs ?? "—"} GB/s`
              : `VRAM ${data?.inputs.total_vram_gib ?? "—"}G (${data?.summary.vram_bw_gbs ?? "—"} GB/s) · ${ramType.toUpperCase()} ${ramChannels}通道 ${data?.summary.ram_bw_gbs ?? "—"} GB/s · PCIe ${data?.summary.pcie_bw_gbs ?? "—"} GB/s`}
          </div>
        </div>
        <div className="kpi-tile calc-kpi">
          <div className="kpi-label">候选模型最大规模</div>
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
          <div className="kpi-label">候选模型最高估计解码速度</div>
          <div className="kpi-value" style={{ color: "var(--ok)" }}>
            {data ? `${data.summary.peak_tps} tok/s` : "—"}
          </div>
          <div className="kpi-sub">
            不含输入处理和启动时间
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
          { label: "80B MoE", b: "80", moe: true, active: "3.5" },
          { label: "125B MoE", b: "125", moe: true, active: "4.2" },
          { label: "235B MoE", b: "235", moe: true, active: "22" },
          { label: "671B MoE", b: "671", moe: true, active: "37" },
          { label: "27B 稠密", b: "27", moe: false },
        ];
        return (
          <section className="glass-card" style={{ padding: "18px 20px", display: "flex", flexDirection: "column", gap: 14 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <div>
                <h2 style={{ margin: 0, fontSize: 15.5, fontWeight: 800 }}>自定义模型</h2>
                <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 2 }}>
                  有模型文件时，填写所有分片的实际大小。读盘时间不含编译、缓存构建和预热。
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
                    onChange={(e) => { setCustomParamsStr(e.target.value); setWeight(""); }}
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

              <label style={{display:"grid",gap:5,fontSize:11.5,fontWeight:700,color:"var(--ink-secondary)"}}>
                实际权重 (GiB)
                <input className="input" type="number" min={0.01} step="any" value={weight}
                  placeholder="可选，默认按量化估算" onChange={e => setWeight(e.target.value)} />
              </label>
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
                          setWeight("");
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
                    <div className="kpi-label">单路解码估计</div>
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
                    <div className="kpi-label">输入处理 / 估算并发容量</div>
                    <div className="kpi-value" style={{ fontSize: 22 }}>
                      {cm.status === "insufficient" ? "—" : `${cm.prefill_tps} tok/s`}
                    </div>
                    <div className="kpi-sub">
                      {cm.status === "insufficient"
                        ? `需至少 ${(cm.size_gib + cm.kv_cache_gib + 1.5).toFixed(1)} GiB 显存+内存`
                        : `容量约 ${cm.max_concurrency} 路并发 · 原生 ${cm.native_max_ctx_k}K`}
                    </div>
                  </div>
                  <div className="kpi-tile" style={{ padding: "12px 14px" }}>
                    <div className="kpi-label">{concurrency} 路预计总吞吐 / 读盘</div>
                    <div className="kpi-value" style={{ fontSize: 22, color: "var(--indigo-500)" }}>
                      {cm.status === "insufficient" || cm.fits_concurrency === false ? "—" : `${cm.total_concurrent_tps} tok/s`}
                    </div>
                    <div className="kpi-sub">
                      {cm.status === "insufficient" || cm.fits_storage === false
                        ? cm.storage_note
                        : cm.fits_concurrency === false ? "目标并发超出容量"
                        : `单人 ${cm.concurrent_per_user_tps} tok/s · 仅读盘约 ${cm.load_seconds}s`}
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

        <div style={{fontSize:12,color:"var(--ink-secondary)",lineHeight:1.6}}>
          文件标记来自对应量化版本的实测大小。其余权重、解码和并发为估算值。输入处理速率不代表首字延迟。
        </div>
        <div className="glass-table-wrap">
          <table className="glass-table">
            <thead>
              <tr>
                <th>参数规模 & 代表模型</th>
                <th>权重 / KV</th>
                <th>状态 / 模式</th>
                <th>预估解码速度</th>
                <th>输入处理 / 并发容量</th>
                <th>{concurrency}路总吞吐</th>
                <th>纯读盘估算</th>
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
                      <div>{r.size_gib} GiB {r.weight_source === "file" && <small>文件</small>}</div>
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
                          <span>{r.prefill_tps} tok/s</span>
                          <div style={{ fontSize: 10.5, color: r.unlock_applied ? "var(--ok)" : "var(--ink-muted)", fontWeight: 600 }}>
                            容量约 {r.max_concurrency} 路
                          </div>
                        </div>
                      ) : (
                        "—"
                      )}
                    </td>
                    <td style={{ fontFamily: "var(--font-mono)", fontWeight: 800, color: "var(--indigo-500)", whiteSpace: "nowrap" }}>
                      {r.fits_concurrency === false && r.status !== "insufficient" ? "超过容量" : r.total_concurrent_tps > 0 ? (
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
                        {r.fits_storage === false ? "—" : r.load_seconds >= 60 ? `${(r.load_seconds / 60).toFixed(1)} 分钟` : `${r.load_seconds} 秒`}
                      </div>
                      <div style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>{r.storage_note}</div>
                    </td>
                    <td style={{ textAlign: "right", whiteSpace: "nowrap" }}>
                      {r.repo_id && r.status !== "insufficient" ? (
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          disabled={dlBusyId === r.id || r.fits_storage === false}
                          onClick={() => void handleQuickDownloadModel(r.id, r.repo_id!, r.example, r.reference_bytes)}
                          title={r.fits_storage === false ? "单盘可用空间不足" : r.reference_bytes ? "仅下载与测算大小一致的文件" : `一键从魔搭匹配最优量化并下载 ${r.repo_id}`}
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
