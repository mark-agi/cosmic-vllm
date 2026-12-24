import { assignedVramGiB } from "../lib/gpuInventory";
import { LoadTiming } from "../components/LoadTiming";
import React, { useEffect, useMemo, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api, fmtBytes, formatEngineLabel } from "../lib/api";
import type { AppEdition, DownloadTask, HardwareSnapshot, LocalModel, MachineScanResult, MediaModelItem, MediaStudioStatus, RuntimeStatus } from "../types";
import {
  IconArrowUpRight,
  IconAvatar,
  IconCheck,
  IconDiscover,
  IconDownload,
  IconFolder,
  IconImage,
  IconLock,
  IconMic,
  IconModels,
  IconPlay,
  IconPlus,
  IconRefresh,
  IconSearch,
  IconStop,
  IconTrash,
  IconVideo,
  ModelAvatar,
} from "../components/Icons";

interface Props {
  edition?: AppEdition;
  models: LocalModel[];
  modelDirs: string[];
  hardware: HardwareSnapshot | null;
  runtime: RuntimeStatus | null;
  downloads?: DownloadTask[];
  onRefresh: () => void;
  onRefreshDownloads?: () => void;
  onLoadModelClick: (modelId: string) => void;
  onEject: () => void;
  onOpenMediaTab?: (subTab: "image" | "video" | "speech" | "avatar" | "engines") => void;
  onNavigateDiscover?: (repair?: LocalModel) => void;
}

type VaultModality = "all" | "llm" | "image" | "video" | "speech" | "digital_human";

function fmtCtx(ctx?: number): string {
  if (!ctx || ctx <= 0) return "64K";
  return ctx >= 1024 ? `${Math.round(ctx / 1024)}K` : String(ctx);
}

export const ModelsView: React.FC<Props> = ({
  edition = "windows",
  models,
  modelDirs,
  hardware,
  runtime,
  downloads = [],
  onRefresh,
  onRefreshDownloads,
  onLoadModelClick,
  onEject,
  onOpenMediaTab,
  onNavigateDiscover,
}) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [query, setQuery] = useState("");
  const [modality, setModality] = useState<VaultModality>("all");
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [retryingGroupKey, setRetryingGroupKey] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [mediaSt, setMediaSt] = useState<MediaStudioStatus | null>(null);
  const [mediaBusyId, setMediaBusyId] = useState<string | null>(null);
  const [machineScanning, setMachineScanning] = useState(false);
  const [scanResult, setScanResult] = useState<MachineScanResult | null>(null);
  const [showAddPath, setShowAddPath] = useState(false);
  const [customPath, setCustomPath] = useState("");
  const [addingPath, setAddingPath] = useState(false);

  const handleMachineScan = async () => {
    setMachineScanning(true);
    setError("");
    try {
      const res = await api.scanMachineModels();
      setScanResult(res);
      onRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setMachineScanning(false);
    }
  };

  const handleAddPath = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = customPath.trim();
    if (!trimmed) return;
    setAddingPath(true);
    setError("");
    try {
      await api.addLibraryPath(trimmed);
      setCustomPath("");
      setShowAddPath(false);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setAddingPath(false);
    }
  };

  useEffect(() => {
    api.mediaStatus(edition).then(setMediaSt).catch(() => {});
  }, [edition, models.length]);

  const refreshAll = () => {
    onRefresh();
    api.mediaStatus(edition).then(setMediaSt).catch(() => {});
  };

  const handleDeleteMedia = async (m: MediaModelItem) => {
    if (!window.confirm(`确定删除多模态模型「${m.name}」的本地权重文件吗？`)) return;
    setMediaBusyId(m.id);
    setError("");
    try {
      const res = await api.mediaDeleteModel(m.id, edition);
      setMediaSt(res.status);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setMediaBusyId(null);
    }
  };

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.fromTo(
          ".model-card-anim",
          { y: 12, opacity: 0 },
          { y: 0, opacity: 1, duration: 0.28, stagger: 0.03, ease: "power2.out", overwrite: "auto", clearProps: "transform,opacity" },
        );
      });
    },
    { scope: rootRef, dependencies: [models.length] },
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return models;
    return models.filter(
      (m) =>
        (m.name || "").toLowerCase().includes(q) ||
        (m.quant || "").toLowerCase().includes(q) ||
        (m.params || "").toLowerCase().includes(q) ||
        (m.format || "").toLowerCase().includes(q),
    );
  }, [models, query]);

  const handleDelete = async (m: LocalModel) => {
    if (!window.confirm(`确定删除本地模型「${m.name}」吗？此操作将直接删除磁盘文件且不可恢复。`)) return;
    setDeletingId(m.id);
    setError("");
    try {
      await api.deleteModel(m.id);
      onRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setDeletingId(null);
    }
  };

  const totalSizeGib = models.reduce((acc, m) => acc + (m.size_gib || 0), 0);
  const downloadedMediaModels = useMemo(
    () => (mediaSt?.models || []).filter((m) => m.downloaded || m.downloading),
    [mediaSt],
  );
  const mediaModelsFiltered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return downloadedMediaModels.filter((m) => {
      if (modality === "llm") return false;
      if (modality !== "all" && m.engine_id !== modality) return false;
      if (q && !m.name.toLowerCase().includes(q) && !m.id.toLowerCase().includes(q) && !m.summary.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [downloadedMediaModels, modality, query]);
  const downloadedMediaCount = downloadedMediaModels.filter((m) => m.downloaded).length;
  const totalMediaGib = downloadedMediaModels
    .filter((m) => m.downloaded)
    .reduce((acc, m) => acc + (m.size_gib || 0), 0);
  const incompleteCount = models.filter(m => m.complete_shards === false).length;
  const totalDownloadedCount = models.length - incompleteCount + downloadedMediaCount;
  const totalVaultGib = totalSizeGib + totalMediaGib;
  const hasAnyLocal = models.length > 0 || downloadedMediaModels.length > 0;
  const showLlmCards = (modality === "all" || modality === "llm") && filtered.length > 0;
  const showMediaCards = modality !== "llm" && mediaModelsFiltered.length > 0;

  return (
    <div ref={rootRef} className="page-scroll scroll-area">
      <div className="page-header">
        <div style={{ display: "flex", alignItems: "baseline", gap: 12 }}>
          <h1 className="page-title">本地模型库</h1>
          <span style={{ fontSize: 12.5, fontFamily: "var(--font-mono)", color: "var(--ink-muted)" }}>
            {totalDownloadedCount} 个已下载{incompleteCount > 0 && " · " + incompleteCount + " 个待修复"} · {totalVaultGib.toFixed(1)} GiB
          </span>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          {hardware && (
            <span className="tag cyan" style={{ height: 32, padding: "0 12px" }}>
              {edition === "macos" || hardware.is_apple_silicon
                ? `统一内存 ${(hardware.ram?.total_gib ?? 0).toFixed(0)}G`
                : `显存 ${assignedVramGiB(hardware).toFixed(0)}G · 内存 ${(hardware.ram?.total_gib ?? 0).toFixed(0)}G`}
            </span>
          )}
          <button type="button" className="btn btn-primary" disabled={machineScanning} onClick={handleMachineScan}>
            <IconSearch size={14} />
            {machineScanning ? "全机扫描中…" : "全机扫描"}
          </button>
          <button type="button" className="btn" onClick={() => setShowAddPath((v) => !v)}>
            <IconPlus size={14} />
            添加目录
          </button>
          <button type="button" className="btn" onClick={refreshAll}>
            <IconRefresh size={15} />
            刷新
          </button>
        </div>
      </div>

      {scanResult && (
        <div
          className="glass-card"
          style={{
            padding: "10px 14px",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 10,
            flexWrap: "wrap",
            borderColor: "rgba(52, 211, 153, 0.32)",
            background: "var(--ok-soft)",
          }}
        >
          <span style={{ fontSize: 12.5, color: "var(--ok)", fontWeight: 600 }}>
            {scanResult.message}（已持久化索引，重启不丢失）
          </span>
          <span style={{ fontSize: 11.5, fontFamily: "var(--font-mono)", color: "var(--ink-secondary)" }}>
            扫描 {scanResult.scanned_dirs} 目录 · {scanResult.elapsed_ms} ms
          </span>
        </div>
      )}

      {showAddPath && (
        <form
          onSubmit={handleAddPath}
          className="glass-card"
          style={{ padding: "12px 14px", display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}
        >
          <input
            type="text"
            className="input"
            style={{ flex: "1 1 280px", fontFamily: "var(--font-mono)", fontSize: 12.5 }}
            placeholder="输入本地模型目录或 .gguf 文件绝对路径（例如 D:\Models 或 /data/models）"
            value={customPath}
            onChange={(e) => setCustomPath(e.target.value)}
            autoFocus
          />
          <button type="submit" className="btn btn-primary btn-sm" disabled={addingPath || !customPath.trim()}>
            {addingPath ? "保存中…" : "加入并持久化"}
          </button>
          <button type="button" className="btn btn-sm" onClick={() => setShowAddPath(false)}>
            取消
          </button>
        </form>
      )}

      {/* Modality Filter Pills */}
      <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
        <div className="seg-pills" style={{ flexWrap: "wrap" }}>
          {(
            [
              { id: "all", label: "全部" },
              { id: "llm", label: `大语言模型 (${models.length})` },
              { id: "image", label: "图片" },
              { id: "video", label: "视频" },
              { id: "speech", label: "语音" },
              { id: "digital_human", label: "数字人" },
            ] as { id: VaultModality; label: string }[]
          ).map((t) => (
            <button key={t.id} type="button" className={`seg-btn ${modality === t.id ? "active" : ""}`} onClick={() => setModality(t.id)}>
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {/* Search & Scan Dirs Strip */}
      <div className="glass-card" style={{ padding: "14px 18px", display: "flex", flexDirection: "column", gap: 12 }}>
        <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
          <div style={{ position: "relative", flex: "1 1 280px", minWidth: 220 }}>
            <span
              style={{
                position: "absolute",
                left: 12,
                top: "50%",
                transform: "translateY(-50%)",
                color: "var(--ink-muted)",
                display: "grid",
                placeItems: "center",
              }}
            >
              <IconSearch size={15} />
            </span>
            <input
              type="search"
              className="input"
              style={{ paddingLeft: 36 }}
              placeholder="按模型名称、参数规模、量化格式 (Q4 / Q8 / FP16) 筛选..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>

          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
            <span style={{ fontSize: 12, color: "var(--ink-muted)", display: "inline-flex", alignItems: "center", gap: 5 }}>
              <IconFolder size={14} /> 扫描目录:
            </span>
            {modelDirs.map((dir) => (
              <span
                key={dir}
                className="tag"
                style={{ fontFamily: "var(--font-mono)", fontSize: 11, maxWidth: 320, overflow: "hidden", textOverflow: "ellipsis" }}
                title={dir}
              >
                {dir}
              </span>
            ))}
          </div>
        </div>
        {error && <div className="tag danger" style={{ alignSelf: "flex-start" }}>{error}</div>}
      </div>

      {/* Unified Multi-Shard Download Progress & Single-Click Retry Banner */}
      {(() => {
        const grouped = new Map<string, { key: string; groupId: string; title: string; tasks: DownloadTask[] }>();
        for (const t of downloads) {
          if (t.status === "completed") continue;
          const key = t.group_id ? `group:${t.group_id}` : `repo:${t.source || "hub"}:${t.repo_id || t.filename || t.id}`;
          if (!grouped.has(key)) {
            grouped.set(key, {
              key,
              groupId: t.group_id || "",
              title: t.repo_id || t.filename,
              tasks: [],
            });
          }
          grouped.get(key)!.tasks.push(t);
        }
        const activeGroups = Array.from(grouped.values());
        if (activeGroups.length === 0) return null;
        return (
          <div className="glass-card" style={{ padding: "12px 16px", display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span style={{ fontSize: 13, fontWeight: 600 }}>进行中 / 待重试下载组（{activeGroups.length}）</span>
              {onNavigateDiscover && (
                <button type="button" className="btn btn-sm" onClick={() => onNavigateDiscover()}>
                  <IconDiscover size={13} /> 查看详情
                </button>
              )}
            </div>
            {activeGroups.map((g) => {
              const total = g.tasks.length;
              const done = g.tasks.filter((t) => t.status === "completed").length;
              const totalBytes = g.tasks.reduce((acc, t) => acc + Math.max(0, t.total_bytes || 0), 0);
              const dlBytes = g.tasks.reduce((acc, t) => acc + Math.max(0, t.downloaded_bytes || 0), 0);
              const pct = totalBytes > 0
                ? Math.min(100, Math.round((dlBytes / totalBytes) * 100))
                : Math.round(g.tasks.reduce((acc, t) => acc + (t.progress_pct || 0), 0) / Math.max(1, total));
              const hasRetryable = g.tasks.some((t) => ["failed", "paused", "cancelled"].includes(t.status));
              const busy = retryingGroupKey === g.key;
              return (
                <div
                  key={g.key}
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 6,
                    padding: "8px 10px",
                    borderRadius: 10,
                    background: "var(--surface-subtle)",
                    border: "1px solid var(--line)",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <span style={{ fontSize: 12.5, fontWeight: 600 }}>{g.title}</span>
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <span className="tag" style={{ fontFamily: "var(--font-mono)" }}>
                        {done}/{total} 分片 · {pct}%{totalBytes > 0 ? ` · ${fmtBytes(dlBytes)}/${fmtBytes(totalBytes)}` : ""}
                      </span>
                      {hasRetryable && (
                        <button
                          type="button"
                          className="btn btn-sm btn-primary"
                          disabled={busy}
                          onClick={() => {
                            setRetryingGroupKey(g.key);
                            void (async () => {
                              try {
                                if (g.groupId) {
                                  await api.retryDownloadGroup(g.groupId);
                                } else {
                                  await Promise.all(
                                    g.tasks
                                      .filter((t) => ["failed", "paused", "cancelled"].includes(t.status))
                                      .map((t) => api.retryDownload(t.id).catch(() => {})),
                                  );
                                }
                                (onRefreshDownloads ?? onRefresh)();
                              } catch (e) {
                                setError(e instanceof Error ? e.message : String(e));
                              } finally {
                                setRetryingGroupKey(null);
                              }
                            })();
                          }}
                        >
                          <IconRefresh size={12} /> {busy ? "重试中…" : "一键重试"}
                        </button>
                      )}
                    </div>
                  </div>
                  <div style={{ height: 4, borderRadius: 999, background: "rgba(128,128,128,0.18)", overflow: "hidden" }}>
                    <div
                      style={{
                        width: `${pct}%`,
                        height: "100%",
                        background: hasRetryable ? "var(--warn)" : "var(--cyan-500, #0ea5e9)",
                        transition: "width 0.25s ease",
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        );
      })()}

      {/* Unified Clean Empty State — Zero Undownloaded Recommendations */}
      {!showLlmCards && !showMediaCards && (
        <div
          className="glass-card"
          data-testid="models-empty-state"
          style={{
            padding: "56px 24px",
            textAlign: "center",
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            gap: 12,
          }}
        >
          <div
            style={{
              width: 52,
              height: 52,
              borderRadius: 16,
              background: "var(--surface-subtle)",
              border: "1px solid var(--line)",
              color: "var(--ink-muted)",
              display: "grid",
              placeItems: "center",
            }}
          >
            <IconModels size={24} />
          </div>
          <div style={{ fontSize: 17, fontWeight: 600, letterSpacing: "-0.02em", color: "var(--ink)" }}>
            {!hasAnyLocal ? "本地模型库为空" : "当前筛选暂无已下载模型"}
          </div>
          <p style={{ margin: 0, fontSize: 13, color: "var(--ink-muted)", maxWidth: 420 }}>
            {!hasAnyLocal
              ? "从模型广场下载的大语言模型与多模态模型会自动入库到这里。"
              : "尝试清空搜索关键词或切换到「全部」查看已下载模型。"}
          </p>
          {!hasAnyLocal ? (
            <div style={{ display: "flex", gap: 8, marginTop: 4, flexWrap: "wrap", justifyContent: "center" }}>
              <button type="button" className="btn btn-primary" disabled={machineScanning} onClick={handleMachineScan}>
                <IconSearch size={14} />
                {machineScanning ? "正在扫描全机…" : "全机扫描本地模型"}
              </button>
              {onNavigateDiscover && (
                <button type="button" className="btn" onClick={() => onNavigateDiscover()}>
                  <IconDiscover size={14} />
                  前往模型广场
                </button>
              )}
            </div>
          ) : hasAnyLocal ? (
            <button
              type="button"
              className="btn"
              style={{ marginTop: 4 }}
              onClick={() => {
                setQuery("");
                setModality("all");
              }}
            >
              显示全部已下载
            </button>
          ) : null}
        </div>
      )}

      {/* Downloaded LLM Cards Grid */}
      {showLlmCards && (
        <div className="grid-3">
          {filtered.map((m) => {
            const incomplete = m.complete_shards === false;
            const expected = Number(/-(\d{5})-of-(\d{5})\.gguf$/i.exec(m.path)?.[2]);
            const missing = expected - m.shards;
            const isLoaded = runtime?.status === "ready" && runtime.model?.id === m.id;
            const isLoadingThis = runtime?.status === "loading" && runtime.model?.id === m.id;
            const fitType = m.fit?.fit || "";
            const fitClass =
              fitType === "full_vram" || fitType === "vram_full"
                ? "ok"
                : fitType === "hybrid_ok" || fitType === "unified_pool"
                  ? "cyan"
                  : fitType === "overflow" || fitType === "tight"
                    ? "warn"
                    : "";

            return (
              <article
                key={m.id}
                className={`glass-card interactive model-card-anim ${isLoaded ? "hud-card" : ""}`}
                style={{
                  display: "flex",
                  flexDirection: "column",
                  gap: 12,
                  borderColor: isLoaded ? "var(--accent)" : undefined,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 10 }}>
                  <div style={{ display: "flex", alignItems: "flex-start", gap: 12, minWidth: 0, flex: 1 }}>
                    <ModelAvatar avatarUrl={m.avatar_url} vendor={m.vendor} name={m.name} size={54} />
                    <div style={{ minWidth: 0 }}>
                      <div
                        style={{
                          fontWeight: 800,
                          fontSize: 14.5,
                          color: "var(--ink)",
                          wordBreak: "break-word",
                          lineHeight: 1.35,
                        }}
                      >
                        {m.name}
                      </div>
                      <div
                        style={{
                          marginTop: 3,
                          fontSize: 11.5,
                          fontFamily: "var(--font-mono)",
                          color: "var(--ink-muted)",
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                          whiteSpace: "nowrap",
                        }}
                        title={m.display_path || m.path}
                      >
                        {m.repo_id || m.folder || m.display_path || m.path}
                      </div>
                    </div>
                  </div>
                  {incomplete ? (
                    <span className="tag warn">{missing > 0 ? "缺 " + missing + " 片" : "分片不完整"}</span>
                  ) : m.fit?.badge ? (
                    <span className={`tag ${fitClass}`}>{m.fit.badge}</span>
                  ) : null}
                </div>

                {/* Objective Spec Strip — Zero noisy marketing tags */}
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "minmax(0, 0.85fr) minmax(0, 1.45fr) minmax(0, 1fr) minmax(0, 0.7fr)",
                    gap: 8,
                    padding: "10px 12px",
                    borderRadius: 13,
                    background: "var(--surface-subtle)",
                    border: "1px solid var(--line)",
                  }}
                >
                  <div>
                    <div style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>{incomplete ? "已下载" : "体积"}</div>
                    <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: 12.5 }}>
                      {(m.size_gib ?? 0).toFixed(1)}G
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>量化</div>
                    <div
                      style={{
                        fontFamily: "var(--font-mono)",
                        fontWeight: 700,
                        fontSize: 12,
                        whiteSpace: "nowrap",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                      }}
                      title={m.quant}
                    >
                      {m.quant}
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>最大上下文</div>
                    <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: 12.5 }}>
                      {fmtCtx(m.max_context)}
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>架构</div>
                    <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: 12.5 }}>
                      {m.is_moe ? "MoE" : "稠密"}
                    </div>
                  </div>
                </div>

                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                  <span className="tag">{(m.format || "gguf").toUpperCase()}</span>
                  {m.params && <span className="tag">{m.params}</span>}
                  {m.block_count && (
                    <span className="tag indigo">
                      {m.block_count} 层{m.expert_count ? ` · ${m.expert_count} 专家` : ""}
                    </span>
                  )}
                  {incomplete && missing > 0 ? (
                    <span className="tag warn">已有 {m.shards} / {expected} 片</span>
                  ) : !incomplete && m.shards > 1 && <span className="tag">{m.shards} 分片</span>}
                  {isLoaded && runtime?.engine_id && (
                    <span className="tag ok">
                      <IconLock size={11} />
                      已锁定 · {runtime.engine_label || formatEngineLabel(runtime.engine_id)}
                    </span>
                  )}
                </div>

                {isLoadingThis && (
                  <div
                    className="glass-card-subtle"
                    style={{ padding: "8px 10px", display: "flex", flexDirection: "column", gap: 6 }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, fontWeight: 700, color: "var(--cyan-500)" }}>
                      <div><LoadTiming runtime={runtime} />{runtime?.load_stage || "正在写入显存与内存…"}</div>
                      <span style={{ fontFamily: "var(--font-mono)" }}>{runtime?.load_progress_pct ?? 10}%</span>
                    </div>
                    <div className="progress-track">
                      <div
                        className="progress-fill"
                        style={{
                          width: `${Math.max(8, Math.min(100, runtime?.load_progress_pct ?? 10))}%`,
                        }}
                      />
                    </div>
                  </div>
                )}

                <div style={{ marginTop: "auto", display: "flex", gap: 8, paddingTop: 4 }}>
                  {isLoaded ? (
                    <button type="button" className="btn btn-danger" style={{ flex: 1 }} onClick={() => onEject()}>
                      <IconStop size={14} />
                      卸载模型并解锁模式
                    </button>
                  ) : isLoadingThis ? (
                    <button type="button" className="btn btn-primary" style={{ flex: 1 }} onClick={() => onLoadModelClick(m.id)}>
                      查看加载进度 ({runtime?.load_progress_pct ?? 10}%)
                    </button>
                  ) : incomplete ? (
                    <button
                      type="button"
                      className="btn btn-primary"
                      style={{ flex: 1 }}
                      onClick={() => onNavigateDiscover ? onNavigateDiscover(m) : setError("请在模型广场选择同名版本补齐分片。")}
                    >
                      <IconDownload size={14} />修复分片
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-primary"
                      style={{ flex: 1 }}
                      onClick={() => onLoadModelClick(m.id)}
                    >
                      <IconPlay size={14} />
                      选择模式并加载
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn"
                    title="删除磁盘文件"
                    disabled={isLoaded || deletingId === m.id}
                    onClick={() => handleDelete(m)}
                    style={{ width: 38, padding: 0 }}
                  >
                    <IconTrash size={15} />
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}

      {/* Downloaded Multimodal Models Only */}
      {showMediaCards && (
        <section style={{ display: "flex", flexDirection: "column", gap: 12, marginTop: showLlmCards ? 8 : 0 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
            <h2 style={{ margin: 0, fontSize: 15, fontWeight: 600, color: "var(--ink-secondary)" }}>
              多模态模型 ({mediaModelsFiltered.length})
            </h2>
          </div>
          <div className="grid-3">
            {mediaModelsFiltered.map((mm) => {
              const ModIcon =
                mm.engine_id === "image"
                  ? IconImage
                  : mm.engine_id === "video"
                    ? IconVideo
                    : mm.engine_id === "speech"
                      ? IconMic
                      : IconAvatar;
              const apiRoute =
                mm.engine_id === "image"
                  ? "/v1/images/generations"
                  : mm.engine_id === "video"
                    ? "/v1/videos"
                    : mm.engine_id === "speech"
                      ? mm.capability === "asr"
                        ? "/v1/audio/transcriptions"
                        : "/v1/audio/speech"
                      : "/v1/digital-human/generations";
              const engineName =
                mm.engine_id === "image"
                  ? "Cosmic 图像生成引擎"
                  : mm.engine_id === "video"
                    ? "Cosmic 视频生成引擎"
                    : mm.engine_id === "speech"
                      ? "Cosmic 语音与克隆引擎"
                      : "Cosmic 口播数字人引擎";
              const studioTab = mm.engine_id === "digital_human" ? "avatar" : mm.engine_id;
              return (
                <article
                  key={mm.id}
                  className="glass-card interactive model-card-anim"
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 10,
                    borderColor: mm.downloaded ? "rgba(63, 115, 84, 0.35)" : undefined,
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 10 }}>
                    <div style={{ display: "flex", alignItems: "flex-start", gap: 10, minWidth: 0, flex: 1 }}>
                      <span
                        style={{
                          width: 40,
                          height: 40,
                          borderRadius: 10,
                          background: "var(--surface-subtle)",
                          border: "1px solid var(--line)",
                          display: "grid",
                          placeItems: "center",
                          flexShrink: 0,
                        }}
                      >
                        <ModIcon size={18} />
                      </span>
                      <div style={{ minWidth: 0 }}>
                        <div style={{ fontWeight: 700, fontSize: 13.8, color: "var(--ink)", lineHeight: 1.35 }}>{mm.name}</div>
                        <div style={{ fontSize: 11, fontFamily: "var(--font-mono)", color: "var(--ink-muted)", marginTop: 2 }}>{mm.id}</div>
                      </div>
                    </div>
                    <span className={`tag ${mm.downloaded ? "ok" : mm.downloading ? "cyan" : ""}`}>
                      {mm.downloaded ? "已就绪" : mm.downloading ? "下载中…" : `${mm.size_gib} GB`}
                    </span>
                  </div>

                  <p style={{ margin: 0, fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.55 }}>{mm.summary}</p>

                  <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                    <span className="tag cyan">{engineName}</span>
                    <span className="tag" style={{ fontFamily: "var(--font-mono)", fontSize: 10.5 }}>{apiRoute}</span>
                    <span className={`tag ${mm.fit === "ready" ? "ok" : ""}`}>{mm.fit_note}</span>
                  </div>

                  <div style={{ marginTop: "auto", display: "flex", gap: 8, paddingTop: 4 }}>
                    {mm.downloaded ? (
                      <>
                        <button
                          type="button"
                          className="btn btn-primary"
                          style={{ flex: 1 }}
                          onClick={() => onOpenMediaTab?.(studioTab)}
                        >
                          <IconCheck size={14} /> 去工坊运行 / 导出 API
                          <IconArrowUpRight size={13} />
                        </button>
                        <button
                          type="button"
                          className="btn"
                          title="删除本地多模态模型权重"
                          disabled={mediaBusyId === mm.id}
                          onClick={() => handleDeleteMedia(mm)}
                          style={{ width: 38, padding: 0 }}
                        >
                          <IconTrash size={15} />
                        </button>
                      </>
                    ) : (
                      <button type="button" className="btn" style={{ flex: 1 }} disabled>
                        后台下载权重中…
                      </button>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
};
