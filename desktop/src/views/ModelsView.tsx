import React, { useEffect, useMemo, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api, formatEngineLabel } from "../lib/api";
import type { AppEdition, HardwareSnapshot, LocalModel, MediaModelItem, MediaStudioStatus, RuntimeStatus } from "../types";
import {
  IconArrowUpRight,
  IconAvatar,
  IconCheck,
  IconDownload,
  IconFolder,
  IconImage,
  IconLock,
  IconMic,
  IconModels,
  IconPlay,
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
  onRefresh: () => void;
  onLoadModelClick: (modelId: string) => void;
  onEject: () => void;
  onOpenMediaTab?: (subTab: "image" | "video" | "speech" | "avatar" | "engines") => void;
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
  onRefresh,
  onLoadModelClick,
  onEject,
  onOpenMediaTab,
}) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [query, setQuery] = useState("");
  const [modality, setModality] = useState<VaultModality>("all");
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [mediaSt, setMediaSt] = useState<MediaStudioStatus | null>(null);
  const [mediaBusyId, setMediaBusyId] = useState<string | null>(null);

  useEffect(() => {
    api.mediaStatus(edition).then(setMediaSt).catch(() => {});
  }, [edition, models.length]);

  const refreshAll = () => {
    onRefresh();
    api.mediaStatus(edition).then(setMediaSt).catch(() => {});
  };

  const handleDownloadMedia = async (m: MediaModelItem) => {
    setMediaBusyId(m.id);
    setError("");
    try {
      const res = await api.mediaDownloadModel(m.id, edition);
      setMediaSt(res.status);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setMediaBusyId(null);
    }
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
        m.name.toLowerCase().includes(q) ||
        m.quant.toLowerCase().includes(q) ||
        m.params.toLowerCase().includes(q) ||
        m.format.toLowerCase().includes(q),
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
  const mediaModelsFiltered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = (mediaSt?.models || []).filter((m) => {
      if (modality === "llm") return false;
      if (modality !== "all" && m.engine_id !== modality) return false;
      if (q && !m.name.toLowerCase().includes(q) && !m.id.toLowerCase().includes(q) && !m.summary.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
    return list;
  }, [mediaSt, modality, query]);
  const downloadedMediaCount = (mediaSt?.models || []).filter((m) => m.downloaded).length;

  return (
    <div ref={rootRef} className="page-scroll scroll-area">
      <div className="page-header">
        <div>
          <p className="page-eyebrow">UNIFIED LOCAL MODEL VAULT</p>
          <h1 className="page-title">本地模型库</h1>
          <p className="page-sub">
            {models.length} 个大语言模型 ({totalSizeGib.toFixed(1)} GiB) · {downloadedMediaCount}/{(mediaSt?.models || []).length} 个多模态模型就绪（图片 · 视频 · 语音 · 口播数字人）
          </p>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          {hardware && (
            <span className="tag cyan" style={{ height: 32, padding: "0 12px" }}>
              {edition === "macos" || hardware.is_apple_silicon
                ? `Apple 统一内存 ${hardware.ram.total_gib.toFixed(0)}G`
                : `显存 ${hardware.total_vram_gib.toFixed(0)}G · 内存 ${hardware.ram.total_gib.toFixed(0)}G · 联合池 ${hardware.unified_budget_gib.toFixed(0)}G`}
            </span>
          )}
          <button type="button" className="btn" onClick={refreshAll}>
            <IconRefresh size={15} />
            重新扫描
          </button>
        </div>
      </div>

      {/* Modality Filter Pills */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
        <div className="seg-pills" style={{ flexWrap: "wrap" }}>
          {(
            [
              { id: "all", label: "全部模态" },
              { id: "llm", label: `大语言模型 (${models.length})` },
              { id: "image", label: "图片生成" },
              { id: "video", label: "视频生成" },
              { id: "speech", label: "语音与克隆" },
              { id: "digital_human", label: "口播数字人" },
            ] as { id: VaultModality; label: string }[]
          ).map((t) => (
            <button key={t.id} type="button" className={`seg-btn ${modality === t.id ? "active" : ""}`} onClick={() => setModality(t.id)}>
              {t.label}
            </button>
          ))}
        </div>
        <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>全部已就绪模型统一注册进 /v1/models 与 CosmicAPI 网关</span>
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

      {/* Model Cards Grid */}
      {(modality === "all" || modality === "llm") && (filtered.length === 0 ? (
        modality === "llm" ? (
        <div
          className="glass-card"
          style={{
            padding: "48px 24px",
            textAlign: "center",
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            gap: 10,
          }}
        >
          <div
            style={{
              width: 48,
              height: 48,
              borderRadius: 12,
              background: "var(--surface-subtle)",
              border: "1px solid var(--line)",
              color: "var(--ink-muted)",
              display: "grid",
              placeItems: "center",
            }}
          >
            <IconModels size={22} />
          </div>
          <div style={{ fontSize: 16, fontWeight: 600, color: "var(--ink)" }}>
            {models.length === 0 ? "本地暂未检测到模型文件" : "没有匹配当前关键词的模型"}
          </div>
          <p style={{ margin: 0, fontSize: 13, color: "var(--ink-muted)", maxWidth: 460 }}>
            {models.length === 0
              ? "前往左侧「模型广场」即可从 ModelScope 魔搭或 HuggingFace 一键拉取大语言模型及多模态模型到本地。"
              : "尝试清空搜索框或更换关键词重新检索。"}
          </p>
        </div>
        ) : null
      ) : (
        <div className="grid-3">
          {filtered.map((m) => {
            const isLoaded = runtime?.status === "ready" && runtime.model?.id === m.id;
            const isLoadingThis = runtime?.status === "loading" && runtime.model?.id === m.id;
            const fitClass =
              m.fit.fit === "full_vram" || m.fit.fit === "vram_full"
                ? "ok"
                : m.fit.fit === "hybrid_ok" || m.fit.fit === "unified_pool"
                  ? "cyan"
                  : m.fit.fit === "overflow" || m.fit.fit === "tight"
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
                  <span className={`tag ${fitClass}`}>{m.fit.badge}</span>
                </div>

                {/* Objective Spec Strip — Zero noisy marketing tags */}
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(4, minmax(0, 1fr))",
                    gap: 8,
                    padding: "10px 12px",
                    borderRadius: 13,
                    background: "var(--surface-subtle)",
                    border: "1px solid var(--line)",
                  }}
                >
                  <div>
                    <div style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>体积</div>
                    <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: 12.5 }}>
                      {m.size_gib.toFixed(1)}G
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>量化</div>
                    <div style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: 12.5 }}>{m.quant}</div>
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
                  <span className="tag">{m.format.toUpperCase()}</span>
                  {m.params && <span className="tag">{m.params}</span>}
                  {m.block_count && (
                    <span className="tag indigo">
                      {m.block_count} 层{m.expert_count ? ` · ${m.expert_count} 专家` : ""}
                    </span>
                  )}
                  {m.shards > 1 && (
                    <span className={`tag ${m.complete_shards === false ? "warn" : ""}`}>
                      {m.shards} 分片{m.complete_shards === false ? " (不完整)" : ""}
                    </span>
                  )}
                  {isLoaded && runtime?.engine_id && (
                    <span className="tag ok">
                      <IconLock size={11} />
                      已锁定 · {formatEngineLabel(runtime.engine_id)}
                    </span>
                  )}
                </div>

                {isLoadingThis && (
                  <div
                    className="glass-card-subtle"
                    style={{ padding: "8px 10px", display: "flex", flexDirection: "column", gap: 6 }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, fontWeight: 700, color: "var(--cyan-500)" }}>
                      <span>{runtime?.load_stage || "正在写入显存与内存…"}</span>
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
                    <button type="button" className="btn btn-danger" style={{ flex: 1 }} onClick={onEject}>
                      <IconStop size={14} />
                      卸载模型并解锁模式
                    </button>
                  ) : isLoadingThis ? (
                    <button type="button" className="btn btn-primary" style={{ flex: 1 }} onClick={() => onLoadModelClick(m.id)}>
                      查看加载进度 ({runtime?.load_progress_pct ?? 10}%)
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-primary"
                      style={{ flex: 1 }}
                      disabled={m.complete_shards === false}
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
      ))}

      {/* Multimodal Models Section inside Unified Vault */}
      {modality !== "llm" && mediaModelsFiltered.length > 0 && (
        <section style={{ display: "flex", flexDirection: "column", gap: 12, marginTop: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
            <h2 style={{ margin: 0, fontSize: 15.5, fontWeight: 700, color: "var(--ink)" }}>
              多模态专精模型（图片 · 视频 · 语音与克隆 · 口播数字人）
            </h2>
            <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>
              下载后自动路由至对应 Cosmic 专精引擎并开放标准 /v1 API
            </span>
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
                      <button
                        type="button"
                        className="btn btn-primary"
                        style={{ flex: 1 }}
                        disabled={mediaBusyId === mm.id || mm.downloading}
                        onClick={() => handleDownloadMedia(mm)}
                      >
                        <IconDownload size={14} />
                        {mm.downloading ? "后台拉取权重中…" : `一键下载模型 (${mm.size_gib} GB)`}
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
