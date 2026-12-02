import React, { useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api, fmtBytes, fmtCount } from "../lib/api";
import type { AppEdition, DownloadTask, FeaturedModel, HubFileItem, HubModelItem, MediaModelItem, MediaStudioStatus } from "../types";
import {
  IconAvatar,
  IconBolt,
  IconCheck,
  IconDownload,
  IconFolder,
  IconHuggingFace,
  IconImage,
  IconMic,
  IconModelScope,
  IconRefresh,
  IconSearch,
  IconTrash,
  IconVideo,
  IconX,
  ModelAvatar,
  ModelBrandIcon,
} from "../components/Icons";

interface Props {
  edition: AppEdition;
  downloads: DownloadTask[];
  onRefreshDownloads: () => void;
  onOpenMediaTab?: (subTab: "image" | "video" | "speech" | "avatar" | "engines") => void;
}

type HubSource = "modelscope" | "huggingface";
type DiscoverModality = "all" | "llm" | "image" | "video" | "speech" | "digital_human";

const QUICK_QUERIES_DEFAULT: { label: string; q: string; source?: HubSource }[] = [
  { label: "Qwen3", q: "Qwen3" },
  { label: "DeepSeek", q: "DeepSeek" },
  { label: "Llama", q: "Llama" },
  { label: "GGUF", q: "GGUF" },
  { label: "MoE", q: "MoE" },
  { label: "Gemma", q: "Gemma" },
];

const QUICK_QUERIES_MAC: { label: string; q: string; source?: HubSource }[] = [
  { label: "Apple 4-bit Qwen3", q: "mlx-community Qwen3 4bit", source: "huggingface" },
  { label: "Apple 4-bit DeepSeek", q: "mlx-community DeepSeek 4bit", source: "huggingface" },
  { label: "Apple 4-bit Gemma", q: "mlx-community gemma 4bit", source: "huggingface" },
  { label: "Qwen3 GGUF", q: "Qwen3 GGUF", source: "modelscope" },
  { label: "DeepSeek", q: "DeepSeek" },
  { label: "Llama", q: "Llama" },
];

const HubAvatar: React.FC<{ avatarUrl?: string; vendor?: string; name: string }> = ({ avatarUrl, vendor, name }) => (
  <ModelAvatar avatarUrl={avatarUrl} vendor={vendor} name={name} size={54} />
);

export const DiscoverView: React.FC<Props> = ({ edition, downloads, onRefreshDownloads, onOpenMediaTab }) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const filesDialogRef = useRef<HTMLDialogElement | null>(null);

  const [source, setSource] = useState<HubSource>("modelscope");
  const [modality, setModality] = useState<DiscoverModality>("all");
  const [mediaSt, setMediaSt] = useState<MediaStudioStatus | null>(null);
  const [mediaDlBusyId, setMediaDlBusyId] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [featured, setFeatured] = useState<FeaturedModel[]>([]);
  const [results, setResults] = useState<HubModelItem[]>([]);
  const [searching, setSearching] = useState(false);
  const [searchErr, setSearchErr] = useState("");
  const [searchNotice, setSearchNotice] = useState("");
  const [quickToast, setQuickToast] = useState<{ ok: boolean; msg: string } | null>(null);
  const [quickBusyId, setQuickBusyId] = useState<string | null>(null);
  const [hasSearched, setHasSearched] = useState(false);

  // File picker modal state
  const [selectedRepo, setSelectedRepo] = useState<{ source: HubSource; repoId: string; title: string; avatarUrl?: string } | null>(null);
  const [files, setFiles] = useState<HubFileItem[]>([]);
  const [filesLoading, setFilesLoading] = useState(false);
  const [filesErr, setFilesErr] = useState("");
  const [dlStarting, setDlStarting] = useState<string | null>(null);

  useEffect(() => {
    api.hubFeatured().then((r) => setFeatured(r.items)).catch(() => {});
    api.mediaStatus(edition).then((st) => setMediaSt(st)).catch(() => {});
  }, [edition]);

  useEffect(() => {
    const busy = mediaSt?.models.some((m) => m.downloading);
    if (!busy) return;
    const t = window.setInterval(() => {
      api.mediaStatus(edition).then((st) => setMediaSt(st)).catch(() => {});
    }, 2000);
    return () => window.clearInterval(t);
  }, [mediaSt, edition]);

  const handleDownloadMediaModel = async (m: MediaModelItem) => {
    setMediaDlBusyId(m.id);
    try {
      const res = await api.mediaDownloadModel(m.id, edition);
      setMediaSt(res.status);
      setQuickToast({ ok: true, msg: `已开始后台下载「${m.name}」，完成后将自动入库并开放标准 API` });
      window.setTimeout(() => setQuickToast(null), 5000);
    } catch (e) {
      setQuickToast({ ok: false, msg: e instanceof Error ? e.message : String(e) });
    } finally {
      setMediaDlBusyId(null);
    }
  };

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.fromTo(
          ".hub-card-anim",
          { y: 10, opacity: 0 },
          {
            y: 0,
            opacity: 1,
            duration: 0.24,
            stagger: 0.025,
            ease: "power2.out",
            overwrite: "auto",
            clearProps: "transform,opacity",
          },
        );
      });
    },
    { scope: rootRef, dependencies: [source, results.length, featured.length] },
  );

  // Native <dialog> sync
  useEffect(() => {
    const dialog = filesDialogRef.current;
    if (!dialog) return;
    if (selectedRepo && !dialog.open) {
      dialog.showModal();
    } else if (!selectedRepo && dialog.open) {
      dialog.close();
    }
  }, [selectedRepo]);

  const closeFilesDialog = () => {
    const dialog = filesDialogRef.current;
    if (dialog) dialog.returnValue = "";
    setSelectedRepo(null);
  };

  const handleDialogClick = (e: React.MouseEvent<HTMLDialogElement>) => {
    const dialog = filesDialogRef.current;
    if (!dialog) return;
    const rect = dialog.getBoundingClientRect();
    const inside =
      e.clientX >= rect.left && e.clientX <= rect.right && e.clientY >= rect.top && e.clientY <= rect.bottom;
    if (!inside) closeFilesDialog();
  };

  const doSearch = async (qOverride?: string, srcOverride?: HubSource) => {
    const targetQ = (qOverride ?? query).trim();
    const targetSrc = srcOverride ?? source;
    if (!targetQ) {
      setHasSearched(false);
      setResults([]);
      return;
    }
    setSearching(true);
    setSearchErr("");
    setSearchNotice("");
    setHasSearched(true);
    try {
      const res = await api.hubSearch(targetSrc, targetQ, 1);
      setResults(res.items);
      if (res.notice) setSearchNotice(res.notice);
    } catch (e) {
      setSearchErr(e instanceof Error ? e.message : String(e));
      setResults([]);
    } finally {
      setSearching(false);
    }
  };

  const quickInstallModel = async (src: HubSource, repoId: string, preferredFile = "", avatarUrl = "") => {
    setQuickBusyId(repoId);
    setQuickToast(null);
    try {
      const res = await api.hubQuickDownload(src, repoId, preferredFile, avatarUrl);
      const names = (res.selected_files || []).map((f) => f.name).join(" / ");
      setQuickToast({
        ok: true,
        msg: `已自动匹配推荐量化文件并开始下载：${names || repoId}（完成后将自动入库到「模型库」）`,
      });
      onRefreshDownloads();
    } catch (e) {
      setQuickToast({
        ok: false,
        msg: `一键下载失败 (${repoId})：${e instanceof Error ? e.message : String(e)}`,
      });
    } finally {
      setQuickBusyId(null);
    }
  };

  const openRepoFiles = async (src: HubSource, repoId: string, title: string, avatarUrl = "") => {
    setSelectedRepo({ source: src, repoId, title, avatarUrl });
    setFiles([]);
    setFilesErr("");
    setFilesLoading(true);
    try {
      const res = await api.hubFiles(src, repoId);
      setFiles(res.files);
    } catch (e) {
      setFilesErr(e instanceof Error ? e.message : String(e));
    } finally {
      setFilesLoading(false);
    }
  };

  const startFileDownload = async (file: HubFileItem) => {
    if (!selectedRepo) return;
    setDlStarting(file.path);
    try {
      await api.startDownload({
        source: selectedRepo.source,
        repo_id: selectedRepo.repoId,
        filename: file.name || file.path,
        url: file.download_url,
        total_bytes: file.size_bytes,
        expected_sha256: file.sha256 || "",
        avatar_url: selectedRepo.avatarUrl || "",
      });
      onRefreshDownloads();
      closeFilesDialog();
    } catch (e) {
      setFilesErr(e instanceof Error ? e.message : String(e));
    } finally {
      setDlStarting(null);
    }
  };

  const sourceLabel = (s: HubSource) =>
    s === "modelscope" ? "ModelScope 魔搭" : "HuggingFace";

  return (
    <div ref={rootRef} className="page-scroll scroll-area">
      <div className="page-header">
        <div>
          <p className="page-eyebrow">MODEL HUB</p>
          <h1 className="page-title">模型广场</h1>
          <p className="page-sub">
            直连 ModelScope 魔搭与 HuggingFace，一键下载模型权重并自动入库
          </p>
        </div>

        {/* Source Switcher with authentic official SVG brand icons */}
        <div className="seg-pills" role="tablist" aria-label="模型下载源切换">
          {(["modelscope", "huggingface"] as HubSource[]).map((src) => (
            <button
              key={src}
              type="button"
              role="tab"
              aria-selected={source === src}
              className={`seg-btn ${source === src ? "active" : ""}`}
              style={{ display: "inline-flex", alignItems: "center", gap: 7 }}
              onClick={() => {
                setSource(src);
                setSearchErr("");
                setSearchNotice("");
                if (query.trim()) doSearch(query, src);
              }}
            >
              {src === "modelscope" ? (
                <>
                  <IconModelScope size={18} />
                  <span>ModelScope 魔搭</span>
                </>
              ) : (
                <>
                  <IconHuggingFace size={18} />
                  <span>HuggingFace</span>
                </>
              )}
            </button>
          ))}
        </div>
      </div>

      {/* Search Bar Card */}
      <form
        className="glass-card"
        style={{ padding: "14px 18px", display: "flex", flexDirection: "column", gap: 12 }}
        onSubmit={(e) => {
          e.preventDefault();
          doSearch();
        }}
      >
        <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
          <div style={{ position: "relative", flex: "1 1 320px" }}>
            <span
              style={{
                position: "absolute",
                left: 13,
                top: "50%",
                transform: "translateY(-50%)",
                color: "var(--ink-muted)",
                display: "grid",
                placeItems: "center",
              }}
            >
              <IconSearch size={16} />
            </span>
            <input
              type="search"
              className="input"
              style={{ paddingLeft: 38, height: 42 }}
              placeholder={`在 ${sourceLabel(source)} 搜索开源模型，如 Qwen3-32B-GGUF、DeepSeek、Llama...`}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
          <button type="submit" className="btn btn-primary btn-lg" disabled={searching}>
            <IconSearch size={15} />
            {searching ? "检索中..." : "搜索模型"}
          </button>
          {hasSearched && (
            <button
              type="button"
              className="btn"
              onClick={() => {
                setQuery("");
                setHasSearched(false);
                setResults([]);
                setSearchErr("");
              }}
            >
              返回精选
            </button>
          )}
        </div>

        <div style={{ display: "flex", gap: 7, flexWrap: "wrap", alignItems: "center" }}>
          <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>
            {edition === "macos" ? "Apple 热门检索:" : "热门检索:"}
          </span>
          {(edition === "macos" ? QUICK_QUERIES_MAC : QUICK_QUERIES_DEFAULT).map((item) => (
            <button
              key={item.label}
              type="button"
              className="btn btn-sm"
              onClick={() => {
                const nextSrc = item.source ?? source;
                if (nextSrc !== source) setSource(nextSrc);
                setQuery(item.q);
                doSearch(item.q, nextSrc);
              }}
            >
              {item.label}
            </button>
          ))}
        </div>
        {searchErr && <div className="tag danger" style={{ alignSelf: "flex-start" }}>{searchErr}</div>}
        {searchNotice && <div className="tag warn" style={{ alignSelf: "flex-start", height: "auto", padding: "6px 10px" }}>{searchNotice}</div>}
        {quickToast && (
          <div
            style={{
              padding: "10px 14px",
              borderRadius: 12,
              background: quickToast.ok ? "var(--ok-soft)" : "var(--danger-soft)",
              border: `1px solid ${quickToast.ok ? "rgba(5,150,105,0.28)" : "rgba(220,38,38,0.28)"}`,
              color: quickToast.ok ? "var(--ok)" : "var(--danger)",
              fontSize: 12.5,
              fontWeight: 600,
            }}
          >
            {quickToast.msg}
          </div>
        )}
      </form>

      {/* Active Downloads Queue */}
      {downloads.length > 0 && (
        <section className="glass-card hud-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <div style={{ fontWeight: 600, fontSize: 14.5, display: "inline-flex", alignItems: "center", gap: 8 }}>
              <IconDownload size={15} />
              下载与自动入库队列 ({downloads.length})
            </div>
            <button type="button" className="btn btn-sm" onClick={onRefreshDownloads}>
              <IconRefresh size={13} />
              刷新进度
            </button>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {downloads.map((t) => (
              <div
                key={t.id}
                style={{
                  padding: "11px 14px",
                  borderRadius: 14,
                  background: "var(--surface-subtle)",
                  border: "1px solid var(--line)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 7,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10 }}>
                  <div style={{ fontWeight: 700, fontSize: 13, minWidth: 0, overflow: "hidden", textOverflow: "ellipsis" }}>
                    {t.filename} <span style={{ fontWeight: 500, color: "var(--ink-muted)" }}>({t.repo_id})</span>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
                    <span
                      className={`tag ${
                        t.status === "completed"
                          ? "ok"
                          : t.status === "failed" || t.status === "cancelled"
                            ? "danger"
                            : "cyan"
                      }`}
                    >
                      {t.status === "downloading"
                        ? `${t.progress_pct.toFixed(1)}% · ${fmtBytes(t.speed_bps)}/s`
                        : t.status === "queued"
                          ? "连接下载源..."
                          : t.status === "verifying"
                            ? "SHA256 校验中..."
                            : t.status === "completed"
                              ? "已入库就绪"
                              : t.status === "paused"
                                ? "已暂停"
                                : t.status === "cancelled"
                                  ? "已取消"
                                  : "下载失败"}
                    </span>
                    {["queued", "downloading"].includes(t.status) ? (
                      <button
                        type="button"
                        className="btn btn-sm btn-danger"
                        onClick={() => api.cancelDownload(t.id).then(onRefreshDownloads)}
                      >
                        取消
                      </button>
                    ) : (
                      <>
                        {["failed", "paused", "cancelled"].includes(t.status) && (
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            onClick={() => api.retryDownload(t.id).then(onRefreshDownloads)}
                          >
                            <IconRefresh size={12} />
                            重试
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => api.deleteDownload(t.id).then(onRefreshDownloads)}
                        >
                          <IconTrash size={12} />
                        </button>
                      </>
                    )}
                  </div>
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, fontFamily: "var(--font-mono)", color: "var(--ink-muted)" }}>
                  <span>
                    {fmtBytes(t.downloaded_bytes)} {t.total_bytes > 0 ? `/ ${fmtBytes(t.total_bytes)}` : ""}
                  </span>
                  <span>
                    {t.status === "downloading" && t.eta_seconds ? `预计剩余 ${Math.ceil(t.eta_seconds)}s` : `${(t.progress_pct || 0).toFixed(1)}%`}
                  </span>
                </div>
                <div className="progress-track">
                  <div className="progress-fill" style={{ width: `${Math.min(100, t.progress_pct || 0)}%` }} />
                </div>
                {t.error && <div style={{ fontSize: 11.5, color: "var(--danger)" }}>{t.error}</div>}
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Search Results OR Hardware-Neutral Featured Models */}
      {hasSearched ? (
        <section style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <h2 style={{ margin: 0, fontSize: 16, fontWeight: 800 }}>
              {sourceLabel(source)} 检索结果 ({results.length})
            </h2>
          </div>

          {results.length === 0 && !searching ? (
            <div className="glass-card" style={{ textAlign: "center", padding: "40px 20px", color: "var(--ink-muted)" }}>
              未在 {sourceLabel(source)} 找到与「{query}」匹配的模型仓库，请尝试切换来源或简化关键词。
            </div>
          ) : (
            <div className="grid-3">
              {results.map((item) => (
                <article
                  key={`${item.source}:${item.repo_id}`}
                  className="glass-card interactive hub-card-anim"
                  style={{ display: "flex", flexDirection: "column", gap: 10 }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 10 }}>
                    <div style={{ display: "flex", alignItems: "flex-start", gap: 12, minWidth: 0, flex: 1 }}>
                      <HubAvatar avatarUrl={item.avatar_url} vendor={item.vendor} name={item.repo_id} />
                      <div style={{ minWidth: 0 }}>
                        <div style={{ fontWeight: 800, fontSize: 14.5, color: "var(--ink)", wordBreak: "break-word" }}>
                          {item.name}
                        </div>
                        <div style={{ fontSize: 11.5, fontFamily: "var(--font-mono)", color: "var(--ink-muted)" }}>
                          {item.repo_id}
                        </div>
                      </div>
                    </div>
                    <span className="tag cyan" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                      {item.source === "modelscope" ? (
                        <>
                          <IconModelScope size={12} /> 魔搭
                        </>
                      ) : (
                        <>
                          <IconHuggingFace size={12} /> HF
                        </>
                      )}
                    </span>
                  </div>

                  <p
                    style={{
                      margin: 0,
                      fontSize: 12.5,
                      color: "var(--ink-secondary)",
                      display: "-webkit-box",
                      WebkitLineClamp: 2,
                      WebkitBoxOrient: "vertical",
                      overflow: "hidden",
                      minHeight: 36,
                    }}
                  >
                    {item.description || "开源大语言模型权重仓库"}
                  </p>

                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    {item.is_gguf && <span className="tag ok">GGUF</span>}
                    {item.is_moe && <span className="tag indigo">MoE</span>}
                    {item.downloads > 0 && <span className="tag">下载 {fmtCount(item.downloads)}</span>}
                    {item.stars > 0 && <span className="tag">星标 {fmtCount(item.stars)}</span>}
                  </div>

                  <div style={{ marginTop: "auto", display: "flex", gap: 8, paddingTop: 4 }}>
                    <button
                      type="button"
                      className="btn btn-primary"
                      style={{ flex: 1 }}
                      disabled={quickBusyId === item.repo_id}
                      onClick={() => quickInstallModel(item.source === "huggingface" ? "huggingface" : "modelscope", item.repo_id, "", item.avatar_url || "")}
                    >
                      <IconBolt size={14} />
                      {quickBusyId === item.repo_id ? "匹配最佳量化中..." : "一键下载安装"}
                    </button>
                    <button
                      type="button"
                      className="btn"
                      title="手动选择其他量化文件"
                      onClick={() => openRepoFiles(item.source === "huggingface" ? "huggingface" : "modelscope", item.repo_id, item.name, item.avatar_url || "")}
                    >
                      <IconFolder size={14} />
                      选版本
                    </button>
                  </div>
                </article>
              ))}
            </div>
          )}
        </section>
      ) : (
        <section style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
            <div>
              <h2 style={{ margin: 0, fontSize: 16, fontWeight: 800 }}>全模态开源模型广场</h2>
              <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                支持大语言模型、图片生成、视频生成、语音克隆与口播数字人一键下载 · 自动匹配对应引擎并导出标准 API
              </span>
            </div>
            <div className="seg-pills" style={{ flexWrap: "wrap" }}>
              {(
                [
                  { id: "all", label: "全部精选" },
                  { id: "llm", label: "大语言模型" },
                  { id: "image", label: "图片生成" },
                  { id: "video", label: "视频生成" },
                  { id: "speech", label: "语音与克隆" },
                  { id: "digital_human", label: "口播数字人" },
                ] as { id: DiscoverModality; label: string }[]
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  className={`seg-btn ${modality === tab.id ? "active" : ""}`}
                  onClick={() => setModality(tab.id)}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          {(modality === "all" || modality === "llm") && (
            <>
              {modality === "all" && (
                <div style={{ fontSize: 13, fontWeight: 700, color: "var(--ink-secondary)" }}>大语言模型（LLM 对话 · /v1/chat/completions）</div>
              )}
              <div className="grid-3">
            {featured.map((f) => {
              const fitClass =
                f.fit.fit === "full_vram" || f.fit.fit === "vram_full"
                  ? "ok"
                  : f.fit.fit === "hybrid_ok" || f.fit.fit === "unified_pool"
                    ? "cyan"
                    : "warn";
              const targetRepo = f.alt_modelscope_id || f.id;
              return (
                <article
                  key={f.id}
                  className="glass-card interactive hub-card-anim"
                  style={{ display: "flex", flexDirection: "column", gap: 10 }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 10 }}>
                    <div style={{ display: "flex", alignItems: "flex-start", gap: 12, minWidth: 0, flex: 1 }}>
                      <HubAvatar avatarUrl={f.avatar_url} vendor={f.vendor} name={f.title} />
                      <div style={{ minWidth: 0 }}>
                        <div style={{ fontWeight: 800, fontSize: 14.5, color: "var(--ink)" }}>{f.title}</div>
                        <div style={{ fontSize: 11.5, fontFamily: "var(--font-mono)", color: "var(--ink-muted)" }}>
                          {targetRepo}
                        </div>
                      </div>
                    </div>
                    <span className={`tag ${fitClass}`}>{f.fit.badge}</span>
                  </div>

                  <p style={{ margin: 0, fontSize: 12.5, color: "var(--ink-secondary)", lineHeight: 1.55 }}>
                    {f.benchmark_note}
                  </p>

                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    <span className="tag">{f.params}</span>
                    {f.is_moe && <span className="tag indigo">MoE</span>}
                    <span className="tag">{fmtBytes(f.size_bytes)}</span>
                    <span className="tag cyan">{f.recommended_engine}</span>
                  </div>

                  <div style={{ marginTop: "auto", display: "flex", gap: 8, paddingTop: 4 }}>
                    <button
                      type="button"
                      className="btn btn-primary"
                      style={{ flex: 1 }}
                      disabled={quickBusyId === targetRepo}
                      onClick={() => quickInstallModel(f.source === "huggingface" ? "huggingface" : "modelscope", targetRepo, f.recommended_file, f.avatar_url || "")}
                    >
                      <IconBolt size={14} />
                      {quickBusyId === targetRepo ? "自动加入下载..." : "一键下载安装"}
                    </button>
                    <button
                      type="button"
                      className="btn"
                      title="浏览全部量化版本"
                      onClick={() => openRepoFiles(f.source === "huggingface" ? "huggingface" : "modelscope", targetRepo, f.title, f.avatar_url || "")}
                    >
                      <IconFolder size={14} />
                      选量化
                    </button>
                  </div>
                </article>
              );
            })}
              </div>
            </>
          )}

          {modality !== "llm" && (mediaSt?.models || []).length > 0 && (
            <>
              <div style={{ fontSize: 13, fontWeight: 700, color: "var(--ink-secondary)", marginTop: modality === "all" ? 8 : 0 }}>
                {modality === "all"
                  ? "多模态专精模型（图片 · 视频 · 语音与克隆 · 口播数字人 · 自动调用对应引擎）"
                  : modality === "image"
                    ? "图片生成模型（Cosmic 图像生成引擎 · /v1/images/generations）"
                    : modality === "video"
                      ? "视频生成模型（Cosmic 视频生成引擎 · /v1/videos）"
                      : modality === "speech"
                        ? "语音合成、克隆与识别模型（Cosmic 语音引擎 · /v1/audio/*）"
                        : "口播数字人模型（Cosmic 口播数字人引擎 · /v1/digital-human/*）"}
              </div>
              <div className="grid-3">
                {(mediaSt?.models || [])
                  .filter((m) => modality === "all" || m.engine_id === modality)
                  .map((m) => {
                    const ModIcon =
                      m.engine_id === "image"
                        ? IconImage
                        : m.engine_id === "video"
                          ? IconVideo
                          : m.engine_id === "speech"
                            ? IconMic
                            : IconAvatar;
                    const modLabel =
                      m.engine_id === "image"
                        ? "图片生成"
                        : m.engine_id === "video"
                          ? "视频生成"
                          : m.engine_id === "speech"
                            ? m.capability === "asr"
                              ? "语音识别"
                              : "语音合成/克隆"
                            : "口播数字人";
                    const studioSubTab = m.engine_id === "digital_human" ? "avatar" : m.engine_id;
                    return (
                      <article key={m.id} className="glass-card interactive hub-card-anim" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 10 }}>
                          <div style={{ display: "flex", alignItems: "flex-start", gap: 10, minWidth: 0, flex: 1 }}>
                            <span
                              style={{
                                width: 42,
                                height: 42,
                                borderRadius: 11,
                                background: "var(--surface-subtle)",
                                border: "1px solid var(--line)",
                                display: "grid",
                                placeItems: "center",
                                flexShrink: 0,
                              }}
                            >
                              <ModIcon size={19} />
                            </span>
                            <div style={{ minWidth: 0 }}>
                              <div style={{ fontWeight: 700, fontSize: 13.8, color: "var(--ink)", lineHeight: 1.35 }}>{m.name}</div>
                              <div style={{ fontSize: 11, fontFamily: "var(--font-mono)", color: "var(--ink-muted)", marginTop: 2 }}>{m.id}</div>
                            </div>
                          </div>
                          <span className={`tag ${m.downloaded ? "ok" : m.fit === "ready" ? "cyan" : ""}`}>
                            {m.downloaded ? "已入库" : m.fit_note}
                          </span>
                        </div>

                        <p style={{ margin: 0, fontSize: 12.2, color: "var(--ink-secondary)", lineHeight: 1.55 }}>{m.summary}</p>

                        <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                          <span className="tag indigo">{modLabel}</span>
                          <span className="tag">{m.size_gib} GB</span>
                          <span className="tag">{m.license}</span>
                          {m.tags.slice(0, 2).map((tg) => (
                            <span key={tg} className="tag">{tg}</span>
                          ))}
                        </div>

                        {m.download_error && <div style={{ fontSize: 11.5, color: "var(--danger)" }}>{m.download_error}</div>}

                        <div style={{ marginTop: "auto", display: "flex", gap: 8, paddingTop: 4 }}>
                          {m.downloaded ? (
                            <button
                              type="button"
                              className="btn btn-primary"
                              style={{ flex: 1 }}
                              onClick={() => onOpenMediaTab?.(studioSubTab)}
                            >
                              <IconCheck size={14} /> 已就绪 · 去工坊调用
                            </button>
                          ) : (
                            <button
                              type="button"
                              className="btn btn-primary"
                              style={{ flex: 1 }}
                              disabled={mediaDlBusyId === m.id || m.downloading}
                              onClick={() => handleDownloadMediaModel(m)}
                            >
                              <IconDownload size={14} />
                              {m.downloading ? "后台拉取权重中…" : `一键下载模型 (${m.size_gib} GB)`}
                            </button>
                          )}
                        </div>
                      </article>
                    );
                  })}
              </div>
            </>
          )}
        </section>
      )}

      {/* Native <dialog> File Picker Modal */}
      <dialog
        ref={filesDialogRef}
        className="cosmic-modal"
        closedby="any"
        onCancel={(e) => {
          e.preventDefault();
          closeFilesDialog();
        }}
        onClick={handleDialogClick}
      >
        <div
          style={{
            padding: "18px 22px",
            borderBottom: "1px solid var(--line)",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 12,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 12, minWidth: 0 }}>
            <ModelBrandIcon vendor={selectedRepo?.repoId} name={selectedRepo?.title || ""} size={42} />
            <div style={{ minWidth: 0 }}>
              <div style={{ fontWeight: 700, fontSize: 16 }}>{selectedRepo?.title}</div>
              <div style={{ fontSize: 12, fontFamily: "var(--font-mono)", color: "var(--ink-muted)" }}>
                {selectedRepo?.source.toUpperCase()} · {selectedRepo?.repoId}
              </div>
            </div>
          </div>
          <button type="button" className="btn btn-sm" onClick={closeFilesDialog} aria-label="关闭弹窗">
            <IconX size={15} />
          </button>
        </div>

        <div className="scroll-area" style={{ padding: "16px 22px 22px", maxHeight: "64dvh", display: "flex", flexDirection: "column", gap: 10 }}>
          {filesLoading && <div style={{ padding: 28, textAlign: "center", color: "var(--ink-muted)" }}>正在获取仓库文件列表...</div>}
          {filesErr && <div className="tag danger">{filesErr}</div>}
          {!filesLoading && !filesErr && files.length === 0 && (
            <div style={{ padding: 28, textAlign: "center", color: "var(--ink-muted)" }}>
              该仓库暂未发现可直接下载的 GGUF / SafeTensors 权重文件。
            </div>
          )}
          {!filesLoading && !filesErr && files.length > 0 && files.every((f) => f.format !== "gguf") && selectedRepo && (
            <div
              style={{
                padding: "12px 14px",
                borderRadius: 12,
                background: "var(--accent-soft)",
                border: "1px solid var(--accent-border)",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: 12,
                flexWrap: "wrap",
              }}
            >
              <div style={{ fontSize: 12.5, color: "var(--ink)", lineHeight: 1.5 }}>
                <strong>Apple 超频 / 完整权重目录</strong> · 需同时下载全部权重分片与词表配置方可加载推理
              </div>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                disabled={quickBusyId === selectedRepo.repoId}
                onClick={async () => {
                  await quickInstallModel(selectedRepo.source, selectedRepo.repoId, "", selectedRepo.avatarUrl || "");
                  closeFilesDialog();
                }}
              >
                <IconBolt size={13} />
                {quickBusyId === selectedRepo.repoId ? "加入队列..." : "一键完整下载此模型"}
              </button>
            </div>
          )}
          {files.map((file) => (
            <div
              key={file.path}
              style={{
                padding: "12px 14px",
                borderRadius: 14,
                background: "var(--surface-subtle)",
                border: "1px solid var(--line)",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: 12,
              }}
            >
              <div style={{ minWidth: 0 }}>
                <div style={{ fontWeight: 700, fontSize: 13, fontFamily: "var(--font-mono)", wordBreak: "break-all" }}>
                  {file.name || file.path}
                </div>
                <div style={{ display: "flex", gap: 6, marginTop: 5, flexWrap: "wrap" }}>
                  <span className="tag">{file.quant || file.format.toUpperCase()}</span>
                  <span className="tag">{fmtBytes(file.size_bytes)}</span>
                  <span className={`tag ${file.fit.fit === "full_vram" || file.fit.fit === "vram_full" ? "ok" : "cyan"}`}>{file.fit.badge}</span>
                </div>
              </div>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                disabled={dlStarting === file.path}
                onClick={() => startFileDownload(file)}
              >
                <IconDownload size={13} />
                {dlStarting === file.path ? "加入队列..." : "下载"}
              </button>
            </div>
          ))}
        </div>
      </dialog>
    </div>
  );
};
