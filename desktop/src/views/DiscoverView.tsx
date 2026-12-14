import React, { useEffect, useMemo, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api, fmtBytes, fmtCount } from "../lib/api";
import type {
  AppEdition,
  DownloadTask,
  FeaturedModel,
  HubFileItem,
  HubFormatFilter,
  HubModelItem,
  HubSizeTier,
  HubSortKey,
  HubVendorFilter,
  MediaModelItem,
  MediaStudioStatus,
} from "../types";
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

interface DownloadGroup {
  key: string;
  source: string;
  repoId: string;
  title: string;
  subtitle: string;
  tasks: DownloadTask[];
  totalFiles: number;
  completedFiles: number;
  activeFiles: number;
  failedFiles: number;
  totalBytes: number;
  downloadedBytes: number;
  speedBps: number;
  progressPct: number;
  etaSeconds: number | null;
  status: DownloadTask["status"];
  activeFilename: string;
  firstError: string;
}

function fmtEta(sec: number): string {
  const s = Math.max(1, Math.ceil(sec));
  if (s < 60) return `${s} 秒`;
  const m = Math.floor(s / 60);
  const remS = s % 60;
  if (m < 60) return remS > 0 ? `${m} 分 ${remS} 秒` : `${m} 分钟`;
  const h = Math.floor(m / 60);
  const remM = m % 60;
  return remM > 0 ? `${h} 小时 ${remM} 分` : `${h} 小时`;
}

const SORT_OPTIONS: { id: HubSortKey; label: string }[] = [
  { id: "default", label: "综合热门" },
  { id: "newest", label: "最新发布" },
  { id: "downloads", label: "热度最多" },
  { id: "likes", label: "点赞最多" },
];

const SIZE_TIER_OPTIONS: { id: HubSizeTier; label: string }[] = [
  { id: "all", label: "全部参数" },
  { id: "tiny", label: "≤4B 轻量" },
  { id: "small", label: "4B–14B 主力" },
  { id: "medium", label: "14B–36B 旗舰" },
  { id: "large", label: "36B–100B" },
  { id: "xlarge", label: "100B+ 超大" },
];

const FORMAT_OPTIONS: { id: HubFormatFilter; label: string }[] = [
  { id: "all", label: "全部格式" },
  { id: "gguf", label: "GGUF 通用" },
  { id: "apple", label: "苹果极速" },
  { id: "moe", label: "MoE 稀疏" },
];

const VENDOR_OPTIONS: { id: HubVendorFilter; label: string; quickQuery?: string }[] = [
  { id: "all", label: "全部系列" },
  { id: "qwen", label: "Qwen3", quickQuery: "Qwen3" },
  { id: "deepseek", label: "DeepSeek" },
  { id: "llama", label: "Llama" },
  { id: "gemma", label: "Gemma" },
  { id: "glm", label: "GLM" },
  { id: "minimax", label: "MiniMax" },
  { id: "mistral", label: "Mistral" },
];

function fmtUpdatedAt(raw?: number | string): string {
  if (!raw) return "";
  let ms = 0;
  if (typeof raw === "number") {
    ms = raw > 1e12 ? raw : raw * 1000;
  } else if (/^\d+$/.test(raw.trim())) {
    const n = Number(raw.trim());
    ms = n > 1e12 ? n : n * 1000;
  } else {
    const parsed = Date.parse(raw);
    if (Number.isFinite(parsed)) ms = parsed;
  }
  if (!ms || !Number.isFinite(ms)) return "";
  const diffSec = Math.max(0, Math.floor((Date.now() - ms) / 1000));
  if (diffSec < 3600) return `${Math.max(1, Math.floor(diffSec / 60))} 分钟前`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)} 小时前`;
  if (diffSec < 86400 * 30) return `${Math.floor(diffSec / 86400)} 天前`;
  const d = new Date(ms);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}

const HubAvatar: React.FC<{ avatarUrl?: string; vendor?: string; name: string }> = ({ avatarUrl, vendor, name }) => (
  <ModelAvatar avatarUrl={avatarUrl} vendor={vendor} name={name} size={46} />
);

export const DiscoverView: React.FC<Props> = ({ edition, downloads, onRefreshDownloads, onOpenMediaTab }) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const filesDialogRef = useRef<HTMLDialogElement | null>(null);

  const [source, setSource] = useState<HubSource>("modelscope");
  const [modality, setModality] = useState<DiscoverModality>("all");
  const [llmViewMode, setLlmViewMode] = useState<"live" | "featured">("live");
  const [sortBy, setSortBy] = useState<HubSortKey>("default");
  const [sizeTier, setSizeTier] = useState<HubSizeTier>("all");
  const [formatFilter, setFormatFilter] = useState<HubFormatFilter>("all");
  const [vendorFilter, setVendorFilter] = useState<HubVendorFilter>("all");
  const [mediaSt, setMediaSt] = useState<MediaStudioStatus | null>(null);
  const [mediaDlBusyId, setMediaDlBusyId] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [featured, setFeatured] = useState<FeaturedModel[]>([]);
  const [results, setResults] = useState<HubModelItem[]>([]);
  const [totalCount, setTotalCount] = useState(0);
  const [page, setPage] = useState(1);
  const [hasMore, setHasMore] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [searching, setSearching] = useState(false);
  const [searchErr, setSearchErr] = useState("");
  const [searchNotice, setSearchNotice] = useState("");
  const [quickToast, setQuickToast] = useState<{ ok: boolean; msg: string; repoUrl?: string } | null>(null);
  const [quickBusyId, setQuickBusyId] = useState<string | null>(null);
  const [cardErrors, setCardErrors] = useState<Record<string, string>>({});
  const [hasSearched, setHasSearched] = useState(false);
  const reqSeqRef = useRef(0);
  const queueSectionRef = useRef<HTMLElement | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const showToast = (toast: { ok: boolean; msg: string; repoUrl?: string }) => {
    setQuickToast(toast);
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setQuickToast(null), toast.ok ? 6500 : 10000);
  };

  // File picker modal state
  const [selectedRepo, setSelectedRepo] = useState<{ source: HubSource; repoId: string; title: string; avatarUrl?: string } | null>(null);
  const [files, setFiles] = useState<HubFileItem[]>([]);
  const [filesLoading, setFilesLoading] = useState(false);
  const [filesErr, setFilesErr] = useState("");
  const [dlStarting, setDlStarting] = useState<string | null>(null);

  useEffect(() => {
    api.hubFeatured().then((r) => setFeatured(Array.isArray(r?.items) ? r.items : [])).catch(() => {});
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

  const fetchHubModels = async (opts?: {
    q?: string;
    src?: HubSource;
    sort?: HubSortKey;
    size?: HubSizeTier;
    fmt?: HubFormatFilter;
    vendor?: HubVendorFilter;
    nextPage?: number;
    append?: boolean;
    markSearched?: boolean;
  }) => {
    const targetQ = (opts?.q ?? query).trim();
    const targetSrc = opts?.src ?? source;
    const targetSort = opts?.sort ?? sortBy;
    const targetSize = opts?.size ?? sizeTier;
    const targetFmt = opts?.fmt ?? formatFilter;
    const targetVendor = opts?.vendor ?? vendorFilter;
    const targetPage = opts?.nextPage ?? 1;
    const append = Boolean(opts?.append);
    const seq = ++reqSeqRef.current;

    if (append) {
      setLoadingMore(true);
    } else {
      setSearching(true);
      setSearchErr("");
      setSearchNotice("");
    }
    if (opts?.markSearched) {
      setHasSearched(true);
      setLlmViewMode("live");
    }
    try {
      const res = await api.hubSearch(targetSrc, targetQ, targetPage, {
        pageSize: 24,
        sort: targetSort,
        sizeTier: targetSize,
        formatFilter: targetFmt,
        vendor: targetVendor,
      });
      if (seq !== reqSeqRef.current) return;
      const incoming = Array.isArray(res.items) ? res.items : [];
      setResults((prev) => {
        if (!append) return incoming;
        const seen = new Set(prev.map((x) => `${x.source}:${x.repo_id}`));
        return [...prev, ...incoming.filter((x) => !seen.has(`${x.source}:${x.repo_id}`))];
      });
      setTotalCount(Number(res.total || incoming.length));
      setPage(targetPage);
      setHasMore(Boolean(res.has_more));
      if (res.notice) setSearchNotice(res.notice);
    } catch (e) {
      if (seq !== reqSeqRef.current) return;
      setSearchErr(e instanceof Error ? e.message : String(e));
      if (!append) {
        setResults([]);
        setHasMore(false);
      }
    } finally {
      if (seq === reqSeqRef.current) {
        setSearching(false);
        setLoadingMore(false);
      }
    }
  };

  // Auto-load live official hub catalog on mount & whenever source or filter pills change
  useEffect(() => {
    void fetchHubModels({ nextPage: 1, append: false });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [source, sortBy, sizeTier, formatFilter, vendorFilter]);

  const doSearch = async (qOverride?: string, srcOverride?: HubSource) => {
    const targetQ = (qOverride ?? query).trim();
    const targetSrc = srcOverride ?? source;
    await fetchHubModels({
      q: targetQ,
      src: targetSrc,
      nextPage: 1,
      append: false,
      markSearched: Boolean(targetQ),
    });
  };

  const resetToFeatured = () => {
    setQuery("");
    setSortBy("default");
    setSizeTier("all");
    setFormatFilter("all");
    setVendorFilter("all");
    setHasSearched(false);
    setLlmViewMode("featured");
    setSearchErr("");
    setSearchNotice("");
  };

  const hasActiveFilters =
    hasSearched ||
    query.trim().length > 0 ||
    sortBy !== "default" ||
    sizeTier !== "all" ||
    formatFilter !== "all" ||
    vendorFilter !== "all";

  const quickInstallModel = async (src: HubSource, repoId: string, preferredFile = "", avatarUrl = "", webUrl = "") => {
    setQuickBusyId(repoId);
    setCardErrors((prev) => {
      if (!prev[repoId]) return prev;
      const next = { ...prev };
      delete next[repoId];
      return next;
    });
    try {
      const res = await api.hubQuickDownload(src, repoId, preferredFile, avatarUrl);
      const selected = res.selected_files || [];
      const summary =
        selected.length > 1
          ? `已开始下载「${repoId}」（共 ${selected.length} 个文件），完成后将自动入库到「模型库」`
          : selected.length === 1
            ? `已开始下载「${selected[0].name}」（${repoId}），完成后将自动入库到「模型库」`
            : `已开始下载「${repoId}」，完成后将自动入库到「模型库」`;
      showToast({ ok: true, msg: summary });
      onRefreshDownloads();
    } catch (e) {
      const rawMsg = e instanceof Error ? e.message : String(e);
      const friendly = rawMsg.includes("找到可直接下载的")
        ? "该官网仓库暂无可直接下载的模型权重文件（可能仅为文档/脚本仓），请换一个带 GGUF / 苹果极速 标签的模型。"
        : rawMsg;
      setCardErrors((prev) => ({ ...prev, [repoId]: friendly }));
      showToast({
        ok: false,
        msg: `下载未启动 (${repoId})：${friendly}`,
        repoUrl: webUrl || (src === "modelscope" ? `https://modelscope.cn/models/${repoId}` : ""),
      });
    } finally {
      setQuickBusyId(null);
    }
  };

  const groupedDownloads = useMemo<DownloadGroup[]>(() => {
    const map = new Map<string, DownloadTask[]>();
    for (const t of downloads) {
      const key = `${t.source || "hub"}::${t.repo_id || t.filename || t.id}`;
      const list = map.get(key);
      if (list) list.push(t);
      else map.set(key, [t]);
    }
    const groups: DownloadGroup[] = [];
    for (const [key, tasks] of map.entries()) {
      const first = tasks[0];
      const totalFiles = tasks.length;
      const completedFiles = tasks.filter((t) => t.status === "completed").length;
      const downloadingTasks = tasks.filter((t) => t.status === "downloading");
      const verifyingTasks = tasks.filter((t) => t.status === "verifying");
      const queuedTasks = tasks.filter((t) => t.status === "queued");
      const failedTasks = tasks.filter((t) => t.status === "failed");
      const pausedTasks = tasks.filter((t) => t.status === "paused");
      const cancelledTasks = tasks.filter((t) => t.status === "cancelled");
      const activeFiles = downloadingTasks.length + verifyingTasks.length + queuedTasks.length;

      const totalBytes = tasks.reduce((acc, t) => acc + Math.max(0, t.total_bytes || 0), 0);
      const downloadedBytes = tasks.reduce((acc, t) => {
        if (t.status === "completed" && t.total_bytes > 0) return acc + Math.max(t.downloaded_bytes || 0, t.total_bytes);
        return acc + Math.max(0, t.downloaded_bytes || 0);
      }, 0);
      const speedBps = downloadingTasks.reduce((acc, t) => acc + Math.max(0, t.speed_bps || 0), 0);

      let progressPct = 0;
      if (completedFiles === totalFiles) {
        progressPct = 100;
      } else if (totalBytes > 0) {
        progressPct = Math.min(100, Math.max(0, (downloadedBytes / totalBytes) * 100));
      } else {
        const sumPct = tasks.reduce((acc, t) => acc + (t.status === "completed" ? 100 : Math.max(0, t.progress_pct || 0)), 0);
        progressPct = totalFiles > 0 ? Math.min(100, sumPct / totalFiles) : 0;
      }

      const remainingBytes = Math.max(0, totalBytes - downloadedBytes);
      let etaSeconds: number | null = null;
      if (speedBps > 0 && remainingBytes > 0) {
        etaSeconds = remainingBytes / speedBps;
      } else if (downloadingTasks.length === 1 && downloadingTasks[0].eta_seconds) {
        etaSeconds = downloadingTasks[0].eta_seconds;
      }

      let status: DownloadTask["status"] = "completed";
      if (downloadingTasks.length > 0) status = "downloading";
      else if (verifyingTasks.length > 0) status = "verifying";
      else if (queuedTasks.length > 0) status = "queued";
      else if (completedFiles === totalFiles) status = "completed";
      else if (failedTasks.length > 0) status = "failed";
      else if (pausedTasks.length > 0) status = "paused";
      else if (cancelledTasks.length > 0) status = "cancelled";

      const repoId = first.repo_id || "";
      const title = repoId || first.filename;
      const subtitle = totalFiles === 1 && repoId && first.filename !== repoId ? first.filename : "";
      const activeFilename = downloadingTasks[0]?.filename || verifyingTasks[0]?.filename || "";
      const firstError = failedTasks.find((t) => t.error)?.error || tasks.find((t) => t.error)?.error || "";

      groups.push({
        key,
        source: first.source || "modelscope",
        repoId,
        title,
        subtitle,
        tasks,
        totalFiles,
        completedFiles,
        activeFiles,
        failedFiles: failedTasks.length,
        totalBytes,
        downloadedBytes,
        speedBps,
        progressPct,
        etaSeconds,
        status,
        activeFilename,
        firstError,
      });
    }
    return groups;
  }, [downloads]);

  const groupByRepo = useMemo(() => {
    const map = new Map<string, DownloadGroup>();
    for (const g of groupedDownloads) {
      if (g.repoId) map.set(g.repoId, g);
    }
    return map;
  }, [groupedDownloads]);

  const scrollToDownloadQueue = () => {
    queueSectionRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const [groupBusyKey, setGroupBusyKey] = useState<string | null>(null);

  const runGroupAction = async (group: DownloadGroup, action: "cancel" | "retry" | "delete") => {
    setGroupBusyKey(group.key);
    try {
      if (action === "cancel") {
        const targets = group.tasks.filter((t) => ["queued", "downloading", "verifying"].includes(t.status));
        await Promise.all(targets.map((t) => api.cancelDownload(t.id).catch(() => {})));
      } else if (action === "retry") {
        const targets = group.tasks.filter((t) => ["failed", "paused", "cancelled"].includes(t.status));
        await Promise.all(targets.map((t) => api.retryDownload(t.id).catch(() => {})));
      } else {
        await Promise.all(group.tasks.map((t) => api.deleteDownload(t.id).catch(() => {})));
      }
      onRefreshDownloads();
    } finally {
      setGroupBusyKey(null);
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
        <h1 className="page-title">模型广场</h1>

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
                setLlmViewMode("live");
                setSearchErr("");
                setSearchNotice("");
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
              placeholder={`实时检索 ${sourceLabel(source)} 全量开源模型，如 Qwen4、DeepSeek、Gemma、Llama...`}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
          <button type="submit" className="btn btn-primary btn-lg" disabled={searching}>
            <IconSearch size={15} />
            {searching ? "同步官网中..." : "搜索模型"}
          </button>
          {hasActiveFilters && (
            <button
              type="button"
              className="btn"
              onClick={resetToFeatured}
            >
              返回精选
            </button>
          )}
        </div>

        {/* Multi-Facet Community Filter Bar: Sort + Size + Format + Series */}
        <div style={{ display: "flex", flexDirection: "column", gap: 8, paddingTop: 4, borderTop: "1px solid var(--line)" }}>
          <div style={{ display: "flex", gap: 14, flexWrap: "wrap", alignItems: "center", justifyContent: "space-between" }}>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              <span style={{ fontSize: 11.5, fontWeight: 600, color: "var(--ink-muted)", minWidth: 32 }}>排序</span>
              <div className="seg-pills">
                {SORT_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`seg-btn ${sortBy === opt.id ? "active" : ""}`}
                    onClick={() => {
                      setSortBy(opt.id);
                      setLlmViewMode("live");
                    }}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              <span style={{ fontSize: 11.5, fontWeight: 600, color: "var(--ink-muted)", minWidth: 32 }}>格式</span>
              <div className="seg-pills">
                {FORMAT_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`seg-btn ${formatFilter === opt.id ? "active" : ""}`}
                    onClick={() => {
                      setFormatFilter(opt.id);
                      setLlmViewMode("live");
                    }}
                  >
                    {opt.id === "apple" && edition === "macos" ? "苹果极速 · 推荐" : opt.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
            <span style={{ fontSize: 11.5, fontWeight: 600, color: "var(--ink-muted)", minWidth: 32 }}>参数</span>
            {SIZE_TIER_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                className={`btn btn-sm ${sizeTier === opt.id ? "btn-primary" : ""}`}
                onClick={() => {
                  setSizeTier(opt.id);
                  setLlmViewMode("live");
                }}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
            <span style={{ fontSize: 11.5, fontWeight: 600, color: "var(--ink-muted)", minWidth: 32 }}>系列</span>
            {VENDOR_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                className={`btn btn-sm ${vendorFilter === opt.id ? "btn-primary" : ""}`}
                onClick={() => {
                  setVendorFilter(opt.id);
                  setLlmViewMode("live");
                  if (opt.quickQuery) {
                    setHasSearched(true);
                  }
                }}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
        {searchErr && <div className="tag danger" style={{ alignSelf: "flex-start" }}>{searchErr}</div>}
        {searchNotice && <div className="tag warn" style={{ alignSelf: "flex-start", height: "auto", padding: "6px 10px" }}>{searchNotice}</div>}
        {quickToast && (
          <div
            style={{
              padding: "10px 14px",
              borderRadius: 12,
              background: quickToast.ok ? "var(--ok-soft)" : "var(--danger-soft)",
              border: `1px solid ${quickToast.ok ? "rgba(31,138,76,0.24)" : "rgba(215,0,21,0.24)"}`,
              color: quickToast.ok ? "var(--ok)" : "var(--danger)",
              fontSize: 12.5,
              fontWeight: 500,
              lineHeight: 1.55,
              wordBreak: "break-word",
              overflowWrap: "anywhere",
            }}
          >
            {quickToast.msg}
          </div>
        )}
      </form>

      {/* Unified Per-Model Download Queue */}
      {groupedDownloads.length > 0 && (
        <section ref={queueSectionRef} className="glass-card hud-card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <div style={{ fontWeight: 600, fontSize: 14.5, display: "inline-flex", alignItems: "center", gap: 8 }}>
              <IconDownload size={15} />
              下载队列 ({groupedDownloads.length})
            </div>
            <button type="button" className="btn btn-sm" onClick={onRefreshDownloads}>
              <IconRefresh size={13} />
              刷新进度
            </button>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {groupedDownloads.map((g) => {
              const isActive = g.activeFiles > 0;
              const canRetry = !isActive && g.tasks.some((t) => ["failed", "paused", "cancelled"].includes(t.status));
              const busy = groupBusyKey === g.key;
              return (
                <div
                  key={g.key}
                  data-testid="download-group-card"
                  style={{
                    padding: "13px 16px",
                    borderRadius: 16,
                    background: "var(--surface-subtle)",
                    border: "1px solid var(--line)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 8,
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0, flex: "1 1 260px" }}>
                      <div style={{ minWidth: 0 }}>
                        <div
                          style={{
                            fontWeight: 600,
                            fontSize: 14,
                            color: "var(--ink)",
                            overflow: "hidden",
                            textOverflow: "ellipsis",
                            whiteSpace: "nowrap",
                          }}
                          title={g.title}
                        >
                          {g.title}
                        </div>
                        {g.subtitle && (
                          <div
                            style={{
                              fontSize: 11.5,
                              fontFamily: "var(--font-mono)",
                              color: "var(--ink-muted)",
                              overflow: "hidden",
                              textOverflow: "ellipsis",
                              whiteSpace: "nowrap",
                            }}
                          >
                            {g.subtitle}
                          </div>
                        )}
                      </div>
                      {g.totalFiles > 1 && (
                        <span className="tag" style={{ fontFamily: "var(--font-mono)", flexShrink: 0 }}>
                          {g.completedFiles} / {g.totalFiles} 文件
                        </span>
                      )}
                      <span className="tag" style={{ flexShrink: 0 }}>
                        {g.source === "huggingface" ? "HF" : "魔搭"}
                      </span>
                    </div>

                    <div style={{ display: "flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
                      <span
                        className={`tag ${
                          g.status === "completed"
                            ? "ok"
                            : g.status === "failed" || g.status === "cancelled"
                              ? "danger"
                              : "cyan"
                        }`}
                        style={{ fontFamily: "var(--font-mono)" }}
                      >
                        {g.status === "downloading"
                          ? `${g.progressPct.toFixed(1)}% · ${g.speedBps > 0 ? `${fmtBytes(g.speedBps)}/s` : "连接中…"}`
                          : g.status === "queued"
                            ? "排队下载中…"
                            : g.status === "verifying"
                              ? "校验中…"
                              : g.status === "completed"
                                ? "已入库就绪"
                                : g.status === "paused"
                                  ? "已暂停"
                                  : g.status === "cancelled"
                                    ? "已取消"
                                    : g.failedFiles > 0 && g.completedFiles > 0
                                      ? `${g.failedFiles} 个分片失败`
                                      : "下载失败"}
                      </span>
                      {isActive ? (
                        <button
                          type="button"
                          className="btn btn-sm btn-danger"
                          disabled={busy}
                          onClick={() => runGroupAction(g, "cancel")}
                        >
                          取消
                        </button>
                      ) : (
                        <>
                          {canRetry && (
                            <button
                              type="button"
                              className="btn btn-primary btn-sm"
                              disabled={busy}
                              onClick={() => runGroupAction(g, "retry")}
                            >
                              <IconRefresh size={12} />
                              重试
                            </button>
                          )}
                          <button
                            type="button"
                            className="btn btn-sm"
                            title="移除记录"
                            disabled={busy}
                            onClick={() => runGroupAction(g, "delete")}
                          >
                            <IconTrash size={12} />
                          </button>
                        </>
                      )}
                    </div>
                  </div>

                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: 12,
                      fontSize: 11.5,
                      fontFamily: "var(--font-mono)",
                      color: "var(--ink-muted)",
                    }}
                  >
                    <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {fmtBytes(g.downloadedBytes)}
                      {g.totalBytes > 0 ? ` / ${fmtBytes(g.totalBytes)}` : ""}
                      {g.totalFiles > 1 && g.activeFilename ? ` · ${g.activeFilename}` : ""}
                    </span>
                    <span style={{ flexShrink: 0 }}>
                      {g.status === "downloading" && g.etaSeconds
                        ? `预计剩余 ${fmtEta(g.etaSeconds)}`
                        : `${g.progressPct.toFixed(1)}%`}
                    </span>
                  </div>

                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${Math.min(100, g.progressPct)}%` }} />
                  </div>

                  {g.firstError && (
                    <div style={{ fontSize: 11.5, color: "var(--danger)", wordBreak: "break-word" }}>{g.firstError}</div>
                  )}

                  {g.totalFiles > 1 && (
                    <details style={{ marginTop: 2 }}>
                      <summary
                        style={{
                          cursor: "pointer",
                          fontSize: 11.5,
                          color: "var(--ink-muted)",
                          userSelect: "none",
                          listStylePosition: "inside",
                        }}
                      >
                        查看 {g.totalFiles} 个文件分片明细
                      </summary>
                      <div
                        style={{
                          marginTop: 8,
                          paddingTop: 8,
                          borderTop: "1px solid var(--line)",
                          display: "flex",
                          flexDirection: "column",
                          gap: 6,
                          maxHeight: 220,
                          overflowY: "auto",
                        }}
                      >
                        {g.tasks.map((t) => (
                          <div
                            key={t.id}
                            style={{
                              display: "flex",
                              justifyContent: "space-between",
                              alignItems: "center",
                              gap: 10,
                              fontSize: 11.5,
                              fontFamily: "var(--font-mono)",
                              color: "var(--ink-secondary)",
                            }}
                          >
                            <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", flex: 1 }}>
                              {t.filename}
                            </span>
                            <span style={{ color: "var(--ink-muted)", flexShrink: 0 }}>
                              {fmtBytes(t.downloaded_bytes)}
                              {t.total_bytes > 0 ? ` / ${fmtBytes(t.total_bytes)}` : ""}
                            </span>
                            <span
                              style={{
                                flexShrink: 0,
                                color:
                                  t.status === "completed"
                                    ? "var(--ok)"
                                    : t.status === "failed" || t.status === "cancelled"
                                      ? "var(--danger)"
                                      : "var(--accent)",
                              }}
                            >
                              {t.status === "completed"
                                ? "完成"
                                : t.status === "downloading"
                                  ? `${(t.progress_pct || 0).toFixed(0)}%`
                                  : t.status === "queued"
                                    ? "排队"
                                    : t.status === "verifying"
                                      ? "校验"
                                      : t.status === "failed"
                                        ? "失败"
                                        : "已停止"}
                            </span>
                          </div>
                        ))}
                      </div>
                    </details>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Modality Switcher + Live Official Full Hub OR Curated Picks */}
      <section style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
          <div className="seg-pills" style={{ flexWrap: "wrap" }}>
            {(
              [
                { id: "all", label: "全部" },
                { id: "llm", label: "大语言模型" },
                { id: "image", label: "图片" },
                { id: "video", label: "视频" },
                { id: "speech", label: "语音" },
                { id: "digital_human", label: "数字人" },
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

          {(modality === "all" || modality === "llm") && (
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <div className="seg-pills">
                <button
                  type="button"
                  className={`seg-btn ${llmViewMode === "live" ? "active" : ""}`}
                  onClick={() => setLlmViewMode("live")}
                >
                  官网全量实时库{totalCount > 0 ? ` (${fmtCount(totalCount)})` : ""}
                </button>
                <button
                  type="button"
                  className={`seg-btn ${llmViewMode === "featured" ? "active" : ""}`}
                  onClick={() => setLlmViewMode("featured")}
                >
                  本机精选推荐 ({featured.length})
                </button>
              </div>
              {llmViewMode === "live" && (
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={searching}
                  onClick={() => void fetchHubModels({ nextPage: 1, append: false })}
                  title="立即同步官网最新列表"
                >
                  <IconRefresh size={13} />
                  刷新官网
                </button>
              )}
            </div>
          )}
        </div>

        {(modality === "all" || modality === "llm") && llmViewMode === "live" && (
          <>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
              <div style={{ fontSize: 13, fontWeight: 600, color: "var(--ink-secondary)" }}>
                {sourceLabel(source)} 官网实时模型 · 已加载 {results.length}
                {totalCount > results.length ? ` / 共 ${fmtCount(totalCount)} 个` : " 个"}
              </div>
              {searching && <span className="tag cyan">正在从官网实时拉取…</span>}
            </div>

            {results.length === 0 && !searching ? (
              <div className="glass-card" style={{ textAlign: "center", padding: "36px 20px", color: "var(--ink-muted)", display: "flex", flexDirection: "column", alignItems: "center", gap: 10 }}>
                <div>
                  未在 {sourceLabel(source)} 找到符合当前筛选条件的模型，可以放宽参数/格式筛选或切换下载源。
                </div>
                <div style={{ display: "flex", gap: 8 }}>
                  <button type="button" className="btn btn-sm btn-primary" onClick={resetToFeatured}>
                    查看本机精选推荐
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => {
                      setQuery("");
                      setSizeTier("all");
                      setFormatFilter("all");
                      setVendorFilter("all");
                    }}
                  >
                    清空筛选条件
                  </button>
                </div>
              </div>
            ) : (
              <>
                <div className="grid-3">
                  {results.map((item) => {
                    const relTime = fmtUpdatedAt(item.updated_at);
                    const fitBadge = item.fit?.badge || "";
                    const fitClass =
                      item.fit?.fit === "full_vram" || item.fit?.fit === "vram_full"
                        ? "ok"
                        : item.fit?.fit === "hybrid_ok" || item.fit?.fit === "unified_pool"
                          ? "cyan"
                          : "warn";
                    return (
                      <article
                        key={`${item.source}:${item.repo_id}`}
                        className="glass-card interactive hub-card-anim"
                        style={{ display: "flex", flexDirection: "column", gap: 10 }}
                      >
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 10 }}>
                          <div style={{ display: "flex", alignItems: "flex-start", gap: 12, minWidth: 0, flex: 1 }}>
                            <HubAvatar avatarUrl={item.avatar_url} vendor={item.vendor} name={item.repo_id} />
                            <div style={{ minWidth: 0, flex: 1 }}>
                              <div
                                style={{
                                  fontWeight: 700,
                                  fontSize: 14.5,
                                  color: "var(--ink)",
                                  lineHeight: 1.32,
                                  wordBreak: "break-word",
                                }}
                              >
                                {item.name}
                              </div>
                              <div
                                style={{
                                  fontSize: 11.5,
                                  fontFamily: "var(--font-mono)",
                                  color: "var(--ink-muted)",
                                  overflow: "hidden",
                                  textOverflow: "ellipsis",
                                  whiteSpace: "nowrap",
                                  marginTop: 2,
                                }}
                                title={item.repo_id}
                              >
                                {item.repo_id}
                              </div>
                            </div>
                          </div>
                          <span className="tag cyan" style={{ display: "inline-flex", alignItems: "center", gap: 4, flexShrink: 0 }}>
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
                            minHeight: 34,
                            lineHeight: 1.5,
                          }}
                        >
                          {item.description || item.chinese_name || "开源大语言模型权重仓库"}
                        </p>

                        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                          {item.params_label && (
                            <span className="tag cyan" style={{ fontFamily: "var(--font-mono)", fontWeight: 600 }}>
                              {item.params_label}
                            </span>
                          )}
                          {item.is_apple_native && <span className="tag ok">苹果极速</span>}
                          {item.is_gguf && <span className="tag ok">GGUF</span>}
                          {item.is_moe && <span className="tag indigo">MoE</span>}
                          {fitBadge && <span className={`tag ${fitClass}`}>{fitBadge}</span>}
                          {item.downloads > 0 && <span className="tag">下载 {fmtCount(item.downloads)}</span>}
                          {item.stars > 0 && <span className="tag">点赞 {fmtCount(item.stars)}</span>}
                          {relTime && <span className="tag">{relTime}</span>}
                        </div>

                        {cardErrors[item.repo_id] && (
                          <div
                            style={{
                              fontSize: 11.5,
                              color: "var(--danger)",
                              background: "var(--danger-soft)",
                              border: "1px solid rgba(215,0,21,0.2)",
                              borderRadius: 10,
                              padding: "7px 10px",
                              lineHeight: 1.45,
                            }}
                          >
                            {cardErrors[item.repo_id]}
                          </div>
                        )}

                        <div style={{ marginTop: "auto", display: "flex", gap: 8, paddingTop: 4 }}>
                          {(() => {
                            const grp = groupByRepo.get(item.repo_id);
                            if (grp && grp.activeFiles > 0) {
                              return (
                                <button
                                  type="button"
                                  className="btn btn-primary"
                                  style={{ flex: 1 }}
                                  onClick={scrollToDownloadQueue}
                                >
                                  <IconDownload size={14} />
                                  下载中 {grp.progressPct.toFixed(0)}%{grp.speedBps > 0 ? ` · ${fmtBytes(grp.speedBps)}/s` : ""}
                                </button>
                              );
                            }
                            if (grp && grp.status === "completed") {
                              return (
                                <button
                                  type="button"
                                  className="btn"
                                  style={{ flex: 1, color: "var(--ok)", borderColor: "rgba(31,138,76,0.35)" }}
                                  onClick={scrollToDownloadQueue}
                                >
                                  <IconCheck size={14} />
                                  已下载入库
                                </button>
                              );
                            }
                            return (
                              <button
                                type="button"
                                className="btn btn-primary"
                                style={{ flex: 1 }}
                                disabled={quickBusyId === item.repo_id}
                                onClick={() =>
                                  quickInstallModel(
                                    item.source === "huggingface" ? "huggingface" : "modelscope",
                                    item.repo_id,
                                    "",
                                    item.avatar_url || "",
                                    item.web_url || "",
                                  )
                                }
                              >
                                <IconBolt size={14} />
                                {quickBusyId === item.repo_id ? "匹配最佳量化中..." : "一键下载安装"}
                              </button>
                            );
                          })()}
                          <button
                            type="button"
                            className="btn"
                            title="手动选择其他量化文件"
                            onClick={() =>
                              openRepoFiles(
                                item.source === "huggingface" ? "huggingface" : "modelscope",
                                item.repo_id,
                                item.name,
                                item.avatar_url || "",
                              )
                            }
                          >
                            <IconFolder size={14} />
                            选版本
                          </button>
                        </div>
                      </article>
                    );
                  })}
                </div>

                {hasMore && (
                  <div style={{ display: "flex", justifyContent: "center", paddingTop: 6 }}>
                    <button
                      type="button"
                      className="btn btn-lg"
                      disabled={loadingMore}
                      onClick={() => void fetchHubModels({ nextPage: page + 1, append: true })}
                    >
                      <IconRefresh size={14} />
                      {loadingMore
                        ? "正在加载更多模型…"
                        : `加载更多模型（已显示 ${results.length}${totalCount > results.length ? ` / 共 ${fmtCount(totalCount)}` : ""}）`}
                    </button>
                  </div>
                )}
              </>
            )}
          </>
        )}

        {(modality === "all" || modality === "llm") && llmViewMode === "featured" && (
          <>
            {modality === "all" && (
              <div style={{ fontSize: 13, fontWeight: 600, color: "var(--ink-secondary)" }}>本机精选推荐</div>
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
                    <div style={{ display: "flex", alignItems: "flex-start", gap: 12, minWidth: 0 }}>
                      <HubAvatar avatarUrl={f.avatar_url} vendor={f.vendor} name={f.title} />
                      <div style={{ minWidth: 0, flex: 1 }}>
                        <div
                          style={{
                            fontWeight: 600,
                            fontSize: 14.5,
                            letterSpacing: "-0.015em",
                            color: "var(--ink)",
                            lineHeight: 1.32,
                            wordBreak: "break-word",
                          }}
                        >
                          {f.title}
                        </div>
                        <div
                          style={{
                            marginTop: 2,
                            fontSize: 11.5,
                            fontFamily: "var(--font-mono)",
                            color: "var(--ink-muted)",
                            overflow: "hidden",
                            textOverflow: "ellipsis",
                            whiteSpace: "nowrap",
                          }}
                          title={targetRepo}
                        >
                          {targetRepo}
                        </div>
                      </div>
                    </div>

                    <p style={{ margin: 0, fontSize: 12.5, color: "var(--ink-secondary)", lineHeight: 1.55 }}>
                      {f.benchmark_note}
                    </p>

                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                      <span className={`tag ${fitClass}`}>{f.fit.badge}</span>
                      <span className="tag">{f.params}</span>
                      {f.is_moe && <span className="tag indigo">MoE</span>}
                      <span className="tag">{fmtBytes(f.size_bytes)}</span>
                      <span className="tag cyan">{f.recommended_engine}</span>
                    </div>

                    {cardErrors[targetRepo] && (
                      <div
                        style={{
                          fontSize: 11.5,
                          color: "var(--danger)",
                          background: "var(--danger-soft)",
                          border: "1px solid rgba(215,0,21,0.2)",
                          borderRadius: 10,
                          padding: "7px 10px",
                          lineHeight: 1.45,
                        }}
                      >
                        {cardErrors[targetRepo]}
                      </div>
                    )}

                    <div style={{ marginTop: "auto", display: "flex", gap: 8, paddingTop: 4 }}>
                      {(() => {
                        const grp = groupByRepo.get(targetRepo);
                        if (grp && grp.activeFiles > 0) {
                          return (
                            <button
                              type="button"
                              className="btn btn-primary"
                              style={{ flex: 1 }}
                              onClick={scrollToDownloadQueue}
                            >
                              <IconDownload size={14} />
                              下载中 {grp.progressPct.toFixed(0)}%{grp.speedBps > 0 ? ` · ${fmtBytes(grp.speedBps)}/s` : ""}
                            </button>
                          );
                        }
                        if (grp && grp.status === "completed") {
                          return (
                            <button
                              type="button"
                              className="btn"
                              style={{ flex: 1, color: "var(--ok)", borderColor: "rgba(31,138,76,0.35)" }}
                              onClick={scrollToDownloadQueue}
                            >
                              <IconCheck size={14} />
                              已下载入库
                            </button>
                          );
                        }
                        return (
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
                        );
                      })()}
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
              <div style={{ fontSize: 13, fontWeight: 600, color: "var(--ink-secondary)", marginTop: modality === "all" ? 8 : 0 }}>
                {modality === "all"
                  ? "多模态模型"
                  : modality === "image"
                    ? "图片生成模型"
                    : modality === "video"
                      ? "视频生成模型"
                      : modality === "speech"
                        ? "语音合成与识别"
                        : "口播数字人模型"}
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

      {/* Floating Viewport-Anchored Liquid Glass Feedback Toast (always visible when scrolled!) */}
      {quickToast && (
        <div
          role="status"
          style={{
            position: "fixed",
            bottom: 28,
            left: "50%",
            transform: "translateX(-50%)",
            zIndex: 9999,
            maxWidth: "min(680px, calc(100vw - 48px))",
            padding: "12px 16px",
            borderRadius: 16,
            background: quickToast.ok ? "rgba(22, 101, 52, 0.94)" : "rgba(153, 27, 27, 0.94)",
            backdropFilter: "blur(18px)",
            WebkitBackdropFilter: "blur(18px)",
            border: "1px solid rgba(255,255,255,0.18)",
            boxShadow: "0 16px 40px rgba(0,0,0,0.28)",
            color: "#ffffff",
            fontSize: 13,
            fontWeight: 500,
            display: "flex",
            alignItems: "center",
            gap: 12,
            lineHeight: 1.45,
          }}
        >
          <span style={{ flex: 1, wordBreak: "break-word" }}>{quickToast.msg}</span>
          {quickToast.ok && groupedDownloads.length > 0 && (
            <button
              type="button"
              className="btn btn-sm"
              style={{ background: "rgba(255,255,255,0.18)", color: "#fff", borderColor: "rgba(255,255,255,0.28)", flexShrink: 0 }}
              onClick={scrollToDownloadQueue}
            >
              查看进度 ↑
            </button>
          )}
          <button
            type="button"
            className="btn btn-sm"
            style={{ background: "transparent", color: "#fff", borderColor: "transparent", padding: "2px 6px", flexShrink: 0 }}
            onClick={() => setQuickToast(null)}
            aria-label="关闭提示"
          >
            <IconX size={14} />
          </button>
        </div>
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
