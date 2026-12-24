import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { api, fmtBytes, fmtCount } from "../lib/api";
import type {
  AppEdition,
  DownloadTask,
  FeaturedModel,
  HubFileItem,
  LocalModel,
  HubFormatFilter,
  HubModelItem,
  HubSizeTier,
  HubSortKey,
  HubVendorFilter,
  MediaModelItem,
  MediaStudioStatus,
} from "../types";
import {
  IconAlertTriangle,
  IconModels,
  IconSliders,
  IconChat,
  IconDatabase,
  IconAvatar,
  IconCheck,
  IconDownload,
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
  repairModel?: LocalModel | null;
  onRefreshDownloads: () => void;
  onOpenMediaTab?: (subTab: "image" | "video" | "speech" | "avatar" | "engines") => void;
}

type HubSource = "modelscope" | "huggingface";
type DiscoverModality = "all" | "llm" | "image" | "video" | "speech" | "digital_human";

interface DownloadGroup {
  key: string;
  groupId?: string;
  source: string;
  repoId: string;
  title: string;
  tasks: DownloadTask[];
  totalFiles: number;
  completedFiles: number;
  activeFiles: number;
  totalBytes: number;
  downloadedBytes: number;
  speedBps: number;
  progressPct: number;
  etaSeconds: number | null;
  status: DownloadTask["status"];
  firstError: string;
  needsWeights: string;
}

const SPLIT_GGUF = /^(.+)-(\d{5})-of-(\d{5})\.gguf$/i;
const STORAGE_UNITS = ["B", "KiB", "MiB", "GiB", "TiB"];

function weightSize(bytes: number) {
  if (!bytes) return "大小未知";
  const i = Math.min(STORAGE_UNITS.length - 1, Math.max(0, Math.floor(Math.log2(bytes) / 10)));
  return (bytes / 1024 ** i).toFixed(i > 1 ? 2 : 0) + " " + STORAGE_UNITS[i];
}

// A draft can have the same quant label as a standalone weight. Check the
// folder too, as older downloads flattened MTP/ into the model directory.
function isDraft(path: string) {
  const parts = path.replaceAll("\\", "/").toLowerCase().split("/");
  const name = parts.pop() || "";
  return name.includes(".gguf") && (
    parts.some(p => ["mtp", "draft", "dflash", "mmproj", "imatrix", "ngram"].includes(p)) ||
    /mmproj|imatrix|-ngram-|mtp-|-mtp\.|draft-|dflash[-_]|-dflash\./.test(name)
  );
}

function missingPart(paths: string[]) {
  const first = SPLIT_GGUF.exec(paths[0] || "");
  if (!first) return false;
  const indices = paths.map(p => SPLIT_GGUF.exec(p)).map(m => Number(m?.[2])).sort((a,b) => a-b);
  return indices.length !== Number(first[3]) || indices.some((n,i) => n !== i+1);
}

function weightVariants(files: HubFileItem[]) {
  const groups = new Map<string, HubFileItem[]>();
  const safeOnly = files.every(f => f.format === "safetensors");
  for (const file of files) {
    const path = file.path || file.name;
    if (isDraft(path)) continue;
    const split = SPLIT_GGUF.exec(path);
    const key = safeOnly ? "safetensors" : split ? split[1] + ":" + split[3] : path;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(file);
  }
  return [...groups.values()].map(group => {
    const parts = group.sort((a,b) => a.path.localeCompare(b.path));
    const first = parts[0];
    const split = SPLIT_GGUF.exec(first.path);
    const label = safeOnly ? "SafeTensors" : split ? split[1].split("/").pop() : (first.name || first.path).replace(/\.gguf$/i, "");
    const size = parts.every(p => p.size_bytes > 0) ? parts.reduce((sum,p) => sum + p.size_bytes, 0) : 0;
    return { first, parts, label, size, safeOnly, incomplete: missingPart(parts.map(p => p.path)) };
  }).sort((a,b) => (a.size || Infinity) - (b.size || Infinity));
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

const VENDOR_OPTIONS: { id: HubVendorFilter; label: string }[] = [
  { id: "all", label: "全部系列" },
  { id: "qwen", label: "Qwen" },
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

export const DiscoverView: React.FC<Props> = ({ edition, downloads, repairModel, onRefreshDownloads, onOpenMediaTab }) => {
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
  const [submitted, setSubmitted] = useState("");
  const [refresh, setRefresh] = useState(0);
  const activeSearch = useRef<AbortController | null>(null);
  const llmVisible = modality === "all" || modality === "llm";
  const live = llmVisible && llmViewMode === "live";
  const reqSeqRef = useRef(0);
  const queueSectionRef = useRef<HTMLElement | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const showToast = (toast: { ok: boolean; msg: string; repoUrl?: string }) => {
    setQuickToast(toast);
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setQuickToast(null), toast.ok ? 6500 : 10000);
  };

  // File picker modal state
  const [selectedRepo, setSelectedRepo] = useState<{
    source: HubSource; repoId: string; title: string; avatarUrl?: string; repairFile?: string;
  } | null>(null);
  const openedRepair = useRef<string | null>(null);
  const [files, setFiles] = useState<HubFileItem[]>([]);
  const [filesLoading, setFilesLoading] = useState(false);
  const [filesErr, setFilesErr] = useState("");
  const filesRequest = useRef(0);
  const repairFile = selectedRepo?.repairFile;
  const variants = useMemo(() => {
    const all = weightVariants(files);
    if (!repairFile) return all;
    // Do not silently substitute a different quant or combine look-alike subfolders.
    const matches = all.filter(v => v.parts.some(p =>
      (p.name || p.path.split("/").pop())?.toLowerCase() === repairFile.toLowerCase()
    ));
    return matches.length === 1 ? matches : [];
  }, [files, repairFile]);
  const [dlStarting, setDlStarting] = useState<string | null>(null);

  useEffect(() => {
    api.hubFeatured().then((r) => setFeatured(Array.isArray(r?.items) ? r.items : [])).catch(() => {});
    api.mediaStatus(edition).then((st) => setMediaSt(st)).catch(() => {});
  }, [edition]);

  useEffect(() => {
    const busy = mediaSt?.models.some((m) => m.downloading);
    if (!busy) return;
    const t = window.setInterval(() => {
      if (!document.hidden) api.mediaStatus(edition).then((st) => setMediaSt(st)).catch(() => {});
    }, 3000);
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
    filesRequest.current++;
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

  // Edits stay in the input until submit. Paging, filters and retries
  // always refer to the query that produced the visible list.
  const fetchHubModels = useCallback(async (nextPage = 1) => {
    const append = nextPage > 1;
    const seq = ++reqSeqRef.current;
    activeSearch.current?.abort();
    const request = new AbortController();
    activeSearch.current = request;
    const timeout = window.setTimeout(() => request.abort(), 25_000);
    setSearchErr("");
    setSearchNotice("");
    setLoadingMore(append);
    setSearching(!append);
    if (!append) {
      setPage(1);
      setResults([]);
      setHasMore(false);
      setTotalCount(0);
    }
    try {
      const res = await api.hubSearch(source, submitted, nextPage, {
        pageSize: 24, sort: sortBy, sizeTier, formatFilter, vendor: vendorFilter, signal: request.signal,
      });
      if (seq !== reqSeqRef.current) return;
      if (!Array.isArray(res?.items) || res.source !== source || request.signal.aborted) throw new Error("Invalid search response");
      const incoming = res.items;
      setResults(prev => {
        const unique = new Map((append ? prev : []).map(x => [`${x.source}:${x.repo_id}`, x] as const));
        for (const item of incoming) unique.set(`${item.source}:${item.repo_id}`, item);
        return [...unique.values()];
      });
      setTotalCount(Number(res.total) || incoming.length);
      setPage(nextPage);
      setHasMore(Boolean(res.has_more) && incoming.length > 0);
      if (res.notice) setSearchNotice(res.notice);
    } catch {
      if (seq !== reqSeqRef.current) return;
      const reason = request.signal.aborted ? "响应超时" : "暂时无法连接";
      setSearchErr(`${sourceLabel(source)} ${reason}。${append ? "已保留当前列表。" : "可以重试或先查看本机精选。"}`);
    } finally {
      window.clearTimeout(timeout);
      if (seq === reqSeqRef.current) {
        activeSearch.current = null;
        setSearching(false);
        setLoadingMore(false);
      }
    }
  }, [source, submitted, sortBy, sizeTier, formatFilter, vendorFilter]);

  useEffect(() => {
    if (live) void fetchHubModels();
    else {
      setLoadingMore(false);
      setSearching(false);
      setSearchErr("");
      setSearchNotice("");
      setTotalCount(0);
      setResults([]);
      setHasMore(false);
    }
    return () => {
      ++reqSeqRef.current;
      activeSearch.current?.abort();
      activeSearch.current = null;
    };
  }, [live, fetchHubModels, refresh]);

  const doSearch = () => {
    if (!llmVisible) setModality("llm");
    setLlmViewMode("live");
    setSubmitted(query.trim());
    setRefresh(n => n + 1);
  };

  const clearFilters = (view: "featured" | "live") => {
    setQuery("");
    setSubmitted("");
    setSortBy("default");
    setSizeTier("all");
    setFormatFilter("all");
    setVendorFilter("all");
    if (!llmVisible) setModality("llm");
    setLlmViewMode(view);
    if (view === "live") setRefresh(n => n + 1);
  };
  const resetToFeatured = () => clearFilters("featured");

  const hasActiveFilters = Boolean(submitted || query.trim()) ||
    sortBy !== "default" || sizeTier !== "all" || formatFilter !== "all" || vendorFilter !== "all";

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
      const bytes = selected.reduce((sum, file) => sum + (file.size_bytes || 0), 0);
      showToast({ ok: true, msg: [repoId.split("/").pop(), "已加入队列", selected.length + " 个文件", bytes && weightSize(bytes)].filter(Boolean).join(" · ") });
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
      const split = SPLIT_GGUF.exec(t.filename);
      const variant = t.blocked_reason || isDraft(t.filename) || (!split && isDraft((t.url || "").split("?")[0])) ? "aux"
        : split ? split[1] + ":" + split[3] : /\.gguf$/i.test(t.filename) ? t.filename : "other";
      const key = t.group_id
        ? `group::${t.group_id}`
        : [t.source || "hub", t.repo_id || t.filename || t.id, variant].join("::");
      if (!map.has(key)) map.set(key, []);
      map.get(key)!.push(t);
    }
    const groups: DownloadGroup[] = [];
    for (const [key, records] of map.entries()) {
      // The API returns newest first. Repeated downloads must not double-count a shard.
      const byFile = new Map<string, DownloadTask>();
      for (const record of records) if (!byFile.has(record.filename)) byFile.set(record.filename, record);
      const tasks = Array.from(byFile.values());
      const needsWeights = key.endsWith("::aux") ? (tasks.find(t => t.blocked_reason)?.blocked_reason || "辅助文件，需下载主模型")
        : missingPart(tasks.map(t => t.filename)) ? "分片不全，需重新选择版本"
        : tasks.some(t => t.status === "completed" && t.total_bytes > 0 && t.downloaded_bytes !== t.total_bytes)
          ? "文件不完整，需重新下载" : "";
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
      const firstError = failedTasks.find((t) => t.error)?.error || tasks.find((t) => t.error)?.error || "";

      groups.push({
        key,
        groupId: first.group_id || tasks.find((t) => t.group_id)?.group_id || "",
        source: first.source || "modelscope",
        repoId,
        title,
        tasks: records,
        needsWeights,
        totalFiles,
        completedFiles,
        activeFiles,
        totalBytes,
        downloadedBytes,
        speedBps,
        progressPct,
        etaSeconds,
        status,
        firstError,
      });
    }
    return groups;
  }, [downloads]);

  const groupByRepo = useMemo(() => {
    const map = new Map<string, DownloadGroup>();
    for (const g of groupedDownloads) {
      if (!g.repoId || g.needsWeights) continue;
      if (!map.has(g.repoId) || g.activeFiles > 0) map.set(g.repoId, g);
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
        if (group.groupId) {
          await api.retryDownloadGroup(group.groupId);
        } else {
          const targets = group.tasks.filter((t) => ["failed", "paused", "cancelled"].includes(t.status));
          await Promise.all(targets.map((t) => api.retryDownload(t.id).catch(() => {})));
        }
      } else {
        await Promise.all(group.tasks.map((t) => api.deleteDownload(t.id).catch(() => {})));
      }
      onRefreshDownloads();
    } finally {
      setGroupBusyKey(null);
    }
  };

  const openRepoFiles = useCallback(async (src: HubSource, repoId: string, title: string, avatarUrl = "", repairFile = "") => {
    const request = ++filesRequest.current;
    setSelectedRepo({ source: src, repoId, title, avatarUrl, repairFile });
    setFiles([]);
    setFilesErr("");
    setFilesLoading(true);
    try {
      const res = await api.hubFiles(src, repoId);
      if (request === filesRequest.current && res.repo_id === repoId) setFiles(res.files);
    } catch (e) {
      if (request === filesRequest.current) setFilesErr(e instanceof Error ? e.message : String(e));
    } finally {
      if (request === filesRequest.current) setFilesLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!repairModel || openedRepair.current === repairModel.id) return;
    openedRepair.current = repairModel.id;
    const filename = repairModel.path.replaceAll("\\", "/").split("/").pop() || "";
    const prior = downloads.find(t => t.dest_path === repairModel.path) ||
      downloads.find(t => t.filename === filename && t.repo_id === repairModel.repo_id);
    const repo = repairModel.repo_id || prior?.repo_id ||
      (/^Qwen4-35B-A3B-GSQ-RCO-[A-Z0-9_]+-\d{5}-of-00002\.gguf$/i.test(filename)
        ? "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF" : "");
    if (!/^[\w.-]+\/[\w.-]+$/.test(repo) || !SPLIT_GGUF.test(filename)) {
      // Never send a user's local path or an inferred private filename to a public hub.
      setQuery(repairModel.name);
      showToast({ ok: false, msg: "未找到原仓库。请核对搜索词，再选择相同的量化版本。" });
      return;
    }
    const src = prior?.source === "huggingface" ? "huggingface" : "modelscope";
    setSource(src);
    void openRepoFiles(src, repo, repo, repairModel.avatar_url || "", filename);
  }, [repairModel, downloads, openRepoFiles]);

  const startFileDownload = async ({ first: file, incomplete, safeOnly, size }: typeof variants[number]) => {
    if (!selectedRepo || dlStarting || incomplete) return;
    const request = filesRequest.current;
    const { source: src, repoId, avatarUrl } = selectedRepo;
    setDlStarting(file.path);
    setFilesErr("");
    try {
      if (safeOnly || SPLIT_GGUF.test(file.path)) {
        // The backend validates all siblings by exact path before starting any transfer.
        await api.hubQuickDownload(src, repoId, safeOnly ? "" : file.path, avatarUrl || "");
      } else {
        await api.startDownload({
          source: src, repo_id: repoId, filename: file.name || file.path, url: file.download_url,
          total_bytes: file.size_bytes, expected_sha256: file.sha256 || "", avatar_url: avatarUrl || "",
        });
      }
      onRefreshDownloads();
      if (request === filesRequest.current) closeFilesDialog();
      showToast({ ok: true, msg: repairFile ? "已开始校验并补齐分片" : "已加入队列 · " + weightSize(size) });
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      if (request === filesRequest.current) setFilesErr(msg);
      else showToast({ ok: false, msg });
    } finally {
      setDlStarting(null);
    }
  };

  const sourceLabel = (s: HubSource) => s === "modelscope" ? "魔搭" : "Hugging Face";
  function filter<T extends string>(label: string, options: {id:T;label:string}[], value:T, update: (v:T) => void) {
    return (
      <select aria-label={label} value={value} className="select" style={{ minWidth: 0, width: "auto", flex: "1 1 108px", padding: "6px 9px" }}
        onChange={e => { update(e.target.value as T); setLlmViewMode("live"); }}>
        {options.map(opt => <option value={opt.id} key={opt.id}>{opt.label}</option>)}
      </select>
    );
  }

  function actions(src: HubSource, repoId: string, title: string, avatar = "", preferred = "", webUrl = "") {
    const group = groupByRepo.get(repoId);
    const active = Boolean(group?.activeFiles);
    const done = group?.status === "completed";
    return (
      <>
        {cardErrors[repoId] && <div role="alert" style={{ fontSize: 12, color: "var(--danger)", overflowWrap: "anywhere" }}>{cardErrors[repoId]}</div>}
        <div style={{ display: "flex", gap: 8, marginTop: "auto" }}>
          <button type="button" className="btn btn-sm" style={{ flex: 1 }} title="选择量化版本"
            onClick={() => openRepoFiles(src, repoId, title, avatar)}>
            <IconSliders size={14} />选版本
          </button>
          <button type="button" className={"btn btn-sm" + (done ? "" : " btn-primary")} style={{ flex: 1 }}
            disabled={!active && !done && quickBusyId !== null}
            onClick={active || done ? scrollToDownloadQueue : () => quickInstallModel(src, repoId, preferred, avatar, webUrl)}>
            {done ? <IconCheck size={14}/> : <IconDownload size={14}/>}
            {active && group ? group.status === "verifying" ? "校验中" : Math.floor(group.progressPct) + "%"
              : done ? "已下载" : quickBusyId === repoId ? "匹配中…" : "下载"}
          </button>
        </div>
      </>
    );
  }

  const cardGrid: React.CSSProperties = { display: "grid", gridTemplateColumns: "repeat(auto-fill,minmax(min(100%,276px),1fr))", gap: 12 };
  const cardStyle: React.CSSProperties = { padding: 16, minWidth: 0, display: "flex", flexDirection: "column", gap: 14 };
  const caption: React.CSSProperties = { fontSize: 12, lineHeight: 1.5, color: "var(--ink-secondary)", overflowWrap: "anywhere" };
  const heading: React.CSSProperties = { font: "620 15px/1.32 var(--font-display)", overflowWrap: "anywhere" };
  const inline: React.CSSProperties = { display: "flex", alignItems: "center", gap: 8, minWidth: 0, flexWrap: "wrap" };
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
                if (!llmVisible) setModality("llm");
                setLlmViewMode("live");
                if (live && src === source && searchErr) setRefresh(n => n + 1);
              }}
            >
              {src === "modelscope" ? (
                <>
                  <IconModelScope size={18} />
                  <span>魔搭</span>
                </>
              ) : (
                <>
                  <IconHuggingFace size={18} />
                  <span>Hugging Face</span>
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
          <div style={{ position: "relative", flex: "1 1 156px" }}>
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
              aria-label="搜索模型" placeholder="搜索模型或发布者"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
          <button type="submit" className="btn btn-primary btn-lg" disabled={searching && submitted === query.trim()}>
            {searching && submitted === query.trim() ? "正在搜索…" : "搜索"}
          </button>
          {hasActiveFilters && (
            <button
              type="button"
              className="btn"
              onClick={() => clearFilters("live")}
            >
              重置
            </button>
          )}
        </div>
        {live && (
          <div style={inline}>
            {filter("排序", SORT_OPTIONS, sortBy, setSortBy)}
            {filter("格式", FORMAT_OPTIONS, formatFilter, setFormatFilter)}
            {filter("参数", SIZE_TIER_OPTIONS, sizeTier, setSizeTier)}
            {filter("系列", VENDOR_OPTIONS, vendorFilter, setVendorFilter)}
          </div>
        )}
        {live && searchErr && (
          <div role="alert" style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: 10, padding: "12px 14px", background: "var(--bg-soft)", border: "1px solid var(--line)", borderRadius: 12 }}>
            <div style={{ flex: "1 1 220px", color: "var(--ink-secondary)", fontSize: 13, lineHeight: 1.6, overflowWrap: "anywhere" }}>
              {submitted && <strong>“{submitted}” · </strong>}{searchErr}
            </div>
            <button type="button" className="btn btn-sm btn-primary" onClick={() => void fetchHubModels(results.length ? page + 1 : 1)}>
              <IconRefresh size={13} />重试
            </button>
            {!hasActiveFilters && <button type="button" className="btn btn-sm" onClick={resetToFeatured}>查看本机精选</button>}
          </div>
        )}
        {live && searchNotice && <div className="tag warn" style={{ alignSelf: "flex-start", height: "auto", padding: "6px 10px" }}>{searchNotice}</div>}
      </form>

      {groupedDownloads.length > 0 && (
        <section ref={queueSectionRef} className="glass-card" style={{ padding: "12px 16px" }}>
          <div style={{ ...inline, justifyContent: "space-between" }}>
            <strong style={{ ...inline, fontSize: 14 }}><IconDownload size={16} />下载队列 · {groupedDownloads.length}</strong>
            <button type="button" className="btn btn-sm" onClick={onRefreshDownloads} aria-label="刷新进度" title="刷新进度">
              <IconRefresh size={13} />
            </button>
          </div>
          <div className="scroll-area" style={{ maxHeight: "28dvh", overflowY: "auto" }}>
            {groupedDownloads.map(g => {
              const active = g.activeFiles > 0;
              const busy = groupBusyKey === g.key;
              const issue = !active && g.needsWeights;
              const statuses = { completed: "已下载", verifying: "校验中", downloading: "下载中", queued: "排队中", failed: "失败", cancelled: "已取消", paused: "已暂停" };
              const canSelect = g.repoId && (g.source === "modelscope" || g.source === "huggingface");
              return (
                <div key={g.key} data-testid="download-group-card" style={{ borderTop: "1px solid var(--line)", padding: "10px 0 4px", marginTop: 8 }}>
                  <div style={inline}>
                    <div style={{ flex: "1 1 200px", minWidth: 0 }}>
                      <div title={g.title} style={{ ...heading, fontSize: 14 }}>{g.title.split("/").pop()}</div>
                      <div style={{ ...inline, ...caption, marginTop: 4 }}>
                        {issue ? <span className="tag warn" style={{ whiteSpace: "normal", height: "auto", padding: "3px 7px" }}><IconAlertTriangle size={13}/>{issue}</span>
                          : <span>{statuses[g.status]}{g.status === "downloading" ? " · " + g.progressPct.toFixed(1) + "%" : ""}</span>}
                        <span>{g.downloadedBytes > 0 && g.status === "downloading" && weightSize(g.downloadedBytes) + " / "}{weightSize(g.totalBytes)}</span>
                        {g.speedBps > 0 && <span>{fmtBytes(g.speedBps)}/s</span>}
                        {active && g.etaSeconds !== null && <span>剩余 {fmtEta(g.etaSeconds)}</span>}
                      </div>
                    </div>
                    {active ? (
                      <button type="button" disabled={busy} className="btn btn-sm btn-danger" onClick={() => runGroupAction(g,"cancel")}>取消</button>
                    ) : (
                      <>
                        {issue && canSelect ? (
                          <button className="btn btn-sm" type="button" onClick={() => openRepoFiles(g.source as HubSource, g.repoId, g.title)}>
                            <IconSliders size={13}/>选主模型
                          </button>
                        ) : !issue && g.status !== "completed" && (
                          <button className="btn btn-sm" type="button" disabled={busy} onClick={() => runGroupAction(g,"retry")}>
                            <IconRefresh size={13}/>重试
                          </button>
                        )}
                        <button className="btn btn-sm" type="button" disabled={busy} title="移除记录" aria-label="移除记录" onClick={() => runGroupAction(g,"delete")}>
                          <IconTrash size={14}/>
                        </button>
                      </>
                    )}
                  </div>
                  {active && <div className="progress-track" style={{ marginTop: 8 }}><div className="progress-fill" style={{width:g.progressPct + "%"}} /></div>}
                  {g.firstError && <div style={{ ...caption, color: "var(--danger)" }}>{g.firstError}</div>}
                  <details style={{ ...caption, marginTop: 5 }}>
                    <summary style={{ cursor: "pointer" }}>{g.totalFiles > 1 ? g.completedFiles + " / " + g.totalFiles + " 个文件" : g.tasks[0].filename}</summary>
                    {g.tasks.map(t => <div key={t.id}>{t.filename} · {g.key.endsWith("::aux") ? "辅助文件" : statuses[t.status]} · {weightSize(t.downloaded_bytes)} / {weightSize(t.total_bytes)}</div>)}
                  </details>
                </div>
              );
            })}
          </div>
        </section>
      )}

      <section style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        <div style={{ ...inline, justifyContent: "space-between" }}>
          <div className="seg-pills hub-kind-strip" style={{ flexWrap: "wrap" }}>
            {([
              ["all", "全部", IconModels], ["llm", "对话", IconChat], ["image", "图片", IconImage],
              ["video", "视频", IconVideo], ["speech", "语音", IconMic], ["digital_human", "数字人", IconAvatar],
            ] as const).map(([id, label, Icon]) => (
              <button key={id} type="button" className={"seg-btn" + (modality === id ? " active" : "")}
                aria-pressed={modality === id} style={{ ...inline, gap: 5, justifyContent: "center" }} onClick={() => setModality(id)}>
                <Icon size={15}/>{label}
              </button>
            ))}
          </div>
          {llmVisible && (
            <div style={inline}>
              <div className="seg-pills">
                <button type="button" className={"seg-btn" + (live ? " active" : "")} onClick={() => setLlmViewMode("live")}>
                  全部模型{totalCount > 0 ? " · " + fmtCount(totalCount) : ""}
                </button>
                <button type="button" className={"seg-btn" + (!live ? " active" : "")} onClick={() => setLlmViewMode("featured")}>精选</button>
              </div>
              {live && <button type="button" className="btn btn-sm" disabled={searching} onClick={() => void fetchHubModels()} aria-label="刷新列表" title="刷新列表">
                <IconRefresh size={14}/>
              </button>}
            </div>
          )}
        </div>
        {live && (
          <>
            {searching && <div role="status" style={caption}>正在加载{sourceLabel(source)}模型…</div>}
            {results.length === 0 && searchErr ? null : results.length === 0 && !searching ? (
              <div className="glass-card" style={{ textAlign: "center", padding: "36px 20px", color: "var(--ink-muted)", display: "flex", flexDirection: "column", alignItems: "center", gap: 10 }}>
                <div>
                  没有匹配的模型，请调整筛选或切换下载源。
                </div>
                <div style={{ display: "flex", gap: 8 }}>
                  <button type="button" className="btn btn-sm btn-primary" onClick={resetToFeatured}>
                    查看本机精选推荐
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => clearFilters("live")}
                  >
                    清空筛选条件
                  </button>
                </div>
              </div>
            ) : (
              <>
                <div style={cardGrid}>
                  {results.map(item => (
                    <article key={item.source + ":" + item.repo_id} className="glass-card hub-card-anim" style={cardStyle}>
                      <div style={{ ...inline, flexWrap: "nowrap", gap: 12 }}>
                        <HubAvatar avatarUrl={item.avatar_url} vendor={item.vendor} name={item.repo_id}/>
                        <div style={{ minWidth: 0 }} title={item.description || item.chinese_name || item.repo_id}>
                          <div style={heading}>{item.name}</div>
                          <div style={{...caption, marginTop: 3}}>{item.owner || item.repo_id.split("/")[0]}</div>
                        </div>
                      </div>
                      <div style={{ ...caption, ...inline }} title={[item.fit?.badge, fmtUpdatedAt(item.updated_at), item.stars ? fmtCount(item.stars) + " 赞" : ""].filter(Boolean).join(" · ")}>
                        <IconDatabase size={14} />
                        {[item.params_label, item.is_apple_native ? "Cosmic 苹果核" : item.is_gguf ? "GGUF" : !item.params_label && "模型", item.is_moe && "MoE"].filter(Boolean).join(" · ")}
                        {item.downloads > 0 && <span style={{ ...inline, gap: 4, marginLeft: "auto" }} aria-label={"下载量 " + item.downloads}>
                          <IconDownload size={12}/>{fmtCount(item.downloads)}
                        </span>}
                      </div>
                      {actions(item.source === "huggingface" ? "huggingface" : "modelscope", item.repo_id, item.name, item.avatar_url, "", item.web_url)}
                    </article>
                  ))}
                </div>
                {hasMore && !searchErr && (
                  <div style={{ display: "flex", justifyContent: "center", paddingTop: 6 }}>
                    <button
                      type="button"
                      className="btn btn-lg"
                      disabled={loadingMore}
                      onClick={() => void fetchHubModels(page + 1)}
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

        {llmVisible && !live && (
          <div style={cardGrid}>
            {featured.map(f => {
              const src = f.source === "huggingface" ? "huggingface" : "modelscope";
              const target = src === "huggingface" ? f.id : f.alt_modelscope_id || f.id;
              return (
                <article key={f.id} className="glass-card hub-card-anim" style={cardStyle}>
                  <div style={{ ...inline, gap: 12, flexWrap: "nowrap" }}>
                    <HubAvatar avatarUrl={f.avatar_url} vendor={f.vendor} name={target}/>
                    <div title={f.benchmark_note} style={{ minWidth: 0 }}>
                      <div style={heading}>{f.title}</div>
                      <div style={{...caption, marginTop: 3}}>{f.params}</div>
                    </div>
                  </div>
                  <div style={{...caption, ...inline}} title={f.recommended_file}>
                    <IconDatabase size={14}/>{weightSize(f.size_bytes)}
                    {f.fit?.badge && <span style={{marginLeft: "auto"}}>{f.fit.badge}</span>}
                  </div>
                  {actions(src, target, f.title, f.avatar_url, f.recommended_file)}
                </article>
              );
            })}
          </div>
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
              <div style={{ fontWeight: 700, fontSize: 16, overflowWrap: "anywhere" }}>{selectedRepo?.title}</div>
              <div style={{ fontSize: 12, fontFamily: "var(--font-mono)", color: "var(--ink-muted)" }}>
                {selectedRepo && sourceLabel(selectedRepo.source)} · {repairFile ? "修复分片" : "选择版本"}
              </div>
            </div>
          </div>
          <button type="button" className="btn btn-sm" onClick={closeFilesDialog} aria-label="关闭弹窗">
            <IconX size={15} />
          </button>
        </div>

        <div className="scroll-area" style={{ padding: "16px 22px 22px", maxHeight: "64dvh", display: "flex", flexDirection: "column", gap: 10 }}>
          {filesLoading && <div role="status" style={caption}>正在读取模型版本…</div>}
          {filesErr && <div role="alert" style={{...caption, color:"var(--danger)"}}>{filesErr}</div>}
          {repairFile && !filesLoading && !filesErr && variants.length === 1 && !variants[0].incomplete && (
            <div style={caption}>同目录已有分片将先校验，通过后直接复用。下方显示完整模型大小。</div>
          )}
          {!filesLoading && !filesErr && variants.length === 0 && (
            <div role="status" style={caption}>{repairFile ? "无法唯一匹配原版本，请切换来源或手动核对。" : "未找到主模型，请换一个下载源。"}</div>
          )}
          {!filesLoading && selectedRepo && repairFile && (filesErr || !variants.length || variants[0].incomplete) && (
            <div style={inline}>
              <button type="button" className="btn btn-sm" onClick={() => openRepoFiles(
                selectedRepo.source === "modelscope" ? "huggingface" : "modelscope", selectedRepo.repoId,
                selectedRepo.title, selectedRepo.avatarUrl, repairFile
              )}><IconRefresh size={14}/>换源重试</button>
              <button type="button" className="btn btn-sm" onClick={() => openRepoFiles(
                selectedRepo.source, selectedRepo.repoId, selectedRepo.title, selectedRepo.avatarUrl
              )}>查看全部版本</button>
            </div>
          )}
          {variants.map(v => (
            <div key={v.first.path} data-testid="weight-variant"
              style={{ ...inline, padding: "10px 0", gap: 12, borderBottom: "1px solid var(--line)" }}>
              <div style={{ flex: "1 1 200px", minWidth: 0 }} title={v.parts.map(f => f.path).join("\n")}>
                <div style={{ ...heading, fontSize: 14 }}>{v.label}</div>
                <div style={{ ...inline, ...caption, marginTop: 5 }}>
                  {v.incomplete ? <span className="tag warn">缺少分片</span> : v.safeOnly ? "含配置与词表" :
                    v.parts.length > 1 ? (
                      <>
                        <span aria-hidden="true" style={{ display: "flex", gap: 2, width: 90 }}>
                          {v.parts.slice(0, 16).map(p => <span key={p.path} style={{ flex: p.size_bytes || 1, height: 5, borderRadius: 2, background: "var(--accent)" }}/>)}
                        </span>{v.parts.length} 个分片{v.parts.some(p => p.download_url?.includes("/ngram/")) && " · 含 Q8_0 词表"}
                      </>
                    ) : v.first.fit?.badge || v.first.format.toUpperCase()}
                </div>
              </div>
              <span style={{...caption, fontFamily: "var(--font-mono)"}}>{v.incomplete ? "—" : weightSize(v.size)}</span>
              <button type="button" className="btn btn-primary btn-sm" disabled={v.incomplete || dlStarting !== null}
                title={v.incomplete ? "此版本分片不全，无法下载" : "下载完整版本"} onClick={() => startFileDownload(v)}>
                <IconDownload size={14}/>{dlStarting === v.first.path ? "加入中…" : repairFile ? "校验并补齐" : "下载"}
              </button>
            </div>
          ))}
        </div>
      </dialog>
    </div>
  );
};
