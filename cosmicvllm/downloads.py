from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any

from .gguf import AUXILIARY_MESSAGE, DFLASH_MESSAGE, has_dflash_header, has_dflash_prefix, is_gguf_sidecar, is_valid_gguf_file

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) CosmicVLLM/4.2.0"
CHUNK_SIZE = 8 * 1024 * 1024   # 8 MiB per range slice (finer resume + smoother progress)
READ_SLICE = 256 * 1024        # 256 KiB live-progress read slices (never stuck at 0 KB!)
WORKERS = 8
MAX_CONCURRENT_DOWNLOADS = 2

try:
    import httpx as _httpx
except Exception:  # pragma: no cover - optional in minimal test envs
    _httpx = None

_DIRECT_DOMAINS = (
    "modelscope.cn",
    "alicdn.com",
    "aliyun.com",
    "aliyuncs.com",
    "xn--api-o99fw79b.com",
    "cosmicagi.cn",
    "cosmicagi.online",
    "tsinghua.edu.cn",
    "hf-mirror.com",
)
class _Redirect308Handler(urllib.request.HTTPRedirectHandler):
    """Support HTTP 308 Permanent Redirect (e.g. hf-mirror.com) in stdlib urllib."""

    http_error_308 = urllib.request.HTTPRedirectHandler.http_error_307


class _FixedEndpoint(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_AUTH_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}), _FixedEndpoint())
_AUTH_SYSTEM = urllib.request.build_opener(_FixedEndpoint())
_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _Redirect308Handler())
_SYS_OPENER = urllib.request.build_opener(_Redirect308Handler())


def _prefers_direct(url: str) -> bool:
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
    except Exception:
        return False
    return any(host == d or host.endswith("." + d) for d in _DIRECT_DOMAINS)


def open_url_resilient(req: urllib.request.Request, timeout: int = 25):
    """Open URL cleanly even when the user toggles a Windows/macOS VPN ON or OFF mid-session.

    For China domestic / Cosmic hosts (modelscope.cn, alicdn.com, cosmicagi.cn, niulai API),
    always try a direct no-proxy connection FIRST so a dead/closed VPN system proxy never freezes
    downloads at 0 KB; fall back to the active system proxy if direct fails.
    """
    direct_first = _prefers_direct(req.full_url)
    # Account requests include login cookies, authorization codes or short-lived
    # access tokens. Never let redirects forward those to a different endpoint.
    host = (urllib.parse.urlsplit(req.full_url).hostname or "").lower()
    sensitive = host in {"xn--api-o99fw79b.com", "cosmicapi.online", "cosmicapi.cn"} or any(
        name.lower() in {"cookie", "x-auth-session"} for name, _ in req.header_items()
    )
    pair = (_AUTH_DIRECT, _AUTH_SYSTEM) if sensitive else (_DIRECT_OPENER, _SYS_OPENER)
    first, second = pair if direct_first else pair[::-1]
    try:
        return first.open(req, timeout=timeout)
    except urllib.error.HTTPError:
        # A response from the server already arrived. Never retry a rejection.
        raise
    except (OSError, urllib.error.URLError) as original:
        if req.get_method() not in ("GET", "HEAD"):
            raise
        try:
            return second.open(req, timeout=timeout)
        except Exception:
            raise original


_DEFAULT_OPEN_URL_RESILIENT = open_url_resilient


def _build_pooled_clients(direct_first: bool):
    """Create Keep-Alive HTTP clients (direct + system proxy fallback) for fast chunked transfers."""
    if _httpx is None or open_url_resilient is not _DEFAULT_OPEN_URL_RESILIENT:
        return None
    limits = _httpx.Limits(max_connections=WORKERS + 4, max_keepalive_connections=WORKERS + 2, keepalive_expiry=60.0)
    timeout = _httpx.Timeout(connect=15.0, read=45.0, write=15.0, pool=15.0)
    direct = _httpx.Client(follow_redirects=True, trust_env=False, limits=limits, timeout=timeout,
                           headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
    system = _httpx.Client(follow_redirects=True, trust_env=True, limits=limits, timeout=timeout,
                           headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
    return (direct, system) if direct_first else (system, direct)


class AuxiliaryWeightError(ValueError):
    """An auxiliary GGUF cannot be installed as standalone model weights."""


class _MirrorSwitchError(IOError):
    """Recoverable transfer or mirror-content error eligible for cross-mirror failover."""


class _MirrorContentError(_MirrorSwitchError):
    """Non-transient mirror content rejection (HTML/JSON/LFS/<1KB/bad range/401/403/404)."""


class _MirrorMetadataMismatchError(_MirrorSwitchError):
    """Mirror ETag/size differed from partial .part; reset .part and restart from byte 0 on same mirror."""


def _is_network_or_protocol_error(exc: BaseException) -> bool:
    if isinstance(exc, (_MirrorSwitchError, OSError, urllib.error.URLError, TimeoutError, ssl.SSLError, http.client.HTTPException)):
        return True
    if _httpx is not None and isinstance(
        exc, (_httpx.TimeoutException, _httpx.RemoteProtocolError, _httpx.TransportError)
    ):
        return True
    return False


_MIRROR_HTTP_CODES = frozenset({401, 403, 404, 408, 410, 416, 429, 500, 502, 503, 504})
_WEIGHT_SUFFIXES = (".gguf", ".safetensors", ".ninfer")
_TEXT_OR_CONFIG_SUFFIXES = (".json", ".jinja", ".txt", ".md", ".model")


def _is_weight_file(filename: str) -> bool:
    return (filename or "").lower().endswith(_WEIGHT_SUFFIXES)


def _is_text_or_config_file(filename: str) -> bool:
    return (filename or "").lower().endswith(_TEXT_OR_CONFIG_SUFFIXES)


def _is_html_prefix(data: bytes) -> bool:
    lead = data.lstrip()[:64].lower()
    return lead.startswith((b"<html", b"<!doctype html", b"<head", b"<body", b"<?xml"))


def _is_json_prefix(data: bytes, filename: str) -> bool:
    if _is_text_or_config_file(filename):
        return False
    lead = data.lstrip()[:16]
    return lead.startswith((b"{", b"["))


def _is_lfs_pointer_prefix(data: bytes) -> bool:
    return data.lstrip().startswith(b"version https://git-lfs.github.com/spec/v1")


def _norm_etag(etag: str | None) -> str:
    s = str(etag or "").strip()
    if s.startswith("W/"):
        s = s[2:].strip()
    return s.strip('"').strip()


def _mirror_metadata_matches(prev_etag: str, prev_total: int, new_etag: str, new_total: int) -> bool:
    if prev_total > 0 and new_total > 0 and prev_total != new_total:
        return False
    pe = _norm_etag(prev_etag)
    ne = _norm_etag(new_etag)
    if pe and pe != ne:
        return False
    return True


def _check_response_headers(headers: Any, filename: str) -> None:
    ct = str((headers.get("Content-Type") or headers.get("content-type") or "")).lower()
    if "text/html" in ct or "application/xhtml" in ct:
        raise _MirrorContentError("下载源返回了 HTML 错误页面而非模型文件，请换源重试。")
    if "application/json" in ct and not (filename or "").lower().endswith(".json"):
        raise _MirrorContentError("下载源返回了 JSON 错误响应而非模型文件，请换源重试。")


def _check_first_bytes(chunk: bytes, filename: str, total_bytes: int = 0) -> None:
    if has_dflash_prefix(chunk):
        raise AuxiliaryWeightError(DFLASH_MESSAGE)
    if _is_lfs_pointer_prefix(chunk):
        raise _MirrorContentError("下载源返回了 Git LFS 指针文件而非真实模型权重，请换源重试。")
    if _is_html_prefix(chunk):
        raise _MirrorContentError("下载源返回了 HTML 错误页面而非模型文件，请换源重试。")
    if _is_json_prefix(chunk, filename):
        raise _MirrorContentError("下载源返回了 JSON 错误响应而非模型文件，请换源重试。")
    if _is_weight_file(filename) and 0 < total_bytes < 1024:
        raise _MirrorContentError("下载源返回的模型文件小于 1KB，疑似空指针或损坏文件，请换源重试。")


def derive_alternate_urls(source: str, repo_id: str, url: str) -> list[str]:
    """Auto-derive ModelScope <-> HF-Mirror <-> HuggingFace fallback URLs for real hub URLs."""
    clean_repo = (repo_id or "").strip().strip("/")
    if not url or not clean_repo or "/" not in clean_repo:
        return []
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return []
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    rel_path = ""
    if host == "modelscope.cn" or host.endswith(".modelscope.cn"):
        marker = f"/models/{clean_repo}/resolve/"
        idx = path.find(marker)
        if idx >= 0:
            rest = path[idx + len(marker):]
            if "/" in rest:
                rel_path = rest.split("/", 1)[1]
    elif host in ("hf-mirror.com", "huggingface.co") or host.endswith((".hf-mirror.com", ".huggingface.co")):
        marker = f"/{clean_repo}/resolve/"
        idx = path.find(marker)
        if idx >= 0:
            rest = path[idx + len(marker):]
            if "/" in rest:
                rel_path = rest.split("/", 1)[1]
    if not rel_path:
        return []
    rel_path = urllib.parse.quote(urllib.parse.unquote(rel_path).lstrip("/"), safe="/")
    candidates = [
        f"https://modelscope.cn/models/{clean_repo}/resolve/master/{rel_path}",
        f"https://hf-mirror.com/{clean_repo}/resolve/main/{rel_path}",
        f"https://huggingface.co/{clean_repo}/resolve/main/{rel_path}",
    ]
    return [u for u in candidates if u != url]


def _atomic_replace_with_backoff(
    src: str,
    dst: str,
    cancel_ev: threading.Event | None = None,
    *,
    max_attempts: int = 6,
) -> None:
    """Replace dst with src, retrying Windows AV/file locks with bounded exponential backoff (0.1s..2.0s)."""
    for attempt in range(max_attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == max_attempts - 1:
                raise
            delay = min(2.0, 0.1 * (2 ** attempt))
            if cancel_ev is not None:
                cancel_ev.wait(delay)
                if cancel_ev.is_set():
                    return
            else:
                time.sleep(delay)
        except OSError as exc:
            winerr = getattr(exc, "winerror", None)
            if winerr in (5, 32) and attempt < max_attempts - 1:
                delay = min(2.0, 0.1 * (2 ** attempt))
                if cancel_ev is not None:
                    cancel_ev.wait(delay)
                    if cancel_ev.is_set():
                        return
                else:
                    time.sleep(delay)
                continue
            raise


def _auxiliary_source(filename: str, url: str, *, allow_companion: bool = False) -> str:
    # A rename can hide the original file's role. Inspect the decoded URL path
    # too, but allow the shared ISTA N-gram payload under its local 2/2 alias.
    try:
        remote = urllib.parse.unquote(urllib.parse.urlsplit(url).path)
    except ValueError:
        remote = ""
    low_fn = (filename or "").lower()
    low_remote = remote.lower()
    if "dflash" in low_fn or "dflash" in low_remote:
        return DFLASH_MESSAGE
    if allow_companion and "mmproj" in low_fn and ".gguf" in low_fn:
        return ""
    if is_gguf_sidecar(filename):
        return DFLASH_MESSAGE if "dflash" in low_fn else AUXILIARY_MESSAGE
    if is_gguf_sidecar(remote) and "dflash" in low_remote:
        return DFLASH_MESSAGE
    return ""


@dataclass
class DownloadTask:
    id: str
    source: str
    repo_id: str
    filename: str
    url: str
    dest_path: str
    expected_sha256: str = ""
    avatar_url: str = ""
    alternate_urls: list[str] = field(default_factory=list)
    group_id: str = ""
    allow_companion: bool = False
    status: str = "queued"  # queued | downloading | verifying | completed | paused | cancelled | failed
    total_bytes: int = 0
    downloaded_bytes: int = 0
    speed_bps: float = 0.0
    eta_seconds: float | None = None
    error: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    blocked_reason: str = ""

    def check_auxiliary(self) -> str:
        if not self.blocked_reason:
            self.blocked_reason = _auxiliary_source(
                self.filename, self.url, allow_companion=self.allow_companion
            )
        if not self.blocked_reason:
            # Recheck historical and paused tasks without touching their files.
            path = self.dest_path if self.status == "completed" else self.dest_path + ".part"
            if has_dflash_header(path, fresh=True):
                self.blocked_reason = DFLASH_MESSAGE
        return self.blocked_reason

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["alternate_urls"] = list(self.alternate_urls or [])
        pct = (self.downloaded_bytes / self.total_bytes * 100.0) if self.total_bytes > 0 else 0.0
        d["progress_pct"] = round(min(pct, 100.0), 1)
        return d


class DownloadManager:
    """Multi-threaded Range-resumable downloader immune to VPN toggles with live 256 KiB progress."""

    def __init__(self, state_path: Path, on_complete=None) -> None:
        p = Path(state_path)
        self.state_file = p if p.suffix.lower() == ".json" else (p / "downloads.json")
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.on_complete = on_complete
        self._lock = threading.RLock()
        self._tasks: dict[str, DownloadTask] = {}
        self._cancel_flags: dict[str, threading.Event] = {}
        self._destination_locks: dict[str, threading.Lock] = {}
        self._active_sem = threading.BoundedSemaphore(MAX_CONCURRENT_DOWNLOADS)
        self._load()

    def _load(self) -> None:
        if self.state_file.exists():
            try:
                raw = json.loads(self.state_file.read_text(encoding="utf-8-sig"))
                for item in raw:
                    valid = {k: v for k, v in item.items() if k in DownloadTask.__dataclass_fields__}
                    t = DownloadTask(**valid)
                    t.alternate_urls = [str(u) for u in (t.alternate_urls or []) if u and u != t.url]
                    if t.status in ("queued", "downloading", "verifying"):
                        t.status = "paused"
                    t.check_auxiliary()
                    self._tasks[t.id] = t
            except Exception:
                pass

    def _persist(self) -> None:
        items = [asdict(t) for t in self._tasks.values()]
        tmp = self.state_file.with_name(f"{self.state_file.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.state_file)

    def _group_summary_locked(self, group_id: str) -> dict[str, Any] | None:
        members = [t for t in self._tasks.values() if t.group_id == group_id]
        if not members:
            return None
        members.sort(key=lambda t: (t.created_at, t.filename))
        total_b = sum(max(0, int(t.total_bytes or 0)) for t in members)
        done_b = sum(
            min(int(t.total_bytes or 0), int(t.downloaded_bytes or 0))
            if t.total_bytes > 0 else int(t.downloaded_bytes or 0)
            for t in members
        )
        statuses = {t.status for t in members}
        if "downloading" in statuses or "verifying" in statuses or "queued" in statuses:
            grp_status = "downloading"
        elif "failed" in statuses:
            grp_status = "failed"
        elif "paused" in statuses:
            grp_status = "paused"
        elif statuses == {"cancelled"}:
            grp_status = "cancelled"
        elif statuses == {"completed"}:
            grp_status = "completed"
        else:
            grp_status = "paused"
        pct = round(min((done_b / total_b) * 100.0, 100.0), 1) if total_b > 0 else 0.0
        failed_ids = [t.id for t in members if t.status in ("failed", "paused", "cancelled")]
        return {
            "group_id": group_id,
            "source": members[0].source,
            "repo_id": members[0].repo_id,
            "status": grp_status,
            "group_downloaded_bytes": done_b,
            "group_total_bytes": total_b,
            "progress_pct": pct,
            "total_files": len(members),
            "completed_files": sum(1 for t in members if t.status == "completed"),
            "failed_files": sum(1 for t in members if t.status == "failed"),
            "downloading_files": sum(1 for t in members if t.status in ("queued", "downloading", "verifying")),
            "failed_shard_ids": failed_ids,
            "shards": [
                {
                    "id": t.id,
                    "filename": t.filename,
                    "status": t.status,
                    "downloaded_bytes": t.downloaded_bytes,
                    "total_bytes": t.total_bytes,
                    "error": t.error,
                }
                for t in members
            ],
        }

    def list_groups(self) -> list[dict[str, Any]]:
        with self._lock:
            seen: list[str] = []
            for t in sorted(self._tasks.values(), key=lambda x: x.created_at, reverse=True):
                if t.group_id and t.group_id not in seen:
                    seen.append(t.group_id)
            out: list[dict[str, Any]] = []
            for gid in seen:
                summary = self._group_summary_locked(gid)
                if summary:
                    out.append(summary)
            return out

    def get_group(self, group_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._group_summary_locked(group_id)

    def list_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            tasks = sorted(self._tasks.values(), key=lambda t: t.created_at, reverse=True)
            group_cache: dict[str, dict[str, Any]] = {}
            out: list[dict[str, Any]] = []
            for t in tasks:
                d = t.to_dict()
                if t.group_id:
                    if t.group_id not in group_cache:
                        summary = self._group_summary_locked(t.group_id)
                        if summary:
                            group_cache[t.group_id] = summary
                    grp = group_cache.get(t.group_id)
                    if grp:
                        d["group_downloaded_bytes"] = grp["group_downloaded_bytes"]
                        d["group_total_bytes"] = grp["group_total_bytes"]
                        d["group_progress_pct"] = grp["progress_pct"]
                        d["group_status"] = grp["status"]
                out.append(d)
            return out

    def start(
        self,
        source: str,
        repo_id: str,
        filename: str,
        url: str,
        dest_dir: str,
        total_bytes: int = 0,
        expected_sha256: str = "",
        avatar_url: str = "",
        alternate_urls: list[str] | None = None,
        group_id: str = "",
        allow_companion: bool = False,
    ) -> dict[str, Any]:
        safe_repo = repo_id.replace("/", os.sep).replace("\\", os.sep).strip(os.sep)
        safe_name = filename.replace("/", os.sep).replace("\\", os.sep).lstrip(os.sep)
        reason = _auxiliary_source(filename, url, allow_companion=allow_companion and bool(group_id))
        if reason:
            raise AuxiliaryWeightError(reason)
        dest_path = os.path.join(dest_dir, safe_repo.split(os.sep)[-1], os.path.basename(safe_name))
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        # Persist repo metadata & real avatar URL alongside the model folder for Local Library display
        try:
            meta_file = Path(os.path.dirname(dest_path)) / ".cosmic_meta.json"
            existing_meta: dict[str, Any] = {}
            if meta_file.is_file():
                existing_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if not isinstance(existing_meta, dict):
                existing_meta = {}
            if repo_id:
                existing_meta["repo_id"] = repo_id
            if source:
                existing_meta["source"] = source
            if avatar_url:
                existing_meta["avatar_url"] = avatar_url
            files_map = existing_meta.get("files") if isinstance(existing_meta.get("files"), dict) else {}
            files_map[os.path.basename(safe_name)] = {
                "repo_id": repo_id,
                "source": source,
                "avatar_url": avatar_url or existing_meta.get("avatar_url") or "",
                "updated_at": time.time(),
            }
            existing_meta["files"] = files_map
            meta_file.write_text(json.dumps(existing_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

        alt_candidates = list(alternate_urls or [])
        if not alt_candidates:
            alt_candidates = derive_alternate_urls(source, repo_id, url)
        clean_alts: list[str] = []
        for u in alt_candidates:
            su = str(u or "").strip()
            if su and su != url and su not in clean_alts:
                clean_alts.append(su)

        now = time.time()
        task = DownloadTask(
            id=uuid.uuid4().hex[:12],
            source=source,
            repo_id=repo_id,
            filename=os.path.basename(safe_name),
            url=url,
            dest_path=dest_path,
            expected_sha256=expected_sha256 or "",
            avatar_url=avatar_url or "",
            alternate_urls=clean_alts,
            group_id=str(group_id or ""),
            allow_companion=bool(allow_companion and group_id),
            status="queued",
            total_bytes=int(total_bytes or 0),
            created_at=now,
            updated_at=now,
        )
        ev = threading.Event()
        with self._lock:
            self._tasks[task.id] = task
            self._cancel_flags[task.id] = ev
            self._persist()

        threading.Thread(target=self._worker, args=(task.id, ev), daemon=True).start()
        return task.to_dict()

    def start_group(
        self,
        source: str,
        repo_id: str,
        files: list[dict[str, Any]],
        dest_dir: str,
        avatar_url: str = "",
        group_id: str = "",
    ) -> dict[str, Any]:
        """Start a multi-file model download group (sharded GGUF, Safetensors+configs, mmproj companions)."""
        if not files:
            raise ValueError("下载文件列表不能为空。")
        gid = str(group_id or "").strip() or f"grp-{uuid.uuid4().hex[:10]}"
        has_main_weight = False
        for item in files:
            fn = str(item.get("name") or item.get("path") or item.get("filename") or "")
            url = str(item.get("download_url") or item.get("url") or "")
            if not fn or not url:
                raise ValueError("分组下载项缺少文件名或下载地址。")
            low = fn.lower()
            is_mmproj = "mmproj" in low and low.endswith(".gguf")
            if is_mmproj:
                continue
            reason = _auxiliary_source(fn, url, allow_companion=False)
            if reason:
                raise AuxiliaryWeightError(reason)
            if _is_weight_file(fn):
                has_main_weight = True
        if not has_main_weight:
            raise AuxiliaryWeightError(AUXILIARY_MESSAGE)

        for item in files:
            fn = str(item.get("name") or item.get("path") or item.get("filename") or "")
            url = str(item.get("download_url") or item.get("url") or "")
            low = fn.lower()
            is_mmproj = "mmproj" in low and low.endswith(".gguf")
            self.start(
                source=source,
                repo_id=repo_id,
                filename=fn,
                url=url,
                dest_dir=dest_dir,
                total_bytes=int(item.get("size_bytes") or item.get("total_bytes") or 0),
                expected_sha256=str(item.get("sha256") or item.get("expected_sha256") or ""),
                avatar_url=avatar_url,
                alternate_urls=list(item.get("alternate_urls") or []),
                group_id=gid,
                allow_companion=is_mmproj,
            )
        summary = self.get_group(gid)
        assert summary is not None
        return summary

    def retry_group(self, group_id: str) -> dict[str, Any] | None:
        """One-click retry for all failed/paused/cancelled shards in a download group."""
        with self._lock:
            members = [t for t in self._tasks.values() if t.group_id == group_id]
            if not members:
                return None
            retry_ids = [t.id for t in members if t.status in ("failed", "paused", "cancelled")]
        for tid in retry_ids:
            self.retry(tid)
        return self.get_group(group_id)

    def retry(self, task_id: str) -> dict[str, Any] | None:
        """Resume or retry a paused/failed/cancelled download cleanly from existing .part chunks."""
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return None
            if task.status in ("queued", "downloading", "verifying"):
                return task.to_dict()
            if task.check_auxiliary():
                raise AuxiliaryWeightError(task.blocked_reason)
            task.status = "queued"
            task.error = ""
            task.speed_bps = 0.0
            task.eta_seconds = None
            task.updated_at = time.time()
            ev = threading.Event()
            self._cancel_flags[task.id] = ev
            self._persist()
        threading.Thread(target=self._worker, args=(task.id, ev), daemon=True).start()
        return task.to_dict()

    def cancel(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return None
            ev = self._cancel_flags.get(task_id)
            if ev:
                ev.set()
            if task.status in ("queued", "downloading", "verifying"):
                task.status = "cancelled"
                task.speed_bps = 0.0
                task.eta_seconds = None
                task.updated_at = time.time()
                self._persist()
            return task.to_dict()

    def delete(self, task_id: str) -> bool:
        self.cancel(task_id)
        with self._lock:
            removed = self._tasks.pop(task_id, None)
            self._cancel_flags.pop(task_id, None)
            self._persist()
            return removed is not None

    def _worker(self, task_id: str, cancel_ev: threading.Event) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            key = os.path.normcase(os.path.abspath(task.dest_path))
            guard = self._destination_locks.setdefault(key, threading.Lock())
        # A cancelled worker can still be draining a response when Retry starts.
        with guard:
            acquired = False
            while not cancel_ev.is_set():
                if self._active_sem.acquire(timeout=0.5):
                    acquired = True
                    break
            if not acquired:
                return
            try:
                self._transfer(task, cancel_ev)
            finally:
                self._active_sem.release()

    def _stream(
        self,
        task: DownloadTask,
        cancel_ev: threading.Event,
        part_path: str,
        *,
        _rotate_mirrors: bool = True,
        _state: dict[str, Any] | None = None,
        _fast_fail_on_network: bool = False,
    ) -> None:
        """Resilient single-stream downloader with Range-resume and cross-mirror failover."""
        state = _state if _state is not None else {
            "got": 0,
            "etag": "",
            "total": int(task.total_bytes or 0),
        }
        mirrors = (
            [task.url] + [u for u in (task.alternate_urls or []) if u and u != task.url]
            if _rotate_mirrors
            else [task.url]
        )
        start = time.monotonic()
        last_ui = 0.0
        last_err: Exception | None = None

        for m_idx, mirror_url in enumerate(mirrors):
            if cancel_ev.is_set():
                return
            has_more_mirrors = _rotate_mirrors and (m_idx < len(mirrors) - 1)
            if _rotate_mirrors and m_idx > 0:
                with self._lock:
                    task.url = mirror_url
                    task.alternate_urls = [u for u in mirrors if u != mirror_url]
                    task.updated_at = time.time()

            max_attempts = 1 if (has_more_mirrors or _fast_fail_on_network) else 8
            for attempt in range(max_attempts):
                if cancel_ev.is_set():
                    return
                got = int(state.get("got") or 0)
                active_etag = str(state.get("etag") or "")
                active_total = int(state.get("total") or task.total_bytes or 0)
                headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
                resuming = got > 0 and active_total > 0
                if resuming:
                    headers["Range"] = f"bytes={got}-"
                req = urllib.request.Request(mirror_url, headers=headers)
                force_restart_from_zero = False
                try:
                    with open_url_resilient(req, timeout=40) as resp:
                        code = getattr(resp, "status", None) or resp.getcode()
                        if code in _MIRROR_HTTP_CODES:
                            cls = _MirrorContentError if code in (401, 403, 404, 410, 416) else _MirrorSwitchError
                            raise cls(
                                f"下载源返回 HTTP {code}，链接可能已失效或限流，请重试或换源。"
                            )
                        _check_response_headers(resp.headers, task.filename)
                        resp_etag = _norm_etag(resp.headers.get("ETag"))
                        cr_hdr = (resp.headers.get("Content-Range") or "").strip()

                        if resuming:
                            m_cr = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", cr_hdr, re.I)
                            if code == 206 and m_cr:
                                cr_start, _, cr_total = map(int, m_cr.groups())
                                if cr_start == got and _mirror_metadata_matches(
                                    active_etag, active_total, resp_etag, cr_total
                                ):
                                    mode = "r+b"
                                    active_etag = resp_etag or active_etag
                                    state["etag"] = active_etag
                                else:
                                    # ETag or total_bytes mismatched on new mirror -> reset .part cleanly
                                    got = 0
                                    state["got"] = 0
                                    state["etag"] = resp_etag
                                    state["total"] = cr_total
                                    task.total_bytes = cr_total
                                    with self._lock:
                                        task.downloaded_bytes = 0
                                    Path(part_path).unlink(missing_ok=True)
                                    Path(task.dest_path + ".state.json").unlink(missing_ok=True)
                                    force_restart_from_zero = True
                            elif code in (200, None) and not cr_hdr:
                                # Server ignored Range on resume; restart cleanly from 0
                                got = 0
                                state["got"] = 0
                                state["etag"] = resp_etag
                                length = resp.headers.get("Content-Length", "")
                                if length.isdigit():
                                    task.total_bytes = int(length)
                                    state["total"] = int(length)
                                with self._lock:
                                    task.downloaded_bytes = 0
                                mode = "wb"
                            else:
                                raise _MirrorContentError("下载源续传范围异常，请换源后重试。")
                        else:
                            if code not in (200, None) or cr_hdr:
                                raise _MirrorContentError("下载源未返回完整文件，请换源后重试。")
                            length = resp.headers.get("Content-Length", "")
                            if length.isdigit():
                                cl_val = int(length)
                                if task.total_bytes > 0 and cl_val != task.total_bytes:
                                    raise _MirrorContentError(
                                        f"文件大小不符，预期 {task.total_bytes} 字节，下载源返回 {length} 字节。"
                                    )
                                task.total_bytes = cl_val
                                state["total"] = cl_val
                            if task.filename.lower().endswith(".gguf") and not (
                                task.total_bytes > 0 or task.expected_sha256
                            ):
                                raise ValueError("下载源没有提供 GGUF 大小或校验信息，请更换下载源。")
                            if _is_weight_file(task.filename) and 0 < task.total_bytes < 1024:
                                raise _MirrorContentError(
                                    "下载源返回的模型文件小于 1KB，疑似空指针或损坏文件，请换源重试。"
                                )
                            state["etag"] = resp_etag
                            mode = "wb"

                        if not force_restart_from_zero:
                            with open(part_path, mode) as f:
                                if mode == "r+b":
                                    f.seek(got)
                                while not cancel_ev.is_set():
                                    chunk = resp.read(READ_SLICE)
                                    if not chunk:
                                        break
                                    if got == 0:
                                        _check_first_bytes(chunk, task.filename, task.total_bytes)
                                    got += len(chunk)
                                    if task.total_bytes > 0 and got > task.total_bytes:
                                        raise ValueError("下载数据超出预期大小，请换源后重试。")
                                    f.write(chunk)
                                    state["got"] = got
                                    now = time.monotonic()
                                    if now - last_ui >= 0.25 or got == task.total_bytes:
                                        last_ui = now
                                        with self._lock:
                                            task.downloaded_bytes = got
                                            task.speed_bps = got / max(now - start, 0.1)
                                            task.eta_seconds = (
                                                (task.total_bytes - got) / task.speed_bps
                                                if task.total_bytes > 0 else None
                                            )
                                            task.updated_at = time.time()

                    if force_restart_from_zero:
                        # Retry immediately on the same mirror from byte 0
                        req0 = urllib.request.Request(
                            mirror_url,
                            headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"},
                        )
                        with open_url_resilient(req0, timeout=40) as resp0:
                            code0 = getattr(resp0, "status", None) or resp0.getcode()
                            if code0 in _MIRROR_HTTP_CODES:
                                raise _MirrorSwitchError(f"下载源返回 HTTP {code0}，请换源后重试。")
                            _check_response_headers(resp0.headers, task.filename)
                            if code0 not in (200, None):
                                raise _MirrorSwitchError("下载源未返回完整文件，请换源后重试。")
                            length0 = resp0.headers.get("Content-Length", "")
                            if length0.isdigit():
                                task.total_bytes = int(length0)
                                state["total"] = int(length0)
                            state["etag"] = _norm_etag(resp0.headers.get("ETag"))
                            with open(part_path, "wb") as f:
                                while not cancel_ev.is_set():
                                    chunk = resp0.read(READ_SLICE)
                                    if not chunk:
                                        break
                                    if got == 0:
                                        _check_first_bytes(chunk, task.filename, task.total_bytes)
                                    got += len(chunk)
                                    if task.total_bytes > 0 and got > task.total_bytes:
                                        raise ValueError("下载数据超出预期大小，请换源后重试。")
                                    f.write(chunk)
                                    state["got"] = got
                                    now = time.monotonic()
                                    if now - last_ui >= 0.25 or got == task.total_bytes:
                                        last_ui = now
                                        with self._lock:
                                            task.downloaded_bytes = got
                                            task.speed_bps = got / max(now - start, 0.1)
                                            task.eta_seconds = (
                                                (task.total_bytes - got) / task.speed_bps
                                                if task.total_bytes > 0 else None
                                            )
                                            task.updated_at = time.time()

                    if cancel_ev.is_set():
                        return
                    if task.total_bytes <= 0 or got >= task.total_bytes:
                        return
                    raise _MirrorSwitchError(f"下载流中断（已收 {got}/{task.total_bytes} 字节）")
                except AuxiliaryWeightError:
                    raise
                except ValueError as ve:
                    last_err = ve
                    raise
                except urllib.error.HTTPError as he:
                    if he.code in _MIRROR_HTTP_CODES:
                        cls = _MirrorContentError if he.code in (401, 403, 404, 410, 416) else _MirrorSwitchError
                        last_err = cls(
                            f"下载源返回 HTTP {he.code}，链接可能已失效或无权访问，请重试或换源。"
                        )
                        if has_more_mirrors:
                            break
                        if _fast_fail_on_network:
                            raise last_err from he
                        if he.code in (401, 403, 404, 410, 416):
                            raise ValueError(str(last_err)) from he
                        if attempt == max_attempts - 1:
                            raise last_err from he
                        cancel_ev.wait(min(2 * (attempt + 1), 6))
                    else:
                        raise ValueError(f"下载源返回 HTTP {he.code}。") from he
                except _MirrorContentError as mce:
                    last_err = mce
                    if has_more_mirrors:
                        break
                    if _fast_fail_on_network:
                        raise
                    raise ValueError(str(mce)) from mce
                except _MirrorSwitchError as mse:
                    last_err = mse
                    if has_more_mirrors or _fast_fail_on_network:
                        break
                    if attempt == max_attempts - 1:
                        raise
                    cancel_ev.wait(min(2 * (attempt + 1), 6))
                except Exception as exc:
                    last_err = exc
                    if has_more_mirrors or _fast_fail_on_network:
                        break
                    if attempt == max_attempts - 1:
                        raise
                    cancel_ev.wait(min(2 * (attempt + 1), 6))

            if has_more_mirrors:
                continue
            if last_err is not None:
                raise last_err

    def _verify(self, task: DownloadTask, path: str, cancel_ev: threading.Event) -> None:
        size = os.path.getsize(path)
        if size == 0 or (task.total_bytes > 0 and size != task.total_bytes):
            raise ValueError(f"下载不完整，实际 {size} 字节，预期 {task.total_bytes} 字节。请重试。")
        with self._lock:
            if cancel_ev.is_set():
                return
            task.status = "verifying"
            task.downloaded_bytes = size
            task.total_bytes = size
            task.speed_bps = 0.0
            task.eta_seconds = None
            task.updated_at = time.time()
            self._persist()
        with open(path, "rb") as f:
            head = f.read(512)
            _check_first_bytes(head, task.filename, size)
            if task.filename.lower().endswith(".gguf") or head.startswith(b"GGUF"):
                if len(head) < 24 or head[:4] != b"GGUF" or int.from_bytes(head[4:8], "little") not in (2, 3):
                    raise ValueError("文件不是有效的 GGUF 模型，请核对下载源。")
                if has_dflash_header(path, fresh=True):
                    raise AuxiliaryWeightError(DFLASH_MESSAGE)
            if task.expected_sha256:
                f.seek(0)
                h = hashlib.sha256()
                while True:
                    if cancel_ev.is_set():
                        return
                    b = f.read(16 * 1024 * 1024)
                    if not b:
                        break
                    h.update(b)
                if h.hexdigest().lower() != task.expected_sha256.lower():
                    raise ValueError("SHA-256 校验失败，文件未入库。请重试。")

    def _probe_mirror(self, url: str, filename: str) -> tuple[int, str]:
        """Probe content length and ETag using HEAD with Range 0-0 fallback."""
        total = 0
        etag = ""
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
            with open_url_resilient(req, timeout=18) as r:
                code = getattr(r, "status", None) or r.getcode()
                if code in _MIRROR_HTTP_CODES and code not in (405, 501):
                    raise _MirrorSwitchError(f"下载源返回 HTTP {code}，请换源后重试。")
                _check_response_headers(r.headers, filename)
                etag = _norm_etag(r.headers.get("ETag"))
                cl = r.headers.get("Content-Length")
                if cl and cl.isdigit():
                    total = int(cl)
        except (_MirrorSwitchError, AuxiliaryWeightError):
            raise
        except urllib.error.HTTPError as he:
            if he.code in _MIRROR_HTTP_CODES and he.code not in (405, 501):
                raise _MirrorSwitchError(f"下载源返回 HTTP {he.code}，请换源后重试。") from he
        except Exception:
            pass

        if total <= 0 or not etag:
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"},
                )
                with open_url_resilient(req, timeout=18) as r:
                    code = getattr(r, "status", None) or r.getcode()
                    if code in _MIRROR_HTTP_CODES:
                        raise _MirrorSwitchError(f"下载源返回 HTTP {code}，请换源后重试。")
                    _check_response_headers(r.headers, filename)
                    r_etag = _norm_etag(r.headers.get("ETag"))
                    if r_etag:
                        etag = r_etag
                    cr = r.headers.get("Content-Range") or ""
                    if "/" in cr:
                        tot_part = cr.rsplit("/", 1)[-1].strip()
                        if tot_part.isdigit():
                            total = int(tot_part)
                    elif code in (200, None):
                        cl = r.headers.get("Content-Length")
                        if cl and cl.isdigit():
                            total = int(cl)
            except (_MirrorSwitchError, AuxiliaryWeightError):
                raise
            except urllib.error.HTTPError as he:
                if he.code in _MIRROR_HTTP_CODES:
                    raise _MirrorSwitchError(f"下载源返回 HTTP {he.code}，请换源后重试。") from he
            except Exception:
                pass
        return total, etag

    def _transfer(self, task: DownloadTask, cancel_ev: threading.Event) -> None:
        part_path = task.dest_path + ".part"
        state_path = task.dest_path + ".state.json"
        try:
            # Never replace a user-owned auxiliary model when a new task
            # happens to target that same path.
            if has_dflash_header(task.dest_path, fresh=True):
                raise AuxiliaryWeightError(DFLASH_MESSAGE)
            with self._lock:
                if cancel_ev.is_set():
                    return
                task.status = "downloading"
                task.error = ""
                task.updated_at = time.time()
                self._persist()

            mirrors = [task.url] + [u for u in (task.alternate_urls or []) if u and u != task.url]
            stream_state: dict[str, Any] = {
                "got": 0,
                "etag": "",
                "total": int(task.total_bytes or 0),
            }
            active_etag = ""
            active_total = int(task.total_bytes or 0)
            last_err: Exception | None = None

            for mirror_idx, mirror_url in enumerate(mirrors):
                if cancel_ev.is_set():
                    return
                has_next_mirror = mirror_idx < len(mirrors) - 1
                with self._lock:
                    task.url = mirror_url
                    task.alternate_urls = [u for u in mirrors if u != mirror_url]
                    task.updated_at = time.time()

                try:
                    if mirror_idx > 0:
                        active_etag = str(stream_state.get("etag") or active_etag)
                        active_total = int(stream_state.get("total") or active_total or task.total_bytes or 0)
                    if task.total_bytes <= 0 or mirror_idx > 0:
                        probe_total, probe_etag = self._probe_mirror(mirror_url, task.filename)
                        if mirror_idx > 0:
                            if not _mirror_metadata_matches(active_etag, active_total, probe_etag, probe_total):
                                # Cleanly reset partial .part / .state.json when ETag or total_bytes mismatch
                                Path(part_path).unlink(missing_ok=True)
                                Path(state_path).unlink(missing_ok=True)
                                stream_state = {
                                    "got": 0,
                                    "etag": probe_etag,
                                    "total": probe_total or task.total_bytes,
                                }
                                with self._lock:
                                    task.downloaded_bytes = 0
                                if probe_total > 0:
                                    task.total_bytes = probe_total
                                active_total = int(task.total_bytes or 0)
                                active_etag = probe_etag
                            else:
                                if probe_etag:
                                    active_etag = probe_etag
                                    stream_state["etag"] = probe_etag
                                if probe_total > 0:
                                    stream_state["total"] = probe_total
                                    if task.total_bytes <= 0:
                                        task.total_bytes = probe_total
                                        active_total = probe_total
                        else:
                            if probe_total > 0 and task.total_bytes <= 0:
                                task.total_bytes = probe_total
                                active_total = probe_total
                                stream_state["total"] = probe_total
                            if probe_etag:
                                active_etag = probe_etag
                                stream_state["etag"] = probe_etag

                    total = task.total_bytes

                    # A missing second shard must not force another 20 GiB transfer.
                    # Only reuse existing bytes against a trusted upstream digest.
                    if (
                        mirror_idx == 0
                        and task.expected_sha256
                        and total > 0
                        and os.path.isfile(task.dest_path)
                        and not os.path.exists(state_path)
                        and os.path.getsize(task.dest_path) == total
                    ):
                        try:
                            self._verify(task, task.dest_path, cancel_ev)
                        except AuxiliaryWeightError:
                            raise
                        except ValueError:
                            with self._lock:
                                if cancel_ev.is_set():
                                    return
                                task.status = "downloading"
                                task.downloaded_bytes = 0
                        else:
                            with self._lock:
                                if cancel_ev.is_set():
                                    return
                                task.status = "completed"
                            self._finish(task)
                            return

                    if total > 0:
                        try:
                            dest_dir = os.path.dirname(part_path) or "."
                            os.makedirs(dest_dir, exist_ok=True)
                            free_bytes = shutil.disk_usage(dest_dir).free
                            existing_alloc = 0
                            if os.path.isfile(part_path):
                                st = os.stat(part_path)
                                existing_alloc = (
                                    getattr(st, "st_blocks", 0) * 512
                                    if hasattr(st, "st_blocks")
                                    else st.st_size
                                )
                            needed = max(0, total - existing_alloc) + 64 * 1024 * 1024
                            if free_bytes < needed:
                                need_gb = total / (1024 ** 3)
                                free_gb = free_bytes / (1024 ** 3)
                                raise ValueError(
                                    f"磁盘可用空间不足：需要约 {need_gb:.2f} GiB，当前仅剩 {free_gb:.2f} GiB，请清理空间或更换模型保存目录。"
                                )
                        except ValueError:
                            raise
                        except Exception:
                            pass

                    if total <= CHUNK_SIZE:
                        self._stream(
                            task,
                            cancel_ev,
                            part_path,
                            _rotate_mirrors=False,
                            _state=stream_state,
                            _fast_fail_on_network=has_next_mirror,
                        )
                        active_etag = str(stream_state.get("etag") or active_etag)
                        active_total = int(stream_state.get("total") or task.total_bytes or 0)
                    else:
                        for _chunk_pass in range(2):
                            num_chunks = (total + CHUNK_SIZE - 1) // CHUNK_SIZE
                            done: set[int] = set()
                            source_id = hashlib.sha256(mirror_url.encode("utf-8")).hexdigest()
                            prev_mirror_etag = active_etag if (mirror_idx > 0 and _chunk_pass == 0) else ""
                            if os.path.exists(state_path) and os.path.exists(part_path) and os.path.getsize(part_path) == total:
                                try:
                                    st = json.loads(Path(state_path).read_text(encoding="utf-8"))
                                    saved_etag = str(st.get("etag") or "")
                                    saved_total = int(st.get("total") or 0)
                                    mirror_compat = _mirror_metadata_matches(saved_etag, saved_total, active_etag, total)
                                    if mirror_idx > 0 and not mirror_compat:
                                        # Unconditionally reset partial .part/.state.json on ETag/total mismatch even with expected_sha256
                                        Path(part_path).unlink(missing_ok=True)
                                        Path(state_path).unlink(missing_ok=True)
                                        with self._lock:
                                            task.downloaded_bytes = 0
                                        done = set()
                                    elif (
                                        saved_total == total
                                        and st.get("chunk_size") == CHUNK_SIZE
                                        and (
                                            (mirror_idx > 0 and mirror_compat)
                                            or (mirror_idx == 0 and (task.expected_sha256 or st.get("source_id") == source_id))
                                        )
                                    ):
                                        done = {int(i) for i in st.get("done", []) if 0 <= int(i) < num_chunks}
                                        if not active_etag and saved_etag:
                                            active_etag = saved_etag
                                            prev_mirror_etag = saved_etag if mirror_idx > 0 else ""
                                except Exception:
                                    pass
                            if not os.path.exists(part_path) or os.path.getsize(part_path) != total:
                                with open(part_path, "wb") as f:
                                    f.truncate(total)
                                done = set()

                            pending = [i for i in range(num_chunks) if i not in done]
                            t0 = time.time()
                            initial_done = sum(min(CHUNK_SIZE, max(0, total - i * CHUNK_SIZE)) for i in done)
                            completed_bytes = [min(total, initial_done)]
                            inflight_by_chunk: dict[int, int] = {}
                            session_streamed = [0]
                            last_ui_ts = [0.0]
                            wlock = threading.Lock()
                            chunk_etag_ref = [active_etag if _chunk_pass == 0 else ""]

                            def _report_progress(force: bool = False) -> None:
                                now = time.time()
                                if not force and (now - last_ui_ts[0]) < 0.25:
                                    return
                                last_ui_ts[0] = now
                                live_done = min(total, completed_bytes[0] + sum(inflight_by_chunk.values()))
                                dt = max(now - t0, 0.2)
                                spd = session_streamed[0] / dt
                                eta = (total - live_done) / spd if spd > 0 else None
                                with self._lock:
                                    task.downloaded_bytes = live_done
                                    task.speed_bps = spd
                                    task.eta_seconds = round(eta, 1) if eta is not None else None
                                    task.updated_at = now

                            fallback_single_stream = threading.Event()
                            worker_abort = threading.Event()
                            pooled_clients = _build_pooled_clients(_prefers_direct(mirror_url))

                            def _read_chunk_pooled(s: int, e: int, idx: int, elen: int) -> bytes | None:
                                """Stream one Range slice via persistent Keep-Alive pool. Returns None if server ignores Range (200)."""
                                assert pooled_clients is not None
                                first_c, second_c = pooled_clients
                                range_hdr = {"Range": f"bytes={s}-{e}"}
                                last_chunk_exc: Exception | None = None
                                for client in (first_c, second_c):
                                    if cancel_ev.is_set() or fallback_single_stream.is_set() or worker_abort.is_set():
                                        return b""
                                    parts: list[bytes] = []
                                    chunk_got = 0
                                    try:
                                        with client.stream("GET", mirror_url, headers=range_hdr) as resp:
                                            status_code = resp.status_code
                                            if status_code == 200 and total > CHUNK_SIZE:
                                                return None
                                            if status_code in _MIRROR_HTTP_CODES:
                                                cls = _MirrorContentError if status_code in (401, 403, 404, 410, 416) else _MirrorSwitchError
                                                raise cls(
                                                    f"下载源返回 HTTP {status_code}，链接可能已失效或无权访问，请重试或换源。"
                                                )
                                            _check_response_headers(resp.headers, task.filename)
                                            resp_etag = _norm_etag(resp.headers.get("etag"))
                                            if resp_etag:
                                                with wlock:
                                                    if prev_mirror_etag and done and not _mirror_metadata_matches(
                                                        prev_mirror_etag, total, resp_etag, total
                                                    ):
                                                        chunk_etag_ref[0] = resp_etag
                                                        raise _MirrorMetadataMismatchError("镜像 ETag 不一致，重置分段并重新下载。")
                                                    if not chunk_etag_ref[0]:
                                                        chunk_etag_ref[0] = resp_etag
                                            cr = re.fullmatch(
                                                r"bytes (\d+)-(\d+)/(\d+)",
                                                resp.headers.get("content-range", "").strip(),
                                                re.I,
                                            )
                                            if status_code != 206 or not cr or tuple(map(int, cr.groups())) != (s, e, total):
                                                raise _MirrorContentError("分段下载范围与预期不符，请换源后重试。")
                                            for piece in resp.iter_bytes(chunk_size=READ_SLICE):
                                                if cancel_ev.is_set() or fallback_single_stream.is_set() or worker_abort.is_set():
                                                    return b""
                                                if not piece:
                                                    continue
                                                if idx == 0 and chunk_got == 0:
                                                    _check_first_bytes(piece, task.filename, total)
                                                if chunk_got + len(piece) > elen:
                                                    raise ValueError("下载分段超出预期大小。")
                                                parts.append(piece)
                                                plen = len(piece)
                                                chunk_got += plen
                                                with wlock:
                                                    inflight_by_chunk[idx] = chunk_got
                                                    session_streamed[0] += plen
                                                    _report_progress(False)
                                        buf = b"".join(parts)
                                        if len(buf) != elen:
                                            raise IOError(f"short read {len(buf)} != {elen}")
                                        return buf
                                    except (ValueError, AuxiliaryWeightError):
                                        raise
                                    except _MirrorSwitchError:
                                        with wlock:
                                            prev = inflight_by_chunk.pop(idx, 0)
                                            session_streamed[0] = max(0, session_streamed[0] - prev)
                                        raise
                                    except Exception as exc:
                                        with wlock:
                                            prev = inflight_by_chunk.pop(idx, 0)
                                            session_streamed[0] = max(0, session_streamed[0] - prev)
                                        last_chunk_exc = exc
                                        continue
                                raise last_chunk_exc or IOError("chunk transfer failed")

                            def fetch_chunk(idx: int) -> None:
                                if cancel_ev.is_set() or fallback_single_stream.is_set() or worker_abort.is_set():
                                    return
                                s = idx * CHUNK_SIZE
                                e = min(total - 1, s + CHUNK_SIZE - 1)
                                elen = e - s + 1
                                http200_strikes = 0
                                chunk_attempts = 1 if has_next_mirror else 8
                                for attempt in range(chunk_attempts):
                                    if cancel_ev.is_set() or fallback_single_stream.is_set() or worker_abort.is_set():
                                        return
                                    parts: list[bytes] = []
                                    chunk_got = 0
                                    try:
                                        if pooled_clients is not None:
                                            buf = _read_chunk_pooled(s, e, idx, elen)
                                            if buf is None:
                                                http200_strikes += 1
                                                if http200_strikes >= 2 or not done:
                                                    fallback_single_stream.set()
                                                    return
                                                cancel_ev.wait(1.5)
                                                continue
                                            if cancel_ev.is_set() or fallback_single_stream.is_set() or worker_abort.is_set():
                                                return
                                        else:
                                            req = urllib.request.Request(
                                                mirror_url,
                                                headers={
                                                    "User-Agent": USER_AGENT,
                                                    "Range": f"bytes={s}-{e}",
                                                    "Accept-Encoding": "identity",
                                                },
                                            )
                                            try:
                                                resp_cm = open_url_resilient(req, timeout=35)
                                            except urllib.error.HTTPError as he:
                                                if he.code in _MIRROR_HTTP_CODES:
                                                    cls = _MirrorContentError if he.code in (401, 403, 404, 410, 416) else _MirrorSwitchError
                                                    raise cls(
                                                        f"下载源返回 HTTP {he.code}，链接可能已失效或无权访问，请重试或换源。"
                                                    ) from he
                                                raise
                                            with resp_cm as resp:
                                                status_code = getattr(resp, "status", None) or resp.getcode()
                                                if status_code == 200 and total > CHUNK_SIZE:
                                                    http200_strikes += 1
                                                    if http200_strikes >= 2 or not done:
                                                        fallback_single_stream.set()
                                                        return
                                                    cancel_ev.wait(1.5)
                                                    continue
                                                if status_code in _MIRROR_HTTP_CODES:
                                                    cls = _MirrorContentError if status_code in (401, 403, 404, 410, 416) else _MirrorSwitchError
                                                    raise cls(
                                                        f"下载源返回 HTTP {status_code}，链接可能已失效或无权访问，请重试或换源。"
                                                    )
                                                _check_response_headers(resp.headers, task.filename)
                                                resp_etag = _norm_etag(resp.headers.get("ETag"))
                                                if resp_etag:
                                                    with wlock:
                                                        if prev_mirror_etag and done and not _mirror_metadata_matches(
                                                            prev_mirror_etag, total, resp_etag, total
                                                        ):
                                                            chunk_etag_ref[0] = resp_etag
                                                            raise _MirrorMetadataMismatchError("镜像 ETag 不一致，重置分段并重新下载。")
                                                        if not chunk_etag_ref[0]:
                                                            chunk_etag_ref[0] = resp_etag
                                                cr = re.fullmatch(
                                                    r"bytes (\d+)-(\d+)/(\d+)",
                                                    resp.headers.get("Content-Range", "").strip(),
                                                    re.I,
                                                )
                                                if status_code != 206 or not cr or tuple(map(int, cr.groups())) != (s, e, total):
                                                    raise _MirrorContentError("分段下载范围与预期不符，请换源后重试。")
                                                while True:
                                                    if cancel_ev.is_set() or fallback_single_stream.is_set() or worker_abort.is_set():
                                                        return
                                                    piece = resp.read(READ_SLICE)
                                                    if not piece:
                                                        break
                                                    if idx == 0 and chunk_got == 0:
                                                        _check_first_bytes(piece, task.filename, total)
                                                    if chunk_got + len(piece) > elen:
                                                        raise ValueError("下载分段超出预期大小。")
                                                    parts.append(piece)
                                                    plen = len(piece)
                                                    chunk_got += plen
                                                    with wlock:
                                                        inflight_by_chunk[idx] = chunk_got
                                                        session_streamed[0] += plen
                                                        _report_progress(False)
                                            buf = b"".join(parts)
                                            if len(buf) != elen:
                                                raise IOError(f"short read {len(buf)} != {elen}")
                                        # Serialize writes inside wlock to prevent Windows [WinError 32] file-sharing lock errors
                                        with wlock:
                                            if cancel_ev.is_set() or worker_abort.is_set():
                                                return
                                            with open(part_path, "r+b") as f:
                                                f.seek(s)
                                                f.write(buf)
                                            inflight_by_chunk.pop(idx, None)
                                            done.add(idx)
                                            completed_bytes[0] = min(total, completed_bytes[0] + elen)
                                            _report_progress(True)
                                            if len(done) % 4 == 0 or len(done) == num_chunks:
                                                state_tmp = f"{state_path}.tmp"
                                                Path(state_tmp).write_text(
                                                    json.dumps({
                                                        "total": total,
                                                        "chunk_size": CHUNK_SIZE,
                                                        "source_id": source_id,
                                                        "etag": chunk_etag_ref[0],
                                                        "done": sorted(done),
                                                    }),
                                                    encoding="utf-8",
                                                )
                                                os.replace(state_tmp, state_path)
                                        return
                                    except (ValueError, AuxiliaryWeightError):
                                        worker_abort.set()
                                        raise
                                    except _MirrorContentError:
                                        with wlock:
                                            prev = inflight_by_chunk.pop(idx, 0)
                                            session_streamed[0] = max(0, session_streamed[0] - prev)
                                            _report_progress(True)
                                        worker_abort.set()
                                        raise
                                    except _MirrorSwitchError:
                                        with wlock:
                                            prev = inflight_by_chunk.pop(idx, 0)
                                            session_streamed[0] = max(0, session_streamed[0] - prev)
                                            _report_progress(True)
                                        if has_next_mirror:
                                            worker_abort.set()
                                            raise
                                        if attempt == chunk_attempts - 1 or worker_abort.is_set():
                                            worker_abort.set()
                                            raise
                                        cancel_ev.wait(min(2 * (attempt + 1), 10))
                                    except Exception:
                                        with wlock:
                                            prev = inflight_by_chunk.pop(idx, 0)
                                            session_streamed[0] = max(0, session_streamed[0] - prev)
                                            _report_progress(True)
                                        if attempt == chunk_attempts - 1 or worker_abort.is_set():
                                            worker_abort.set()
                                            raise
                                        cancel_ev.wait(min(2 * (attempt + 1), 10))

                            mismatch_restart = False
                            ex = ThreadPoolExecutor(max_workers=WORKERS)
                            try:
                                futures = [ex.submit(fetch_chunk, i) for i in pending]
                                for fut in as_completed(futures):
                                    try:
                                        fut.result()
                                    except _MirrorMetadataMismatchError:
                                        worker_abort.set()
                                        mismatch_restart = True
                                        break
                                    except Exception:
                                        worker_abort.set()
                                        raise
                            finally:
                                ex.shutdown(wait=True, cancel_futures=True)
                                if chunk_etag_ref[0]:
                                    active_etag = chunk_etag_ref[0]
                                    stream_state["etag"] = chunk_etag_ref[0]
                                stream_state["total"] = total
                                if mismatch_restart and _chunk_pass == 0:
                                    Path(part_path).unlink(missing_ok=True)
                                    Path(state_path).unlink(missing_ok=True)
                                    with self._lock:
                                        task.downloaded_bytes = 0
                                elif done and has_next_mirror:
                                    state_tmp = f"{state_path}.tmp"
                                    Path(state_tmp).write_text(
                                        json.dumps({
                                            "total": total,
                                            "chunk_size": CHUNK_SIZE,
                                            "source_id": source_id,
                                            "etag": chunk_etag_ref[0],
                                            "done": sorted(done),
                                        }),
                                        encoding="utf-8",
                                    )
                                    os.replace(state_tmp, state_path)
                                if pooled_clients is not None:
                                    for c in pooled_clients:
                                        try:
                                            c.close()
                                        except Exception:
                                            pass

                            if mismatch_restart and _chunk_pass == 0:
                                continue
                            active_total = total
                            if cancel_ev.is_set():
                                return
                            if fallback_single_stream.is_set():
                                # A stream overwrites the sparse file, invalidating every saved range.
                                Path(state_path).unlink(missing_ok=True)
                                stream_state = {"got": 0, "etag": active_etag, "total": total}
                                self._stream(
                                    task,
                                    cancel_ev,
                                    part_path,
                                    _rotate_mirrors=False,
                                    _state=stream_state,
                                    _fast_fail_on_network=has_next_mirror,
                                )
                            break

                    if cancel_ev.is_set():
                        return
                    try:
                        self._verify(task, part_path, cancel_ev)
                    except AuxiliaryWeightError:
                        Path(state_path).unlink(missing_ok=True)
                        raise
                    except ValueError:
                        Path(state_path).unlink(missing_ok=True)
                        raise

                    # Only a verified file may become visible to the model library.
                    with self._lock:
                        if cancel_ev.is_set():
                            return
                    _atomic_replace_with_backoff(part_path, task.dest_path, cancel_ev)
                    if cancel_ev.is_set():
                        return
                    with self._lock:
                        if cancel_ev.is_set():
                            return
                        Path(state_path).unlink(missing_ok=True)
                        task.status = "completed"
                    self._finish(task)
                    return
                except AuxiliaryWeightError:
                    raise
                except Exception as exc:
                    last_err = exc
                    if has_next_mirror and _is_network_or_protocol_error(exc):
                        # Preserve verified offset; next mirror's ETag/total_bytes probe decides keep vs reset
                        if isinstance(exc, _MirrorContentError) and stream_state.get("got", 0) == 0:
                            Path(part_path).unlink(missing_ok=True)
                            Path(state_path).unlink(missing_ok=True)
                        continue
                    if has_next_mirror and "磁盘可用空间不足" not in str(exc):
                        # Reset corrupted state before trying next mirror
                        Path(part_path).unlink(missing_ok=True)
                        Path(state_path).unlink(missing_ok=True)
                        stream_state = {"got": 0, "etag": "", "total": int(task.total_bytes or 0)}
                        continue
                    raise

            if last_err is not None:
                raise last_err
        except Exception as e:
            # Clean zero-byte / orphaned invalid .part files on failure
            try:
                if os.path.isfile(part_path):
                    sz = os.path.getsize(part_path)
                    if sz == 0 or isinstance(e, AuxiliaryWeightError):
                        os.unlink(part_path)
            except OSError:
                pass
            with self._lock:
                if not cancel_ev.is_set() and task.status != "cancelled":
                    task.status = "failed"
                    task.error = str(e)
                    if isinstance(e, AuxiliaryWeightError):
                        task.blocked_reason = str(e)
                    task.speed_bps = 0.0
                    task.eta_seconds = None
                    task.updated_at = time.time()
                    self._persist()

    def _finish(self, task: DownloadTask) -> None:
        with self._lock:
            task.speed_bps = 0.0
            task.eta_seconds = 0.0
            task.updated_at = time.time()
            self._persist()
        if self.on_complete:
            try:
                self.on_complete()
            except Exception:
                pass
