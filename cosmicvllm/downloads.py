from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from .gguf import AUXILIARY_MESSAGE, DFLASH_MESSAGE, has_dflash_header, has_dflash_prefix, is_gguf_sidecar

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) CosmicVLLM/3.1.0"
CHUNK_SIZE = 16 * 1024 * 1024  # 16 MiB per range slice
READ_SLICE = 256 * 1024        # 256 KiB live-progress read slices (never stuck at 0 KB!)
WORKERS = 6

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


class AuxiliaryWeightError(ValueError):
    """An auxiliary GGUF cannot be installed as standalone model weights."""


def _auxiliary_source(filename: str, url: str) -> str:
    # A rename can hide the original file's role. Inspect the decoded URL path
    # too, but allow the shared ISTA N-gram payload under its local 2/2 alias.
    try:
        remote = urllib.parse.unquote(urllib.parse.urlsplit(url).path)
    except ValueError:
        remote = ""
    if is_gguf_sidecar(filename):
        return DFLASH_MESSAGE if "dflash" in filename.lower() else AUXILIARY_MESSAGE
    if is_gguf_sidecar(remote) and "dflash" in remote.lower():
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
            self.blocked_reason = _auxiliary_source(self.filename, self.url)
        if not self.blocked_reason:
            # Recheck historical and paused tasks without touching their files.
            path = self.dest_path if self.status == "completed" else self.dest_path + ".part"
            if has_dflash_header(path, fresh=True):
                self.blocked_reason = DFLASH_MESSAGE
        return self.blocked_reason

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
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
        self._load()

    def _load(self) -> None:
        if self.state_file.exists():
            try:
                raw = json.loads(self.state_file.read_text(encoding="utf-8-sig"))
                for item in raw:
                    valid = {k: v for k, v in item.items() if k in DownloadTask.__dataclass_fields__}
                    t = DownloadTask(**valid)
                    if t.status in ("queued", "downloading", "verifying"):
                        t.status = "paused"
                    t.check_auxiliary()
                    self._tasks[t.id] = t
            except Exception:
                pass

    def _persist(self) -> None:
        items = [asdict(t) for t in self._tasks.values()]
        self.state_file.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")

    def list_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            tasks = sorted(self._tasks.values(), key=lambda t: t.created_at, reverse=True)
            return [t.to_dict() for t in tasks]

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
    ) -> dict[str, Any]:
        safe_repo = repo_id.replace("/", os.sep).replace("\\", os.sep).strip(os.sep)
        safe_name = filename.replace("/", os.sep).replace("\\", os.sep).lstrip(os.sep)
        reason = _auxiliary_source(filename, url)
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
            self._transfer(task, cancel_ev)

    def _stream(self, task: DownloadTask, cancel_ev: threading.Event, part_path: str) -> None:
        req = urllib.request.Request(task.url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
        got = 0
        start = time.monotonic()
        last_ui = 0.0
        with open_url_resilient(req, timeout=30) as resp:
            if resp.getcode() not in (200, None) or resp.headers.get("Content-Range"):
                raise ValueError("下载源未返回完整文件，请换源后重试。")
            length = resp.headers.get("Content-Length", "")
            if length.isdigit():
                if task.total_bytes > 0 and int(length) != task.total_bytes:
                    raise ValueError(f"文件大小不符，预期 {task.total_bytes} 字节，下载源返回 {length} 字节。")
                task.total_bytes = int(length)
            if task.filename.lower().endswith(".gguf") and not (task.total_bytes > 0 or task.expected_sha256):
                raise ValueError("下载源没有提供 GGUF 大小或校验信息，请更换下载源。")
            with open(part_path, "wb") as f:
                while not cancel_ev.is_set():
                    chunk = resp.read(READ_SLICE)
                    if not chunk:
                        break
                    if got == 0 and has_dflash_prefix(chunk):
                        raise AuxiliaryWeightError(DFLASH_MESSAGE)
                    got += len(chunk)
                    if task.total_bytes > 0 and got > task.total_bytes:
                        raise ValueError("下载数据超出预期大小，请换源后重试。")
                    f.write(chunk)
                    now = time.monotonic()
                    if now - last_ui >= 0.25 or got == task.total_bytes:
                        last_ui = now
                        with self._lock:
                            task.downloaded_bytes = got
                            task.speed_bps = got / max(now - start, 0.1)
                            task.eta_seconds = ((task.total_bytes - got) / task.speed_bps
                                                if task.total_bytes > 0 else None)
                            task.updated_at = time.time()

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
            header = f.read(24)
            if task.filename.lower().endswith(".gguf") or header.startswith(b"GGUF"):
                if len(header) != 24 or header[:4] != b"GGUF" or int.from_bytes(header[4:8], "little") not in (2, 3):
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

    def _transfer(self, task: DownloadTask, cancel_ev: threading.Event) -> None:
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

            # Probe content length if missing (HEAD with Range 0-0 fallback, proxy-resilient)
            if task.total_bytes <= 0:
                try:
                    req = urllib.request.Request(task.url, method="HEAD", headers={"User-Agent": USER_AGENT})
                    with open_url_resilient(req, timeout=18) as r:
                        cl = r.headers.get("Content-Length")
                        if cl and cl.isdigit():
                            task.total_bytes = int(cl)
                except Exception:
                    pass
            if task.total_bytes <= 0:
                try:
                    req = urllib.request.Request(
                        task.url,
                        headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"},
                    )
                    with open_url_resilient(req, timeout=18) as r:
                        cr = r.headers.get("Content-Range") or ""
                        if "/" in cr:
                            tot_part = cr.rsplit("/", 1)[-1].strip()
                            if tot_part.isdigit():
                                task.total_bytes = int(tot_part)
                except Exception:
                    pass

            total = task.total_bytes
            part_path = task.dest_path + ".part"
            state_path = task.dest_path + ".state.json"

            # A missing second shard must not force another 20 GiB transfer.
            # Only reuse existing bytes against a trusted upstream digest.
            if (task.expected_sha256 and total > 0 and os.path.isfile(task.dest_path)
                    and not os.path.exists(state_path) and os.path.getsize(task.dest_path) == total):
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

            if total <= CHUNK_SIZE:
                for attempt in range(5):
                    if cancel_ev.is_set():
                        return
                    try:
                        self._stream(task, cancel_ev, part_path)
                        break
                    except ValueError:
                        raise
                    except Exception:
                        if attempt == 4:
                            raise
                        cancel_ev.wait(min(2 * (attempt + 1), 6))
            else:
                num_chunks = (total + CHUNK_SIZE - 1) // CHUNK_SIZE
                done: set[int] = set()
                source_id = hashlib.sha256(task.url.encode("utf-8")).hexdigest()
                if os.path.exists(state_path) and os.path.exists(part_path) and os.path.getsize(part_path) == total:
                    try:
                        st = json.loads(Path(state_path).read_text(encoding="utf-8"))
                        # Without an independent checksum, never mix saved ranges across URLs.
                        if (st.get("total") == total and st.get("chunk_size") == CHUNK_SIZE
                                and (task.expected_sha256 or st.get("source_id") == source_id)):
                            done = {int(i) for i in st.get("done", []) if 0 <= int(i) < num_chunks}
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

                def fetch_chunk(idx: int) -> None:
                    if cancel_ev.is_set() or fallback_single_stream.is_set():
                        return
                    s = idx * CHUNK_SIZE
                    e = min(total - 1, s + CHUNK_SIZE - 1)
                    elen = e - s + 1
                    for attempt in range(6):
                        if cancel_ev.is_set() or fallback_single_stream.is_set():
                            return
                        parts: list[bytes] = []
                        chunk_got = 0
                        try:
                            req = urllib.request.Request(
                                task.url,
                                headers={"User-Agent": USER_AGENT, "Range": f"bytes={s}-{e}", "Accept-Encoding": "identity"},
                            )
                            with open_url_resilient(req, timeout=25) as resp:
                                status_code = getattr(resp, "status", None) or resp.getcode()
                                # If upstream CDN ignored Range and returned full HTTP 200, abort chunked mode cleanly!
                                if status_code == 200 and total > CHUNK_SIZE:
                                    fallback_single_stream.set()
                                    return
                                cr = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", resp.headers.get("Content-Range", "").strip(), re.I)
                                if status_code != 206 or not cr or tuple(map(int, cr.groups())) != (s, e, total):
                                    raise ValueError("分段下载范围与预期不符，请换源后重试。")
                                while True:
                                    if cancel_ev.is_set() or fallback_single_stream.is_set():
                                        return
                                    piece = resp.read(READ_SLICE)
                                    if not piece:
                                        break
                                    if idx == 0 and chunk_got == 0 and has_dflash_prefix(piece):
                                        # Stop the other range workers before queuing more transfers.
                                        fallback_single_stream.set()
                                        raise AuxiliaryWeightError(DFLASH_MESSAGE)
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
                                with open(part_path, "r+b") as f:
                                    f.seek(s)
                                    f.write(buf)
                                inflight_by_chunk.pop(idx, None)
                                done.add(idx)
                                completed_bytes[0] = min(total, completed_bytes[0] + elen)
                                _report_progress(True)
                                if len(done) % 4 == 0 or len(done) == num_chunks:
                                    Path(state_path).write_text(
                                        json.dumps({"total": total, "chunk_size": CHUNK_SIZE,
                                                    "source_id": source_id, "done": sorted(done)}),
                                        encoding="utf-8",
                                    )
                            return
                        except ValueError:
                            raise
                        except Exception:
                            with wlock:
                                prev = inflight_by_chunk.pop(idx, 0)
                                session_streamed[0] = max(0, session_streamed[0] - prev)
                                _report_progress(True)
                            if attempt == 5:
                                raise
                            cancel_ev.wait(min(2 * (attempt + 1), 6))

                with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                    list(ex.map(fetch_chunk, pending))

                if cancel_ev.is_set():
                    return
                if fallback_single_stream.is_set():
                    # A stream overwrites the sparse file, invalidating every saved range.
                    Path(state_path).unlink(missing_ok=True)
                    self._stream(task, cancel_ev, part_path)

            if cancel_ev.is_set():
                return
            try:
                self._verify(task, part_path, cancel_ev)
            except ValueError:
                Path(state_path).unlink(missing_ok=True)
                raise

            # Only a verified file may become visible to the model library.
            for attempt in range(6):
                try:
                    with self._lock:
                        if cancel_ev.is_set():
                            return
                        Path(state_path).unlink(missing_ok=True)
                        os.replace(part_path, task.dest_path)
                        task.status = "completed"
                    break
                except PermissionError:
                    if attempt == 5:
                        raise
                    cancel_ev.wait(0.35 * (attempt + 1))
            self._finish(task)
        except Exception as e:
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
