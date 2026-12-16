from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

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
    if direct_first:
        try:
            return _DIRECT_OPENER.open(req, timeout=timeout)
        except Exception as direct_err:
            try:
                return _SYS_OPENER.open(req, timeout=timeout)
            except Exception:
                raise direct_err
    try:
        return _SYS_OPENER.open(req, timeout=timeout)
    except Exception as sys_err:
        # If system proxy died (e.g., VPN just closed), retry direct automatically!
        try:
            return _DIRECT_OPENER.open(req, timeout=timeout)
        except Exception:
            raise sys_err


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
        try:
            with self._lock:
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

            # Small file or unknown total -> resumable single stream with live 256 KiB ticks
            if total <= CHUNK_SIZE:
                last_err: Exception | None = None
                for attempt in range(5):
                    if cancel_ev.is_set():
                        return
                    try:
                        req = urllib.request.Request(task.url, headers={"User-Agent": USER_AGENT})
                        t0 = time.time()
                        got = 0
                        last_ui = 0.0
                        with open_url_resilient(req, timeout=25) as resp, open(part_path, "wb") as f:
                            while True:
                                if cancel_ev.is_set():
                                    return
                                chunk = resp.read(READ_SLICE)
                                if not chunk:
                                    break
                                f.write(chunk)
                                got += len(chunk)
                                now = time.time()
                                if now - last_ui >= 0.25 or got == total:
                                    last_ui = now
                                    dt = max(now - t0, 0.1)
                                    with self._lock:
                                        task.downloaded_bytes = got
                                        if total <= 0:
                                            task.total_bytes = got
                                        task.speed_bps = got / dt
                                        task.eta_seconds = (
                                            (task.total_bytes - got) / task.speed_bps
                                            if task.speed_bps > 0 and task.total_bytes > got
                                            else 0.0
                                        )
                                        task.updated_at = now
                        last_err = None
                        break
                    except Exception as e:
                        last_err = e
                        time.sleep(min(2 * (attempt + 1), 6))
                if last_err is not None:
                    raise last_err
                os.replace(part_path, task.dest_path)
            else:
                num_chunks = (total + CHUNK_SIZE - 1) // CHUNK_SIZE
                done: set[int] = set()
                if os.path.exists(state_path) and os.path.exists(part_path) and os.path.getsize(part_path) == total:
                    try:
                        st = json.loads(Path(state_path).read_text(encoding="utf-8"))
                        if st.get("total") == total and st.get("chunk_size") == CHUNK_SIZE:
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

                def _safe_replace(src: str, dst: str) -> None:
                    last_exc: Exception | None = None
                    for i in range(6):
                        try:
                            os.replace(src, dst)
                            return
                        except PermissionError as exc:
                            last_exc = exc
                            time.sleep(0.35 * (i + 1))
                    if last_exc is not None:
                        raise last_exc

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
                                headers={"User-Agent": USER_AGENT, "Range": f"bytes={s}-{e}"},
                            )
                            with open_url_resilient(req, timeout=25) as resp:
                                status_code = getattr(resp, "status", None) or resp.getcode()
                                # If upstream CDN ignored Range and returned full HTTP 200, abort chunked mode cleanly!
                                if status_code == 200 and total > CHUNK_SIZE:
                                    fallback_single_stream.set()
                                    return
                                while True:
                                    if cancel_ev.is_set() or fallback_single_stream.is_set():
                                        return
                                    piece = resp.read(READ_SLICE)
                                    if not piece:
                                        break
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
                                        json.dumps({"total": total, "chunk_size": CHUNK_SIZE, "done": sorted(done)}),
                                        encoding="utf-8",
                                    )
                            return
                        except Exception:
                            with wlock:
                                prev = inflight_by_chunk.pop(idx, 0)
                                session_streamed[0] = max(0, session_streamed[0] - prev)
                                _report_progress(True)
                            if attempt == 5:
                                raise
                            time.sleep(min(2 * (attempt + 1), 6))

                with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                    list(ex.map(fetch_chunk, pending))

                if cancel_ev.is_set():
                    return
                if fallback_single_stream.is_set():
                    # Server ignored Range: download cleanly via single resumable stream without OOM
                    req_s = urllib.request.Request(task.url, headers={"User-Agent": USER_AGENT})
                    got_s = 0
                    t0_s = time.time()
                    last_ui_s = 0.0
                    with open_url_resilient(req_s, timeout=30) as resp, open(part_path, "wb") as f:
                        while True:
                            if cancel_ev.is_set():
                                return
                            piece = resp.read(READ_SLICE)
                            if not piece:
                                break
                            f.write(piece)
                            got_s += len(piece)
                            now_s = time.time()
                            if now_s - last_ui_s >= 0.25 or got_s == total:
                                last_ui_s = now_s
                                spd_s = got_s / max(now_s - t0_s, 0.1)
                                with self._lock:
                                    task.downloaded_bytes = got_s
                                    task.total_bytes = max(total, got_s)
                                    task.speed_bps = spd_s
                                    task.eta_seconds = round((task.total_bytes - got_s) / spd_s, 1) if spd_s > 0 else None
                                    task.updated_at = now_s
                _safe_replace(part_path, task.dest_path)
                if os.path.exists(state_path):
                    try:
                        os.remove(state_path)
                    except OSError:
                        pass

            if task.expected_sha256:
                with self._lock:
                    task.status = "verifying"
                    task.speed_bps = 0.0
                    task.eta_seconds = None
                    task.updated_at = time.time()
                    self._persist()
                h = hashlib.sha256()
                with open(task.dest_path, "rb") as f:
                    while True:
                        if cancel_ev.is_set():
                            return
                        b = f.read(16 * 1024 * 1024)
                        if not b:
                            break
                        h.update(b)
                if h.hexdigest().lower() != task.expected_sha256.lower():
                    raise ValueError("SHA-256 checksum mismatch")

            with self._lock:
                task.status = "completed"
                task.downloaded_bytes = task.total_bytes or os.path.getsize(task.dest_path)
                task.speed_bps = 0.0
                task.eta_seconds = 0.0
                task.updated_at = time.time()
                self._persist()
            if self.on_complete:
                try:
                    self.on_complete()
                except Exception:
                    pass
        except Exception as e:
            with self._lock:
                if task.status != "cancelled":
                    task.status = "failed"
                    task.error = str(e)
                    task.speed_bps = 0.0
                    task.eta_seconds = None
                    task.updated_at = time.time()
                    self._persist()
