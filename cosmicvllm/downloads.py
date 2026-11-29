from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) CosmicVLLM/2.2.0"
CHUNK_SIZE = 16 * 1024 * 1024  # 16 MiB
WORKERS = 6


@dataclass
class DownloadTask:
    id: str
    source: str
    repo_id: str
    filename: str
    url: str
    dest_path: str
    expected_sha256: str = ""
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
        d["progress_pct"] = round(100.0 * self.downloaded_bytes / self.total_bytes, 2) if self.total_bytes > 0 else 0.0
        return d


class DownloadManager:
    def __init__(self, data_dir: Path, on_complete=None):
        self.data_dir = data_dir
        self.state_file = data_dir / "downloads.json"
        self.on_complete = on_complete
        self._lock = threading.Lock()
        self._tasks: dict[str, DownloadTask] = {}
        self._cancel_flags: dict[str, threading.Event] = {}
        self._load()

    def _load(self) -> None:
        if self.state_file.is_file():
            try:
                raw = json.loads(self.state_file.read_text(encoding="utf-8"))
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

    def start(self, source: str, repo_id: str, filename: str, url: str, dest_dir: str,
              total_bytes: int = 0, expected_sha256: str = "") -> dict[str, Any]:
        safe_repo = repo_id.replace("/", os.sep).replace("\\", os.sep).strip(os.sep)
        safe_name = filename.replace("/", os.sep).replace("\\", os.sep).lstrip(os.sep)
        dest_path = os.path.join(dest_dir, safe_repo.split(os.sep)[-1], os.path.basename(safe_name))
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)

        now = time.time()
        task = DownloadTask(
            id=uuid.uuid4().hex[:12],
            source=source,
            repo_id=repo_id,
            filename=os.path.basename(safe_name),
            url=url,
            dest_path=dest_path,
            expected_sha256=expected_sha256 or "",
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
                task.updated_at = time.time()
                self._persist()

            # Probe content length if missing (HEAD with Range 0-0 fallback)
            if task.total_bytes <= 0:
                try:
                    req = urllib.request.Request(task.url, method="HEAD", headers={"User-Agent": USER_AGENT})
                    with urllib.request.urlopen(req, timeout=20) as r:
                        cl = r.headers.get("Content-Length")
                        if cl:
                            task.total_bytes = int(cl)
                except Exception:
                    pass
            if task.total_bytes <= 0:
                try:
                    req = urllib.request.Request(
                        task.url,
                        headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"},
                    )
                    with urllib.request.urlopen(req, timeout=20) as r:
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

            # Small file or unknown total -> single stream
            if total <= CHUNK_SIZE:
                req = urllib.request.Request(task.url, headers={"User-Agent": USER_AGENT})
                t0 = time.time()
                got = 0
                with urllib.request.urlopen(req, timeout=60) as resp, open(part_path, "wb") as f:
                    while True:
                        if cancel_ev.is_set():
                            return
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        got += len(chunk)
                        dt = max(time.time() - t0, 0.1)
                        with self._lock:
                            task.downloaded_bytes = got
                            if total <= 0:
                                task.total_bytes = got
                            task.speed_bps = got / dt
                            task.eta_seconds = (task.total_bytes - got) / task.speed_bps if task.speed_bps > 0 and task.total_bytes > got else 0.0
                            task.updated_at = time.time()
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
                session_bytes = [0]
                initial_done = sum(min(CHUNK_SIZE, max(0, total - i * CHUNK_SIZE)) for i in done)
                done_bytes = [min(total, initial_done)]
                wlock = threading.Lock()

                def fetch_chunk(idx: int) -> None:
                    if cancel_ev.is_set():
                        return
                    s = idx * CHUNK_SIZE
                    e = min(total - 1, s + CHUNK_SIZE - 1)
                    elen = e - s + 1
                    for attempt in range(6):
                        if cancel_ev.is_set():
                            return
                        try:
                            req = urllib.request.Request(
                                task.url,
                                headers={"User-Agent": USER_AGENT, "Range": f"bytes={s}-{e}"},
                            )
                            with urllib.request.urlopen(req, timeout=60) as resp:
                                buf = resp.read()
                            if len(buf) != elen:
                                raise IOError(f"short read {len(buf)} != {elen}")
                            with open(part_path, "r+b") as f:
                                f.seek(s)
                                f.write(buf)
                            with wlock:
                                done.add(idx)
                                session_bytes[0] += elen
                                done_bytes[0] = min(total, done_bytes[0] + elen)
                                dt = max(time.time() - t0, 0.1)
                                spd = session_bytes[0] / dt
                                eta = (total - done_bytes[0]) / spd if spd > 0 else None
                                with self._lock:
                                    task.downloaded_bytes = done_bytes[0]
                                    task.speed_bps = spd
                                    task.eta_seconds = round(eta, 1) if eta is not None else None
                                    task.updated_at = time.time()
                                if len(done) % 4 == 0 or len(done) == num_chunks:
                                    Path(state_path).write_text(
                                        json.dumps({"total": total, "chunk_size": CHUNK_SIZE, "done": sorted(done)}),
                                        encoding="utf-8",
                                    )
                            return
                        except Exception:
                            if attempt == 5:
                                raise
                            time.sleep(min(2 * (attempt + 1), 8))

                with ThreadPoolExecutor(max_workers=WORKERS) as ex:
                    list(ex.map(fetch_chunk, pending))

                if cancel_ev.is_set():
                    return
                os.replace(part_path, task.dest_path)
                if os.path.exists(state_path):
                    os.remove(state_path)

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
