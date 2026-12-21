"""Small local-only jobs. No user paths, commands, uploads or persistent reports."""
from __future__ import annotations

import copy
import os
from pathlib import Path
import platform
import re
import threading
import time
import uuid

from .board_health import read_health
from .config import default_runtimes_dir
from .diagnostic_probes import cpu_check, memory_check, disk_check

STEPS = {
    "all": ("cpu", "memory", "health", "disk", "board"),
    "gpu_burn": ("gpu_burn",), "dcgm": ("dcgm",),
    "cpu": ("cpu",), "memory": ("memory",), "disk": ("health", "disk"), "board": ("board",),
}
ACTIVE = {"running", "stopping"}


def _local_directory(path: Path) -> bool:
    """Skip UNC, mapped shares, non-disk mounts and unknown filesystem types."""
    try:
        if not path.is_absolute() or str(path).startswith(("//", "\\\\")):
            return False
        if os.name == "nt":
            import ctypes
            drive_type = ctypes.windll.kernel32.GetDriveTypeW
            drive_type.argtypes = [ctypes.c_wchar_p]
            if drive_type(path.anchor) not in (2, 3):
                return False
            real = path.resolve(strict=True)
            return not real.anchor.startswith("\\\\") and drive_type(real.anchor) in (2, 3)
        real = path.resolve(strict=True)
        best, kind = -1, ""
        with open("/proc/self/mountinfo", encoding="utf8", errors="replace") as mounts:
            for row in mounts:
                left, _, right = row.partition(" - ")
                mount = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), left.split()[4]))
                if len(mount.parts) >= best and real.is_relative_to(mount):
                    best, kind = len(mount.parts), right.split()[0]
        return kind in {"ext2", "ext3", "ext4", "btrfs", "xfs", "zfs", "f2fs", "exfat", "vfat", "ntfs", "ntfs3", "bcachefs"}
    except (IndexError, OSError, RuntimeError, ValueError):
        return False


def _skipped(summary: str, detail: str = "") -> dict:
    return {"status": "skipped", "summary": summary, "detail": detail, "metrics": []}


def _storage(cancel: threading.Event, directory: Path) -> dict:
    if not _local_directory(directory):
        return _skipped("未确认本地磁盘", "请选择已连接的本地目录。网络盘、内存盘和无法识别的文件系统会跳过写入。")
    return disk_check(cancel, directory)


class HardwareDiagnostics:
    """One active job per local host process. Keep just the latest result in RAM."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._closed = False
        self._owner = None
        self._job = {"state": "idle"}

    def snapshot(self, owner) -> dict:
        with self._lock:
            if owner != self._owner:
                return {"state": "idle"}
            return copy.deepcopy(self._job)

    def stop(self, owner, job_id: str) -> dict | None:
        with self._lock:
            if owner != self._owner or self._job.get("id") != job_id:
                return None
            if self._job["state"] in ACTIVE:
                self._job["state"] = "stopping"
                self._cancel.set()
            return copy.deepcopy(self._job)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._cancel.set()

    def start(self, owner, scope: str, volume: str, directory: Path, *,
              gpu_uuid: str = "", gpu_index: int | None = None) -> dict | None:
        if scope in {"gpu_burn", "dcgm"} and (platform.system() != "Linux" or not gpu_uuid):
            raise NotImplementedError
        if platform.system() not in {"Windows", "Linux"}:
            raise NotImplementedError
        steps = STEPS[scope]
        with self._lock:
            if self._closed:
                raise RuntimeError("service closing")
            if self._job["state"] in ACTIVE:
                return None
            self._owner = owner
            self._cancel = threading.Event()
            self._job = {
                "state": "running", "id": uuid.uuid4().hex, "scope": scope, "volume": volume,
                "started_at": int(time.time()), "elapsed_ms": 0, "current": steps[0],
                "steps": list(steps), "results": [],
            }
            if gpu_uuid:
                self._job["gpu_index"] = gpu_index
            try:
                threading.Thread(target=self._run, args=(steps, directory, gpu_uuid), daemon=not gpu_uuid,
                                 name="factory-hardware-check").start()
            except RuntimeError:
                self._job = {"state": "idle"}
                raise
            return copy.deepcopy(self._job)

    def _run(self, steps: tuple[str, ...], directory: Path, gpu_uuid: str) -> None:
        begin = time.monotonic()
        health = None
        completed = False
        try:
            for key in steps:
                with self._lock:
                    if self._cancel.is_set():
                        break
                    self._job["current"] = key
                started = time.monotonic()
                try:
                    if key in {"gpu_burn", "dcgm"}:
                        from .gpu_checks import run_check
                        result = run_check(key, self._cancel, default_runtimes_dir(), gpu_uuid)
                    elif key == "cpu":
                        result = cpu_check(self._cancel)
                    elif key == "memory":
                        result = memory_check(self._cancel)
                    elif key == "disk":
                        if health is not None and health["disk"]["status"] in {"failed", "warning"}:
                            result = _skipped("系统有磁盘告警", "已跳过写入，请先备份重要文件并检查磁盘。")
                        else:
                            result = _storage(self._cancel, directory)
                    else:
                        if health is None:
                            health = read_health()
                        result = health["disk" if key == "health" else "board"]
                except Exception:
                    # Exceptions can contain account names, directories or raw hardware data.
                    result = _skipped("检测中断", "本项未能取得有效结果，请稍后单独重测。")
                with self._lock:
                    if result["status"] == "cancelled":
                        self._cancel.set()
                        break
                    self._job["results"].append({**result, "key": key,
                                                 "elapsed_ms": round((time.monotonic() - started) * 1000)})
                    self._job["elapsed_ms"] = round((time.monotonic() - begin) * 1000)
            completed = len(self._job["results"]) == len(steps)
        finally:
            with self._lock:
                self._job.update(current=None, elapsed_ms=round((time.monotonic() - begin) * 1000),
                                 state="cancelled" if self._cancel.is_set() else "completed" if completed else "error")
