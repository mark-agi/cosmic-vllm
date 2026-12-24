"""Bounded local checks. No subprocesses, privileges, path disclosure or raw devices."""
from __future__ import annotations

import ctypes
import math
import os
import random
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

_MIB = 1024**2
_RESERVE = 512 * _MIB
_DISK_BLOCKS = 32
_PAGE = 4096
_PATTERNS = (0x00, 0xFF, 0xAA, 0x55)
_Checkpoint = Callable[[], None]


def _result(status: str, summary: str, detail: str, **metrics: str) -> dict:
    return {
        "status": status, "summary": summary, "detail": detail,
        "metrics": [{"label": k, "value": v} for k, v in metrics.items()],
    }


class _Stopped(Exception):
    pass


def _run(cancel: threading.Event, seconds: float, probe: Callable[[_Checkpoint], dict]) -> dict:
    deadline = time.perf_counter() + seconds

    def checkpoint() -> None:
        # Cooperative. In particular we must wait for an outstanding filesystem
        # operation to return and close the temporary file before leaving.
        if cancel.is_set() or time.perf_counter() >= deadline:
            raise _Stopped

    try:
        checkpoint()
        return probe(checkpoint)
    except _Stopped:
        if cancel.is_set():
            return _result("cancelled", "已停止检测", "本次未完成全部校验。")
        return _result("warning", "检测超时", "请等系统负载下降后重试。")
    except MemoryError:
        return _result("skipped", "内存余量不足", "请释放一些内存后重试。")


def cpu_check(cancel: threading.Event) -> dict:
    return _run(cancel, 5, _cpu)


def _cpu(checkpoint: _Checkpoint) -> dict:
    count = 2**21
    squares = 0
    reciprocal = 0.0
    started = time.perf_counter()
    for start in range(1, count + 1, 8192):
        checkpoint()
        # Evaluate 16-element exact blocks in Python so real integer + FP ALU
        # verification across all 2^21 terms completes well under the 5s deadline
        # even under heavy parallel test load.
        for i in range(start, start + 8192, 16):
            squares += 16 * i * i + 240 * i + 1240
            reciprocal += 16.0 / (i * (i + 16))
    elapsed = time.perf_counter() - started
    checkpoint()
    # Closed-form references for the sum of squares and a telescoping sum.
    if (squares != count * (count + 1) * (2 * count + 1) // 6
            or not math.isclose(reciprocal, count / (count + 1), rel_tol=1e-10)):
        return _result("failed", "计算结果不一致", "请关闭超频并复测，持续异常时排查处理器及内存。")
    return _result("passed", "整数与浮点运算校验通过",
                   "仅检查单线程短时计算，不覆盖全核负载和长期稳定性。",
                   循环次数=f"{count:,}", 单线程用时=f"{elapsed * 1000:.0f} ms")


def _linux_available() -> int:
    with Path("/proc/meminfo").open(encoding="ascii") as src:
        available = next((int(s.split()[1]) * 1024 for s in src if s.startswith("MemAvailable:")), 0)
    # /proc/meminfo can reflect the entire host in a container. Account for
    # stricter limits at the cgroup root and in our own branch, if present.
    root = Path("/sys/fs/cgroup")
    groups = Path("/proc/self/cgroup").read_text(encoding="utf-8", errors="replace")
    for line in groups.splitlines():
        _, controllers, group = line.split(":", 2)
        if not controllers:
            base = root
            limits, used = ("memory.max", "memory.high"), "memory.current"
        elif "memory" in controllers.split(","):
            base = root / "memory"
            limits, used = ("memory.limit_in_bytes",), "memory.usage_in_bytes"
        else:
            continue
        parts = Path(group.lstrip("/")).parts
        # Some containers report a relative path outside their mount namespace.
        # In that case inspect the exposed root only.
        if ".." in parts:
            parts = ()
        for depth in range(len(parts) + 1):
            folder = base.joinpath(*parts[:depth])
            for name in limits:
                try:
                    bound = (folder / name).read_text().strip()
                except FileNotFoundError:
                    continue
                if bound != "max":
                    available = min(available, int(bound) - int((folder / used).read_text()))
    return max(0, available)


def _windows_available() -> int:
    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
            ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
            ("commit", ctypes.c_uint64), ("commit_available", ctypes.c_uint64),
            ("virtual", ctypes.c_uint64), ("virtual_available", ctypes.c_uint64),
            ("extended", ctypes.c_uint64),
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return 0
    return min(status.available, status.commit_available, status.virtual_available)


def _darwin_available() -> int:
    try:
        import ctypes.util

        libc_path = ctypes.util.find_library("c") or "/usr/lib/libSystem.B.dylib"
        libc = ctypes.CDLL(libc_path)

        class _VMStats64(ctypes.Structure):
            _fields_ = [
                ("free_count", ctypes.c_uint32),
                ("active_count", ctypes.c_uint32),
                ("inactive_count", ctypes.c_uint32),
                ("wire_count", ctypes.c_uint32),
                ("zero_fill_count", ctypes.c_uint64),
                ("reactivations", ctypes.c_uint64),
                ("pageins", ctypes.c_uint64),
                ("pageouts", ctypes.c_uint64),
                ("faults", ctypes.c_uint64),
                ("cow_faults", ctypes.c_uint64),
                ("lookups", ctypes.c_uint64),
                ("hits", ctypes.c_uint64),
                ("purges", ctypes.c_uint64),
                ("purgeable_count", ctypes.c_uint32),
                ("speculative_count", ctypes.c_uint32),
                ("decompressions", ctypes.c_uint64),
                ("compressions", ctypes.c_uint64),
                ("swapins", ctypes.c_uint64),
                ("swapouts", ctypes.c_uint64),
                ("compressor_page_count", ctypes.c_uint32),
                ("throttled_count", ctypes.c_uint32),
                ("external_page_count", ctypes.c_uint32),
                ("internal_page_count", ctypes.c_uint32),
                ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
            ]

        host = libc.mach_host_self()
        pagesize = ctypes.c_size_t(0)
        if libc.host_page_size(host, ctypes.byref(pagesize)) != 0 or pagesize.value <= 0:
            return 0
        vm = _VMStats64()
        count = ctypes.c_uint32(38)  # HOST_VM_INFO64_COUNT
        if libc.host_statistics64(host, 4, ctypes.byref(vm), ctypes.byref(count)) != 0:
            return 0
        pages = int(vm.free_count) + int(vm.inactive_count) + int(vm.speculative_count) + int(vm.purgeable_count)
        return max(0, pages * int(pagesize.value))
    except Exception:
        return 0


def _available_bytes() -> int:
    if sys.platform == "win32":
        return _windows_available()
    if sys.platform == "linux":
        return _linux_available()
    if sys.platform == "darwin":
        return _darwin_available()
    return 0


def memory_check(cancel: threading.Event) -> dict:
    return _run(cancel, 8, _memory)


def _memory(checkpoint: _Checkpoint) -> dict:
    try:
        available = _available_bytes()
    except (OSError, ValueError, IndexError, AttributeError):
        available = 0
    if available <= 0:
        return _result("skipped", "未确认可用内存", "无法读取当前可用内存，已跳过分配。")
    # Avoid consuming the last 512 MiB, more than 1/16 of available memory,
    # or more than 64 MiB of addressable test space.
    size_mib = min(64, available // (16 * _MIB), (available - _RESERVE) // _MIB)
    if size_mib < 8:
        return _result("skipped", "可用内存偏低", "请在可用内存超过 520 MiB 后重试。",
                       可用内存=f"{available // _MIB} MiB")
    checkpoint()
    region = memoryview(bytearray(size_mib * _MIB))
    for pattern in _PATTERNS:
        block = bytes([pattern]) * _MIB
        for start in range(0, len(region), _MIB):
            checkpoint()
            region[start:start + _MIB] = block
        # Finish the entire write before reading back. Reading the same cache
        # line immediately after each write would miss some memory faults.
        for start in range(0, len(region), _MIB):
            checkpoint()
            if region[start:start + _MIB].tobytes() != block:
                return _result("failed", "内存读回数据不一致", "请复测并运行系统内存诊断。",
                               异常模式=f"0x{pattern:02X}", 抽测范围=f"{size_mib} MiB")
    checkpoint()
    return _result("passed", "四种数据模式读写一致",
                   "只抽测当前进程申请的内存，无法覆盖所有内存条和物理地址。",
                   抽测范围=f"{size_mib} MiB", 数据模式="00 / FF / AA / 55")


def disk_check(cancel: threading.Event, directory: Path) -> dict:
    return _run(cancel, 15, lambda checkpoint: _disk(checkpoint, directory))


def _disk(checkpoint: _Checkpoint, directory: Path) -> dict:
    try:
        if not directory.is_dir():
            return _result("skipped", "测试目录不可用", "请检查存储位置是否已连接。")
        free = shutil.disk_usage(directory).free
        if free < _RESERVE + _DISK_BLOCKS * _MIB:
            return _result("skipped", "可用空间偏低", "写入临时文件后至少需保留 512 MiB。",
                           剩余空间=f"{free // _MIB} MiB")
        checkpoint()
        # TemporaryFile is anonymous/unlinked on Linux and delete-on-close
        # on Windows. Never open an existing path or accept a filename.
        with tempfile.TemporaryFile(dir=directory, prefix=".cosmic-check-", buffering=0) as stream:
            written = read = 0.0
            for i in range(_DISK_BLOCKS):
                checkpoint()
                if i and i % 4 == 0 and shutil.disk_usage(directory).free < _RESERVE + (_DISK_BLOCKS - i) * _MIB:
                    return _result("warning", "检测中剩余空间不足", "请释放磁盘空间后重试。")
                # Different deterministic blocks detect offset mistakes and
                # avoid measuring just sparse-file or compression optimizations.
                data = random.Random(i).randbytes(_MIB)
                started = time.perf_counter()
                if stream.write(data) != len(data):
                    return _result("failed", "临时文件写入不完整", "请检查文件系统和剩余空间。")
                written += time.perf_counter() - started
            checkpoint()
            started = time.perf_counter()
            stream.flush()
            os.fsync(stream.fileno())
            written += time.perf_counter() - started
            checkpoint()
            stream.seek(0)
            for i in range(_DISK_BLOCKS):
                checkpoint()
                started = time.perf_counter()
                actual = stream.read(_MIB)
                read += time.perf_counter() - started
                if actual != random.Random(i).randbytes(_MIB):
                    return _result("failed", "磁盘读回数据不一致", "请检查存储设备和文件系统。")
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        return _result("skipped", "无法访问测试目录", "请检查存储位置及当前用户的读写权限。")
    except OSError:
        return _result("failed", "临时文件读写未完成", "请检查空间、权限及存储设备连接。")
    checkpoint()

    def speed(seconds: float) -> str:
        return f"{_DISK_BLOCKS / seconds:,.1f} MiB/s" if seconds > 0 else "—"

    return _result("passed", "临时文件读写一致，读取受系统缓存影响",
                   "顺序写入包含同步落盘请求。读回可能命中缓存，速度仅供参考，未扫描整个磁盘。",
                   测试大小=f"{_DISK_BLOCKS} MiB", 顺序写入=speed(written), 缓存读回=speed(read))
