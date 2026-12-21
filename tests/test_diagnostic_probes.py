from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmicvllm import diagnostic_probes as probes


def _metrics(row):
    assert set(row) == {"status", "summary", "detail", "metrics"}
    assert all(isinstance(value, str) for item in row["metrics"] for value in item.values())
    return {item["label"]: item["value"] for item in row["metrics"]}


def test_cancel_before_start_avoids_allocations_and_files(tmp_path):
    stop = threading.Event()
    stop.set()
    for row in (probes.cpu_check(stop), probes.memory_check(stop), probes.disk_check(stop, tmp_path)):
        assert row["status"] == "cancelled"
        assert not _metrics(row)
    assert not list(tmp_path.iterdir())


def test_cpu_checks_actual_arithmetic(monkeypatch):
    row = probes.cpu_check(threading.Event())
    assert row["status"] == "passed"
    assert _metrics(row)["循环次数"] == "2,097,152"
    monkeypatch.setattr(probes.math, "isclose", lambda *a, **kw: False)
    assert probes.cpu_check(threading.Event())["status"] == "failed"


def test_deadline_cannot_report_success(monkeypatch):
    ticks = iter([0.0, 0.0, 0.1, 6.0])
    monkeypatch.setattr(probes, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    row = probes.cpu_check(threading.Event())
    assert row["status"] == "warning"
    assert "超时" in row["summary"]


def test_windows_available_uses_lower_commit_and_physical_limits(monkeypatch):
    def fill(ptr):
        record = ptr._obj
        assert record.length == 64
        record.available = 1_000
        record.commit_available = 350
        record.virtual_available = 20_000
        return 1

    api = SimpleNamespace(GlobalMemoryStatusEx=fill)
    monkeypatch.setattr(probes.ctypes, "windll", SimpleNamespace(kernel32=api), raising=False)
    assert probes._windows_available() == 350
    api.GlobalMemoryStatusEx = lambda ptr: 0
    assert probes._windows_available() == 0


@pytest.mark.parametrize("v2", [True, False])
def test_linux_uses_cgroup_limit_even_when_parent_is_tighter(monkeypatch, tmp_path, v2):
    def mounted(path):
        return tmp_path / path.lstrip("/") if path.startswith("/") else Path(path)

    monkeypatch.setattr(probes, "Path", mounted)
    mounted("/proc/self").mkdir(parents=True)
    mounted("/proc/meminfo").write_text("MemFree: 256 kB\nMemAvailable: 8388608 kB\n")
    mounted("/proc/self/cgroup").write_text(("0::" if v2 else "2:memory:") + "/work/load\n")
    root = mounted("/sys/fs/cgroup")
    if not v2:
        root /= "memory"
    (root / "work/load").mkdir(parents=True)
    bound, used = ("memory.max", "memory.current") if v2 else ("memory.limit_in_bytes", "memory.usage_in_bytes")
    for folder, limit in [(root / "work", 1024), (root / "work/load", 2048)]:
        (folder / bound).write_text(str(limit * probes._MIB))
        (folder / used).write_text(str(800 * probes._MIB))
    if v2:
        (root / "memory.max").write_text("max")
    assert probes._linux_available() == 224 * probes._MIB


@pytest.mark.parametrize("available", [0, 40, 519])
def test_insufficient_memory_does_not_allocate(monkeypatch, available):
    monkeypatch.setattr(probes, "_available_bytes", lambda: available * probes._MIB)
    monkeypatch.setattr(probes, "bytearray", lambda size: pytest.fail("unexpected allocation"), raising=False)
    assert probes.memory_check(threading.Event())["status"] == "skipped"


@pytest.mark.parametrize(("available", "sample"), [(520, "8 MiB"), (16_384, "64 MiB")])
def test_memory_sample_and_patterns(monkeypatch, available, sample):
    monkeypatch.setattr(probes, "_available_bytes", lambda: available * probes._MIB)
    row = probes.memory_check(threading.Event())
    assert row["status"] == "passed"
    assert _metrics(row) == {"抽测范围": sample, "数据模式": "00 / FF / AA / 55"}


def test_memory_corruption_is_detected(monkeypatch):
    buf = bytearray(8 * probes._MIB)
    monkeypatch.setattr(probes, "_available_bytes", lambda: 520 * probes._MIB)
    monkeypatch.setattr(probes, "bytearray", lambda size: buf, raising=False)
    calls = 0

    def after_first_write():
        nonlocal calls
        calls += 1
        if calls == 10:  # initial checkpoint, eight 1 MiB writes, first read
            buf[-1] = 1

    row = probes._memory(after_first_write)
    assert row["status"] == "failed"
    assert _metrics(row)["异常模式"] == "0x00"


def test_allocation_error_sanitized(monkeypatch):
    def fail(size):
        raise MemoryError("private-data")

    monkeypatch.setattr(probes, "_available_bytes", lambda: 2048 * probes._MIB)
    monkeypatch.setattr(probes, "bytearray", fail, raising=False)
    row = probes.memory_check(threading.Event())
    assert row["status"] == "skipped"
    assert "private-data" not in str(row)


def _free(monkeypatch, mib):
    monkeypatch.setattr(probes.shutil, "disk_usage", lambda path: SimpleNamespace(free=mib * probes._MIB))


def test_disk_reads_only_own_file_and_removes_it(monkeypatch, tmp_path):
    sentinel = tmp_path / ".cosmic-check-user.dat"
    sentinel.write_bytes(b"existing-data")
    _free(monkeypatch, 2048)
    sync = probes.os.fsync
    sizes = []

    def flush(fd):
        sizes.append(probes.os.fstat(fd).st_size)
        sync(fd)

    monkeypatch.setattr(probes.os, "fsync", flush)
    row = probes.disk_check(threading.Event(), tmp_path)
    assert row["status"] == "passed" and "缓存" in row["summary"]
    assert _metrics(row)["测试大小"] == "32 MiB"
    assert sizes == [32 * probes._MIB]
    assert str(tmp_path) not in json.dumps(row, ensure_ascii=False)
    assert list(tmp_path.iterdir()) == [sentinel]
    assert sentinel.read_bytes() == b"existing-data"


def test_disk_never_creates_missing_parent_or_writes_without_space(monkeypatch, tmp_path):
    _free(monkeypatch, 543)
    monkeypatch.setattr(probes.tempfile, "TemporaryFile", lambda **kw: pytest.fail("unexpected write"))
    for path in [tmp_path / "new", tmp_path]:
        assert probes.disk_check(threading.Event(), path)["status"] == "skipped"
    assert not list(tmp_path.iterdir())


def test_space_loss_after_first_chunks_stops_and_cleans_up(monkeypatch, tmp_path):
    sizes = iter([2048, 510])
    monkeypatch.setattr(probes.shutil, "disk_usage", lambda path: SimpleNamespace(free=next(sizes) * probes._MIB))
    assert probes.disk_check(threading.Event(), tmp_path)["status"] == "warning"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("case", ["cancel", "error", "timeout", "corrupt"])
def test_mid_check_always_cleans_up(monkeypatch, tmp_path, case):
    stop = threading.Event()
    _free(monkeypatch, 2048)
    monkeypatch.setattr(probes, "_DISK_BLOCKS", 2)
    clock = SimpleNamespace(perf_counter=lambda: 0.0)
    monkeypatch.setattr(probes, "time", clock)

    def flush(fd):
        if case == "cancel":
            stop.set()
        elif case == "timeout":
            clock.perf_counter = lambda: 20
        elif case == "corrupt":
            probes.os.ftruncate(fd, 17)
        elif case == "error":
            raise OSError("private-path")

    monkeypatch.setattr(probes.os, "fsync", flush)
    row = probes.disk_check(stop, tmp_path)
    assert row["status"] == {"cancel": "cancelled", "timeout": "warning"}.get(case, "failed")
    assert "private-path" not in str(row)
    assert not list(tmp_path.iterdir())
