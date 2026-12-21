"""Ordinary-user, read-only motherboard and disk checks with synthetic sources."""

import json
import subprocess
import threading

import pytest

from cosmicvllm import board_health as health


def metrics(row):
    assert set(row) == {"summary", "detail", "status", "metrics"}
    assert all(isinstance(v, str) and 0 < len(v) <= 64 for m in row["metrics"] for v in m.values())
    return {m["label"]: m["value"] for m in row["metrics"]}


def test_windows_single_local_cim_snapshot(monkeypatch):
    monkeypatch.setattr(health.platform, "system", lambda: "Windows")
    calls = []

    def run(argv, **kw):
        calls.append((argv, kw))
        payload = {
            "boards": [{"Manufacturer": "厂商", "Product": "XYZ  \n \t-01",
                        "Status": "OK", "SerialNumber": "unused-value"}],
            "bios": "1.30", "disks": [0, 0], "extra": "unused-value",
        }
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(payload, ensure_ascii=False).encode("utf-8-sig"))

    monkeypatch.setattr(health.subprocess, "run", run)
    rows = health.read_health()
    assert len(calls) == 1
    argv, options = calls[0]
    assert argv[0].endswith("powershell.exe")
    assert "-NonInteractive" in argv and "-NoProfile" in argv
    script = argv[-1].lower()
    assert "msft_physicaldisk" in script and "win32_baseboard" in script
    assert not any(field in script for field in ("serialnumber", "uniqueid", "select *", "-computername",
                                                    "get-physicaldisk", "runas", "set-ciminstance"))
    assert options["timeout"] < 6 and not options.get("shell")
    assert options["stdin"] == options["stderr"] == subprocess.DEVNULL
    assert rows["board"]["status"] == rows["disk"]["status"] == "passed"
    assert metrics(rows["board"]) == {"制造商": "厂商", "主板型号": "XYZ -01", "固件版本": "1.30"}
    assert metrics(rows["disk"])["状态正常"] == "2 块"
    assert "unused-value" not in str(rows)


@pytest.mark.parametrize("data, expected", [
    ({}, "skipped"), ({"boards": [{"Status": "Unknown", "Product": "To Be Filled By O.E.M."}]}, "skipped"),
    ({"bios": "1.0"}, "limited"), ({"boards": [{"Product": "Board"}]}, "limited"),
    ({"boards": [{"Status": "OK"}, {"Status": "Unknown"}]}, "limited"),
    ({"boards": [{"Status": "OK"}, {"Status": "Error"}]}, "warning"),
    ({"boards": [{"Status": "Pred Fail"}]}, "warning"),
    ({"boards": [{"Status": "Degraded"}]}, "warning"),
    ({"boards": [{"Status": "OK", "Product": "a" * 1000}]}, "passed"),
])
def test_board_status_needs_evidence(data, expected):
    row = health._windows_board(data)
    assert row["status"] == expected
    metrics(row)


@pytest.mark.parametrize("signals, expected", [
    ([], "skipped"), (None, "skipped"), ([True, False, None], "limited"),
    ([5], "limited"), ([0, "0"], "limited"), ([0, 5], "limited"), ([0, 1], "warning"),
    ([0, 2, 1, 5], "failed"), ([0], "passed"),
])
def test_disk_rollup_does_not_hide_bad_or_unknown_states(signals, expected):
    row = health._windows_disk({"disks": signals})
    assert row["status"] == expected
    metrics(row)


@pytest.mark.parametrize("payload", [b"[]", b"{}" * 33000, b"private-error", b"\xff"])
def test_malformed_output_sanitized(monkeypatch, payload):
    monkeypatch.setattr(health.platform, "system", lambda: "Windows")
    monkeypatch.setattr(health.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 0, payload))
    rows = health.read_health()
    assert "private-error" not in str(rows)
    assert rows["board"]["status"] == rows["disk"]["status"] == "skipped"


@pytest.mark.parametrize("exc", [OSError("private-error"), subprocess.TimeoutExpired("private-error", 5),
                                  subprocess.CalledProcessError(2, "private-error")])
def test_cim_failures_are_private(monkeypatch, exc):
    monkeypatch.setattr(health.platform, "system", lambda: "Windows")

    def fail(*a, **kw):
        raise exc

    monkeypatch.setattr(health.subprocess, "run", fail)
    row = health.board_check()
    assert row["status"] == "skipped" and "private-error" not in str(row)


@pytest.fixture
def ubuntu(monkeypatch, tmp_path):
    monkeypatch.setattr(health.platform, "system", lambda: "Linux")
    monkeypatch.setattr(health, "_SYS", tmp_path)

    def write(name, value):
        f = tmp_path / name
        f.parent.mkdir(exist_ok=True, parents=True)
        f.write_text(value, encoding="utf8")
    return write


def test_board_inventory_does_not_include_identity_or_other_chips(ubuntu):
    ubuntu("class/dmi/id/board_vendor", "Vendor")
    ubuntu("class/dmi/id/board_name", "Board")
    ubuntu("class/dmi/id/board_serial", "unused-value")
    ubuntu("class/dmi/id/bios_version", "3.0")
    ubuntu("class/hwmon/hwmon0/name", "amdgpu")
    ubuntu("class/hwmon/hwmon0/temp1_crit_alarm", "1")
    ubuntu("class/hwmon/hwmon1/name", "nvme")
    ubuntu("class/hwmon/hwmon1/temp1_alarm", "1")
    rows = health.read_health()
    assert rows["board"]["status"] == "limited"
    assert metrics(rows["board"]) == {"制造商": "Vendor", "主板型号": "Board", "固件版本": "3.0"}
    assert "unused-value" not in str(rows)
    assert rows["disk"]["status"] == "warning"


def test_monitored_board_alarm_and_unreadable_input(ubuntu):
    ubuntu("class/hwmon/hwmon1/name", "nct6798")
    ubuntu("class/hwmon/hwmon1/fan2_alarm", "0")
    ubuntu("class/hwmon/hwmon1/temp2_crit_alarm", "0")
    assert health.board_check()["status"] == "passed"
    ubuntu("class/hwmon/hwmon1/fan2_alarm", "???")
    assert health.board_check()["status"] == "limited"
    ubuntu("class/hwmon/hwmon1/temp2_crit_alarm", "1")
    row = health.board_check()
    assert row["status"] == "warning" and metrics(row)["告警信号"] == "1 / 1"


def test_disk_online_is_not_smart_or_full_health(ubuntu):
    ubuntu("block/loop0/device/state", "offline")
    ubuntu("block/nvme0n1p2/device/state", "offline")
    ubuntu("block/nvme0n1/device/state", "live")
    ubuntu("block/sda/device/state", "running")
    ubuntu("class/hwmon/hwmon1/name", "nvme")
    ubuntu("class/hwmon/hwmon1/temp1_input", "40150")
    ubuntu("class/hwmon/hwmon2/name", "drivetemp")
    ubuntu("class/hwmon/hwmon2/temp1_input", "50000")
    ubuntu("class/hwmon/hwmon3/name", "coretemp")
    ubuntu("class/hwmon/hwmon3/temp1_input", "90000")
    row = health.disk_health()
    assert row["status"] == "limited" and "SMART" in row["detail"]
    assert metrics(row) == {"可见磁盘": "2 块", "确认在线": "2 块", "最高盘温": "50.0 °C"}
    ubuntu("block/sda/device/state", "offline")
    assert health.disk_health()["status"] == "warning"


def test_linux_no_signals(ubuntu):
    assert {row["status"] for row in health.read_health().values()} == {"skipped"}


def test_concurrent_timeout_does_not_create_another_worker(ubuntu, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    slot = threading.BoundedSemaphore(1)
    monkeypatch.setattr(health, "_SLOT", slot)
    monkeypatch.setattr(health, "_TIMEOUT", 0.05)

    def blocked():
        entered.set()
        release.wait(2)
        return {}

    monkeypatch.setattr(health, "_linux_disk", blocked)
    try:
        row = health.read_health()
        assert entered.wait(1)
        assert "超时" in row["disk"]["detail"]
        assert "上一次" in health.disk_health()["detail"]
    finally:
        release.set()
        assert slot.acquire(timeout=1)
        slot.release()
    assert "超时" in row["disk"]["detail"]


def test_unsupported_os(monkeypatch):
    monkeypatch.setattr(health.platform, "system", lambda: "Darwin")
    assert all(v["status"] == "skipped" for v in health.read_health().values())
