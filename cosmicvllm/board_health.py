"""Read-only hardware indicators. Call read_health() once per diagnostic run."""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import threading
from itertools import islice
from pathlib import Path


_SYS = Path("/sys")
_TIMEOUT = 6.0
_SLOT = threading.BoundedSemaphore(1)
_UNKNOWN = {
    "", "none", "unknown", "n/a", "not specified", "not applicable", "default string",
    "system product name", "base board product name", "base board manufacturer",
    "to be filled by o.e.m.", "to be filled by oem",
}


def _text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    clean = " ".join("".join(c if c.isprintable() else " " for c in value[:256]).split())
    return "" if clean.casefold() in _UNKNOWN else clean[:64]


def _report(status: str, summary: str, metrics: dict, detail: str) -> dict:
    return {
        "status": status, "summary": summary, "detail": detail,
        "metrics": [{"label": k, "value": str(v)} for k, v in metrics.items() if v != ""],
    }


def _missing(part: str, reason: str = "当前系统未提供可读取的状态。") -> dict:
    return _report("skipped", f"未读取到{part}状态", {}, reason)


# Restrict the CIM projection as well as the JSON output. CIM keys and device
# objects must never be sent to the renderer. Failed queries remain independent.
_CIM = r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$r = @{boards=@(); disks=@(); bios=''}
try {
    $r.boards = @(Get-CimInstance -Query 'SELECT Manufacturer, Product, Status FROM Win32_BaseBoard' |
        Select-Object Manufacturer,Product,Status)
} catch {}
try {
    $r.bios = [string](Get-CimInstance -Query 'SELECT SMBIOSBIOSVersion FROM Win32_BIOS' |
        Select-Object -First 1 -ExpandProperty SMBIOSBIOSVersion)
} catch {}
try {
    $r.disks = @(Get-CimInstance -Namespace 'root\Microsoft\Windows\Storage' -Query 'SELECT HealthStatus FROM MSFT_PhysicalDisk' |
        ForEach-Object { if ($null -eq $_.HealthStatus) { 5 } else { [int]$_.HealthStatus } })
} catch {}
$r | ConvertTo-Json -Compress -Depth 3
"""


def _windows() -> dict:
    exe = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    proc = subprocess.run(
        [str(exe), "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", _CIM],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        check=True, timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if len(proc.stdout) > 65536:
        raise ValueError("oversized CIM result")
    data = json.loads(proc.stdout.decode("utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("invalid CIM result")
    return data


def _windows_board(data: dict) -> dict:
    rows = data.get("boards")
    rows = rows if isinstance(rows, list) else []
    first = rows[0] if rows and isinstance(rows[0], dict) else {}
    fields = {
        "制造商": _text(first.get("Manufacturer")), "主板型号": _text(first.get("Product")),
        "固件版本": _text(data.get("bios")),
    }
    states = [_text(b.get("Status")).casefold() if isinstance(b, dict) else "" for b in rows]
    if not any(fields.values()) and not any(states):
        return _missing("主板")
    if any(s in {"error", "nonrecover", "no contact", "lost comm", "pred fail", "degraded", "stressed"}
           for s in states):
        return _report("warning", "Windows 报告主板异常", fields, "请在主板厂商的诊断工具中复查设备状态。")
    if states and all(s == "ok" for s in states):
        return _report("passed", "Windows 报告主板状态正常", fields, "读取系统设备状态，未逐一测试插槽、电路或供电。")
    return _report("limited", "主板状态未确认", fields, "固件或型号信息不能说明主板健康状况。")


def _windows_disk(data: dict) -> dict:
    rows = data.get("disks")
    if not isinstance(rows, list) or not rows:
        return _missing("磁盘健康")
    # MSFT_PhysicalDisk.HealthStatus enumerates 0, 1, 2 and 5. Null is not 0.
    known = [x for x in rows if type(x) is int and x in (0, 1, 2)]
    healthy, caution, bad = (known.count(i) for i in range(3))
    fields = {"可见磁盘": f"{len(rows)} 块", "状态正常": f"{healthy} 块"}
    if caution or bad:
        fields.update({"警告": f"{caution} 块", "异常": f"{bad} 块"})
    if len(rows) != len(known):
        fields["状态未知"] = f"{len(rows) - len(known)} 块"
    if bad or caution:
        return _report("failed" if bad else "warning", "Windows 报告磁盘健康异常", fields,
                       "建议先备份重要文件，再用厂商诊断工具检查。")
    status, summary = ("passed", "Windows 可见磁盘状态正常") if healthy == len(rows) else ("limited", "磁盘健康信息不完整")
    return _report(status, summary, fields, "读取 Windows 存储服务的物理磁盘状态，未执行全盘扫描。")


def _read(path: Path) -> str:
    try:
        with path.open("rb") as f:
            return _text(f.read(256).decode("utf-8", "replace"))
    except OSError:
        return ""


def _entries(folder: Path, pattern: str, limit: int = 128):
    try:
        yield from islice((p for p in folder.iterdir() if re.fullmatch(pattern, p.name)), limit)
    except OSError:
        return


# Only known motherboard/Super I/O drivers. In particular, never count a GPU,
# CPU or storage temperature alarm as a motherboard signal.
_BOARD = re.compile(r"nct6[0-9]{3}[a-z]*|it8[0-9]{3}[a-z]*|it87|w836[0-9a-z]+|asus_ec_sensors|asus_wmi_sensors")
_DRIVE = re.compile(r"nvme|drivetemp")


def _sensors(kind: re.Pattern) -> tuple[int, int, int, int | None]:
    alarms = checked = missing = 0
    peak = None
    for hw in _entries(_SYS / "class/hwmon", r"hwmon[0-9]+"):
        if not kind.fullmatch(_read(hw / "name")):
            continue
        flags = r"(?:temp|fan|in|power|curr)[0-9]+(?:_max|_min|_crit|_lcrit|_emergency)?_(?:alarm|fault)"
        for alarm in _entries(hw, flags):
            value = _read(alarm)
            if value not in ("0", "1"):
                missing += 1
                continue
            checked += 1
            alarms += int(value)
        if kind is _DRIVE:
            value = _read(hw / "temp1_input")
            if re.fullmatch(r"[0-9]{1,6}", value) and 0 < int(value) <= 150000:
                peak = max(peak or 0, int(value))
    return alarms, checked, missing, peak


def _linux_edac() -> tuple[int, int, int]:
    """Read kernel EDAC memory-controller ECC error counters (world-readable sysfs)."""
    mcs = list(_entries(_SYS / "devices/system/edac/mc", r"mc[0-9]+", limit=16))
    if not mcs:
        return 0, 0, 0
    ce = ue = 0
    for mc in mcs:
        c_txt = _read(mc / "ce_count")
        u_txt = _read(mc / "ue_count")
        if c_txt.isdigit():
            ce += int(c_txt)
        if u_txt.isdigit():
            ue += int(u_txt)
    return len(mcs), ce, ue


def _linux_board() -> dict:
    dmi = _SYS / "class/dmi/id"
    fields = {"制造商": _read(dmi / "board_vendor"), "主板型号": _read(dmi / "board_name"),
              "固件版本": _read(dmi / "bios_version")}
    alarms, checked, missing, _ = _sensors(_BOARD)
    if checked:
        fields["告警信号"] = f"{alarms} / {checked}"
    mc_count, edac_ce, edac_ue = _linux_edac()
    if mc_count:
        fields["ECC 纠错"] = f"可纠正 {edac_ce} / 不可纠正 {edac_ue}"
    if edac_ue > 0:
        return _report("failed", "检测到不可纠正内存 ECC 错误", fields,
                       "系统内存控制器记录到不可纠正硬件错误（UE），可能导致随机重启或崩溃，请尽快排查并更换异常内存条。")
    if edac_ce >= 50:
        return _report("warning", "检测到大量可纠正内存 ECC 错误", fields,
                       "内存条出现持续可纠正 ECC 错误，存在老化或接触不良风险，建议停机重新插拔或更换。")
    if alarms:
        return _report("warning", "主板监控芯片有告警", fields, "请在固件监控页复查温度、风扇和供电。")
    if checked and not missing:
        return _report("passed", "可读主板监控信号均未告警", fields, "只检查系统公开的传感器信号，未测试电路和插槽。")
    if not any(fields.values()):
        return _missing("主板")
    return _report("limited", "主板健康信息不完整", fields, "主板型号或固件信息可读，监控信号缺失或不完整。")


def _linux_disk() -> dict:
    # Read current kernel states, not SMART, raw blocks or per-device IDs.
    names = r"nvme[0-9]+n[0-9]+|(?:sd|vd|xvd)[a-z]+|mmcblk[0-9]+"
    states = [_read(d / "device/state") for d in _entries(_SYS / "block", names)]
    alarms, checked, _, peak = _sensors(_DRIVE)
    fields = {}
    if states:
        fields["可见磁盘"] = f"{len(states)} 块"
        if any(states):
            fields["确认在线"] = f"{sum(s in ('live', 'running') for s in states)} 块"
    if peak is not None:
        fields["最高盘温"] = f"{peak / 1000:.1f} °C"
    if checked:
        fields["告警信号"] = f"{alarms} / {checked}"
    if not fields:
        return _missing("磁盘健康")
    if alarms or any(s in {"dead", "offline", "transport-offline", "blocked", "faulty"} for s in states):
        return _report("warning", "磁盘或控制器有异常信号", fields, "请备份重要数据并复查磁盘连接、温度和健康状态。")
    return _report("limited", "未获取完整磁盘健康状态", fields, "仅查看内核公开的设备和温度信息，未读取 SMART 或扫描全盘。")


def read_health() -> dict[str, dict]:
    """One bounded, uncached snapshot. A stuck sysfs driver cannot spawn more workers."""
    system = platform.system()
    parts = {"board": "主板", "disk": "磁盘健康"}

    def missing(reason: str) -> dict:
        return {key: _missing(part, reason) for key, part in parts.items()}

    if system not in {"Linux", "Windows"}:
        return missing("支持 Windows 和 Ubuntu。")
    if not _SLOT.acquire(blocking=False):
        return missing("上一次系统读取尚未结束，请稍后再试。")
    result = missing("系统未能提供状态，可能缺少读取权限。")

    def collect():
        try:
            if system == "Windows":
                data = _windows()
                result["board"] = _windows_board(data)
                result["disk"] = _windows_disk(data)
            else:
                result["board"] = _linux_board()
                result["disk"] = _linux_disk()
        except subprocess.TimeoutExpired:
            result.update(missing("系统读取超时，请稍后再试。"))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        finally:
            _SLOT.release()

    thread = threading.Thread(target=collect, daemon=True, name="hardware-health")
    try:
        thread.start()
    except RuntimeError:
        _SLOT.release()
        return result
    thread.join(_TIMEOUT)
    if thread.is_alive():
        return missing("系统读取超时，请稍后再试。")
    return result


def board_check() -> dict:
    return read_health()["board"]


def disk_health() -> dict:
    return read_health()["disk"]


_FATAL_XID_CODES = frozenset({31, 43, 45, 48, 61, 62, 63, 64, 68, 69, 74, 79, 92, 94, 95, 119, 120})
_XID_RE = re.compile(r"NVRM:\s*Xid\s*\([^)]*\):\s*(\d+)")


def read_xid_errors() -> dict:
    """Read recent Linux kernel NVIDIA Xid error codes without leaking raw log text."""
    if platform.system() != "Linux":
        return {"available": False, "xids": [], "fatal_xids": [], "count": 0}
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
    text = ""
    available = False
    for cmd in (
        ["/usr/bin/journalctl", "-k", "-n", "120", "--no-pager", "-q"],
        ["/bin/dmesg", "-T"],
        ["/usr/bin/dmesg"],
    ):
        if not os.path.isfile(cmd[0]):
            continue
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                errors="replace",
                timeout=2.5,
            )
            if proc.returncode == 0:
                text = proc.stdout
                available = True
                break
        except (OSError, subprocess.SubprocessError):
            continue
    if not available:
        return {"available": False, "xids": [], "fatal_xids": [], "count": 0}
    xids = [int(m.group(1)) for m in _XID_RE.finditer(text)]
    fatal = [code for code in xids if code in _FATAL_XID_CODES]
    return {"available": True, "xids": xids, "fatal_xids": fatal, "count": len(xids)}


_WHEA_PS = r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$events = @()
try {
    $events = @(Get-CimInstance -Query "SELECT RecordNumber, Message, TimeGenerated FROM Win32_NTLogEvent WHERE Logfile='System' AND SourceName='Microsoft-Windows-WHEA-Logger'" |
        Sort-Object -Property RecordNumber -Descending |
        Select-Object -First 64 RecordNumber, TimeGenerated, @{N='IsGpu';E={ ($_.Message -match 'PCI|NVIDIA|GPU|Display') }})
} catch {
    try {
        $events = @(Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='Microsoft-Windows-WHEA-Logger'} -MaxEvents 64 -ErrorAction Stop |
            Select-Object @{N='RecordNumber';E={$_.RecordId}}, @{N='TimeGenerated';E={$_.TimeCreated}}, @{N='IsGpu';E={ ($_.Message -match 'PCI|NVIDIA|GPU|Display') }})
    } catch {}
}
@{ count = $events.Count; pci_gpu_count = @($events | Where-Object { $_.IsGpu }).Count; records = @($events | ForEach-Object { [int64]$_.RecordNumber }) } | ConvertTo-Json -Compress -Depth 2
"""


def read_whea_status() -> dict:
    """Read Windows WHEA hardware error event counts via PowerShell CIM/EventLog."""
    if platform.system() != "Windows":
        return {"available": False, "count": 0, "pci_gpu_count": 0, "records": []}
    exe = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    try:
        proc = subprocess.run(
            [str(exe), "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", _WHEA_PS],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=4,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0 or len(proc.stdout) > 65536:
            return {"available": False, "count": 0, "pci_gpu_count": 0, "records": []}
        doc = json.loads(proc.stdout.decode("utf-8-sig"))
        if not isinstance(doc, dict):
            return {"available": False, "count": 0, "pci_gpu_count": 0, "records": []}
        recs = [int(x) for x in (doc.get("records") or []) if isinstance(x, (int, float))]
        return {
            "available": True,
            "count": int(doc.get("count") or 0),
            "pci_gpu_count": int(doc.get("pci_gpu_count") or 0),
            "records": recs,
        }
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"available": False, "count": 0, "pci_gpu_count": 0, "records": []}


def diff_whea_events(before: dict, after: dict) -> int:
    """Count newly observed WHEA events using RecordNumber set diff (falling back to count diff if unrecorded)."""
    if not isinstance(before, dict) or not isinstance(after, dict):
        return 0
    if not (before.get("available") and after.get("available")):
        return 0
    b_recs = before.get("records")
    a_recs = after.get("records")
    if isinstance(b_recs, list) and isinstance(a_recs, list):
        return len(set(a_recs) - set(b_recs))
    return max(0, int(after.get("count") or 0) - int(before.get("count") or 0))
