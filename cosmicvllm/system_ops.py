"""Background GPU/AI process scanner, safe one-click VRAM cleaner, and managed runtime uninstaller."""
from __future__ import annotations

import ctypes
import os
import platform
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from .config import CosmicConfig, default_data_dir, default_runtimes_dir
from .hardware import _resolve_nvidia_smi, get_hardware_snapshot
from .load_timing import scrub_customer_text
from .runtimes import clear_runtime_caches

# Process names that MUST NEVER be terminated by VRAM cleaner (OS display + CosmicVLLM itself)
_PROTECTED_NAMES: frozenset[str] = frozenset({
    "xorg", "xwayland", "wayland", "gnome-shell", "kwin_wayland", "kwin_x11", "mutter",
    "dwm.exe", "csrss.exe", "explorer.exe", "winlogon.exe", "wininit.exe", "services.exe",
    "lsass.exe", "svchost.exe", "system", "windowserver", "loginwindow", "dock", "finder",
    "systemd", "init", "launchd", "nvidia-persistenced", "nvdisplay.container.exe",
    "cosmicvllm", "cosmic vllm", "cosmic-vllm", "cosmicvllm.exe",
    "cosmic factory", "cosmic-factory", "cosmic factory.exe", "cosmicfactory.exe",
})

_PROTECTED_CMD_HINTS: tuple[str, ...] = (
    "cosmicvllm.api",
    "cosmicvllm.__main__",
    "-m cosmicvllm",
    "cosmicvllm-desktop",
    "cosmic vllm.app",
    "cosmic vllm.exe",
    "cosmic factory.app",
    "cosmic factory.exe",
    "electron",
)

_AI_EXE_PREFIXES: tuple[str, ...] = (
    "python", "vllm", "llama", "ollama", "ktransformers",
    "freetoken", "strata", "ninfer", "sglang", "mlx",
)

_PROC_CACHE_LOCK = threading.Lock()
_PROC_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_RUNTIME_CACHE_LOCK = threading.Lock()
_RUNTIME_CACHE: dict[str, Any] = {"ts": 0.0, "key": None, "data": None}


def clear_system_ops_caches() -> None:
    """Clear process & runtime directory size caches after install/uninstall/eject."""
    with _PROC_CACHE_LOCK:
        _PROC_CACHE.update(ts=0.0, data=None)
    with _RUNTIME_CACHE_LOCK:
        _RUNTIME_CACHE.update(ts=0.0, key=None, data=None)

_AI_CMD_CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("本地并发推理核", ("vllm.entrypoints", "vllm serve", "vllm::", "/vllm", "\\vllm\\")),
    ("本地兼容推理核", ("llama-server", "llama-cli", "llama.cpp")),
    ("本地外部推理服务", ("ollama serve", "ollama_llama_server", "ollama.exe", "/ollama")),
    ("本地压缩推理核", ("ktransformers", "kt_kernel")),
    ("本地极速推理核", ("freetoken", "strata.py", "ninfer-serve", "rapid-mlx", "vllm-mlx", "mlx_lm", "sglang", "llamafactory")),
)


def _protected_pid_set() -> set[int]:
    """Always protect current backend process and its immediate parent (e.g. Electron desktop shell)."""
    out = {os.getpid()}
    ppid = os.getppid()
    if ppid and ppid > 1:
        out.add(ppid)
    return out


def _is_protected_process(pid: int, name: str, cmdline: str, protected_pids: set[int]) -> bool:
    if pid <= 1 or pid in protected_pids:
        return True
    low_name = (name or "").strip().lower()
    low_cmd = (cmdline or "").strip().lower()
    if low_name in _PROTECTED_NAMES:
        return True
    if any(h in low_cmd for h in _PROTECTED_CMD_HINTS):
        return True
    return False


def _classify_ai_process(name: str, cmdline: str, has_gpu_vram: bool) -> str | None:
    hay = f"{name} {cmdline}".lower()
    for cat, pats in _AI_CMD_CATEGORIES:
        if any(p in hay for p in pats):
            return cat
    if has_gpu_vram:
        if "python" in hay or "torch" in hay or "cuda" in hay:
            return "python_gpu"
        return "cuda_compute"
    return None


def _query_nvidia_compute_apps() -> dict[int, dict[str, Any]]:
    """Query active GPU compute processes and per-PID VRAM via nvidia-smi."""
    nvsmi = _resolve_nvidia_smi()
    if not nvsmi:
        return {}
    try:
        res = subprocess.run(
            [nvsmi, "--query-compute-apps=pid,process_name,used_gpu_memory,gpu_uuid", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=3.5,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if res.returncode != 0:
            return {}
    except Exception:
        return {}

    apps: dict[int, dict[str, Any]] = {}
    for line in res.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        pname = os.path.basename(parts[1]) if parts[1] else "cuda-app"
        try:
            vram_mib = float(parts[2])
        except ValueError:
            vram_mib = 0.0
        uuid = parts[3] if len(parts) >= 4 else ""
        if pid in apps:
            apps[pid]["vram_mib"] = round(apps[pid]["vram_mib"] + vram_mib, 1)
            if uuid and uuid not in apps[pid]["gpu_uuids"]:
                apps[pid]["gpu_uuids"].append(uuid)
        else:
            apps[pid] = {
                "pid": pid,
                "name": pname,
                "vram_mib": round(vram_mib, 1),
                "gpu_uuids": [uuid] if uuid else [],
            }
    return apps


def _scan_windows_processes_native() -> list[dict[str, Any]]:
    """Zero-subprocess Win32 process scan via CreateToolhelp32Snapshot (replaces slow PowerShell/WMI)."""
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    psapi = ctypes.windll.psapi  # type: ignore[attr-defined]

    TH32CS_SNAPPROCESS = 0x00000002
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", ctypes.c_uint32),
            ("cntUsage", ctypes.c_uint32),
            ("th32ProcessID", ctypes.c_uint32),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", ctypes.c_uint32),
            ("cntThreads", ctypes.c_uint32),
            ("th32ParentProcessID", ctypes.c_uint32),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", ctypes.c_uint32),
            ("szExeFile", ctypes.c_wchar * 260),
        ]

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32),
            ("PageFaultCount", ctypes.c_uint32),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == INVALID_HANDLE_VALUE:
        return []

    procs: list[dict[str, Any]] = []
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        ok = kernel32.Process32FirstW(ctypes.c_void_p(snap), ctypes.byref(entry))
        while ok:
            pid = int(entry.th32ProcessID)
            exe = str(entry.szExeFile or "").strip()
            low_exe = exe.lower()
            ram_mb = 0.0
            full_path = exe
            # Only open handles for potential AI/Python processes to avoid unnecessary OS handle overhead
            if pid > 4 and any(low_exe.startswith(pref) or pref in low_exe for pref in _AI_EXE_PREFIXES):
                hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
                if not hproc:
                    hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
                if hproc:
                    try:
                        pmc = PROCESS_MEMORY_COUNTERS()
                        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
                        if psapi.GetProcessMemoryInfo(ctypes.c_void_p(hproc), ctypes.byref(pmc), pmc.cb):
                            ram_mb = round(pmc.WorkingSetSize / (1024 * 1024), 1)
                        buf_len = ctypes.c_uint32(512)
                        buf = ctypes.create_unicode_buffer(512)
                        if kernel32.QueryFullProcessImageNameW(ctypes.c_void_p(hproc), 0, buf, ctypes.byref(buf_len)):
                            full_path = buf.value
                    finally:
                        kernel32.CloseHandle(ctypes.c_void_p(hproc))
            procs.append({
                "pid": pid,
                "name": exe,
                "ram_mib": ram_mb,
                "cpu_pct": 0.0,
                "cmdline": full_path[:360],
            })
            ok = kernel32.Process32NextW(ctypes.c_void_p(snap), ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(snap))
    return procs


def _scan_linux_procfs() -> list[dict[str, Any]]:
    """Zero-subprocess Linux /proc scan (2ms total, no ps fork/exec)."""
    procs: list[dict[str, Any]] = []
    page_size = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
    with os.scandir("/proc") as it:
        for entry in it:
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            base = entry.path
            try:
                with open(f"{base}/comm", "r", encoding="utf-8", errors="ignore") as f:
                    name = f.read().strip()
            except OSError:
                continue
            cmdline = name
            try:
                with open(f"{base}/cmdline", "rb") as f:
                    raw = f.read(512)
                if raw:
                    cmdline = raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()[:360] or name
            except OSError:
                pass
            ram_mib = 0.0
            try:
                with open(f"{base}/statm", "r", encoding="utf-8", errors="ignore") as f:
                    parts = f.read().split()
                if len(parts) >= 2 and parts[1].isdigit():
                    ram_mib = round((int(parts[1]) * page_size) / (1024.0 * 1024.0), 1)
            except OSError:
                pass
            procs.append({
                "pid": pid,
                "ram_mib": ram_mib,
                "cpu_pct": 0.0,
                "name": name,
                "cmdline": cmdline,
            })
    return procs


def _scan_os_processes() -> list[dict[str, Any]]:
    """Lightweight cross-platform OS process table scan (zero PowerShell/WMI on Windows, /proc on Linux)."""
    procs: list[dict[str, Any]] = []
    try:
        if os.name == "nt":
            procs = _scan_windows_processes_native()
            if procs:
                return procs
            # Lightweight Win32 fallback (still avoids spawning PowerShell/.NET CLR)
            res = subprocess.run(
                ["tasklist", "/FO", "CSV", "/NH"],
                capture_output=True, text=True, errors="replace", timeout=3.0,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if res.returncode == 0:
                import csv
                for row in csv.reader(res.stdout.splitlines()):
                    if len(row) < 5 or not row[1].strip().isdigit():
                        continue
                    mem_digits = re.sub(r"[^0-9]", "", row[4])
                    ram_mb = round(int(mem_digits) / 1024.0, 1) if mem_digits else 0.0
                    procs.append({
                        "pid": int(row[1].strip()),
                        "name": row[0].strip(),
                        "ram_mib": ram_mb,
                        "cpu_pct": 0.0,
                        "cmdline": row[0].strip(),
                    })
        elif platform.system() == "Linux" and os.path.isdir("/proc"):
            return _scan_linux_procfs()
        else:
            res = subprocess.run(
                ["ps", "-eo", "pid=,rss=,pcpu=,comm=,args="],
                capture_output=True, text=True, errors="replace", timeout=3.0,
            )
            if res.returncode == 0:
                for ln in res.stdout.splitlines():
                    m = re.match(r"^\s*(\d+)\s+(\d+)\s+([0-9.]+)\s+(\S+)\s*(.*)$", ln)
                    if not m:
                        continue
                    procs.append({
                        "pid": int(m.group(1)),
                        "ram_mib": round(int(m.group(2)) / 1024.0, 1),
                        "cpu_pct": round(float(m.group(3)), 1),
                        "name": os.path.basename(m.group(4)),
                        "cmdline": (m.group(5) or m.group(4)).strip()[:360],
                    })
    except Exception:
        pass
    return procs


def list_gpu_and_ai_processes(supervisor: Any = None, *, cache_ttl: float = 0.0) -> dict[str, Any]:
    """List active GPU compute processes and lingering AI inference engines (vllm, llama-server, ollama, etc.)."""
    if cache_ttl > 0.0:
        with _PROC_CACHE_LOCK:
            if _PROC_CACHE["data"] is not None and (time.time() - _PROC_CACHE["ts"]) < cache_ttl:
                return dict(_PROC_CACHE["data"])
    protected_pids = _protected_pid_set()
    managed = supervisor.managed_slot_pids() if supervisor is not None else {}
    gpu_apps = _query_nvidia_compute_apps()
    os_procs = _scan_os_processes()
    os_by_pid = {p["pid"]: p for p in os_procs}

    entries: list[dict[str, Any]] = []
    seen_pids: set[int] = set()

    # 1. Include all processes holding GPU VRAM
    for pid, gapp in gpu_apps.items():
        seen_pids.add(pid)
        op = os_by_pid.get(pid) or {}
        name = str(op.get("name") or gapp.get("name") or f"pid-{pid}")
        cmdline = str(op.get("cmdline") or gapp.get("name") or name)
        protected = pid not in managed or _is_protected_process(pid, name, cmdline, protected_pids)
        cat = _classify_ai_process(name, cmdline, has_gpu_vram=True) or "本地算力计算进程"
        display_name = scrub_customer_text(name)
        entries.append({
            "pid": pid,
            "name": display_name,
            "command_summary": display_name,
            "cmdline": "",  # arguments may contain tokens, filenames or prompts
            "slot_id": managed.get(pid) if not protected else None,
            "category": cat,
            "vram_mib": float(gapp.get("vram_mib") or 0.0),
            "ram_mib": float(op.get("ram_mib") or 0.0),
            "cpu_pct": float(op.get("cpu_pct") or 0.0),
            "gpu_uuids": list(gapp.get("gpu_uuids") or []),
            "protected": protected,
            "killable": not protected,
        })

    # 2. Include lingering background AI inference engines even if currently holding 0 MiB VRAM
    for op in os_procs:
        pid = op["pid"]
        if pid in seen_pids:
            continue
        name = str(op.get("name") or "")
        cmdline = str(op.get("cmdline") or "")
        protected = pid not in managed or _is_protected_process(pid, name, cmdline, protected_pids)
        cat = _classify_ai_process(name, cmdline, has_gpu_vram=False)
        if not cat and pid in managed:
            cat = "本地极速推理核"
        if not cat:
            continue
        seen_pids.add(pid)
        display_name = scrub_customer_text(name)
        entries.append({
            "pid": pid,
            "name": display_name,
            "command_summary": display_name,
            "cmdline": "",  # arguments may contain tokens, filenames or prompts
            "slot_id": managed.get(pid) if not protected else None,
            "category": cat,
            "vram_mib": 0.0,
            "ram_mib": float(op.get("ram_mib") or 0.0),
            "cpu_pct": float(op.get("cpu_pct") or 0.0),
            "gpu_uuids": [],
            "protected": protected,
            "killable": not protected,
        })

    entries.sort(key=lambda x: (x["vram_mib"], x["ram_mib"]), reverse=True)
    result = {
        "processes": entries,
        "count": len(entries),
        "killable_count": sum(1 for e in entries if e["killable"]),
        "total_vram_mib": round(sum(e["vram_mib"] for e in entries), 1),
        "timestamp": time.time(),
    }
    if cache_ttl > 0.0:
        with _PROC_CACHE_LOCK:
            _PROC_CACHE.update(ts=result["timestamp"], data=dict(result))
    return result


def clear_vram_processes(
    pids: list[int] | None = None,
    supervisor: Any = None,
    *,
    slot_id: str | None = None,
) -> dict[str, Any]:
    """Release only our own model slots. Never issue a signal to a scanned PID."""
    listing = list_gpu_and_ai_processes(supervisor)
    owned = {item["pid"]: item for item in listing["processes"]
             if item.get("killable") and item.get("slot_id")}
    if pids is not None:
        if len(pids) != 1 or not slot_id or owned.get(pids[0], {}).get("slot_id") != slot_id:
            raise ValueError("只能停止当前由奇点工厂托管的模型。请刷新进程列表。")
    elif slot_id is not None:
        raise ValueError("请选择要停止的模型进程。")

    def used_mib() -> float | None:
        hw = get_hardware_snapshot(force=True)
        used = hw.get("used_vram_gib")
        return float(used) * 1024 if used is not None and hw.get("gpus") else None

    before = used_mib()
    ejected = 0
    stopped: list[int] = []
    if supervisor is not None:
        if pids is not None:
            supervisor.eject(slot_id, expected_pid=pids[0])
            ejected = 1
            stopped = pids
        else:
            # Capture the selected slots before releasing any. Do not touch a
            # model that another client began loading after this snapshot.
            slots = [s["slot_id"] for s in supervisor.status().get("slots", []) if s.get("slot_id")]
            for sid in slots:
                supervisor.eject(sid)
                ejected += 1
            stopped = [pid for pid, proc in owned.items() if proc["slot_id"] in slots]
    remaining = list_gpu_and_ai_processes(supervisor)["processes"]
    after = used_mib()
    delta = round(max(0.0, before - after), 1) if before is not None and after is not None and ejected else 0.0
    still_live = {item["pid"] for item in remaining}.intersection(stopped)
    stopped = [pid for pid in stopped if pid not in still_live]
    message = f"已卸载 {ejected} 个工厂模型。" if ejected else "没有可卸载的工厂模型。"
    if still_live:
        message += "仍检测到相关进程，请刷新后检查。"
    if delta > 0:
        message += f"全机显存占用下降 {delta:.0f} MiB。"
    return {
        "ok": not still_live,
        "killed_pids": stopped,
        "killed_processes": [{k: owned[pid][k] for k in ("pid", "name", "vram_mib", "category")} for pid in stopped],
        "skipped_pids": [p["pid"] for p in listing["processes"] if p["pid"] not in stopped],
        "freed_vram_mib": delta,
        "remaining_processes": remaining,
        "message": message,
    }


_MANAGED_RUNTIME_MAP: dict[str, tuple[str, list[str], tuple[str, ...]]] = {
    "standard": ("兼容模式 (Cosmic 原生推理核)", ["standard", "llamacpp"], ("llama.cpp",)),
    "vllm": ("并发模式 (Cosmic 并发推理核)", ["vllm", "vllm-venv"], ("vllm",)),
    "cosmic_turbo": ("速度模式 (Cosmic 极速引擎)", ["turbo", "cosmic-mlx-venv"], ("cosmic_runtime",)),
    "cosmic_compress": ("适中模式 (Cosmic 均衡引擎)", ["compress"], ("cosmic_runtime",)),
    "cosmic_universe": ("压缩模式 (Cosmic 压缩引擎)", ["universe"], ("ktransformers",)),
    "cosmic_hyper": ("极致模式 (Cosmic 专核引擎)", ["hyper"], ("cosmic_runtime",)),
    "cuda_toolkit": ("托管 CUDA 运行库", ["cuda"], ()),
}

_RUNTIME_TARGET_ALIASES: dict[str, str] = {
    "llama_cpp": "standard",
    "llamacpp": "standard",
    "llama.cpp": "standard",
    "vllm_engine": "vllm",
}


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        try:
            return round(path.stat().st_size / (1024 * 1024), 1)
        except OSError:
            return 0.0
    total = 0
    try:
        for root, _, files in os.walk(path):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    continue
    except OSError:
        pass
    return round(total / (1024 * 1024), 1)


def _managed_runtime_roots() -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()
    for cand in (default_runtimes_dir(), default_data_dir() / "runtimes"):
        s = os.path.normcase(os.path.abspath(str(cand)))
        if s not in seen:
            seen.add(s)
            roots.append(cand)
    if os.name == "nt":
        for letter in "DEFGHIJK":
            alt = Path(f"{letter}:\\cosmicvllm-runtimes")
            if alt.is_dir():
                s = os.path.normcase(os.path.abspath(str(alt)))
                if s not in seen:
                    seen.add(s)
                    roots.append(alt)
    return roots


def list_installed_runtimes(cfg: CosmicConfig, *, cache_ttl: float = 0.0) -> list[dict[str, Any]]:
    roots = _managed_runtime_roots()
    bins = cfg.resolved_binaries()
    cache_key = (tuple(str(r) for r in roots), tuple(sorted((k, str(v or "")) for k, v in bins.items())))
    if cache_ttl > 0.0:
        with _RUNTIME_CACHE_LOCK:
            if _RUNTIME_CACHE["data"] is not None and _RUNTIME_CACHE["key"] == cache_key and (time.time() - _RUNTIME_CACHE["ts"]) < cache_ttl:
                return [dict(item) for item in _RUNTIME_CACHE["data"]]
    bin_lookup = {
        "standard": bins.get("llamacpp"),
        "vllm": bins.get("vllm_python"),
        "cosmic_turbo": bins.get("freetoken") or bins.get("cosmic_mlx"),
        "cosmic_compress": bins.get("strata"),
        "cosmic_universe": bins.get("kt"),
        "cosmic_hyper": bins.get("cosmic_hyper"),
        "cuda_toolkit": None,
    }
    items: list[dict[str, Any]] = []
    for rid, (label, subdirs, _) in _MANAGED_RUNTIME_MAP.items():
        found_paths: list[str] = []
        size_mb = 0.0
        for root in roots:
            for sd in subdirs:
                p = root / sd
                if p.exists():
                    found_paths.append(str(p))
                    size_mb += _dir_size_mb(p)
        ext_bin = bin_lookup.get(rid)
        installed = bool(found_paths) or bool(ext_bin and os.path.isfile(ext_bin))
        items.append({
            "id": rid,
            "name": label,
            "installed": installed,
            "managed": bool(found_paths),
            "paths": found_paths,
            "binary": ext_bin,
            "size_mb": round(size_mb, 1),
        })
    if cache_ttl > 0.0:
        with _RUNTIME_CACHE_LOCK:
            _RUNTIME_CACHE.update(ts=time.time(), key=cache_key, data=[dict(item) for item in items])
    return items


def uninstall_runtime(
    target: str,
    cfg: CosmicConfig,
    supervisor: Any = None,
    config_store: Any = None,
    *,
    also_kill_processes: bool = True,
) -> dict[str, Any]:
    """Stop supervised models and remove only their managed runtime directories."""
    norm = (target or "").strip().lower()
    norm = _RUNTIME_TARGET_ALIASES.get(norm, norm)
    if norm == "all":
        targets = list(_MANAGED_RUNTIME_MAP.keys())
    elif norm in _MANAGED_RUNTIME_MAP:
        targets = [norm]
    else:
        raise ValueError(f"未知卸载目标: {target}")

    # Names such as "vllm" are not ownership evidence. Shared hosts
    # commonly run other people's jobs with the same executable.
    def matching_slots() -> list[str]:
        if supervisor is None:
            return []
        result = []
        for slot in supervisor.status().get("slots", []):
            engine = slot.get("engine_id")
            if (norm in ("all", "cuda_toolkit") or engine in targets or
                    (norm == "standard" and engine in ("cosmic_turbo", "cosmic_compress", "cosmic_universe"))):
                if not slot.get("slot_id"):
                    raise ValueError("无法确认模型实例，未卸载运行时。")
                result.append(slot["slot_id"])
        return result

    slots = matching_slots()
    if slots and not also_kill_processes:
        raise ValueError("请先停止使用该运行时的工厂模型。")
    for sid in slots:
        supervisor.eject(sid)
    if matching_slots():
        raise ValueError("仍有工厂模型使用此运行时，未删除文件。")
    killed_pids: list[int] = []

    # 3. Remove managed runtime directories ONLY inside managed runtime roots
    roots = _managed_runtime_roots()
    removed_paths: list[str] = []
    freed_mb = 0.0
    errors: list[str] = []

    for root in roots:
        root_resolved = root.resolve() if root.exists() else root
        for t in targets:
            for sd in _MANAGED_RUNTIME_MAP[t][1]:
                cand = root / sd
                if not cand.exists() and not cand.is_symlink():
                    continue
                try:
                    # Safety boundary: ensure target lives strictly inside managed runtimes root
                    cand_resolved = cand.resolve()
                    if root.is_symlink() or cand.is_symlink() or cand_resolved.parent != root_resolved:
                        errors.append(f"跳过非托管路径 {cand.name}")
                        continue
                    freed_mb += _dir_size_mb(cand)
                    if cand.is_symlink() or cand.is_file():
                        cand.unlink(missing_ok=True)
                    else:
                        shutil.rmtree(cand)
                    removed_paths.append(str(cand))
                except Exception as exc:
                    errors.append(f"{cand}: {exc}")

    # Clear config binary overrides pointing into removed directories
    if config_store is not None:
        field_map = {
            "standard": "llamacpp_bin",
            "vllm": "vllm_python",
            "cosmic_turbo": "freetoken_bin",
            "cosmic_compress": "strata_bin",
            "cosmic_universe": "kt_bin",
            "cosmic_hyper": "cosmic_hyper_bin",
        }
        patch: dict[str, Any] = {}
        for t in targets:
            fk = field_map.get(t)
            if fk:
                cur_val = str(getattr(cfg, fk, "") or "")
                if cur_val and any(Path(cur_val).is_relative_to(rp) for rp in removed_paths):
                    patch[fk] = ""
        cuda_override = str(getattr(cfg, "preferred_cuda_path", "") or "")
        if "cuda_toolkit" in targets and cuda_override and any(
            Path(cuda_override).is_relative_to(rp) for rp in removed_paths
        ):
            patch["preferred_cuda_path"] = ""
            patch["preferred_cuda_version"] = ""
        if patch:
            config_store.update(patch)

    clear_runtime_caches(targets)
    clear_system_ops_caches()
    label = "全部推理运行时" if norm == "all" else _MANAGED_RUNTIME_MAP[norm][0]
    msg = (
        f"已停止 {len(slots)} 个工厂模型并卸载 {label}（移除 {len(removed_paths)} 个目录，释放 {freed_mb:.1f} MB 磁盘空间）。"
        if (removed_paths or slots)
        else f"未检测到已安装的托管 {label} 目录（已清理缓存状态）。"
    )
    return {
        "ok": len(errors) == 0,
        "target": norm,
        "removed_paths": removed_paths,
        "freed_disk_mb": round(freed_mb, 1),
        "killed_pids": killed_pids,
        "errors": errors,
        "runtimes": list_installed_runtimes(cfg),
        "message": msg if not errors else f"{msg} 部分文件删除失败：{errors[0]}",
    }
