from __future__ import annotations

import ctypes
import os
import platform
import re
import shutil
import subprocess
import threading
import time
from typing import Any

# Supported NVIDIA consumer GPU PCI device IDs for Linux kernel GPU Unlock
GPU_UNLOCK_SUPPORTED_IDS: dict[str, tuple[str, str, str]] = {
    "2200": ("GA102", "RTX 3090", "Stable"),
    "2203": ("GA102", "RTX 3090 Ti", "Stable"),
    "2204": ("GA102", "RTX 3090", "Stable"),
    "2205": ("GA102", "RTX 3080 12G", "Stable"),
    "2206": ("GA102", "RTX 3080 (10G/20G)", "Stable"),
    "2207": ("GA102", "RTX 3080 Ti", "Stable"),
    "2208": ("GA102", "RTX 3080 Ti", "Stable"),
    "220A": ("GA102", "RTX 3080 LHR", "Stable"),
    "2216": ("GA102", "RTX 3080 LHR", "Stable"),
    "2482": ("GA104", "RTX 3070 Ti", "Stable"),
    "2484": ("GA104", "RTX 3070", "Stable"),
    "2486": ("GA104", "RTX 3060 Ti", "Stable"),
    "2488": ("GA104", "RTX 3070 LHR", "Stable"),
    "2489": ("GA104", "RTX 3060 Ti LHR", "Stable"),
    "2503": ("GA106", "RTX 3060 12G", "Stable"),
    "2504": ("GA106", "RTX 3060 12G LHR", "Stable"),
    "2684": ("AD102", "RTX 4090", "Experimental"),
    "2685": ("AD102", "RTX 4090 D", "Experimental"),
    "2702": ("AD103", "RTX 4080 SUPER", "Experimental"),
    "2704": ("AD103", "RTX 4080", "Experimental"),
    "2705": ("AD103", "RTX 4070 Ti SUPER", "Experimental"),
    "2782": ("AD104", "RTX 4070 Ti", "Experimental"),
    "2783": ("AD104", "RTX 4070 SUPER", "Experimental"),
    "2786": ("AD104", "RTX 4070", "Experimental"),
    "2803": ("AD106", "RTX 4060 Ti 8G", "Experimental"),
    "2805": ("AD106", "RTX 4060 Ti 16G", "Experimental"),
    "2882": ("AD107", "RTX 4060", "Experimental"),
    "1E02": ("TU102", "TITAN RTX", "Experimental"),
    "1E04": ("TU102", "RTX 2080 Ti", "Experimental"),
    "1E07": ("TU102", "RTX 2080 Ti", "Experimental"),
    "1E81": ("TU104", "RTX 2080 SUPER", "Experimental"),
    "1E82": ("TU104", "RTX 2080", "Experimental"),
    "1E84": ("TU104", "RTX 2070 SUPER", "Experimental"),
    "1F08": ("TU106", "RTX 2060", "Experimental"),
}

_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_LAST_GPU_CACHE: dict[str, Any] = {"ts": 0.0, "gpus": [], "cuda_ver": None}
_APPLE_STATIC_CACHE: dict[str, Any] | None = None
_CPU_MODEL_CACHE: str | None = None
_NVSMI_LOCK = threading.Lock()
_NVSMI_COOLDOWN_UNTIL: float = 0.0
_NVSMI_DEGRADED: bool = False


def _apple_vm_stat_ram() -> dict[str, float]:
    """Read real live Apple Silicon / macOS unified memory usage via sysctl + vm_stat."""
    try:
        tot = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], encoding="utf-8", timeout=2).strip())
    except Exception:
        return {"total_gib": 0.0, "available_gib": 0.0, "used_gib": 0.0, "used_pct": 0.0, "commit_total_gib": 0.0, "commit_avail_gib": 0.0}
    gib = 1024 ** 3
    tot_g = round(tot / gib, 2)
    avail_bytes = int(tot * 0.5)
    try:
        out = subprocess.check_output(["vm_stat"], encoding="utf-8", errors="replace", timeout=2)
        m_ps = re.search(r"page size of\s+(\d+)\s+bytes", out)
        page_sz = int(m_ps.group(1)) if m_ps else 16384
        stats: dict[str, int] = {}
        for ln in out.splitlines():
            if ":" not in ln:
                continue
            k, v = ln.split(":", 1)
            digits = re.sub(r"[^0-9]", "", v)
            if digits:
                stats[k.strip().lower()] = int(digits)
        # macOS Activity Monitor "Available" ≈ free + inactive + speculative + purgeable
        free_pages = (
            stats.get("pages free", 0)
            + stats.get("pages inactive", 0)
            + stats.get("pages speculative", 0)
            + stats.get("pages purgeable", 0)
        )
        if free_pages > 0:
            avail_bytes = min(tot, max(0, free_pages * page_sz))
    except Exception:
        pass
    avail_g = round(avail_bytes / gib, 2)
    used_g = round(max(0.0, tot_g - avail_g), 2)
    used_pct = round(100.0 * used_g / tot_g, 1) if tot_g > 0 else 0.0
    return {
        "total_gib": tot_g,
        "available_gib": avail_g,
        "used_gib": used_g,
        "used_pct": used_pct,
        "commit_total_gib": tot_g,
        "commit_avail_gib": avail_g,
    }


def _query_apple_static_info() -> dict[str, Any]:
    global _APPLE_STATIC_CACHE
    if _APPLE_STATIC_CACHE is not None:
        return dict(_APPLE_STATIC_CACHE)
    chip = query_cpu_model()
    gpu_cores = 0
    metal_ver = "Metal 3"
    os_ver = ""
    try:
        os_ver = subprocess.check_output(["sw_vers", "-productVersion"], encoding="utf-8", timeout=2).strip()
    except Exception:
        pass
    try:
        import json as _json
        raw = subprocess.check_output(["system_profiler", "SPDisplaysDataType", "-json"], encoding="utf-8", errors="replace", timeout=5)
        parsed = _json.loads(raw)
        displays = parsed.get("SPDisplaysDataType") or []
        for d in displays:
            model = str(d.get("sppci_model") or "").strip()
            if model and "apple" in model.lower():
                chip = model
            cores_raw = str(d.get("sppci_cores") or "").strip()
            if cores_raw.isdigit():
                gpu_cores = int(cores_raw)
            mtl = str(d.get("spdisplays_mtlgpufamilysupport") or "").strip()
            if mtl:
                m = re.search(r"Metal\s*\d+", mtl, re.IGNORECASE)
                metal_ver = m.group(0).replace("metal", "Metal") if m else mtl
    except Exception:
        pass
    wired_mb = 0
    try:
        wl = subprocess.check_output(["sysctl", "-n", "iogpu.wired_limit_mb"], encoding="utf-8", stderr=subprocess.DEVNULL, timeout=2).strip()
        if wl.isdigit():
            wired_mb = int(wl)
    except Exception:
        pass
    info = {
        "chip": chip,
        "gpu_cores": gpu_cores,
        "metal_ver": metal_ver,
        "os_ver": os_ver,
        "wired_limit_mb": wired_mb,
        "is_apple_silicon": platform.machine().lower() in ("arm64", "aarch64") or "apple" in chip.lower(),
    }
    _APPLE_STATIC_CACHE = dict(info)
    return info


def query_apple_silicon_gpu() -> tuple[list[dict[str, Any]], str | None]:
    """Return normalized Apple Silicon Unified Memory + Metal GPU telemetry for macOS."""
    info = _query_apple_static_info()
    ram = _apple_vm_stat_ram()
    tot_mib = round(ram["total_gib"] * 1024.0, 1)
    # macOS Metal GPU default usable memory ceiling is ~75% of total unified memory (or custom iogpu.wired_limit_mb)
    wired_mb = int(info.get("wired_limit_mb") or 0)
    gpu_budget_mib = float(wired_mb) if wired_mb > 1024 else round(tot_mib * (0.75 if ram["total_gib"] <= 36 else 0.82), 1)
    gpu_budget_mib = min(tot_mib, max(1024.0, gpu_budget_mib)) if tot_mib > 0 else 0.0
    used_mib = round(min(gpu_budget_mib, ram["used_gib"] * 1024.0 * 0.65), 1)
    free_mib = round(max(0.0, gpu_budget_mib - used_mib), 1)
    cores = info.get("gpu_cores") or 0
    chip = str(info.get("chip") or "Apple Silicon")
    metal_ver = str(info.get("metal_ver") or "Metal")
    os_ver = str(info.get("os_ver") or "")
    label = f"{chip} ({cores}核 Metal GPU)" if cores > 0 else f"{chip} (Metal GPU)"
    drv_str = f"macOS {os_ver} · {metal_ver}" if os_ver else metal_ver
    gpu = {
        "index": 0,
        "name": label,
        "chip_name": chip,
        "driver_version": drv_str,
        "pci_device_id": "APPLE_SILICON",
        "device_hex": "APPLE",
        "vram_used_mib": used_mib,
        "vram_total_mib": gpu_budget_mib,
        "vram_free_mib": free_mib,
        "utilization_pct": 0.0,
        "temperature_c": 0.0,
        "power_draw_w": 0.0,
        "power_limit_w": 0.0,
        "pcie_gen": 0,
        "pcie_width": 0,
        "is_apple_silicon": bool(info.get("is_apple_silicon")),
        "unified_memory": bool(info.get("is_apple_silicon")),
        "gpu_cores": cores,
        "metal_version": metal_ver,
        "gpu_unlock_supported": False,
        "gpu_unlock_family": None,
        "gpu_unlock_status": "Unsupported",
    }
    return [gpu], metal_ver


def _safe_float(val: str, default: float = 0.0) -> float:
    try:
        return float(val.strip())
    except Exception:
        return default


def query_cpu_model() -> str:
    global _CPU_MODEL_CACHE
    if _CPU_MODEL_CACHE is not None:
        return _CPU_MODEL_CACHE
    model = platform.processor() or ""
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                val, _ = winreg.QueryValueEx(k, "ProcessorNameString")
                if val:
                    model = str(val).strip()
        except Exception:
            pass
    elif os.path.isfile("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        model = line.split(":", 1)[1].strip()
                        break
        except Exception:
            pass
    elif platform.system().lower() == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], encoding="utf-8", timeout=2)
            if out.strip():
                model = out.strip()
        except Exception:
            pass
    _CPU_MODEL_CACHE = re.sub(r"\s+", " ", model).strip() or f"{platform.machine()} Processor"
    return _CPU_MODEL_CACHE


def _resolve_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if os.name == "nt":
        for cand in (
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ):
            if os.path.isfile(cand):
                return cand
    else:
        for cand in ("/usr/bin/nvidia-smi", "/usr/local/bin/nvidia-smi"):
            if os.path.isfile(cand):
                return cand
    return None


def query_gpus() -> tuple[list[dict[str, Any]], str | None]:
    global _NVSMI_COOLDOWN_UNTIL, _NVSMI_DEGRADED
    if platform.system().lower() == "darwin":
        return query_apple_silicon_gpu()
    now = time.time()
    # Fast-path fresh cache (1.5s) prevents redundant nvidia-smi spawns on concurrent polls
    if _LAST_GPU_CACHE["ts"] > 0 and (now - _LAST_GPU_CACHE["ts"]) < 1.5:
        return list(_LAST_GPU_CACHE["gpus"]), _LAST_GPU_CACHE["cuda_ver"]
    if now < _NVSMI_COOLDOWN_UNTIL:
        return list(_LAST_GPU_CACHE["gpus"]), _LAST_GPU_CACHE["cuda_ver"]

    # On warm cache, avoid piling up nvidia-smi calls; on COLD boot (ts == 0), wait up to 6.5s
    # so concurrent /api/plugins & /api/hardware requests NEVER return an empty GPU/driver list!
    is_cold = _LAST_GPU_CACHE["ts"] <= 0
    acquired = _NVSMI_LOCK.acquire(timeout=6.5) if is_cold else _NVSMI_LOCK.acquire(blocking=False)
    if not acquired:
        return list(_LAST_GPU_CACHE["gpus"]), _LAST_GPU_CACHE["cuda_ver"]
    try:
        # Re-check cache after waiting on cold-boot lock
        if _LAST_GPU_CACHE["ts"] > 0 and (time.time() - _LAST_GPU_CACHE["ts"]) < 1.5:
            return list(_LAST_GPU_CACHE["gpus"]), _LAST_GPU_CACHE["cuda_ver"]
        nvsmi = _resolve_nvidia_smi()
        if not nvsmi:
            return list(_LAST_GPU_CACHE["gpus"]), _LAST_GPU_CACHE["cuda_ver"]
        fields = [
            "index", "name", "driver_version", "pci.device_id",
            "memory.used", "memory.total", "memory.free",
            "utilization.gpu", "temperature.gpu", "power.draw", "power.limit",
            "pcie.link.gen.current", "pcie.link.width.current",
        ]
        try:
            out = subprocess.check_output(
                [nvsmi, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                encoding="utf-8", errors="replace", timeout=6,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            _NVSMI_DEGRADED = False
        except subprocess.TimeoutExpired:
            # Prevent spawning pileups of stuck D-state nvidia-smi processes if kernel driver wedges
            _NVSMI_DEGRADED = True
            _NVSMI_COOLDOWN_UNTIL = time.time() + 30.0
            return list(_LAST_GPU_CACHE["gpus"]), _LAST_GPU_CACHE["cuda_ver"]
        except Exception:
            return list(_LAST_GPU_CACHE["gpus"]), _LAST_GPU_CACHE["cuda_ver"]

        cuda_ver: str | None = _LAST_GPU_CACHE["cuda_ver"]
        try:
            hdr = subprocess.check_output(
                [nvsmi], encoding="utf-8", errors="replace", timeout=5,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            m = re.search(r"CUDA\s+(?:UMD\s+)?Version:\s*([0-9.]+)", hdr)
            if m:
                cuda_ver = m.group(1)
        except subprocess.TimeoutExpired:
            _NVSMI_DEGRADED = True
            _NVSMI_COOLDOWN_UNTIL = time.time() + 30.0
        except Exception:
            pass
    finally:
        _NVSMI_LOCK.release()

    gpus: list[dict[str, Any]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < len(fields):
            continue
        raw_pci = parts[3].upper().replace("0X", "")
        dev_id = raw_pci[:4] if len(raw_pci) >= 4 else raw_pci
        unlock_info = GPU_UNLOCK_SUPPORTED_IDS.get(dev_id)
        gpus.append({
            "index": int(_safe_float(parts[0])),
            "name": parts[1],
            "driver_version": parts[2],
            "pci_device_id": f"0x{raw_pci}",
            "device_hex": dev_id,
            "vram_used_mib": round(_safe_float(parts[4]), 1),
            "vram_total_mib": round(_safe_float(parts[5]), 1),
            "vram_free_mib": round(_safe_float(parts[6]), 1),
            "utilization_pct": round(_safe_float(parts[7]), 1),
            "temperature_c": round(_safe_float(parts[8]), 1),
            "power_draw_w": round(_safe_float(parts[9]), 1),
            "power_limit_w": round(_safe_float(parts[10]), 1),
            "pcie_gen": int(_safe_float(parts[11])),
            "pcie_width": int(_safe_float(parts[12])),
            "gpu_unlock_supported": unlock_info is not None,
            "gpu_unlock_family": unlock_info[0] if unlock_info else None,
            "gpu_unlock_status": unlock_info[2] if unlock_info else "Unsupported",
        })
    _LAST_GPU_CACHE["ts"] = time.time()
    _LAST_GPU_CACHE["gpus"] = list(gpus)
    _LAST_GPU_CACHE["cuda_ver"] = cuda_ver
    return gpus, cuda_ver


def detect_bare_nvidia_gpus() -> list[dict[str, Any]]:
    """Detect NVIDIA GPUs at PCI/OS bus level even before NVIDIA drivers are installed."""
    detected: list[dict[str, Any]] = []
    if os.name == "nt":
        try:
            cmd = [
                "powershell", "-NoProfile", "-Command",
                "Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like '*NVIDIA*' } | ForEach-Object { \"$($_.Name)|$($_.PNPDeviceID)|$($_.DriverVersion)\" }",
            ]
            out = subprocess.check_output(cmd, encoding="utf-8", errors="replace", timeout=5, creationflags=subprocess.CREATE_NO_WINDOW)
            for idx, line in enumerate(out.strip().splitlines()):
                parts = [p.strip() for p in line.split("|")]
                if not parts or not parts[0]:
                    continue
                pnp = parts[1] if len(parts) > 1 else ""
                m_dev = re.search(r"DEV_([0-9A-Fa-f]{4})", pnp)
                dev_hex = m_dev.group(1).upper() if m_dev else ""
                unlock_info = GPU_UNLOCK_SUPPORTED_IDS.get(dev_hex)
                detected.append({
                    "index": idx,
                    "name": parts[0],
                    "device_hex": dev_hex,
                    "pci_device_id": f"0x{dev_hex}10DE" if dev_hex else "",
                    "driver_version": parts[2] if len(parts) > 2 else "",
                    "gpu_unlock_supported": unlock_info is not None,
                    "gpu_unlock_family": unlock_info[0] if unlock_info else None,
                    "gpu_unlock_status": unlock_info[2] if unlock_info else "Unsupported",
                })
        except Exception:
            pass
        return detected

    try:
        out = subprocess.check_output(["lspci", "-nn"], encoding="utf-8", errors="replace", timeout=4)
        for line in out.splitlines():
            low = line.lower()
            if "10de:" not in low and "nvidia" not in low:
                continue
            m_id = re.search(r"\[10de:([0-9a-fA-F]{4})\]", line)
            dev_hex = m_id.group(1).upper() if m_id else ""
            if not any(k in low for k in ("vga", "3d", "display")) and not dev_hex:
                continue
            m_name = re.search(r"NVIDIA Corporation.*?\[([^\]]+)\]\s*\[10de:", line)
            unlock_info = GPU_UNLOCK_SUPPORTED_IDS.get(dev_hex)
            friendly = (
                f"NVIDIA {m_name.group(1)}" if m_name else (
                    f"NVIDIA {unlock_info[1]}" if unlock_info else f"NVIDIA GPU (0x{dev_hex})"
                )
            )
            detected.append({
                "index": len(detected),
                "name": friendly,
                "device_hex": dev_hex,
                "pci_device_id": f"0x{dev_hex}10DE" if dev_hex else "",
                "driver_version": "",
                "gpu_unlock_supported": unlock_info is not None,
                "gpu_unlock_family": unlock_info[0] if unlock_info else None,
                "gpu_unlock_status": unlock_info[2] if unlock_info else "Unsupported",
                "raw_lspci": line.strip(),
            })
    except Exception:
        pass
    return detected


def query_ram() -> dict[str, float]:
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        gib = 1024 ** 3
        return {
            "total_gib": round(st.ullTotalPhys / gib, 2),
            "available_gib": round(st.ullAvailPhys / gib, 2),
            "used_gib": round((st.ullTotalPhys - st.ullAvailPhys) / gib, 2),
            "used_pct": round(float(st.dwMemoryLoad), 1),
            "commit_total_gib": round(st.ullTotalPageFile / gib, 2),
            "commit_avail_gib": round(st.ullAvailPageFile / gib, 2),
        }
    if os.path.isfile("/proc/meminfo"):
        mem: dict[str, int] = {}
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        mem[parts[0].rstrip(":")] = int(parts[1]) * 1024
            tot = mem.get("MemTotal", 0)
            avail = mem.get("MemAvailable", mem.get("MemFree", 0))
            gib = 1024 ** 3
            return {
                "total_gib": round(tot / gib, 2),
                "available_gib": round(avail / gib, 2),
                "used_gib": round((tot - avail) / gib, 2),
                "used_pct": round(100.0 * (tot - avail) / tot, 1) if tot else 0.0,
                "commit_total_gib": round(tot / gib, 2),
                "commit_avail_gib": round(avail / gib, 2),
            }
        except Exception:
            pass
    if platform.system().lower() == "darwin":
        return _apple_vm_stat_ram()
    return {"total_gib": 0.0, "available_gib": 0.0, "used_gib": 0.0, "used_pct": 0.0, "commit_total_gib": 0.0, "commit_avail_gib": 0.0}


def _posix_mount_point(path: str) -> str:
    cur = os.path.abspath(path)
    while not os.path.exists(cur) and cur != os.path.dirname(cur):
        cur = os.path.dirname(cur)
    cur = os.path.realpath(cur)
    while cur != os.path.dirname(cur) and not os.path.ismount(cur):
        cur = os.path.dirname(cur)
    return cur or "/"


def _linux_proc_mountpoints() -> list[str]:
    mounts: list[str] = []
    if not os.path.isfile("/proc/mounts"):
        return mounts
    local_fs = {"ext4", "ext3", "xfs", "btrfs", "zfs", "f2fs", "ntfs", "ntfs3", "exfat", "vfat"}
    try:
        with open("/proc/mounts", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mp = parts[1].replace("\\040", " ")
                fstype = parts[2].lower()
                if fstype not in local_fs:
                    continue
                if mp.startswith("/boot") or mp.startswith("/snap") or mp.startswith("/var/lib/docker"):
                    continue
                if mp == "/" or mp.startswith(("/home", "/data", "/mnt", "/media")):
                    mounts.append(mp)
    except Exception:
        pass
    return mounts


def query_disks(paths: list[str]) -> list[dict[str, Any]]:
    seen: set[Any] = set()
    out: list[dict[str, Any]] = []
    candidates = list(paths)
    if os.name != "nt":
        candidates.extend(_linux_proc_mountpoints())
    for p in candidates:
        if not os.path.exists(p):
            continue
        if os.name == "nt":
            mount = os.path.splitdrive(os.path.abspath(p))[0].upper() or os.path.abspath(p)
            dedupe_key: Any = mount
        else:
            mount = _posix_mount_point(p)
            try:
                dedupe_key = (os.stat(mount).st_dev, mount)
            except Exception:
                dedupe_key = mount
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        try:
            du = shutil.disk_usage(mount)
            gib = 1024 ** 3
            out.append({
                "mount": mount,
                "path": p,
                "total_gib": round(du.total / gib, 1),
                "free_gib": round(du.free / gib, 1),
                "used_gib": round(du.used / gib, 1),
                "used_pct": round(100.0 * du.used / du.total, 1) if du.total else 0.0,
            })
        except Exception:
            pass
    return out


def get_hardware_snapshot(extra_paths: list[str] | None = None, force: bool = False) -> dict[str, Any]:
    now = time.time()
    if not force and _CACHE["data"] is not None and (now - _CACHE["ts"]) < 1.5:
        return _CACHE["data"]

    gpus, cuda_ver = query_gpus()
    bare_gpus = gpus if gpus else detect_bare_nvidia_gpus()
    ram = query_ram()
    disk_paths = [os.path.abspath(os.sep)]
    if os.name == "nt":
        for drv in ["C:\\", "D:\\", "E:\\", "F:\\", "G:\\", "H:\\", "I:\\"]:
            if os.path.exists(drv):
                disk_paths.append(drv)
    if extra_paths:
        disk_paths.extend(extra_paths)

    total_vram_gib = round(sum(g["vram_total_mib"] for g in gpus) / 1024.0, 2)
    free_vram_gib = round(sum(g["vram_free_mib"] for g in gpus) / 1024.0, 2)
    used_vram_gib = round(sum(g["vram_used_mib"] for g in gpus) / 1024.0, 2)
    is_apple = bool(gpus and gpus[0].get("is_apple_silicon"))

    snap = {
        "hostname": platform.node(),
        "os": platform.system(),
        "os_release": platform.release(),
        "arch": platform.machine(),
        "cpu_model": query_cpu_model(),
        "cpu_count": os.cpu_count() or 1,
        "cuda_version": cuda_ver,
        "driver_version": gpus[0]["driver_version"] if gpus else None,
        "driver_installed": bool(gpus and gpus[0].get("driver_version")),
        "gpu_driver_degraded": _NVSMI_DEGRADED,
        "is_apple_silicon": is_apple,
        "unified_memory": is_apple,
        "gpus": gpus,
        "bare_gpus": bare_gpus,
        "total_vram_gib": total_vram_gib,
        "free_vram_gib": free_vram_gib,
        "used_vram_gib": used_vram_gib,
        "ram": ram,
        "unified_budget_gib": round(ram["total_gib"], 1) if is_apple else round(total_vram_gib + ram["total_gib"], 1),
        "disks": query_disks(disk_paths),
        "timestamp": now,
    }
    _CACHE["ts"] = now
    _CACHE["data"] = snap
    return snap


def parse_driver_num(ver: str | None) -> float:
    if not ver:
        return 0.0
    try:
        return float(".".join(ver.strip().split(".")[:2]))
    except Exception:
        return 0.0


def evaluate_model_fit(size_bytes: int, is_moe: bool, name: str, hw: dict[str, Any]) -> dict[str, Any]:
    """Objective hardware-neutral memory sizing supporting NVIDIA discrete GPUs and Apple Silicon Unified Memory."""
    size_gib = size_bytes / (1024 ** 3) if size_bytes else 0.0
    vram_gib = hw.get("total_vram_gib") or 0.0
    ram_gib = (hw.get("ram") or {}).get("total_gib") or 0.0
    is_apple = bool(hw.get("is_apple_silicon") or hw.get("unified_memory") or str(hw.get("os") or "").lower() == "darwin")
    low = name.lower()

    if is_apple:
        if size_gib <= 0:
            return {
                "fit": "unknown",
                "badge": "查看文件规格",
                "recommended_mode": "max_speed",
                "recommended_engine": "Cosmic 苹果超频引擎",
            }
        # Apple Silicon shares one unified memory pool (vram_gib ≈ 75–82% Metal GPU ceiling)
        if vram_gib > 0 and size_gib <= max(2.0, vram_gib - 1.2):
            return {
                "fit": "full_vram",
                "badge": f"统一内存满血直出 ({size_gib:.1f} GiB)",
                "recommended_mode": "max_speed",
                "recommended_engine": "Cosmic 苹果超频引擎",
            }
        if ram_gib > 0 and size_gib <= max(vram_gib, ram_gib - 2.0):
            return {
                "fit": "hybrid_ok",
                "badge": f"统一内存压缩运行 ({size_gib:.1f} GiB)",
                "recommended_mode": "balanced",
                "recommended_engine": "Cosmic 超级压缩引擎",
            }
        return {
            "fit": "overflow",
            "badge": f"需 {size_gib:.0f} GiB+ 统一内存" + (" (支持 SSD 流式)" if is_moe else ""),
            "recommended_mode": "memory_tier",
            "recommended_engine": "Cosmic 超级压缩引擎",
        }

    if size_gib <= 0:
        return {
            "fit": "unknown",
            "badge": "查看文件规格",
            "recommended_mode": "balanced",
            "recommended_engine": "Cosmic 极速狂飙模式" if is_moe else "Cosmic 通用引擎",
        }

    if vram_gib > 0 and size_gib <= (vram_gib - 1.8):
        return {
            "fit": "full_vram",
            "badge": f"显存可全装 ({size_gib:.1f} GiB)",
            "recommended_mode": "max_speed" if is_moe else "balanced",
            "recommended_engine": "Cosmic 极速狂飙模式" if is_moe else ("Cosmic 高并发引擎" if low.endswith("safetensors") else "Cosmic 通用引擎"),
        }

    usable_pool = vram_gib + max(ram_gib - 8.0, 0.0)
    if size_gib <= usable_pool:
        return {
            "fit": "hybrid_ok",
            "badge": f"显存+内存可运行 ({size_gib:.1f} GiB)",
            "recommended_mode": "balanced" if is_moe else "memory_tier",
            "recommended_engine": "Cosmic 超级压缩模式" if is_moe else "Cosmic 通用引擎",
        }

    return {
        "fit": "overflow",
        "badge": f"需 {size_gib:.0f} GiB+ 显存/内存",
        "recommended_mode": "memory_tier",
        "recommended_engine": "Cosmic 超级压缩模式" if is_moe else "Cosmic 通用引擎",
    }
