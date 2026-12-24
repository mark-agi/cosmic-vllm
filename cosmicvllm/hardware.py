from __future__ import annotations

import ctypes
import math
import os
import platform
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

# Linux GPU Unlock recipe IDs (NVIDIA vendor 10DE), pinned to the upstream device table:
# https://github.com/Zagitta/gpu-unlock/blob/7eb51bccae0a0b7e599e084d971170e9a1e82d0c/kernel/gpu_unlock/recipes.c#L387-L434
# Match PCI IDs only. The upstream Stable tier covers identified GeForce RTX 30
# cards. For engineering samples, CMP and ambiguous IDs keep the chip family
# and Experimental tier. A table match does not establish driver readiness.
GPU_UNLOCK_SUPPORTED_IDS: dict[str, tuple[str, str, str]] = {
    # Turing
    "1E03": ("TU102", "RTX 2080 Ti", "Experimental"),
    "1E04": ("TU102", "RTX 2080 Ti", "Experimental"),
    "1E07": ("TU102", "RTX 2080 Ti", "Experimental"),
    "1E2D": ("TU102", "TU102", "Experimental"),
    "1E2E": ("TU102", "TU102", "Experimental"),
    "1E81": ("TU104", "RTX 2080 SUPER", "Experimental"),
    "1E82": ("TU104", "RTX 2080", "Experimental"),
    "1E84": ("TU104", "RTX 2070 SUPER", "Experimental"),
    "1E87": ("TU104", "RTX 2080", "Experimental"),
    "1E89": ("TU104", "RTX 2060", "Experimental"),
    "1EC2": ("TU104", "RTX 2070 SUPER", "Experimental"),
    "1EC7": ("TU104", "RTX 2070 SUPER", "Experimental"),
    "1F02": ("TU106", "RTX 2070", "Experimental"),
    "1F03": ("TU106", "RTX 2060", "Experimental"),
    "1F06": ("TU106", "RTX 2060 SUPER", "Experimental"),
    "1F07": ("TU106", "RTX 2070", "Experimental"),
    "1F08": ("TU106", "RTX 2060", "Experimental"),
    "1F42": ("TU106", "RTX 2060 SUPER", "Experimental"),
    "1F47": ("TU106", "RTX 2060 SUPER", "Experimental"),
    # Ampere
    "2200": ("GA102", "GA102", "Experimental"),
    "2203": ("GA102", "RTX 3090 Ti", "Stable"),
    "2204": ("GA102", "RTX 3090", "Stable"),
    "2205": ("GA102", "RTX 3080 Ti", "Stable"),
    "2206": ("GA102", "RTX 3080", "Stable"),
    "2207": ("GA102", "RTX 3070 Ti", "Stable"),
    "2208": ("GA102", "RTX 3080 Ti", "Stable"),
    "220A": ("GA102", "RTX 3080", "Stable"),
    "220D": ("GA102", "GA102", "Experimental"),
    "2216": ("GA102", "RTX 3080 LHR", "Stable"),
    "222B": ("GA102", "GA102", "Experimental"),
    "222F": ("GA102", "GA102", "Experimental"),
    "2414": ("GA103", "RTX 3060 Ti", "Stable"),
    "2480": ("GA104", "GA104", "Experimental"),
    "2482": ("GA104", "RTX 3070 Ti", "Stable"),
    "2483": ("GA104", "GA104", "Experimental"),
    "2484": ("GA104", "RTX 3070", "Stable"),
    "2486": ("GA104", "RTX 3060 Ti", "Stable"),
    "2487": ("GA104", "RTX 3060", "Stable"),
    "2488": ("GA104", "RTX 3070 LHR", "Stable"),
    "2489": ("GA104", "RTX 3060 Ti LHR", "Stable"),
    "248A": ("GA104", "GA104", "Experimental"),
    "248C": ("GA104", "RTX 3070 Ti", "Stable"),
    "248D": ("GA104", "RTX 3070", "Stable"),
    "248E": ("GA104", "RTX 3060 Ti", "Stable"),
    "249C": ("GA104", "RTX 3080 Laptop", "Stable"),
    "249D": ("GA104", "RTX 3070 Laptop", "Stable"),
    "249F": ("GA104", "GA104", "Experimental"),
    "24A0": ("GA104", "RTX 3070 Ti Laptop", "Stable"),
    "24A4": ("GA104", "GA104", "Experimental"),
    "24AC": ("GA104", "GA104", "Experimental"),
    "24AD": ("GA104", "GA104", "Experimental"),
    "24AF": ("GA104", "GA104", "Experimental"),
    "24BF": ("GA104", "GA104", "Experimental"),
    "24C0": ("GA104", "GA104", "Experimental"),
    "24C7": ("GA104", "RTX 3060", "Stable"),
    "24C8": ("GA104", "RTX 3070", "Stable"),
    "24C9": ("GA104", "RTX 3060 Ti", "Stable"),
    "24DC": ("GA104", "RTX 3080 Laptop", "Stable"),
    "24DD": ("GA104", "RTX 3070 Laptop", "Stable"),
    "24DF": ("GA104", "GA104", "Experimental"),
    "24E0": ("GA104", "RTX 3070 Ti Laptop", "Stable"),
    "2501": ("GA106", "RTX 3060", "Stable"),
    "2503": ("GA106", "RTX 3060", "Stable"),
    "2504": ("GA106", "RTX 3060 LHR", "Stable"),
    "2505": ("GA106", "GA106", "Experimental"),
    "2507": ("GA106", "RTX 3050", "Stable"),
    "2508": ("GA106", "RTX 3050", "Stable"),
    "2509": ("GA106", "RTX 3060", "Stable"),
    "252F": ("GA106", "GA106", "Experimental"),
    "2544": ("GA106", "RTX 3060", "Stable"),
    # Ada Lovelace
    "2684": ("AD102", "RTX 4090", "Experimental"),
    "2685": ("AD102", "RTX 4090 D", "Experimental"),
    "2689": ("AD102", "RTX 4070 Ti SUPER", "Experimental"),
    "2702": ("AD103", "RTX 4080 SUPER", "Experimental"),
    "2704": ("AD103", "RTX 4080", "Experimental"),
    "2705": ("AD103", "RTX 4070 Ti SUPER", "Experimental"),
    "2709": ("AD103", "RTX 4070", "Experimental"),
    "2757": ("AD103", "RTX 4090 Laptop", "Experimental"),
    "2782": ("AD104", "RTX 4070 Ti", "Experimental"),
    "2783": ("AD104", "RTX 4070 SUPER", "Experimental"),
    "2786": ("AD104", "RTX 4070", "Experimental"),
    "2803": ("AD106", "RTX 4060 Ti", "Experimental"),
    "2805": ("AD106", "RTX 4060 Ti", "Experimental"),
    "2882": ("AD107", "RTX 4060", "Experimental"),
    "28A0": ("AD107", "RTX 4060 Laptop", "Experimental"),
    "28E0": ("AD107", "RTX 4060 Laptop", "Experimental"),
    "28E1": ("AD107", "RTX 4050 Laptop", "Experimental"),
}

# Supported NVIDIA Volta GPUs (sm_70) for Linux Volta CUDA-13 Revive compatibility layer (mandatory on V100)
VOLTA_REVIVE_SUPPORTED_IDS: dict[str, tuple[str, str]] = {
    "1DB1": ("GV100", "Tesla V100 SXM2 16G"),
    "1DB3": ("GV100", "Tesla V100 FHHL 16G"),
    "1DB4": ("GV100", "Tesla V100 PCIe 16G"),
    "1DB5": ("GV100", "Tesla V100 SXM2 32G"),
    "1DB6": ("GV100", "Tesla V100 PCIe 32G"),
    "1DB7": ("GV100", "Tesla V100 DGXS 32G"),
    "1DB8": ("GV100", "Tesla V100 SXM3 32G"),
    "1DF6": ("GV100", "Tesla V100S PCIe 32G"),
    "1D81": ("GV100", "NVIDIA TITAN V"),
    "1DBA": ("GV100", "Quadro GV100"),
}


def detect_volta_gpu(name: str, device_hex: str = "") -> bool:
    if device_hex and device_hex.upper() in VOLTA_REVIVE_SUPPORTED_IDS:
        return True
    low = (name or "").lower()
    return any(k in low for k in ("v100", "gv100", "titan v"))


def detect_hyper_core_target(name: str, device_hex: str = "") -> str | None:
    """Return specialized Cosmic Hyper Core (single-GPU ultra engine) target family if hardware matches."""
    if detect_volta_gpu(name, device_hex):
        return "v100"
    low = (name or "").lower()
    if device_hex.upper() == "2B85" or "5090" in low:
        return "rtx5090"
    if any(k in low for k in ("gb10", "dgx spark", "spark")):
        return "dgx_spark"
    return None

_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_LAST_GPU_CACHE: dict[str, Any] = {"ts": 0.0, "gpus": [], "cuda_ver": None}
_APPLE_STATIC_CACHE: dict[str, Any] | None = None
_CPU_MODEL_CACHE: str | None = None
_CPU_SAMPLE_LOCK = threading.Lock()
_LAST_CPU_TIMES: tuple[int, int] | None = None
_LAST_CPU_PCT: float = 0.0
_CUDA_ENV_CACHE: dict[str, Any] = {"ts": 0.0, "key": "", "data": None}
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
        number = float(val.strip())
        return number if math.isfinite(number) else default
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


# Driver versions use different column names. Only cache the negotiated
# format for a short time and never reuse an old utilization or thermal flag.
_SMI_DIALECT: tuple[str, int, float] | None = None
_CUDA_VER_CACHE: dict[str, Any] = {"key": None, "ver": None}
_DISK_CACHE_LOCK = threading.Lock()
_DISK_CACHE: dict[str, Any] = {"ts": 0.0, "key": None, "data": None}


def _query_gpu_table(binary: str, fields: list[str]) -> str:
    global _SMI_DIALECT
    dialects = ("clocks_event_reasons", "clocks_throttle_reasons", "")
    first = 0
    if _SMI_DIALECT and _SMI_DIALECT[0] == binary and time.monotonic() < _SMI_DIALECT[2]:
        first = _SMI_DIALECT[1]
    for choice in range(first, len(dialects)):
        prefix = dialects[choice]
        extra = (["clocks.sm"] + [prefix + "." + reason for reason in (
            "sw_thermal_slowdown", "hw_thermal_slowdown", "sw_power_cap"
        )]) if prefix else []
        try:
            out = subprocess.check_output(
                [binary, f"--query-gpu={','.join(fields + extra)}", "--format=csv,noheader,nounits"],
                encoding="utf-8", errors="replace", timeout=6,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except subprocess.CalledProcessError as exc:
            if exc.returncode in (1, 2) and extra:
                continue
            _SMI_DIALECT = None
            raise
        if choice != first or first == 0:
            _SMI_DIALECT = (binary, choice, time.monotonic() + 90)
        return out
    raise ValueError("No NVIDIA inventory fields")


def _clock_flag(value: str) -> bool | None:
    return {"active": True, "not active": False}.get(value.strip().lower())


def _clock_state(parts: list[str]) -> dict[str, Any]:
    if len(parts) != 19:
        return {}
    sw, hw, power = (_clock_flag(v) for v in parts[16:])
    thermal = True if sw is True or hw is True else False if sw is False and hw is False else None
    mhz = _safe_float(parts[15])
    return {
        "sm_clock_mhz": int(mhz) if math.isfinite(mhz) and 0 < mhz <= 20000 else None,
        "thermal_slowdown": thermal, "sw_thermal_slowdown": sw,
        "hw_thermal_slowdown": hw, "sw_power_cap": power,
    }


def query_gpus(force: bool = False) -> tuple[list[dict[str, Any]], str | None]:
    """A failed probe must never resurrect a previously installed CUDA board."""
    global _NVSMI_COOLDOWN_UNTIL, _NVSMI_DEGRADED
    if platform.system().lower() == "darwin":
        return query_apple_silicon_gpu()
    with _NVSMI_LOCK:
        now = time.time()
        if not force:
            if now < _NVSMI_COOLDOWN_UNTIL:
                return [], None
            if 0 < _LAST_GPU_CACHE["ts"] and now - _LAST_GPU_CACHE["ts"] < 4.0:
                return list(_LAST_GPU_CACHE["gpus"]), _LAST_GPU_CACHE["cuda_ver"]
        _LAST_GPU_CACHE.update(ts=0.0, gpus=[], cuda_ver=None)
        _NVSMI_DEGRADED = False
        _NVSMI_COOLDOWN_UNTIL = 0.0
        nvsmi = _resolve_nvidia_smi()
        if not nvsmi:
            return [], None
        fields = [
            "index", "name", "driver_version", "pci.device_id",
            "memory.used", "memory.total", "memory.free",
            "utilization.gpu", "temperature.gpu", "power.draw", "power.limit",
            "pcie.link.gen.current", "pcie.link.width.current", "pci.bus_id", "uuid",
        ]
        try:
            out = _query_gpu_table(nvsmi, fields)
        except subprocess.CalledProcessError as exc:
            # nvidia-smi code 9 means no driver is loaded. PCI can still be complete.
            _NVSMI_DEGRADED = exc.returncode != 9
            return [], None
        except (subprocess.TimeoutExpired, OSError):
            _NVSMI_DEGRADED = True
            _NVSMI_COOLDOWN_UNTIL = time.time() + 30.0
            return [], None

        gpus = _parse_gpu_rows(out, len(fields))
        drv_key = (nvsmi, gpus[0]["driver_version"]) if gpus and gpus[0].get("driver_version") else None
        cuda_ver: str | None = None
        if not force and drv_key is not None and _CUDA_VER_CACHE["key"] == drv_key and _CUDA_VER_CACHE["ver"]:
            cuda_ver = _CUDA_VER_CACHE["ver"]
        else:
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
            except (subprocess.CalledProcessError, OSError):
                _NVSMI_DEGRADED = True
            if drv_key is not None and cuda_ver:
                _CUDA_VER_CACHE.update(key=drv_key, ver=cuda_ver)
        if (not gpus or len(gpus) != len(out.strip().splitlines())
                or len({g["driver_version"] for g in gpus}) > 1):
            _NVSMI_DEGRADED = True
        if not gpus:
            cuda_ver = None
        _LAST_GPU_CACHE.update(ts=time.time(), gpus=list(gpus), cuda_ver=cuda_ver)
        return gpus, cuda_ver


def _parse_gpu_rows(out: str, width: int) -> list[dict[str, Any]]:
    gpus: list[dict[str, Any]] = []
    seen = set()
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) not in (width, width + 4) or not parts[0].isdecimal():
            continue
        raw_pci = parts[3].upper().replace("0X", "")
        if not re.fullmatch(r"[0-9A-F]{4}10DE", raw_pci):
            continue
        index, bus = int(parts[0]), _pci_slot(parts[13])
        uuid = parts[14] if parts[14].startswith("GPU-") else ""
        keys = {identity for identity in (index, bus, uuid) if identity != ""}
        if keys & seen:
            continue
        seen.update(keys)
        dev_id = raw_pci[:4]
        unlock_info = GPU_UNLOCK_SUPPORTED_IDS.get(dev_id)
        is_volta = detect_volta_gpu(parts[1], dev_id)
        hyper_target = detect_hyper_core_target(parts[1], dev_id)
        gpus.append({
            "index": index,
            "pci_bus_id": bus,
            "gpu_uuid": uuid,
            "name": parts[1],
            "driver_version": parts[2],
            "pci_device_id": f"0x{raw_pci}",
            "device_hex": dev_id,
            "vram_used_mib": round(_safe_float(parts[4]), 1),
            "vram_total_mib": round(_safe_float(parts[5]), 1),
            "vram_free_mib": round(_safe_float(parts[6]), 1),
            "utilization_pct": round(_safe_float(parts[7]), 1),
            "temperature_c": round(_safe_float(parts[8]), 1),
            **_clock_state(parts),
            "power_draw_w": round(_safe_float(parts[9]), 1),
            "power_limit_w": round(_safe_float(parts[10]), 1),
            "pcie_gen": int(_safe_float(parts[11])),
            "pcie_width": int(_safe_float(parts[12])),
            "gpu_unlock_supported": unlock_info is not None,
            "gpu_unlock_family": unlock_info[0] if unlock_info else None,
            "gpu_unlock_status": unlock_info[2] if unlock_info else "Unsupported",
            "volta_revive_supported": is_volta,
            "hyper_core_supported": hyper_target is not None,
            "hyper_core_target": hyper_target,
        })
    return gpus


def _pci_slot(raw: str) -> str:
    m = re.fullmatch(r"(?:([0-9a-f]{4,8}):)?([0-9a-f]{2}:[0-9a-f]{2}\.[0-7])", raw.strip().lower())
    return f"{int(m[1] or '0', 16):04x}:{m[2]}" if m else ""


_BUS_CACHE: tuple[float, list[dict[str, Any]], bool] = (0.0, [], False)
_SNAPSHOT_LOCK = threading.Lock()


def _pci_inventory(force: bool) -> tuple[list[dict[str, Any]], bool]:
    global _BUS_CACHE
    if force or not _BUS_CACHE[0] or time.monotonic() - _BUS_CACHE[0] > 30:
        try:
            cards = detect_bare_nvidia_gpus(strict=True)
            _BUS_CACHE = (time.monotonic(), cards, True)
        except (OSError, subprocess.SubprocessError, ValueError):
            _BUS_CACHE = (time.monotonic(), [], False)
    return _BUS_CACHE[1], _BUS_CACHE[2]


def _merge_boards(active: list[dict[str, Any]], physical: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Match each PCI board at most once. A slot does not establish GPU identity."""
    remaining = list(range(len(physical)))
    inventory = []
    slots = [card["pci_bus_id"] for card in physical if card.get("pci_bus_id")]
    consistent = len(slots) == len(set(slots))
    for gpu in active:
        bus = gpu.get("pci_bus_id")
        device = gpu.get("device_hex")
        match = next((i for i in remaining if bus and bus == physical[i].get("pci_bus_id")), None)
        if match is not None and device != physical[match].get("device_hex"):
            # The card in this slot changed between NVML and PCI reads.
            consistent = False
            continue
        if match is None:
            match = next((i for i in remaining if device and device == physical[i].get("device_hex")
                          and not (bus and physical[i].get("pci_bus_id"))), None)
        if match is not None:
            remaining.remove(match)
        elif not gpu.get("is_apple_silicon"):
            consistent = False
            if bus and bus in slots:
                continue
        inventory.append({**gpu, "compute_available": True})
    for i in remaining:
        inventory.append({**physical[i], "compute_available": False})
    return inventory, consistent


def reconcile_gpu_inventory(active: list[dict[str, Any]], physical: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return _merge_boards(active, physical)[0]


def _physical_board(index: int, device: str, name: str = "", bus: str = "") -> dict[str, Any]:
    unlock = GPU_UNLOCK_SUPPORTED_IDS.get(device)
    family = VOLTA_REVIVE_SUPPORTED_IDS.get(device) or unlock
    name = name or (f"NVIDIA {family[1]}" if family else f"NVIDIA GPU (0x{device})")
    return {
        "index": index, "name": name, "pci_bus_id": bus, "device_hex": device,
        "pci_device_id": f"0x{device}10DE", "driver_version": "",
        "gpu_unlock_supported": unlock is not None,
        "gpu_unlock_family": unlock[0] if unlock else None,
        "gpu_unlock_status": unlock[2] if unlock else "Unsupported",
        "volta_revive_supported": detect_volta_gpu(name, device),
    }


def _windows_nvidia_boards() -> list[dict[str, Any]]:
    # VideoController misses devices with no vendor driver. PnP compatible IDs
    # carry the PCI display class even for "Microsoft Basic Display Adapter".
    script = (
        "$ErrorActionPreference='Stop';[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
        "Get-CimInstance Win32_PnPEntity -Filter \"PNPDeviceID LIKE 'PCI%'\" | "
        "Where-Object { $_.Present -ne $false -and $_.PNPDeviceID -like 'PCI\\VEN_10DE&*' } | "
        "ForEach-Object { $ids=(@($_.CompatibleID)+@($_.HardwareID)) -join ' ';"
        "\"$($_.Name)|$($_.PNPDeviceID)|$($_.PNPClass)|$ids\" }"
    )
    out = subprocess.check_output(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        encoding="utf-8-sig", errors="replace", timeout=10,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    cards = []
    seen = set()
    for row in out.splitlines():
        if not row.strip():
            continue
        name, pnp, category, ids = row.split("|", 3)
        if pnp in seen or not pnp.upper().startswith("PCI\\VEN_10DE&"):
            continue
        seen.add(pnp)
        cls = re.search(r"(?:\\|&)CC_([0-9a-f]{2})", ids, re.I)
        if cls and cls[1] != "03":
            continue
        if not cls and category.lower() != "display":
            if category.lower() in ("", "unknown"):
                raise ValueError("Cannot classify a PCI device")
            continue
        dev = re.search(r"&DEV_([0-9a-f]{4})", pnp, re.I)
        if not dev:
            raise ValueError("Missing NVIDIA PCI device ID")
        cards.append(_physical_board(len(cards), dev[1].upper(), name if "nvidia" in name.lower() else ""))
    return cards


def _sysfs_nvidia_boards(root: Path) -> list[dict[str, Any]]:
    cards = []
    for folder in sorted(root.iterdir()):
        if (folder / "vendor").read_text().strip().lower() != "0x10de":
            continue
        pci_class = (folder / "class").read_text().strip().lower()
        if not re.fullmatch(r"0x[0-9a-f]{6}", pci_class):
            raise ValueError("Invalid NVIDIA PCI class")
        if not pci_class.startswith("0x03"):
            continue
        device = (folder / "device").read_text().strip().removeprefix("0x").upper()
        bus = _pci_slot(folder.name)
        if not bus or not re.fullmatch(r"[0-9A-F]{4}", device):
            raise ValueError("Invalid NVIDIA PCI record")
        cards.append(_physical_board(len(cards), device, bus=bus))
    return cards


def detect_bare_nvidia_gpus(*, strict: bool = False) -> list[dict[str, Any]]:
    """Enumerate physical NVIDIA display devices, including those without a driver."""
    try:
        if os.name == "nt":
            return _windows_nvidia_boards()
        try:
            out = subprocess.check_output(["lspci", "-Dnn"], encoding="utf-8", errors="replace", timeout=4)
        except (OSError, subprocess.SubprocessError):
            if platform.system() != "Linux":
                raise
            return _sysfs_nvidia_boards(Path("/sys/bus/pci/devices"))
        cards = []
        for line in out.splitlines():
            if "10de:" not in line.lower() and "nvidia" not in line.lower():
                continue
            pci_class = re.search(r"\[([0-9a-f]{4})\]", line, re.I)
            if not pci_class:
                raise ValueError("Missing NVIDIA PCI class")
            if not pci_class[1].startswith("03"):
                continue
            dev = re.search(r"\[10de:([0-9a-f]{4})\]", line, re.I)
            if not dev:
                if "nvidia" in line.lower():
                    raise ValueError("Missing NVIDIA PCI device ID")
                continue
            bus = _pci_slot(line.split()[0])
            if not bus:
                raise ValueError("Invalid NVIDIA PCI location")
            model = re.search(r"NVIDIA Corporation.*?\[([^\]]+)\]\s*\[10de:", line, re.I)
            card = _physical_board(len(cards), dev[1].upper(), f"NVIDIA {model[1]}" if model else "", bus)
            card["raw_lspci"] = line.strip()
            cards.append(card)
        return cards
    except (OSError, subprocess.SubprocessError, ValueError):
        if strict:
            raise
        return []


def _kernel_flavor() -> str | None:
    if platform.system() != "Linux":
        return None
    try:
        with open("/proc/driver/nvidia/version", encoding="utf-8") as info:
            version = info.read()
    except OSError:
        return None
    if "Open Kernel Module" in version:
        return "open"
    if "NVIDIA" in version and "Kernel Module" in version:
        return "proprietary"
    return None


def _linux_proc_driver_version() -> str | None:
    if platform.system() != "Linux":
        return None
    try:
        with open("/proc/driver/nvidia/version", encoding="utf-8", errors="ignore") as fh:
            txt = fh.read()
        m = re.search(r"Kernel Module\s+(\d+\.\d+(?:\.\d+)?)", txt)
        return m.group(1) if m else None
    except OSError:
        return None


def _windows_registry_nvidia_driver() -> dict[str, Any]:
    """Detect installed NVIDIA driver on Windows via Registry / NVML DLL even if nvidia-smi is off PATH."""
    if os.name != "nt":
        return {"installed": False, "version": None, "mode": None, "nvml_present": False}
    nvml_present = any(
        os.path.isfile(p)
        for p in (
            r"C:\Windows\System32\nvml.dll",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
        )
    )
    ver: str | None = None
    mode: str | None = None
    try:
        import winreg  # type: ignore

        class_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, class_key) as root:
            idx = 0
            while True:
                try:
                    sub_name = winreg.EnumKey(root, idx)
                    idx += 1
                except OSError:
                    break
                if not sub_name.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, sub_name) as sub:
                        desc = ""
                        try:
                            desc = str(winreg.QueryValueEx(sub, "DriverDesc")[0] or "")
                        except OSError:
                            pass
                        if "nvidia" not in desc.lower():
                            continue
                        raw_ver = str(winreg.QueryValueEx(sub, "DriverVersion")[0] or "").strip()
                        # Windows DriverVersion e.g. "32.0.15.6636" -> last 5 digits "566.36"
                        digits = re.sub(r"[^0-9]", "", raw_ver)
                        if len(digits) >= 5:
                            tail = digits[-5:]
                            ver = f"{tail[:3]}.{tail[3:]}"
                        elif raw_ver:
                            ver = raw_ver
                        try:
                            tcc = int(winreg.QueryValueEx(sub, "AdapterType")[0])
                            mode = "TCC" if tcc == 2 else "WDDM"
                        except OSError:
                            mode = "WDDM"
                        break
                except OSError:
                    continue
    except Exception:
        pass
    return {
        "installed": bool(ver or nvml_present),
        "version": ver,
        "mode": mode or ("WDDM" if (ver or nvml_present) else None),
        "nvml_present": nvml_present,
    }


def query_cpu_percent() -> float:
    """Fast, non-blocking live CPU utilization percentage (0.0 - 100.0)."""
    global _LAST_CPU_TIMES, _LAST_CPU_PCT
    with _CPU_SAMPLE_LOCK:
        try:
            sys_low = platform.system().lower()
            if os.name == "nt":
                class FILETIME(ctypes.Structure):
                    _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]

                idle_ft, kernel_ft, user_ft = FILETIME(), FILETIME(), FILETIME()
                if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle_ft), ctypes.byref(kernel_ft), ctypes.byref(user_ft)):  # type: ignore[attr-defined]
                    idle = (idle_ft.dwHighDateTime << 32) | idle_ft.dwLowDateTime
                    kernel = (kernel_ft.dwHighDateTime << 32) | kernel_ft.dwLowDateTime
                    user = (user_ft.dwHighDateTime << 32) | user_ft.dwLowDateTime
                    total = kernel + user
                    prev = _LAST_CPU_TIMES
                    _LAST_CPU_TIMES = (idle, total)
                    if prev is not None:
                        d_tot = total - prev[1]
                        d_idle = idle - prev[0]
                        if d_tot > 0:
                            _LAST_CPU_PCT = round(max(0.0, min(100.0, 100.0 * (d_tot - d_idle) / d_tot)), 1)
                    return _LAST_CPU_PCT
            elif sys_low == "linux" and os.path.isfile("/proc/stat"):
                with open("/proc/stat", "r", encoding="utf-8", errors="ignore") as fh:
                    first = fh.readline().split()
                if len(first) >= 5 and first[0] == "cpu":
                    vals = [int(x) for x in first[1:9] if x.isdigit()]
                    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                    total = sum(vals)
                    prev = _LAST_CPU_TIMES
                    _LAST_CPU_TIMES = (idle, total)
                    if prev is not None:
                        d_tot = total - prev[1]
                        d_idle = idle - prev[0]
                        if d_tot > 0:
                            _LAST_CPU_PCT = round(max(0.0, min(100.0, 100.0 * (d_tot - d_idle) / d_tot)), 1)
                    return _LAST_CPU_PCT
            elif sys_low == "darwin":
                res = subprocess.run(["ps", "-A", "-o", "%cpu"], capture_output=True, text=True, timeout=1.5)
                if res.returncode == 0:
                    tot_cpu = 0.0
                    for ln in res.stdout.splitlines()[1:]:
                        v = _safe_float(ln, -1.0)
                        if v >= 0.0:
                            tot_cpu += v
                    cores = max(1, int(os.cpu_count() or 1))
                    _LAST_CPU_PCT = round(max(0.0, min(100.0, tot_cpu / cores)), 1)
                    return _LAST_CPU_PCT
        except Exception:
            pass
        return _LAST_CPU_PCT


def check_v100_driver_compatibility(hw: dict[str, Any], edition: str | None = None) -> dict[str, Any]:
    """Dedicated Tesla V100 (sm_70 Volta) Windows & Linux driver compatibility evaluator."""
    ed = (edition or platform.system()).lower()
    if ed in ("darwin", "mac", "osx"):
        ed = "macos"
    elif ed != "linux":
        ed = "windows"

    has_volta = bool(hw.get("has_volta_gpu")) or any(
        g.get("volta_revive_supported") or detect_volta_gpu(str(g.get("name") or ""), str(g.get("device_hex") or ""))
        for g in (hw.get("bare_gpus") or hw.get("gpus") or [])
    )
    drv_ver = str(hw.get("driver_version") or "").strip()
    drv_num = parse_driver_num(drv_ver)
    branch = int(drv_num) if drv_num > 0 else 0
    flavor = hw.get("nvidia_kernel_flavor")

    if not has_volta:
        return {
            "has_volta": False,
            "compatible": True,
            "status": "not_applicable",
            "recommended_series": "",
            "warning": "",
            "optimizations": [],
        }

    optimizations = [
        "强制 --dtype float16（禁用 Volta sm_70 不支持的 BF16）",
        "自动切换 Volta 兼容注意力（禁用 FA2 / Marlin sm_80+ 算子）",
        "支持 --enforce-eager 稳定模式与 2GB PTX JIT 缓存",
    ]
    if ed == "windows":
        recommended = "NVIDIA R550 / R566 / R572 / R580 Data Center 或 Studio 驱动（CUDA 12.x）"
        if branch <= 0:
            return {
                "has_volta": True,
                "compatible": False,
                "status": "missing_driver",
                "recommended_series": recommended,
                "warning": "检测到 Tesla V100，尚未安装 Windows NVIDIA 驱动。建议安装 R550 / R566 / R572 系列。",
                "optimizations": optimizations,
            }
        if branch < 525:
            return {
                "has_volta": True,
                "compatible": False,
                "status": "too_old",
                "recommended_series": recommended,
                "warning": f"Windows V100 当前驱动 {drv_ver} 过旧（不支持 CUDA 12），请升级至 {recommended}。",
                "optimizations": optimizations,
            }
        if branch > 580:
            return {
                "has_volta": True,
                "compatible": False,
                "status": "too_new_volta_dropped",
                "recommended_series": recommended,
                "warning": f"Windows V100 当前驱动 {drv_ver} (R{branch}) 可能已移除 Volta sm_70 支持，建议回退至 {recommended}。",
                "optimizations": optimizations,
            }
        return {
            "has_volta": True,
            "compatible": True,
            "status": "ok",
            "recommended_series": recommended,
            "warning": "",
            "optimizations": optimizations,
        }

    # Linux V100
    recommended = "nvidia-driver-580（专有内核模块，不可使用 -open 版）"
    if branch <= 0:
        return {
            "has_volta": True,
            "compatible": False,
            "status": "missing_driver",
            "recommended_series": recommended,
            "warning": f"检测到 Tesla V100，请安装 {recommended}。",
            "optimizations": optimizations,
        }
    if flavor == "open":
        return {
            "has_volta": True,
            "compatible": False,
            "status": "open_kernel_incompatible",
            "recommended_series": recommended,
            "warning": "Tesla V100 (Volta) 不支持 NVIDIA 开放内核模块，请切换为专有内核驱动 nvidia-driver-580。",
            "optimizations": optimizations,
        }
    if branch > 580:
        return {
            "has_volta": True,
            "compatible": False,
            "status": "too_new_volta_dropped",
            "recommended_series": recommended,
            "warning": f"Linux 驱动 {drv_ver} 超过 R580，Volta 架构可能掉卡，建议锁定 {recommended}。",
            "optimizations": optimizations,
        }
    if branch < 535:
        return {
            "has_volta": True,
            "compatible": False,
            "status": "too_old",
            "recommended_series": recommended,
            "warning": f"Linux 驱动 {drv_ver} 偏旧，建议升级至 {recommended}。",
            "optimizations": optimizations,
        }
    return {
        "has_volta": True,
        "compatible": True,
        "status": "ok",
        "recommended_series": recommended,
        "warning": "" if branch == 580 else f"当前专有驱动 {drv_ver} 可用（推荐 R580 专有版以获得最佳兼容）。",
        "optimizations": optimizations,
    }


def _find_bundled_cudart_paths(cfg: Any = None) -> list[dict[str, str]]:
    """Locate bundled CUDA runtime shared libraries inside CosmicVLLM managed runtimes or PyTorch."""
    found: list[dict[str, str]] = []
    seen: set[str] = set()
    search_roots: list[tuple[str, Path]] = []
    try:
        from .config import default_data_dir, default_runtimes_dir
        rt_root = default_runtimes_dir()
        search_roots.append(("managed_standard", rt_root / "standard"))
        search_roots.append(("managed_vllm", rt_root / "vllm"))
        search_roots.append(("managed_turbo", rt_root / "turbo"))
        search_roots.append(("managed_cuda", rt_root / "cuda"))
        alt_rt = default_data_dir() / "runtimes"
        if alt_rt != rt_root:
            search_roots.append(("data_standard", alt_rt / "standard"))
    except Exception:
        pass
    if cfg is not None:
        try:
            bins = cfg.resolved_binaries()
            for key in ("llamacpp", "vllm_python", "freetoken"):
                p = bins.get(key)
                if p and os.path.isfile(p):
                    pp = Path(p).resolve().parent
                    search_roots.append((key, pp))
                    if key in ("vllm_python", "freetoken"):
                        search_roots.append((f"{key}_venv", pp.parent))
        except Exception:
            pass

    for source, root in search_roots:
        if not root.is_dir():
            continue
        patterns = ("cudart64_*.dll", "cublas64_*.dll") if os.name == "nt" else ("libcudart.so*", "libcublas.so*")
        # Check direct files + nvidia/cuda_runtime/lib inside venvs (bounded, no deep walk)
        candidate_dirs = [root, root / "lib", root / "bin"]
        for pat_dir in ("Lib/site-packages/nvidia/cuda_runtime/bin", "Lib/site-packages/nvidia/cuda_runtime/lib",
                        "lib/python*/site-packages/nvidia/cuda_runtime/lib",
                        "Lib/site-packages/torch/lib", "lib/python*/site-packages/torch/lib"):
            if "*" in pat_dir:
                for hit in root.glob(pat_dir):
                    if hit.is_dir():
                        candidate_dirs.append(hit)
            else:
                d = root / pat_dir
                if d.is_dir():
                    candidate_dirs.append(d)
        for cdir in candidate_dirs:
            if not cdir.is_dir():
                continue
            for pat in patterns:
                for lib in cdir.glob(pat):
                    if lib.is_file():
                        s = str(lib)
                        if s not in seen:
                            seen.add(s)
                            ver = ""
                            m = re.search(r"cudart64_(\d+)", lib.name, re.I)
                            if m:
                                vraw = m.group(1)
                                ver = f"{vraw[:-1]}.{vraw[-1]}" if len(vraw) >= 3 else vraw
                            else:
                                m2 = re.search(r"libcudart\.so\.(\d+(?:\.\d+)?)", lib.name)
                                if m2:
                                    ver = m2.group(1)
                            found.append({"source": source, "path": s, "name": lib.name, "version": ver})
                            break
    return found


def detect_cuda_environment(
    cfg: Any = None,
    hw: dict[str, Any] | None = None,
    edition: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Independently probe CUDA Toolkit (nvcc / CUDA_PATH), bundled cudart runtime, and driver max CUDA."""
    ed = (edition or platform.system()).lower()
    if ed in ("darwin", "mac", "osx"):
        ed = "macos"
    elif ed != "linux":
        ed = "windows"

    if ed == "macos" or (hw and hw.get("is_apple_silicon")):
        return {
            "id": "cuda_toolkit",
            "applicable": False,
            "ready": True,
            "runtime_ready": True,
            "toolkit_installed": False,
            "nvcc_path": None,
            "nvcc_version": None,
            "cuda_path": None,
            "driver_max_cuda": hw.get("cuda_version") if hw else "Metal",
            "bundled_cudart": [],
            "available_installations": [],
            "active_version": "Metal",
            "status": "ok",
            "status_label": "Apple Metal 原生就绪",
            "message": "macOS 使用 Apple Metal 统一内存加速，无需 CUDA。",
            "warnings": [],
        }

    pref_path = str(getattr(cfg, "preferred_cuda_path", "") or "").strip() if cfg else ""
    pref_ver = str(getattr(cfg, "preferred_cuda_version", "") or "").strip() if cfg else ""
    drv_cuda = str((hw or {}).get("cuda_version") or "").strip() or None
    cache_key = f"{ed}|{pref_path}|{pref_ver}|{drv_cuda}"
    now = time.time()
    if not force and _CUDA_ENV_CACHE["data"] is not None and _CUDA_ENV_CACHE["key"] == cache_key and (now - _CUDA_ENV_CACHE["ts"]) < 15.0:
        return dict(_CUDA_ENV_CACHE["data"])

    # 1. Discover installed CUDA Toolkit directories
    installations: list[dict[str, str]] = []
    seen_roots: set[str] = set()
    cand_roots: list[Path] = []
    if pref_path:
        cand_roots.append(Path(pref_path))
    for env_k in ("CUDA_HOME", "CUDA_PATH"):
        v = (os.environ.get(env_k) or "").strip()
        if v:
            cand_roots.append(Path(v))
    if os.name == "nt":
        tk_base = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if tk_base.is_dir():
            for child in sorted(tk_base.iterdir(), reverse=True):
                if child.is_dir():
                    cand_roots.append(child)
    else:
        for base in (Path("/usr/local"), Path("/opt")):
            if base.is_dir():
                for child in sorted(base.glob("cuda*"), reverse=True):
                    if child.is_dir():
                        cand_roots.append(child)

    nvcc_name = "nvcc.exe" if os.name == "nt" else "nvcc"
    nvcc_path: str | None = None
    cuda_path: str | None = None
    for root in cand_roots:
        try:
            real = str(root.resolve())
        except OSError:
            real = str(root)
        if real in seen_roots or not root.is_dir():
            continue
        nv = root / "bin" / nvcc_name
        if nv.is_file():
            seen_roots.add(real)
            m_ver = re.search(r"(\d+\.\d+)", root.name)
            installations.append({
                "path": str(root),
                "nvcc": str(nv),
                "version": m_ver.group(1) if m_ver else "",
            })
            if not nvcc_path:
                nvcc_path = str(nv)
                cuda_path = str(root)

    if not nvcc_path:
        which_nv = shutil.which("nvcc")
        if which_nv and os.path.isfile(which_nv):
            nvcc_path = which_nv
            cuda_path = str(Path(which_nv).resolve().parent.parent)
            if cuda_path not in seen_roots:
                installations.append({"path": cuda_path, "nvcc": nvcc_path, "version": ""})

    nvcc_ver: str | None = None
    if nvcc_path:
        try:
            res = subprocess.run(
                [nvcc_path, "--version"],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=4,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            txt = (res.stdout or "") + "\n" + (res.stderr or "")
            m = re.search(r"release\s+(\d+\.\d+(?:\.\d+)?)", txt, re.I)
            if m:
                nvcc_ver = m.group(1)
                if installations and not installations[0]["version"]:
                    installations[0]["version"] = nvcc_ver
        except Exception:
            pass

    # 2. Detect bundled cudart / runtime libraries
    bundled = _find_bundled_cudart_paths(cfg)
    bundled_ver = next((b["version"] for b in bundled if b.get("version")), None)
    toolkit_installed = bool(nvcc_path)
    runtime_ready = bool(bundled or toolkit_installed or drv_cuda)

    warnings: list[str] = []
    if nvcc_ver and drv_cuda:
        if parse_driver_num(nvcc_ver) > parse_driver_num(drv_cuda) + 0.05:
            warnings.append(f"CUDA Toolkit ({nvcc_ver}) 高于当前驱动支持上限 (CUDA {drv_cuda})，建议切换低版本 CUDA 或升级驱动。")

    active_ver = nvcc_ver or bundled_ver or drv_cuda
    has_gpu = bool((hw or {}).get("gpus") or (hw or {}).get("bare_gpus"))
    if toolkit_installed:
        status = "warn" if warnings else "ok"
        label = f"Toolkit {nvcc_ver or '已装'} · 就绪"
        msg = f"CUDA Toolkit {nvcc_ver or ''} ({cuda_path or nvcc_path}) · 驱动最高支持 CUDA {drv_cuda or '未知'}"
    elif bundled:
        status = "ok"
        label = f"内置运行库 CUDA {bundled_ver or drv_cuda or '12'} · 就绪"
        msg = f"已检测到内置 CUDA 运行库（推理免装完整 Toolkit）；驱动最高支持 CUDA {drv_cuda or '未知'}"
    elif drv_cuda:
        status = "ok"
        label = f"驱动支持 CUDA {drv_cuda} · 可推理"
        msg = f"驱动支持最高 CUDA {drv_cuda}；如需源码编译/JIT 可选装 CUDA Toolkit"
    else:
        status = "warn" if has_gpu else "idle"
        label = "未检测到 CUDA" if has_gpu else "无 NVIDIA GPU"
        msg = "未检测到 CUDA Toolkit 或内置运行库，请先安装显卡驱动或一键配置 CUDA 环境。" if has_gpu else "当前无 NVIDIA GPU，无需 CUDA。"

    result = {
        "id": "cuda_toolkit",
        "applicable": True,
        "ready": bool(runtime_ready and not warnings),
        "runtime_ready": runtime_ready,
        "toolkit_installed": toolkit_installed,
        "nvcc_path": nvcc_path,
        "nvcc_version": nvcc_ver,
        "cuda_path": cuda_path,
        "preferred_cuda_path": pref_path,
        "preferred_cuda_version": pref_ver,
        "driver_max_cuda": drv_cuda,
        "bundled_cudart": bundled[:6],
        "available_installations": installations,
        "active_version": active_ver,
        "status": status,
        "status_label": label,
        "message": msg,
        "warnings": warnings,
    }
    _CUDA_ENV_CACHE.update(ts=now, key=cache_key, data=dict(result))
    return result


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


def _query_disks_cached(paths: list[str], force: bool = False) -> list[dict[str, Any]]:
    key = tuple(paths)
    now = time.time()
    if not force:
        with _DISK_CACHE_LOCK:
            if _DISK_CACHE["data"] is not None and _DISK_CACHE["key"] == key and (now - _DISK_CACHE["ts"]) < 30.0:
                return list(_DISK_CACHE["data"])
    disks = query_disks(paths)
    with _DISK_CACHE_LOCK:
        _DISK_CACHE.update(ts=now, key=key, data=list(disks))
    return disks


def get_hardware_snapshot(extra_paths: list[str] | None = None, force: bool = False) -> dict[str, Any]:
    with _SNAPSHOT_LOCK:
        return _read_snapshot(extra_paths, force)


def _read_snapshot(extra_paths: list[str] | None, force: bool) -> dict[str, Any]:
    if not force and _CACHE["data"] is not None and time.time() - _CACHE["ts"] < 4.0:
        return _CACHE["data"]

    gpus, cuda_ver = query_gpus(force=force)
    physical, pci_ok = ([], True) if platform.system() == "Darwin" else _pci_inventory(force)
    bare_gpus, consistent = _merge_boards(gpus, physical)
    if not consistent and not force and pci_ok:
        # PCI may be up to 30 seconds older than the last driver poll.
        physical, pci_ok = _pci_inventory(True)
        bare_gpus, consistent = _merge_boards(gpus, physical)
    if not consistent:
        # Do not hand a mismatched board back to direct query_gpus() callers.
        with _NVSMI_LOCK:
            _LAST_GPU_CACHE.update(ts=0.0, gpus=[], cuda_ver=None)
    complete = pci_ok and consistent and not _NVSMI_DEGRADED
    gpus = [g for g in bare_gpus if g["compute_available"]]
    unavailable = [g for g in bare_gpus if not g["compute_available"]]
    kernel = _kernel_flavor()
    for card in unavailable:
        card["reason"] = ("Volta 需要 NVIDIA 专有内核驱动，当前为开放版。"
                          if kernel == "open" and card.get("volta_revive_supported")
                          else "系统已识别，NVIDIA 驱动尚未提供计算设备。")
    targets = {g.get("hyper_core_target") or detect_hyper_core_target(
        str(g.get("name") or ""), str(g.get("device_hex") or "")) for g in gpus}
    now = time.time()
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

    drv_ver: str | None = gpus[0]["driver_version"] if gpus else None
    drv_installed = bool(gpus and gpus[0].get("driver_version"))
    drv_mode: str | None = None
    if not drv_installed and not is_apple and not _NVSMI_DEGRADED:
        if os.name == "nt":
            win_reg = _windows_registry_nvidia_driver()
            if win_reg.get("installed"):
                drv_installed = True
                drv_ver = win_reg.get("version") or drv_ver
                drv_mode = win_reg.get("mode")
        elif platform.system() == "Linux":
            proc_ver = _linux_proc_driver_version()
            if proc_ver:
                drv_installed = True
                drv_ver = proc_ver
                drv_mode = kernel

    has_volta = any(
        g.get("volta_revive_supported") or detect_volta_gpu(str(g.get("name") or ""), str(g.get("device_hex") or ""))
        for g in bare_gpus
    )
    snap = {
        "hostname": platform.node(),
        "os": platform.system(),
        "os_release": platform.release(),
        "arch": platform.machine(),
        "cpu_model": query_cpu_model(),
        "cpu_count": os.cpu_count() or 1,
        "cpu_usage_pct": query_cpu_percent(),
        "cuda_version": cuda_ver if gpus else None,
        "driver_version": drv_ver,
        "driver_installed": drv_installed,
        "driver_mode": drv_mode or ("WDDM" if (os.name == "nt" and drv_installed) else kernel),
        "gpu_driver_degraded": _NVSMI_DEGRADED,
        "gpu_inventory_complete": complete,
        "nvidia_kernel_flavor": kernel,
        "is_apple_silicon": is_apple,
        "unified_memory": is_apple,
        "has_volta_gpu": has_volta,
        "volta_driver_ok": complete and bool(gpus) and not any(g.get("volta_revive_supported") for g in unavailable)
        and kernel != "open" and (
            (525 <= parse_driver_num(gpus[0].get("driver_version")) <= 580.99)
            if os.name == "nt"
            else (580 <= parse_driver_num(gpus[0].get("driver_version")) < 581)
        ),
        "hyper_core_target": next((t for t in ("rtx5090", "dgx_spark", "v100") if t in targets), None),
        "gpus": gpus,
        "bare_gpus": bare_gpus,
        "unavailable_gpus": unavailable,
        "gpu_count": len(bare_gpus),
        "compute_gpu_count": len(gpus),
        "total_vram_gib": total_vram_gib,
        "free_vram_gib": free_vram_gib,
        "used_vram_gib": used_vram_gib,
        "ram": ram,
        "unified_budget_gib": round(ram["total_gib"], 1) if is_apple else round(total_vram_gib + ram["total_gib"], 1),
        "disks": _query_disks_cached(disk_paths, force=force),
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
    if not is_apple and "CUDA_VISIBLE_DEVICES" in os.environ:
        from .parallel import selected_hardware
        vram_gib = selected_hardware(hw, None)["total_vram_gib"]
    low = name.lower()

    if is_apple:
        if size_gib <= 0:
            return {
                "fit": "unknown",
                "badge": "查看文件规格",
                "recommended_mode": "max_speed",
                "recommended_engine": "极速模式",
            }
        # Apple Silicon shares one unified memory pool (vram_gib ≈ 75–82% Metal GPU ceiling)
        if vram_gib > 0 and size_gib <= max(0.0, vram_gib - 1.2):
            return {
                "fit": "full_vram",
                "badge": f"权重预计可放入统一内存 ({size_gib:.1f} GiB)",
                "recommended_mode": "max_speed",
                "recommended_engine": "极速模式",
            }
        if ram_gib > 0 and size_gib <= max(vram_gib, ram_gib - 2.0):
            return {
                "fit": "hybrid_ok",
                "badge": f"需缩小上下文并检查统一内存 ({size_gib:.1f} GiB)",
                "recommended_mode": "balanced",
                "recommended_engine": "中档模式",
            }
        return {
            "fit": "overflow",
            "badge": f"需 {size_gib:.0f} GiB+ 统一内存" + (" (支持 SSD 流式)" if is_moe else ""),
            "recommended_mode": "memory_tier",
            "recommended_engine": "极致模式",
        }

    if size_gib <= 0:
        return {
            "fit": "unknown",
            "badge": "查看文件规格",
            "recommended_mode": "balanced",
            "recommended_engine": "极速模式" if is_moe else "中档模式",
        }

    if vram_gib > 0 and size_gib <= (vram_gib - 1.8):
        return {
            "fit": "full_vram",
            "badge": f"权重预计可放入显存 ({size_gib:.1f} GiB)",
            "recommended_mode": "max_speed",
            "recommended_engine": "原装 vLLM" if low.endswith("safetensors") else "极速模式",
        }

    usable_pool = vram_gib + max(ram_gib - 8.0, 0.0)
    if size_gib <= usable_pool:
        return {
            "fit": "hybrid_ok",
            "badge": f"需配合系统内存 ({size_gib:.1f} GiB)",
            "recommended_mode": "balanced" if is_moe else "memory_tier",
            "recommended_engine": "中档模式" if is_moe else "极致模式",
        }

    return {
        "fit": "overflow",
        "badge": f"需 {size_gib:.0f} GiB+ 显存/内存",
        "recommended_mode": "memory_tier",
        "recommended_engine": "极致模式",
    }
