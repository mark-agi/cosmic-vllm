"""Zero-dependency Windows CUDA / cuBLAS GPU Burn executor and telemetry poller.

Uses Python `ctypes` (`nvcuda.dll` + `cublas64_12.dll` / `cublas64_11.dll` / `cublas64_13.dll`)
to drive FP32 matrix multiplication (`cublasSgemm_v2`) with output verification, OR executes a
SHA-256-verified prebuilt `cosmic-gpu-burn.exe` without requiring `torch` or `cupy`.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .board_health import diff_whea_events, read_whea_status
from .diagnostic_probes import _result

_CORE_CUTOFF_C = 82
_HBM_CUTOFF_C = 88
_UUID_RE = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_CUBLAS_DLLS = ("cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll", "cublas64_10.dll")


def parse_temp_c(raw: str | None) -> int | None:
    """Parse an nvidia-smi temperature cell; returns None on [N/A] or non-numeric values."""
    txt = str(raw or "").strip()
    if not txt:
        return None
    low = txt.lower()
    if low in {"n/a", "[n/a]", "[not supported]", "not supported", "err!", "unknown"}:
        return None
    if txt.isdigit():
        return int(txt)
    try:
        val = int(round(float(txt)))
        return val if val >= 0 else None
    except ValueError:
        return None


def _nvidia_smi_path() -> str:
    if os.name == "nt":
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        cand = Path(system_root) / "System32" / "nvidia-smi.exe"
        if cand.is_file():
            return str(cand)
        return "nvidia-smi"
    return "/usr/bin/nvidia-smi"


def poll_nvidia_smi(uuids: list[str]) -> dict[str, Any]:
    """Poll per-GPU power, temperatures ([N/A]-safe HBM), throttle flags, volatile ECC, and clocks."""
    empty = {
        "ok": True if not uuids else False,
        "tot_w": 0.0,
        "max_core": 0,
        "max_hbm": None,
        "min_free_mib": 0,
        "power_brake": False,
        "thermal_throttle": False,
        "ecc_ue": 0,
        "card_count": 0,
        "gpus": [],
    }
    if not uuids:
        return empty
    smi = _nvidia_smi_path()
    cmd = [
        smi,
        "-i", ",".join(uuids),
        "--query-gpu=uuid,index,power.draw,temperature.gpu,temperature.memory,"
        "clocks_throttle_reasons.hw_power_brake_slowdown,clocks_throttle_reasons.hw_thermal_slowdown,"
        "ecc.errors.uncorrected.volatile.total,memory.free,clocks.current.graphics,clocks.current.memory",
        "--format=csv,noheader,nounits",
    ]
    try:
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            errors="replace",
            timeout=4,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
        if res.returncode != 0:
            return empty
    except (OSError, subprocess.SubprocessError):
        return empty

    tot_w = 0.0
    max_core = 0
    max_hbm: int | None = None
    free_vals: list[int] = []
    power_brake = False
    thermal_throttle = False
    ecc_ue = 0
    gpus: list[dict[str, Any]] = []
    seen: set[str] = set()

    for line in res.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9 or parts[0] not in uuids:
            continue
        gpu_uuid = parts[0]
        seen.add(gpu_uuid)
        idx = int(parts[1]) if parts[1].isdigit() else 0
        watts = 0.0
        try:
            watts = float(parts[2])
            tot_w += watts
        except ValueError:
            pass
        core_c = parse_temp_c(parts[3])
        if core_c is not None:
            max_core = max(max_core, core_c)
        hbm_c = parse_temp_c(parts[4])
        if hbm_c is not None:
            max_hbm = hbm_c if max_hbm is None else max(max_hbm, hbm_c)
        pb = parts[5].lower() == "active"
        tt = parts[6].lower() == "active"
        power_brake = power_brake or pb
        thermal_throttle = thermal_throttle or tt
        ue = int(parts[7]) if parts[7].isdigit() else 0
        ecc_ue += ue
        free_mib = int(parts[8]) if parts[8].isdigit() else 0
        if parts[8].isdigit():
            free_vals.append(free_mib)
        sm_clk = int(parts[9]) if len(parts) > 9 and parts[9].isdigit() else None
        mem_clk = int(parts[10]) if len(parts) > 10 and parts[10].isdigit() else None
        gpus.append({
            "uuid": gpu_uuid,
            "index": idx,
            "watts": round(watts, 1),
            "core_temp_c": core_c,
            "hbm_temp_c": hbm_c,
            "power_brake": pb,
            "thermal_throttle": tt,
            "ecc_ue": ue,
            "free_mib": free_mib,
            "sm_clock_mhz": sm_clk,
            "mem_clock_mhz": mem_clk,
        })

    return {
        "ok": len(seen) == len(uuids),
        "tot_w": round(tot_w, 1),
        "max_core": max_core,
        "max_hbm": max_hbm,
        "min_free_mib": min(free_vals) if free_vals else 0,
        "power_brake": power_brake,
        "thermal_throttle": thermal_throttle,
        "ecc_ue": ecc_ue,
        "card_count": len(seen),
        "gpus": gpus,
    }


def poll_windows_whea_errors() -> dict[str, Any]:
    """Poll Windows WHEA hardware error events via PowerShell CIM / WinEvent."""
    return read_whea_status()


def verified_windows_burn_exe(root: Path) -> Path | None:
    """Return path to SHA-256 verified prebuilt cosmic-gpu-burn.exe if installed and intact."""
    folder = root.absolute() / "gpu-burn"
    exe = folder / "cosmic-gpu-burn.exe"
    manifest_file = folder / "factory-build.json"
    try:
        if not exe.is_file() or not manifest_file.is_file():
            return None
        info = exe.lstat()
        m_info = manifest_file.lstat()
        if not stat.S_ISREG(info.st_mode) or not stat.S_ISREG(m_info.st_mode):
            return None
        if not 0 < info.st_size <= 32 * 1024**2 or m_info.st_size > 4096:
            return None
        manifest = json.loads(manifest_file.read_bytes())
        expected = str(manifest.get("cosmic-gpu-burn.exe") or manifest.get("sha256") or "").lower()
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            return None
        actual = hashlib.sha256(exe.read_bytes()).hexdigest().lower()
        if actual != expected:
            return None
        return exe
    except (OSError, ValueError, TypeError):
        return None


def _configure_kernel32_job_api(k32: Any) -> None:
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    k32.CreateJobObjectW.restype = ctypes.c_void_p
    k32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    k32.SetInformationJobObject.restype = ctypes.c_int
    k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k32.AssignProcessToJobObject.restype = ctypes.c_int
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_int


def assign_win_job_object(proc: subprocess.Popen) -> int | None:
    """Attach a Windows child process to a Job Object with KILL_ON_JOB_CLOSE."""
    if os.name != "nt" or proc is None or proc.poll() is not None:
        return None
    try:
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        _configure_kernel32_job_api(k32)
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [("ReadOperationCount", ctypes.c_uint64), ("WriteOperationCount", ctypes.c_uint64),
                        ("OtherOperationCount", ctypes.c_uint64), ("ReadTransferCount", ctypes.c_uint64),
                        ("WriteTransferCount", ctypes.c_uint64), ("OtherTransferCount", ctypes.c_uint64)]

        class _BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", ctypes.c_uint32), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_uint32),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32),
                        ("SchedulingClass", ctypes.c_uint32)]

        class _EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", _BASIC_LIMIT_INFORMATION),
                        ("IoInfo", _IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        info = _EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        # JobObjectExtendedLimitInformation == 9
        job_ptr = ctypes.c_void_p(job)
        if not k32.SetInformationJobObject(job_ptr, 9, ctypes.byref(info), ctypes.sizeof(info)):
            k32.CloseHandle(job_ptr)
            return None
        proc_handle = ctypes.c_void_p(int(proc._handle))  # type: ignore[attr-defined]
        if not k32.AssignProcessToJobObject(job_ptr, proc_handle):
            k32.CloseHandle(job_ptr)
            return None
        return int(job)
    except Exception:
        return None


def close_win_job_object(job_handle: int | None) -> None:
    if os.name == "nt" and job_handle:
        try:
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            _configure_kernel32_job_api(k32)
            k32.CloseHandle(ctypes.c_void_p(job_handle))
        except Exception:
            pass


def _load_cuda_and_cublas() -> tuple[Any, Any]:
    """Load nvcuda.dll and a compatible cublas64_*.dll via ctypes."""
    if os.name != "nt":
        raise RuntimeError("Windows CUDA ctypes burn requires Windows OS")
    nvcuda = ctypes.WinDLL("nvcuda.dll")  # type: ignore[attr-defined]
    cublas = None
    search_dirs: list[Path] = []
    cuda_path = os.environ.get("CUDA_PATH") or ""
    if cuda_path:
        search_dirs.append(Path(cuda_path) / "bin")
    prog_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
    if prog_files.is_dir():
        for ver_dir in sorted(prog_files.iterdir(), reverse=True):
            if (ver_dir / "bin").is_dir():
                search_dirs.append(ver_dir / "bin")

    for dll_name in _CUBLAS_DLLS:
        try:
            cublas = ctypes.WinDLL(dll_name)  # type: ignore[attr-defined]
            break
        except OSError:
            for d in search_dirs:
                cand = d / dll_name
                if cand.is_file():
                    try:
                        cublas = ctypes.WinDLL(str(cand))  # type: ignore[attr-defined]
                        break
                    except OSError:
                        continue
            if cublas is not None:
                break
    if cublas is None:
        raise OSError("未找到 cublas64_11/12/13.dll，请安装 CUDA Runtime 或放置已校验的 cosmic-gpu-burn.exe。")
    return nvcuda, cublas


def _choose_matrix_dim(mem_mib: int) -> int:
    """Choose square FP32 matrix dimension N fitting comfortably in mem_mib (3 matrices: A, B, C, C_ref)."""
    # 4 matrices of N*N float32 = 16 * N^2 bytes
    budget_bytes = max(128, int(mem_mib)) * 1024 * 1024
    max_n = int((budget_bytes / 16.0) ** 0.5)
    # Align to 256 for Tensor Core / cuBLAS SGEMM efficiency, bounded [1024, 8192]
    n = max(1024, min(8192, (max_n // 256) * 256))
    return n


def run_ctypes_burn_loop(
    ordinal: int,
    duration_s: int,
    *,
    mem_mib: int = 1280,
    cancel: threading.Event | None = None,
    matrix_dim: int | None = None,
    progress_cb: Any = None,
) -> dict[str, Any]:
    """Execute real FP32 cuBLAS SGEMM compute + result comparison on Windows via ctypes."""
    nvcuda, cublas = _load_cuda_and_cublas()
    n = int(matrix_dim or _choose_matrix_dim(mem_mib))
    count = n * n
    byte_size = count * ctypes.sizeof(ctypes.c_float)

    # Configure signatures
    nvcuda.cuInit.argtypes = [ctypes.c_uint]
    nvcuda.cuInit.restype = ctypes.c_int
    nvcuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    nvcuda.cuDeviceGet.restype = ctypes.c_int
    cu_ctx_create = getattr(nvcuda, "cuCtxCreate_v2", None) or getattr(nvcuda, "cuCtxCreate")
    cu_ctx_create.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
    cu_ctx_create.restype = ctypes.c_int
    cu_ctx_destroy = getattr(nvcuda, "cuCtxDestroy_v2", None) or getattr(nvcuda, "cuCtxDestroy")
    cu_ctx_destroy.argtypes = [ctypes.c_void_p]
    cu_ctx_destroy.restype = ctypes.c_int
    cu_mem_alloc = getattr(nvcuda, "cuMemAlloc_v2", None) or getattr(nvcuda, "cuMemAlloc")
    cu_mem_alloc.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    cu_mem_alloc.restype = ctypes.c_int
    cu_mem_free = getattr(nvcuda, "cuMemFree_v2", None) or getattr(nvcuda, "cuMemFree")
    cu_mem_free.argtypes = [ctypes.c_uint64]
    cu_mem_free.restype = ctypes.c_int
    cu_htod = getattr(nvcuda, "cuMemcpyHtoD_v2", None) or getattr(nvcuda, "cuMemcpyHtoD")
    cu_htod.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    cu_htod.restype = ctypes.c_int
    cu_dtoh = getattr(nvcuda, "cuMemcpyDtoH_v2", None) or getattr(nvcuda, "cuMemcpyDtoH")
    cu_dtoh.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    cu_dtoh.restype = ctypes.c_int
    nvcuda.cuCtxSynchronize.argtypes = []
    nvcuda.cuCtxSynchronize.restype = ctypes.c_int

    cublas_create = getattr(cublas, "cublasCreate_v2", None) or getattr(cublas, "cublasCreate")
    cublas_create.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    cublas_create.restype = ctypes.c_int
    cublas_destroy = getattr(cublas, "cublasDestroy_v2", None) or getattr(cublas, "cublasDestroy")
    cublas_destroy.argtypes = [ctypes.c_void_p]
    cublas_destroy.restype = ctypes.c_int
    cublas_sgemm = getattr(cublas, "cublasSgemm_v2", None) or getattr(cublas, "cublasSgemm")
    cublas_sgemm.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint64, ctypes.c_int,
    ]
    cublas_sgemm.restype = ctypes.c_int

    def _chk(rc: int, label: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{label} failed (code {rc})")

    _chk(nvcuda.cuInit(0), "cuInit")
    dev = ctypes.c_int(0)
    _chk(nvcuda.cuDeviceGet(ctypes.byref(dev), int(ordinal)), "cuDeviceGet")
    ctx = ctypes.c_void_p()
    _chk(cu_ctx_create(ctypes.byref(ctx), 0, dev.value), "cuCtxCreate")

    d_a = ctypes.c_uint64(0)
    d_b = ctypes.c_uint64(0)
    d_c = ctypes.c_uint64(0)
    handle = ctypes.c_void_p()
    try:
        _chk(cu_mem_alloc(ctypes.byref(d_a), byte_size), "cuMemAlloc(A)")
        _chk(cu_mem_alloc(ctypes.byref(d_b), byte_size), "cuMemAlloc(B)")
        _chk(cu_mem_alloc(ctypes.byref(d_c), byte_size), "cuMemAlloc(C)")

        # Initialize deterministic non-zero matrices: A = 0.01, B = 0.02 => C_ij = 0.0002 * n
        host_a = (ctypes.c_float * count)()
        host_b = (ctypes.c_float * count)()
        # Fast pattern fill via slice or sample
        row_a = (ctypes.c_float * n)(*([0.01] * n))
        row_b = (ctypes.c_float * n)(*([0.02] * n))
        row_bytes = n * ctypes.sizeof(ctypes.c_float)
        base_a = ctypes.addressof(host_a)
        base_b = ctypes.addressof(host_b)
        for r in range(n):
            ctypes.memmove(base_a + r * row_bytes, row_a, row_bytes)
            ctypes.memmove(base_b + r * row_bytes, row_b, row_bytes)
        _chk(cu_htod(d_a.value, host_a, byte_size), "cuMemcpyHtoD(A)")
        _chk(cu_htod(d_b.value, host_b, byte_size), "cuMemcpyHtoD(B)")
        _chk(cublas_create(ctypes.byref(handle)), "cublasCreate")

        host_c = (ctypes.c_float * count)()
        alpha = ctypes.c_float(1.0)
        beta = ctypes.c_float(0.0)
        expected_val = 0.01 * 0.02 * n
        tol = max(1e-2, abs(expected_val) * 1e-3)

        iterations = 0
        errors = 0
        t0 = time.monotonic()
        deadline = t0 + max(1, int(duration_s))
        sample_stride = max(1, count // 64)

        while time.monotonic() < deadline:
            if cancel is not None and cancel.is_set():
                break
            for _ in range(3):
                _chk(
                    cublas_sgemm(
                        handle, 0, 0, n, n, n,
                        ctypes.byref(alpha), d_a.value, n, d_b.value, n,
                        ctypes.byref(beta), d_c.value, n,
                    ),
                    "cublasSgemm",
                )
                iterations += 1
            _chk(nvcuda.cuCtxSynchronize(), "cuCtxSynchronize")
            _chk(cu_dtoh(host_c, d_c.value, byte_size), "cuMemcpyDtoH(C)")
            for idx in range(0, count, sample_stride):
                if abs(float(host_c[idx]) - expected_val) > tol:
                    errors += 1
            if progress_cb is not None:
                progress_cb(iterations, errors, time.monotonic() - t0)

        elapsed = max(1e-4, time.monotonic() - t0)
        gflops = (2.0 * (n ** 3) * iterations) / elapsed / 1e9
        return {
            "ok": errors == 0 and iterations > 0,
            "iterations": iterations,
            "errors": errors,
            "matrix_dim": n,
            "mem_mib": round((3 * byte_size) / (1024 * 1024), 1),
            "elapsed_s": round(elapsed, 2),
            "gflops": round(gflops, 1),
        }
    finally:
        if handle.value:
            try:
                cublas_destroy(handle)
            except Exception:
                pass
        for ptr in (d_a, d_b, d_c):
            if ptr.value:
                try:
                    cu_mem_free(ptr.value)
                except Exception:
                    pass
        if ctx.value:
            try:
                cu_ctx_destroy(ctx)
            except Exception:
                pass


def start_windows_burn_process(
    uuids: list[str],
    indices: list[int],
    duration_s: int,
    mem_mib: int,
    root: Path,
) -> tuple[subprocess.Popen, int | None]:
    """Launch an isolated Windows burn worker subprocess inside a Job Object."""
    verified_exe = verified_windows_burn_exe(root)
    env = dict(os.environ)
    if uuids:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(uuids)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

    if verified_exe is not None:
        cmd = [str(verified_exe), "-tc", "-m", str(mem_mib), str(duration_s)]
        cwd: Path | None = verified_exe.parent
    else:
        py_exe = sys.executable or "python"
        # CUDA_VISIBLE_DEVICES re-indexes targeted GPUs inside the child process to 0 .. len(uuids)-1
        visible_ordinals = list(range(len(uuids))) if uuids else (indices or [0])
        ordinals = ",".join(str(i) for i in visible_ordinals)
        cmd = [
            py_exe, "-S", "-m", "cosmicvllm.windows_burn",
            "--ordinals", ordinals,
            "--duration", str(int(duration_s)),
            "--mem-mib", str(int(mem_mib)),
        ]
        cwd = None

    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        creationflags=flags,
    )
    job_handle = assign_win_job_object(proc)
    return proc, job_handle


def run_windows_gpu_burn(
    cancel: threading.Event,
    root: Path,
    gpu_uuid: str,
    *,
    gpu_index: int = 0,
    duration_s: int = 30,
    mem_mib: int = 1280,
    telemetry_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Windows GPU Burn with live nvidia-smi thermal/power/ECC and WHEA polling."""
    if cancel.is_set():
        return _result("cancelled", "已停止检测", "本次未完成全部校验。")
    if not _UUID_RE.fullmatch(gpu_uuid or ""):
        return _result("skipped", "检测选项无效", "请重新选择一张可用显卡。")

    pre = poll_nvidia_smi([gpu_uuid])
    if not pre["ok"] or not pre["gpus"]:
        return _result("skipped", "显卡状态读取失败", "请检查 NVIDIA 驱动和 nvidia-smi，确认显卡可用后再试。")
    g0 = pre["gpus"][0]
    if (g0["core_temp_c"] or 0) >= 70:
        return _result("skipped", "显卡温度不适合检测", "请检查散热，待温度低于 70 °C 后重试。")
    if g0["free_mib"] < 1536:
        return _result("skipped", "可用显存不足", "请预留至少 1536 MiB 空闲显存后再执行 GPU Burn。")

    whea0 = poll_windows_whea_errors()
    ecc0 = int(pre["ecc_ue"])
    use_mem = min(mem_mib, max(512, int(g0["free_mib"] * 0.65)))
    dur = max(5, min(600, int(duration_s)))

    proc, job_handle = start_windows_burn_process([gpu_uuid], [0], dur, use_mem, root)
    peak_w = float(pre["tot_w"])
    peak_core = int(pre["max_core"])
    peak_hbm = pre["max_hbm"]
    max_sm_clk = g0.get("sm_clock_mhz") or 0
    throttle_seen = False
    power_brake_seen = False
    abort_reason = ""
    abort_status = "warning"

    def _stop_burn_process() -> None:
        nonlocal job_handle
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass
        if job_handle is not None:
            close_win_job_object(job_handle)
            job_handle = None

    try:
        deadline = time.monotonic() + dur + 25
        while proc.poll() is None:
            if cancel.is_set():
                _stop_burn_process()
                return _result("cancelled", "已停止检测", "本次未完成全部校验。")
            if time.monotonic() >= deadline:
                abort_reason = "GPU Burn 执行超时，未能在规定时间内完成。"
                break
            time.sleep(1.0)
            if cancel.is_set():
                _stop_burn_process()
                return _result("cancelled", "已停止检测", "本次未完成全部校验。")
            sample = poll_nvidia_smi([gpu_uuid])
            if not sample["ok"]:
                abort_reason = "压测期间无法读取显卡传感器，已保护中止。"
                break
            peak_w = max(peak_w, float(sample["tot_w"]))
            peak_core = max(peak_core, int(sample["max_core"]))
            if sample["max_hbm"] is not None:
                peak_hbm = sample["max_hbm"] if peak_hbm is None else max(peak_hbm, sample["max_hbm"])
            if sample["gpus"] and sample["gpus"][0].get("sm_clock_mhz"):
                max_sm_clk = max(max_sm_clk, int(sample["gpus"][0]["sm_clock_mhz"]))
            if sample["thermal_throttle"]:
                throttle_seen = True
            if sample["power_brake"]:
                power_brake_seen = True
                abort_reason = "触发显卡硬件供电制动（HW Power Brake），已保护中止。"
                abort_status = "failed"
                break
            if int(sample["ecc_ue"]) > ecc0:
                abort_reason = "压测期间出现不可纠正显存 ECC 错误，已保护中止。"
                abort_status = "failed"
                break
            if sample["max_core"] >= _CORE_CUTOFF_C or (sample["max_hbm"] is not None and sample["max_hbm"] >= _HBM_CUTOFF_C):
                hbm_txt = f" / 显存 {sample['max_hbm']}°C" if sample["max_hbm"] is not None else ""
                abort_reason = f"温度达到安全阈值（核心 {sample['max_core']}°C{hbm_txt}），已自动保护停止。"
                abort_status = "warning"
                break

        # On emergency abort or if the worker is still running, terminate & close Job Object
        # BEFORE reading stdout so proc.stdout.read() never blocks for the full burn duration.
        if abort_reason or proc.poll() is None:
            _stop_burn_process()

        raw_out = ""
        if getattr(proc, "stdout", None) is not None and proc.poll() is not None:
            try:
                raw_out = proc.stdout.read().decode("utf-8", errors="replace")
            except Exception:
                raw_out = ""
    finally:
        _stop_burn_process()
        if getattr(proc, "stdout", None) is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass

    whea1 = poll_windows_whea_errors()
    whea_delta = diff_whea_events(whea0, whea1)

    parsed_json: dict[str, Any] = {}
    for line in reversed(raw_out.splitlines()):
        line_s = line.strip()
        if line_s.startswith("{") and line_s.endswith("}"):
            try:
                parsed_json = json.loads(line_s)
                break
            except ValueError:
                pass

    if telemetry_out is not None:
        telemetry_out.update({
            "gpu_index": gpu_index,
            "peak_watts": peak_w,
            "peak_core_c": peak_core,
            "peak_hbm_c": peak_hbm,
            "max_sm_clock_mhz": max_sm_clk or None,
            "gflops": parsed_json.get("gflops"),
            "iterations": parsed_json.get("iterations"),
            "errors": int(parsed_json.get("errors") or 0),
            "power_brake": power_brake_seen,
            "thermal_throttle": throttle_seen,
            "ecc_ue_delta": max(0, int(poll_nvidia_smi([gpu_uuid]).get("ecc_ue", ecc0)) - ecc0),
            "whea_errors": whea_delta,
        })

    if whea_delta > 0:
        return _result("failed", "检测到 Windows WHEA 硬件错误", "压测期间系统事件日志记录到 WHEA 硬件异常，请检查供电与 PCIe 插槽。",
                       目标时长=f"{dur} 秒", WHEA新增异常=str(whea_delta))
    if abort_reason:
        return _result(abort_status, "已中止 Windows GPU Burn", abort_reason,
                       目标时长=f"{dur} 秒", 峰值功耗=f"{peak_w:.0f} W", 峰值核心温度=f"{peak_core} °C")
    if int(parsed_json.get("errors") or 0) > 0:
        return _result("failed", "GPU Burn 报告计算不一致", "请检查散热与显存稳定性后复测。",
                       目标时长=f"{dur} 秒", 计算错误=str(parsed_json.get("errors")))
    if proc.returncode != 0 or (parsed_json and not parsed_json.get("ok")):
        return _result("warning", "未确认 Windows GPU Burn 完成", "请检查 CUDA 运行库与显存余量后重试。",
                       目标时长=f"{dur} 秒")

    metrics: dict[str, str] = {
        "目标时长": f"{dur} 秒",
        "峰值功耗": f"{peak_w:.0f} W",
        "峰值核心温度": f"{peak_core} °C",
        "计算错误": "0",
    }
    if peak_hbm is not None:
        metrics["峰值显存温度"] = f"{peak_hbm} °C"
    if parsed_json.get("gflops"):
        metrics["计算吞吐"] = f"{parsed_json['gflops']} GFLOPS"
    if parsed_json.get("iterations"):
        metrics["矩阵运算次数"] = str(parsed_json["iterations"])
    if throttle_seen:
        return _result("warning", "GPU Burn 通过但存在高温降频", "压测期间检测到硬件高温降频，建议改善机箱风道或散热。", **metrics)
    return _result("passed", "Windows GPU Burn 计算与稳定性校验通过", "已完成 cuBLAS FP32 矩阵校验与实时传感监控。", **metrics)


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cosmic Windows CUDA/cuBLAS Burn Worker")
    parser.add_argument("--ordinals", default="0")
    parser.add_argument("--duration", type=int, default=30)
    parser.add_argument("--mem-mib", type=int, default=1280)
    args = parser.parse_args(argv)
    ordinals = [int(x) for x in args.ordinals.split(",") if x.strip().isdigit()] or [0]
    results: list[dict[str, Any]] = []
    threads: list[threading.Thread] = []
    lock = threading.Lock()

    def _worker(ord_idx: int) -> None:
        res = run_ctypes_burn_loop(ord_idx, args.duration, mem_mib=args.mem_mib)
        with lock:
            results.append(res)

    for ord_idx in ordinals:
        t = threading.Thread(target=_worker, args=(ord_idx,), daemon=True)
        threads.append(t)
        t.start()
    for t in threads:
        t.join()

    total_iters = sum(int(r.get("iterations") or 0) for r in results)
    total_errs = sum(int(r.get("errors") or 0) for r in results)
    total_gflops = round(sum(float(r.get("gflops") or 0.0) for r in results), 1)
    ok = bool(results) and all(r.get("ok") for r in results) and total_errs == 0
    print(json.dumps({
        "ok": ok,
        "iterations": total_iters,
        "errors": total_errs,
        "gflops": total_gflops,
        "cards": len(results),
    }, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_cli_main())
