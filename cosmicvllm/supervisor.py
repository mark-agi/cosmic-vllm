from __future__ import annotations

import collections
import ctypes
import json
import os
import re
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any
from pathlib import Path

from .config import CosmicConfig
from .kernel_progress import KernelProgress, kernel_progress, needs_gguf_build
from .load_timing import (
    DRIVER_DISPLAY_NAMES,
    ENGINE_DISPLAY_NAMES,
    MODE_DISPLAY_NAMES,
    LoadHistory,
    LoadTiming,
    empty_cuda_cache,
    format_engine_display,
    scrub_customer_text,
    timing_key,
)
from .parallel import auto_gpu_order, parse_selection
from .engines.adapters import EngineLaunchSpec, resolve_launch_spec

# Strict brand sanitizer so internal third-party engine names never leak to UI console logs
_LOG_REDACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bcosmic\s+vllm\b", re.IGNORECASE), "Cosmic Factory"),
    (re.compile(r"原装\s*vllm|vllm\s*官方推理", re.IGNORECASE), "Cosmic 并发推理核"),
    (re.compile(r"llama\.cpp\s*官方推理", re.IGNORECASE), "Cosmic 原生推理核"),
    (re.compile(r"\bfreetoken\b|\bfree\s+token\b|\bft\.exe\b|\bft-venv-cu\d+\b", re.IGNORECASE), "cosmic-turbo"),
    (re.compile(r"\bktransformers\b|\bkt[-_]kernel\b", re.IGNORECASE), "cosmic-universe"),
    (re.compile(r"\bstrata(?:[-_](?:control|q\d+(?:[-_]lite)?))?(?:\.py|\.cmd)?\b", re.IGNORECASE), "cosmic-compress"),
    (re.compile(r"\bninfer(?:[-_]v100)?\b", re.IGNORECASE), "cosmic-hyper"),
    (re.compile(r"\bvolta[-_\s]+forever\b", re.IGNORECASE), "cosmic-volta"),
    (re.compile(r"\brapid[-_]?mlx\b|\bvllm[-_]?mlx\b|\bomlx\b|\bmlx[-_]?lm\b|\bmlx\b", re.IGNORECASE), "cosmic-apple-core"),
    (re.compile(r"llama\.cpp|\bllamacpp\b|llama[-_]server(?:\.exe)?|llama[-_]cli(?:\.exe)?|\bik_llama\b|\bggml\b", re.IGNORECASE), "cosmic-native-core"),
    (re.compile(r"(?<![a-z0-9_.])vllm(?:[_-]core)?(?:\.exe)?(?![a-z0-9_])(?!-tunnel)", re.IGNORECASE), "cosmic-concurrent-core"),
    (re.compile(r"\bllama[-_]?factory\b|\bms[-_]?swift\b", re.IGNORECASE), "cosmic-finetune"),
    (re.compile(r"multi[-_]?turboquant|\bturboquant\b", re.IGNORECASE), "Cosmic KV 压缩"),
    (re.compile(r"\bdflash2?\b", re.IGNORECASE), "辅助预测权重"),
    (re.compile(r"\x1b\[[0-9;]*m"), ""),
]

_OFFLOAD_RE = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers", re.IGNORECASE)
_SHARD_PCT_RE = re.compile(r"(\d{1,3})%\|")


def _sanitize_log(line: str) -> str:
    out = line.rstrip()
    for pat, rep in _LOG_REDACTIONS:
        out = pat.sub(rep, out)
    return out


def _find_free_port(preferred: int = 18080, exclude: set[int] | None = None) -> int:
    blocked = exclude or set()
    for p in range(preferred, preferred + 80):
        if p in blocked:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _sample_proc_rss_gib(pid: int) -> float:
    if pid <= 0:
        return 0.0
    try:
        if os.name == "nt":
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            PROCESS_VM_READ = 0x0010
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            psapi = ctypes.windll.psapi   # type: ignore[attr-defined]
            h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, int(pid))
            if not h:
                h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not h:
                return 0.0
            try:
                pmc = PROCESS_MEMORY_COUNTERS()
                pmc.cb = ctypes.sizeof(pmc)
                if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                    return round(max(pmc.WorkingSetSize, pmc.PagefileUsage) / (1024 ** 3), 2)
            finally:
                k32.CloseHandle(h)
            return 0.0
        status_p = f"/proc/{pid}/status"
        if os.path.isfile(status_p):
            with open(status_p, "r", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    if ln.startswith("VmRSS:"):
                        kb = int(ln.split()[1])
                        return round(kb / (1024 * 1024), 2)
            return 0.0
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], encoding="utf-8", timeout=1.5).strip()
        if out.isdigit():
            return round(int(out) / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def _descendant_pids(root_pid: int) -> set[int]:
    """Collect root_pid plus all child/descendant PIDs (crucial for vLLM multi-GPU TP worker VRAM)."""
    pids: set[int] = {int(root_pid)} if root_pid > 0 else set()
    if not pids:
        return pids
    try:
        children_map: dict[int, list[int]] = {}
        if os.name == "nt":
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command",
                 "Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId) $($_.ParentProcessId)\" }"],
                encoding="utf-8", errors="replace", timeout=2.5,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            for ln in out.splitlines():
                parts = ln.split()
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    children_map.setdefault(int(parts[1]), []).append(int(parts[0]))
        else:
            out = subprocess.check_output(["ps", "-eo", "pid=,ppid="], encoding="utf-8", errors="replace", timeout=1.5)
            for ln in out.splitlines():
                parts = ln.split()
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    children_map.setdefault(int(parts[1]), []).append(int(parts[0]))
        queue = [int(root_pid)]
        while queue:
            cur = queue.pop()
            for child in children_map.get(cur, []):
                if child not in pids:
                    pids.add(child)
                    queue.append(child)
    except Exception:
        pass
    return pids


def _sample_proc_vram_gib(pid: int) -> float:
    if pid <= 0:
        return 0.0
    try:
        tree_pids = _descendant_pids(pid)
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            encoding="utf-8",
            errors="replace",
            timeout=2.5,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        total_mib = 0.0
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) in tree_pids:
                try:
                    total_mib += float(parts[1])
                except ValueError:
                    pass
        return round(total_mib / 1024.0, 2)
    except Exception:
        return 0.0


def diagnose_load_failure(
    logs: list[str],
    returncode: int | None = None,
    engine_label: str = "推理引擎",
) -> tuple[str, list[str]]:
    """Inspect captured stderr/stdout tail and return (human_readable_advice, last_error_lines)."""
    non_empty = [ln.strip() for ln in logs if ln and ln.strip()]
    tail = non_empty[-10:]
    relevant = [line for line in non_empty[-45:] if not any(
        marker in line for marker in ("运行参数:", "自动显存/内存规划:", "正在以 [")
    )]
    diagnostics = [line.lower() for line in relevant]
    failures = [line for line in diagnostics if re.search(
        r"error|failed|not supported|unsupported|only supported|cannot|minimum capability|requires|fatal|exception|incompatible|not found|invalid|unknown|out of memory", line
    )]
    blob = "\n".join(failures or diagnostics)
    shard = next((re.search(r"(\d{5})-of-(\d{5})\.gguf", line)
                  for line in diagnostics if re.search(r"\d{5}-of-\d{5}\.gguf", line)
                  and any(x in line for x in ("no such file", "not found", "missing"))), None)
    if shard:
        advice = (f"缺少第 {int(shard[1])}/{int(shard[2])} 片模型文件。"
                  "请在「模型库」点「修复分片」，保留已有文件，校验后只补缺片。")
    elif any(k in blob for k in (
        "invalid argument:", "unrecognized argument", "unknown argument", "no such option",
        "unknown option", "unrecognized option", "unexpected argument", "invalid choice:",
    )):
        advice = f"{engine_label} 不支持当前启动参数。请检查自定义参数或升级对应引擎。"
    elif any(k in blob for k in (
        "error while loading shared libraries", "cannot open shared object file",
        "no module named", "modulenotfounderror", "undefined symbol", "dll load failed", "glibc_",
    )):
        advice = f"{engine_label} 运行依赖缺失或版本不匹配，请检查系统运行库并重新安装对应引擎。"
    elif any(k in blob for k in (
        "out of memory", "cuda error: out of memory", "cublas_status_alloc_failed",
        "failed to allocate", "no available memory for the cache blocks", "kv cache memory",
        "cudaerrormemoryallocation", "torch.outofmemoryerror",
    )):
        advice = (
            "显存不足 (OOM)：模型或 KV 缓存超出选中显卡可用显存。"
            "建议：勾选更多显卡、调小上下文、切换「均衡档 / 巨模档」，或点击「一键清空显存」清理残留进程。"
        )
    elif any(k in blob for k in (
        "no kernel image is available", "unsupported gpu architecture",
        "cuda driver version is insufficient", "ptxas fatal", "minimum capability",
        "not compatible with the current pytorch installation", "invalid device function",
    )):
        advice = "CUDA 核心与显卡算力或驱动不匹配。请安装支持所选 GPU 架构的引擎和驱动。"
    elif any(re.search(r"bfloat16|bf16|flash[_ -]?att(?:ention|n)|marlin|fp8", line)
             and re.search(r"not support|unsupported|only support|requires|not available|at least|incompatible|cannot use", line)
             for line in failures):
        volta = any(re.search(r"\bv100\b|\bsm_70\b|compute capability (?:is )?7\.0", line) for line in diagnostics)
        label = "V100 (sm_70)" if volta else "当前显卡"
        advice = f"{label} 与所选精度或注意力算子不兼容。请使用 float16 和兼容的注意力后端。"
    elif any(k in blob for k in (
        "nccl error", "distbackenderror", "peer access", "invalid device ordinal", "allreduce failed",
        "process group failed", "tensor_parallel_size must", "raylet failed", "gloo error",
    )):
        advice = (
            "多卡并行通信异常（NCCL / P2P）：双卡或多卡互联初始化失败。"
            "请核对所选显卡和并行数量。异构显卡可优先使用 GGUF 分层。"
        )
    elif any(k in blob for k in (
        "g++: not found", "gcc: not found", "no such file or directory: 'g++'", "no such file or directory: 'gcc'",
        "c++ compiler", "fatal error: python.h",
    )):
        advice = "缺少本机 C/C++ 编译环境（gcc/g++ 或 Python 头文件）。Linux 请执行 sudo apt install -y build-essential 后重试。"
    elif ("nvcc " in blob and any(k in blob for k in ("libcudart", "would build kernels", "mismatch", "incompatible"))):
        advice = "CUDA 编译器 (nvcc) 版本与推理运行时不匹配，系统将自动补齐匹配版 nvcc，请重试或升级系统 CUDA Toolkit。"
    elif any(k in blob for k in ("couldn't find an engine", "can't start it yet")):
        advice = "缺少该模型架构对应的压缩加速组件，请前往「引擎与硬件」重新安装或修复适中模式后重试。"
    elif "another update is already running" in blob:
        advice = "检测到残留的后台组件更新锁，系统已尝试自动清理，请稍候片刻后重试加载。"
    elif any(k in blob for k in (
        "no cuda-capable device", "libcuda.so", "libcudart", "cudart64",
        "cuda initialization", "nvml", "driver shutting down",
    )):
        advice = (
            "未检测到可用 GPU/CUDA 运行库：请前往「引擎与硬件」分别检查 NVIDIA 显卡驱动与 CUDA 计算环境。"
        )
    elif any(k in blob for k in ("unknown model architecture", "unsupported architecture", "unsupported model")):
        advice = f"{engine_label} 暂不支持当前模型架构，请检查引擎版本和模型格式。"
    elif any(k in blob for k in ("no such file or directory", "cannot open file", "permission denied")):
        advice = "无法打开文件，请核对路径、读取权限和分片是否齐全。"
    elif any(k in blob for k in ("invalid gguf", "bad magic", "corrupt", "truncated", "unexpected end of file", "incomplete")):
        advice = "模型权重格式或完整性校验失败，请先核对文件大小、分片和校验值。"
    elif "failed to load model" in blob:
        advice = f"{engine_label} 加载失败，现有日志不足以判定文件损坏。请查看具体错误并核对模型兼容性。"
    else:
        rc_txt = f" (code {returncode})" if returncode is not None else ""
        advice = f"{engine_label} 启动失败并退出{rc_txt}，模型未真正加载成功。"

    last_err = ""
    for ln in reversed(relevant[-10:]):
        low = ln.lower()
        if any(tok in low for tok in ("error", "exception", "fatal", "fail", "oom", "traceback", "cuda", "nccl", "killed", "abort")):
            last_err = ln
            break
    if not last_err and relevant:
        last_err = relevant[-1]
    clean_advice = scrub_customer_text(advice)
    clean_last = scrub_customer_text(last_err[:220]) if last_err else ""
    clean_tail = [scrub_customer_text(t) for t in tail]
    full_msg = f"{clean_advice} | 最后日志：{clean_last}" if clean_last else clean_advice
    return full_msg, clean_tail


def _probe_http_health(base_url: str, details: dict | None = None) -> str:
    """Return 'ok' (200 or 404/405 unsupported), 'loading' (503), 'failed' (explicit engine error), or 'unreachable'."""
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
            if r.status == 200:
                # FreeToken can expose /v1/models and HTTP 200 while weights
                # are still loading, or HTTP 200 {"status": "error", "message": ...}
                # when engine init fails without exiting uvicorn.
                payload = r.read(8193).strip()
                if payload.startswith(b"{"):
                    body = json.loads(payload)
                    if details is not None and isinstance(body, dict):
                        details.update(phase=body.get("phase"), progress=body.get("progress"))
                    status = str(body.get("status") or "").lower()
                    if status in {"loading", "initializing", "starting", "warming_up"}:
                        return "loading"
                    if body.get("error") or status in {"failed", "error"}:
                        if details is not None and isinstance(body, dict):
                            err_msg = str(body.get("message") or body.get("error") or status or "").strip()
                            if err_msg:
                                details["fatal_error"] = err_msg[:400]
                        return "unreachable"
                    if body.get("ready") is False or status in {
                        "unhealthy", "unavailable", "not_ready"
                    }:
                        return "unreachable"
                return "ok"
            if r.status == 503:
                return "loading"
            return "unreachable"
    except urllib.error.HTTPError as he:
        if he.code == 503:
            return "loading"
        if he.code in (404, 405):
            # Engine doesn't expose /health; fall through to /v1/models check
            return "ok"
        return "unreachable"
    except Exception:
        return "unreachable"


def _has_fatal_log_error(logs: list[str]) -> bool:
    blob = "\n".join(logs[-25:]).lower()
    return any(sig in blob for sig in (
        "cuda error: out of memory",
        "torch.outofmemoryerror",
        "enginecore failed to start",
        "runtimeerror: engine core initialization failed",
        "cuda error: no kernel image is available",
        "failed to load model",
        "can't start it yet",
        "couldn't find an engine",
        "another update is already running",
        "could not be downloaded",
        "kernelselectionerror",
        "fatal error: python.h",
        "g++: not found",
        "gcc: not found",
        "would build kernels linking libcudart",
        "traceback (most recent call last)",
    ))


def parse_load_progress_line(line: str) -> tuple[int | None, str | None]:
    """Extract (progress_pct, stage_label) from an engine startup log line."""
    low = line.lower()
    # Startup config dumps contain flags such as "speculative" and "radix".
    # These lines precede the actual engine, sometimes by several minutes.
    if "serverargs(" in low or "resolved config:" in low:
        return None, None
    if "starting the engine and loading the model" in low or "loading the model…" in low:
        return 18, "正在加载模型和专家权重…"
    if "getting the model files" in low or "preparing qwen" in low:
        return 12, "正在检查模型文件…"
    if "gguf expert banks:" in low:
        return 84, "专家缓存已构建，正在准备推理…"
    if "expert banks:" in low:
        return 35, "正在构建专家缓存…"
    if "loading model" in low or "load_model: loading" in low:
        return 14, "正在读取模型元信息并分配显存/统一内存…"
    m_off = _OFFLOAD_RE.search(line)
    if m_off:
        done_l, tot_l = int(m_off.group(1)), max(1, int(m_off.group(2)))
        pct = min(82, max(20, 18 + int(64 * done_l / tot_l)))
        return pct, f"正在将模型层写入 GPU 显存 ({done_l}/{tot_l} 层)…"
    if "loading safetensors" in low or "loading checkpoint shards" in low or "fetching" in low:
        m_pct = _SHARD_PCT_RE.search(line)
        if m_pct:
            p = int(m_pct.group(1))
            return min(82, max(16, 16 + int(0.66 * p))), f"正在载入模型分片权重 ({p}%)…"
        return 35, "正在载入模型权重分片…"
    if "llama threadpool init" in low:
        return 84, "权重加载完成，正在初始化多线程推理池…"
    if "prefix cache" in low or "radix" in low or "speculative" in low or "continuous batching" in low:
        return 86, "正在初始化推理引擎与高速缓存…"
    if "initializing, n_slots" in low or "kv cache" in low or "kv_unified" in low:
        return 88, "正在初始化 KV Cache 与融合注意力加速…"
    if "capturing cuda graphs" in low or "graph capture" in low:
        return 90, "正在编译与预热 GPU 计算图…"
    if "model loaded" in low or "listening on http" in low or "uvicorn running" in low or "application startup complete" in low or "api server is ready to serve" in low:
        return 96, "推理核心已启动，正在完成最终健康检查…"
    return None, None


def update_loading_health(slot: ModelSlot, details: dict, elapsed: float) -> None:
    progress = details.get("progress")
    if isinstance(progress, dict):
        done, total = progress.get("done_bytes"), progress.get("total_bytes")
        if type(done) is int and type(total) is int and 0 <= done <= total <= 2**60 and total:
            slot.timing.observe(elapsed, done, total)
            slot.load_progress_pct = max(slot.load_progress_pct, 14 + int(68 * done / total))
            slot.load_stage = f"正在读取权重 {done / 2**30:.1f} / {total / 2**30:.1f} GiB…"
    if details.get("phase") in ("warmup", "warming_up", "graph_capture"):
        if slot.timing.cold_gguf and slot.timing.source in ("jit", "history", "compile"):
            slot.load_stage = "首次启动，正在准备 GPU 算子编译…"
        else:
            slot.load_progress_pct = max(slot.load_progress_pct, 90)
            slot.load_stage = "正在预热推理引擎…"


def update_kernel_progress(slot: ModelSlot, progress: KernelProgress) -> None:
    if slot.status != "loading" or slot.spec.internal_driver != "turbo_core":
        return
    # Anchor to the actual last write. Repeated health polls never extend an ETA.
    slot.timing.total = progress.last_write - slot.started_at + progress.seconds_left
    slot.timing.source = "compile"
    slot.timing.live_total = None
    # A cache can contain binaries for another toolchain. Current build
    # evidence overrides the guessed warm-up percentage and history bucket.
    slot.timing.cold_gguf = True
    if slot.build_timing_key:
        slot.timing_key = slot.build_timing_key
    slot.load_progress_pct = 20 + int(75 * progress.done / progress.total)
    if progress.done < progress.total:
        slot.load_stage = f"正在编译 GPU 算子 {progress.done} / {progress.total}…"
    else:
        slot.load_stage = "GPU 算子已编译，正在预热并检查模型…"


class ModelSlot:
    """Single live model instance inside the multi-model concurrent pool."""

    def __init__(
        self,
        slot_id: str,
        spec: EngineLaunchSpec,
        model: dict[str, Any],
        mode: str,
        gpu_ids: str = "",
        gen: int = 1,
        timing: LoadTiming | None = None,
    ):
        self.slot_id = slot_id
        self.spec = spec
        self.model = model
        self.mode = mode
        self.gpu_ids = gpu_ids
        self.gen = gen
        self.proc: subprocess.Popen | None = None
        self.pump_thread: threading.Thread | None = None
        self.status: str = "loading"  # loading | ready | error
        self.error: str = ""
        self.error_tail: list[str] = []
        self.verified_ready: bool = False
        self.vram_allocated_gib: float = 0.0
        self.started_at: float = time.time()
        self.ready_at: float | None = None
        self.served_model_id: str | None = None
        self.logs: collections.deque[str] = collections.deque(maxlen=400)
        self.raw_ready_seen: bool = False
        self.load_progress_pct: int = 6
        self.load_stage: str = f"正在启动 {format_engine_display(spec.engine_id, spec.internal_driver)} 并校验权重文件…"
        self.request: tuple = ()
        self.timing_key = ""
        self.build_timing_key = ""
        self.timing = timing or LoadTiming(spec.internal_driver, float(model.get("size_gib") or 0))
        self.loaded_gib: float = 0.0
        self.target_gib: float = round(max(0.2, float(model.get("size_gib") or 0.0)), 2)

    def refresh_proc_health(self) -> None:
        if self.proc is not None and not self.spec.stop_command:
            rc = self.proc.poll()
            if rc is not None and self.status in ("loading", "ready"):
                self.status = "error"
                self.verified_ready = False
                msg, tail = diagnose_load_failure(
                    list(self.logs),
                    rc,
                    format_engine_display(self.spec.engine_id, self.spec.internal_driver),
                )
                self.error = msg
                self.error_tail = tail
                self.load_stage = "推理核心异常退出"

    def to_dict(self, is_primary: bool = False) -> dict[str, Any]:
        self.refresh_proc_health()
        eng_id = self.spec.engine_id
        backend_driver = self.spec.internal_driver
        backend_display = format_engine_display(eng_id, backend_driver)
        mode_label = MODE_DISPLAY_NAMES.get(eng_id, "")
        if backend_driver in ("cosmic_apple_mlx", "apple_mlx_core", "native_metal_core"):
            label = backend_display
        elif mode_label and backend_display not in mode_label:
            label = f"{mode_label} · {backend_display}"
        else:
            label = backend_display
        opts = dict(self.spec.resolved_options)
        if "actual_backend" in opts:
            opts["actual_backend"] = backend_display
        ctx_len = int(opts.get("context_length") or 0) or None
        now = time.time()
        elapsed = (
            round(now - self.started_at, 1)
            if self.status == "loading"
            else (round(self.ready_at - self.started_at, 1) if self.ready_at else None)
        )
        return {
            "slot_id": self.slot_id,
            "is_primary": is_primary,
            "status": self.status,
            "error": scrub_customer_text(self.error) if self.error else "",
            "error_tail": [scrub_customer_text(ln) for ln in self.error_tail],
            "verified_ready": self.verified_ready,
            "vram_allocated_gib": self.vram_allocated_gib,
            "engine_id": eng_id,
            "engine_label": label,
            "backend_driver": backend_driver,
            "backend_display": backend_display,
            "backend_name": backend_display,
            "mode": self.mode,
            "port": self.spec.port,
            "gpu_ids": self.gpu_ids,
            "backend_url": self.spec.base_url,
            "supports_anthropic_native": self.spec.supports_anthropic_native,
            "model": self.model,
            "served_model_id": self.served_model_id or str(self.model.get("name") or ""),
            "context_length": ctx_len,
            "options": opts,
            "plan_summary": scrub_customer_text(str(opts.get("plan_summary") or "")),
            "plan_warning": scrub_customer_text(str(opts.get("plan_warning") or "")),
            "load_progress_pct": 100 if self.status == "ready" else self.load_progress_pct,
            "load_stage": "模型已真实加载并校验就绪" if self.status == "ready" else scrub_customer_text(self.load_stage),
            "loaded_gib": self.loaded_gib,
            "target_gib": self.target_gib,
            "load_elapsed_s": elapsed,
            **(self.timing.fields(max(0, elapsed)) if self.status == "loading" and elapsed is not None else {}),
            "started_at": self.started_at,
            "ready_at": self.ready_at,
            "load_seconds": round(self.ready_at - self.started_at, 1) if self.ready_at else None,
        }


def _terminate_slot_process(proc: subprocess.Popen | None, spec: EngineLaunchSpec | None) -> None:
    if spec and spec.stop_command:
        try:
            subprocess.run(
                spec.stop_command,
                env=spec.env or None,
                capture_output=True,
                timeout=15,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except Exception:
            pass

    if proc and proc.poll() is None:
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=10,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            else:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except ProcessLookupError:
                    proc.terminate()
                proc.wait(timeout=8)
        except Exception:
            try:
                if os.name != "nt":
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                else:
                    proc.kill()
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass

    if spec and spec.port:
        deadline = time.time() + 5.0
        while time.time() < deadline:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                try:
                    s.bind(("127.0.0.1", int(spec.port)))
                    break
                except OSError:
                    time.sleep(0.25)


class RuntimeSupervisor:
    """Multi-model concurrent runtime supervisor with dynamic port allocation, GPU pinning & smart routing."""

    def __init__(self, cfg_getter, on_state_change=None, *, timing_path: Path | None = None):
        self._history = LoadHistory(timing_path)
        self._cfg_getter = cfg_getter
        self._on_state_change = on_state_change
        self._lock = threading.Lock()
        self._slots: dict[str, ModelSlot] = {}
        self._primary_slot_id: str | None = None
        self._load_gen: int = 0
        self._last_mode: str = "balanced"
        self._idle_logs: collections.deque[str] = collections.deque(maxlen=200)

    def _pick_primary_locked(self) -> ModelSlot | None:
        if self._primary_slot_id and self._primary_slot_id in self._slots:
            return self._slots[self._primary_slot_id]
        for s in self._slots.values():
            if s.status == "ready":
                self._primary_slot_id = s.slot_id
                return s
        for s in self._slots.values():
            self._primary_slot_id = s.slot_id
            return s
        self._primary_slot_id = None
        return None

    def status(self) -> dict[str, Any]:
        with self._lock:
            primary = self._pick_primary_locked()
            slots_list = [s.to_dict(is_primary=(primary is not None and s.slot_id == primary.slot_id)) for s in self._slots.values()]
            active_count = sum(1 for s in slots_list if s["status"] in ("loading", "ready"))
            ready_count = sum(1 for s in slots_list if s["status"] == "ready")

            if primary is None:
                return {
                    "slot_id": None,
                    "status": "idle",
                    "error": "",
                    "engine_id": None,
                    "engine_label": None,
                    "backend_driver": None,
                    "backend_display": None,
                    "backend_name": None,
                    "mode": self._last_mode,
                    "backend_url": None,
                    "supports_anthropic_native": False,
                    "model": None,
                    "served_model_id": None,
                    "context_length": None,
                    "options": {},
                    "plan_summary": "",
                    "plan_warning": "",
                    "load_progress_pct": 0,
                    "load_stage": "",
                    "loaded_gib": 0.0,
                    "target_gib": 0.0,
                    "load_elapsed_s": None,
                    "started_at": None,
                    "ready_at": None,
                    "load_seconds": None,
                    "slots": [],
                    "active_count": 0,
                    "ready_count": 0,
                }

            pdict = next(d for d in slots_list if d["is_primary"]).copy()
            pdict["slots"] = slots_list
            pdict["active_count"] = active_count
            pdict["ready_count"] = ready_count
            return pdict

    def ready_slots(self) -> list[dict[str, Any]]:
        with self._lock:
            primary = self._pick_primary_locked()
            out: list[dict[str, Any]] = []
            for s in self._slots.values():
                s.refresh_proc_health()
                if s.status == "ready" and s.spec.base_url:
                    out.append(s.to_dict(is_primary=(primary is not None and s.slot_id == primary.slot_id)))
            return out

    def select_ready_slot(self, requested_model: str, *, slot_id: str = "", workload: str = "") -> dict[str, Any] | None:
        """Explicit routes use only exact matches on already resident weights.

        No process creation or migration, no text-length guessing and no
        crossing into an unrelated primary model if a selected slot disappears.
        """
        if not slot_id and not workload:
            return self.resolve_slot(requested_model)
        if slot_id and workload:
            raise ValueError("请只指定模型实例或任务类型中的一个。")
        if workload and workload not in ("short", "long"):
            raise ValueError("任务类型仅支持 short 或 long。")
        name = requested_model.strip()
        if not name:
            raise ValueError("指定实例或任务类型时需要提供模型标识。")
        matches = []
        for slot in self.ready_slots():
            model = slot.get("model") or {}
            if not slot.get("verified_ready"):
                continue
            if name in (model.get("id"), model.get("name"), slot.get("served_model_id")):
                if slot_id:
                    if slot["slot_id"] == slot_id:
                        return slot
                else:
                    matches.append(slot)
        if not matches:
            return None
        ids = {(s.get("model") or {}).get("id") for s in matches}
        if len(matches) > 1 and (len(ids) != 1 or not all(ids)):
            raise ValueError("存在多个同名模型，请指定模型库 ID 或实例。")
        primary = next((s for s in matches if s.get("is_primary")), matches[0])
        # Never switch to a smaller context than the model the caller selected.
        if workload == "short":
            return next(
                (
                    s for s in matches
                    if (
                        s.get("backend_driver") == "compress_core"
                        or s.get("backend_display") == "Cosmic 均衡引擎"
                        or s.get("backend_name") in ("Strata", "Cosmic 均衡引擎")
                        or s.get("engine_id") == "cosmic_compress"
                    )
                    and (s.get("context_length") or 0) >= (primary.get("context_length") or 0)
                ),
                primary,
            )
        return next(
            (
                s for s in matches
                if (
                    s.get("backend_driver") == "turbo_core"
                    or s.get("backend_display") == "Cosmic 极速引擎"
                    or s.get("backend_name") in ("FreeToken", "Cosmic 极速引擎")
                    or s.get("engine_id") == "cosmic_turbo"
                )
                and (s.get("context_length") or 0) >= (primary.get("context_length") or 0)
            ),
            primary,
        )

    def resolve_slot(self, requested_model: str | None = None) -> dict[str, Any] | None:
        """Route an incoming /v1/* request to the matching concurrent model slot (fallback to primary ready slot)."""
        ready = self.ready_slots()
        if not ready:
            return None
        req = (requested_model or "").strip()
        if req:
            low = req.lower()
            # 1. Exact served_model_id / model.id / model.name match
            for slot in ready:
                mdl = slot.get("model") or {}
                if req in (slot.get("served_model_id"), mdl.get("id"), mdl.get("name")):
                    return slot
            # 2. Case-insensitive exact match
            for slot in ready:
                mdl = slot.get("model") or {}
                names = [str(slot.get("served_model_id") or "").lower(), str(mdl.get("id") or "").lower(), str(mdl.get("name") or "").lower()]
                if low in names:
                    return slot
            # 3. Substring match
            for slot in ready:
                mdl = slot.get("model") or {}
                hay = f"{slot.get('served_model_id') or ''} {mdl.get('name') or ''}".lower()
                if low in hay:
                    return slot
        # 4. Fallback to primary ready slot
        for slot in ready:
            if slot.get("is_primary"):
                return slot
        return ready[0]

    def set_primary(self, slot_id: str) -> dict[str, Any]:
        with self._lock:
            if slot_id not in self._slots:
                raise KeyError(f"模型槽位不存在: {slot_id}")
            self._primary_slot_id = slot_id
        if self._on_state_change:
            threading.Thread(target=self._safe_notify, args=("ready",), daemon=True).start()
        return self.status()

    def logs(self, tail: int = 120, slot_id: str | None = None) -> list[str]:
        with self._lock:
            target = self._slots.get(slot_id) if slot_id else self._pick_primary_locked()
            if target is not None:
                return list(target.logs)[-tail:]
            return list(self._idle_logs)[-tail:]

    def _append_slot_log(self, slot: ModelSlot, line: str) -> None:
        clean = _sanitize_log(line)
        with self._lock:
            slot.logs.append(f"[{time.strftime('%H:%M:%S')}] {clean}")

    def managed_slot_pids(self) -> dict[int, str]:
        """Only a live child handle proves ownership. Matches on name or memory do not."""
        with self._lock:
            return {
                slot.proc.pid: slot.slot_id
                for slot in self._slots.values()
                if slot.proc is not None and slot.proc.poll() is None
            }

    def eject(self, slot_id: str | None = None, *, expected_pid: int | None = None) -> dict[str, Any]:
        to_kill: list[tuple[subprocess.Popen | None, EngineLaunchSpec]] = []
        with self._lock:
            if expected_pid is not None:
                current = self._slots.get(slot_id) if slot_id else None
                if (current is None or current.proc is None or current.proc.pid != expected_pid
                        or current.proc.poll() is not None):
                    raise ValueError("模型进程已改变，请刷新后再试。")
            self._load_gen += 1
            if slot_id:
                slot = self._slots.pop(slot_id, None)
                if slot is not None:
                    to_kill.append((slot.proc, slot.spec))
                if self._primary_slot_id == slot_id:
                    self._primary_slot_id = None
                    self._pick_primary_locked()
            else:
                for s in self._slots.values():
                    to_kill.append((s.proc, s.spec))
                self._slots.clear()
                self._primary_slot_id = None

        for proc, spec in to_kill:
            _terminate_slot_process(proc, spec)

        with self._lock:
            self._idle_logs.append(
                f"[{time.strftime('%H:%M:%S')}] {'指定并发槽位已卸载。' if slot_id else '工厂托管的模型已卸载，显存占用以硬件读数为准。'}"
            )
            next_state = "ready" if any(s.status == "ready" for s in self._slots.values()) else "idle"

        if self._on_state_change:
            threading.Thread(target=self._safe_notify, args=(next_state,), daemon=True).start()
        return self.status()

    def _safe_notify(self, state: str) -> None:
        try:
            if self._on_state_change:
                self._on_state_change(state)
        except Exception:
            pass

    def load(
        self,
        model: dict[str, Any],
        mode: str = "balanced",
        engine_override: str | None = None,
        context_length: int | None = None,
        kv_cache: str | None = None,
        speculative: bool | None = None,
        engine_config: dict[str, Any] | None = None,
        keep_existing: bool = False,
        gpu_ids: str | None = None,
        allow_cpu_fallback: bool = False,
    ) -> dict[str, Any]:
        from .library import check_model_launch
        check_model_launch(model)
        clean_gpu_ids = ",".join(map(str, parse_selection(gpu_ids)))
        request = (mode, context_length, kv_cache, speculative,
                   json.dumps(engine_config or {}, sort_keys=True), allow_cpu_fallback)
        if keep_existing:
            # Do not silently return an existing engine for a different profile.
            reused = False
            with self._lock:
                for existing in self._slots.values():
                    existing.refresh_proc_health()
                    if (
                        existing.status in ("loading", "ready")
                        and existing.model.get("id") == model.get("id")
                        and existing.gpu_ids == clean_gpu_ids
                    ):
                        requested = (engine_override or "auto").strip().lower()
                        if (requested not in ("auto", existing.spec.engine_id) or existing.request != request):
                            raise ValueError("该模型正在使用不同的引擎或加载参数。请先卸载原实例，再切换配置。")
                        self._primary_slot_id = existing.slot_id
                        reused = True
                        break
            if reused:
                return self.status()  # status() acquires the same non-reentrant lock.

        cfg: CosmicConfig = self._cfg_getter()
        with self._lock:
            used_ports = {int(s.spec.port) for s in self._slots.values() if s.spec and s.spec.port}
        port = _find_free_port(18080, exclude=used_ports)

        # Plan and launch in the exact same UUID order. Never mutate the library
        # entry or a running slot, and keep automatic placement unpinned on disk.
        ordered = None if clean_gpu_ids else auto_gpu_order(model, engine_config or {})
        planned = ({**model, "host_cards": ordered, "host_gpu_name": ordered[0].get("name") or ""}
                   if ordered else model)
        spec = resolve_launch_spec(
            model=planned,
            cfg=cfg,
            port=port,
            mode=mode,
            engine_override=engine_override,
            context_length=context_length,
            kv_cache=kv_cache,
            speculative=speculative,
            engine_config=engine_config,
            **({"allow_cpu_fallback": True} if allow_cpu_fallback else {}),
        )
        # Auto-heal existing Linux FreeToken cu13 venvs missing bundled nvcc (even when host sets stale OS CUDA_HOME)
        if spec.internal_driver == "turbo_core" and os.name != "nt":
            from .runtimes import ensure_turbo_nvcc, has_bundled_turbo_nvcc
            if not has_bundled_turbo_nvcc(spec.command[0]) and ensure_turbo_nvcc(spec.command[0], from_install=False):
                spec = resolve_launch_spec(
                    model=planned,
                    cfg=cfg,
                    port=port,
                    mode=mode,
                    engine_override=engine_override,
                    context_length=context_length,
                    kv_cache=kv_cache,
                    speculative=speculative,
                    engine_config=engine_config,
                    **({"allow_cpu_fallback": True} if allow_cpu_fallback else {}),
                )
        # Auto-heal existing Strata 0.1.84 installs missing q4_lite shape engine needed for Qwen4-35B-A3B
        if spec.internal_driver == "compress_core":
            from .runtimes import _clear_stale_strata_lock, ensure_strata_shape_engine
            st_bin = cfg.resolved_binaries().get("strata")
            if st_bin and Path(st_bin).name.lower() == "strata.py":
                _clear_stale_strata_lock(Path(st_bin).parent.parent)
                if spec.resolved_options.get("family") == "qwen4-35b-a3b":
                    if not ensure_strata_shape_engine(st_bin, "q4_lite"):
                        raise RuntimeError("缺少 Qwen4-35B 专用加速组件 (q4_lite) 且自动补齐失败，请检查网络连接或预留至少 2 GiB 磁盘空间后重试。")
        auto_cuda = (ordered is not None and spec.internal_driver in ("native_cuda_core", "turbo_core", "vllm_core")
                     and spec.resolved_options.get("distributed_executor") != "ray"
                     and spec.resolved_options.get("n_gpu_layers") != 0
                     and "CUDA_VISIBLE_DEVICES" not in spec.env)
        if auto_cuda:
            model = planned

        if keep_existing and spec.internal_driver == "compress_core":
            # The controller uses --restart and a single shared data directory.
            with self._lock:
                if any(s.spec.internal_driver == "compress_core" and s.status in ("loading", "ready")
                       for s in self._slots.values()):
                    raise ValueError("该压缩引擎一次仅能运行一个实例，请先卸载正在使用的模型。")
        cold_volta = bool(spec.internal_driver == "native_cuda_core" and
                          spec.resolved_options.get("volta_revive_active") and empty_cuda_cache(spec.env))
        gguf_build = bool(spec.internal_driver == "turbo_core"
                          and str(model.get("format") or "gguf").lower() == "gguf"
                          and spec.env.get("TVM_FFI_CACHE_DIR"))
        cold_gguf = gguf_build and needs_gguf_build(spec.env["TVM_FFI_CACHE_DIR"])
        # Pre-split histories can contain both a 40s warm startup and a 12min cold build.
        profile = (*request, cold_volta, "gguf-compile" if cold_gguf else "gguf-warm") if gguf_build else (*request, cold_volta)
        key = timing_key(model, spec.internal_driver, spec.engine_id, clean_gpu_ids,
                         spec.resolved_options, profile)
        previous = self._history.lookup(key)
        # Validate the complete plan before interrupting a working model.
        if not keep_existing:
            self.eject()
        slot_id = f"slot-{uuid.uuid4().hex[:6]}"
        with self._lock:
            self._load_gen += 1
            gen = self._load_gen
            self._last_mode = mode
            timing = LoadTiming(spec.internal_driver, float(model.get("size_gib") or 0), previous,
                                cold_volta=cold_volta, cold_gguf=cold_gguf)
            slot = ModelSlot(slot_id=slot_id, spec=spec, model=model, mode=mode,
                             gpu_ids=clean_gpu_ids, gen=gen, timing=timing)
            slot.request = request
            slot.timing_key = key
            if gguf_build:
                slot.build_timing_key = key if cold_gguf else timing_key(
                    model, spec.internal_driver, spec.engine_id, clean_gpu_ids,
                    spec.resolved_options, (*request, cold_volta, "gguf-compile"))
            self._slots[slot_id] = slot
            self._primary_slot_id = slot_id

        gpu_note = f" · GPU={clean_gpu_ids}" if clean_gpu_ids else ""
        eng_disp = format_engine_display(spec.engine_id, spec.internal_driver)
        self._append_slot_log(slot, f"正在以 [{eng_disp}] 启动模型 -> {model['name']} (端口 {port}{gpu_note})")
        if spec.resolved_options.get("plan_summary"):
            self._append_slot_log(slot, f"自动显存/内存规划: {spec.resolved_options['plan_summary']}")
        self._append_slot_log(slot, f"运行参数: {spec.resolved_options}")

        child_env = dict(spec.env)
        child_env.setdefault("PYTHONUNBUFFERED", "1")
        child_env.setdefault("PYTHONUTF8", "1")
        # Prevent NVIDIA's 256 MiB default PTX JIT cache from evicting Volta/mixed-GPU kernels
        child_env.setdefault("CUDA_CACHE_MAXSIZE", "2147483648")
        cards = model.get("host_cards") or []
        # Native fallback may still generate layer weights when non-native
        # options were supplied. Bind that original order without replacing a mask.
        native_split = (spec.internal_driver == "native_cuda_core" and cards
                        and spec.resolved_options.get("split_weights")
                        and "CUDA_VISIBLE_DEVICES" not in child_env)
        # Strata accepts absolute hardware indices via --gpu; do not remap a second time.
        # Also preserve single-card CUDA_VISIBLE_DEVICES pinned by adapters.py (e.g. non-shardable GGUF).
        if spec.internal_driver != "compress_core" and "CUDA_VISIBLE_DEVICES" not in child_env and (clean_gpu_ids or auto_cuda or native_split):
            # NVML indices and CUDA enumeration need not agree on mixed GPUs.
            uuids = [g.get("gpu_uuid") for g in cards]
            child_env["CUDA_VISIBLE_DEVICES"] = (",".join(uuids) if uuids and all(uuids) else
                clean_gpu_ids or ",".join(str(g["index"]) for g in cards))
        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "env": child_env,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        else:
            popen_kwargs["start_new_session"] = True

        try:
            proc = subprocess.Popen(spec.command, **popen_kwargs)
        except (ValueError, OSError) as exc:
            detail = f"{format_engine_display(spec.engine_id, spec.internal_driver)} 进程无法启动，请检查安装与执行权限。{scrub_customer_text(str(exc))}"
            self._fail_slot(slot, None, override_msg=detail)
            raise RuntimeError(detail) from exc
        pump_t = threading.Thread(target=self._pump_logs, args=(slot, proc), daemon=True)
        # A cancel can arrive while the OS is creating the process. Never
        # attach an orphan or leave it running until a readiness timeout.
        with self._lock:
            attached = self._slots.get(slot_id) is slot
            if attached:
                slot.proc = proc
                slot.pump_thread = pump_t
                slot.load_progress_pct = 10
                slot.load_stage = "推理进程已拉起，正在读取模型结构与分配显存…"
        if not attached:
            try:
                _terminate_slot_process(proc, spec)
            finally:
                if proc.stdout is not None:
                    proc.stdout.close()
            return self.status()

        pump_t.start()
        threading.Thread(target=self._wait_ready, args=(slot, proc), daemon=True).start()
        return self.status()

    def _pump_logs(self, slot: ModelSlot, proc: subprocess.Popen) -> None:
        if not proc.stdout:
            return
        try:
            for line in proc.stdout:
                is_ready_marker = "API server is ready to serve" in line
                pct, stage = parse_load_progress_line(line)
                # A listening frontend can precede the actual model by minutes.
                if slot.spec.internal_driver == "turbo_core" and pct == 96 and not is_ready_marker:
                    pct, stage = None, None
                clean = _sanitize_log(line)
                with self._lock:
                    if slot.slot_id not in self._slots or self._slots[slot.slot_id] is not slot:
                        break
                    if slot.status == "loading":
                        slot.timing.stage(time.time() - slot.started_at, line)
                    if is_ready_marker:
                        slot.raw_ready_seen = True
                    if pct is not None and pct > slot.load_progress_pct:
                        slot.load_progress_pct = pct
                    if stage and (pct is None or pct >= slot.load_progress_pct):
                        slot.load_stage = stage
                    slot.logs.append(clean)
        except Exception:
            pass
        finally:
            proc.stdout.close()

    def _fail_slot(self, slot: ModelSlot, returncode: int | None, override_msg: str = "") -> None:
        if slot.pump_thread is not None and slot.pump_thread.is_alive():
            try:
                slot.pump_thread.join(timeout=0.6)
            except Exception:
                pass
        with self._lock:
            if self._slots.get(slot.slot_id) is not slot:
                return
            logs_copy = list(slot.logs)
            msg, tail = diagnose_load_failure(
                logs_copy,
                returncode,
                format_engine_display(slot.spec.engine_id, slot.spec.internal_driver),
            )
            slot.status = "error"
            slot.verified_ready = False
            slot.error = scrub_customer_text(override_msg) if override_msg else msg
            slot.error_tail = tail
            slot.load_stage = "模型加载失败，请查看诊断建议与日志"

    def _wait_ready(self, slot: ModelSlot, proc: subprocess.Popen) -> None:
        spec = slot.spec
        deadline = slot.started_at + slot.timing.timeout
        last_mem_poll = 0.0
        exit0_since: float | None = None
        while time.time() < deadline:
            with self._lock:
                if slot.slot_id not in self._slots or self._slots[slot.slot_id] is not slot:
                    return
                raw_ready = slot.raw_ready_seen
                target_gib = slot.target_gib or 1.0
                cur_pct = slot.load_progress_pct
                recent_logs = list(slot.logs)

            # 1. Process crash check (NEVER claim ready if subprocess died)
            rc_now = proc.poll()
            if not spec.stop_command and rc_now is not None:
                self._fail_slot(slot, rc_now)
                return
            if spec.stop_command and rc_now is not None and rc_now != 0:
                self._fail_slot(slot, rc_now)
                return
            if spec.stop_command and (rc_now == 0 or recent_logs):
                from .runtimes import detect_strata_fast_abort
                fast_err = detect_strata_fast_abort(recent_logs, rc_now)
                if fast_err:
                    self._fail_slot(slot, rc_now, override_msg=fast_err)
                    return
            if _has_fatal_log_error(recent_logs) and rc_now is not None:
                self._fail_slot(slot, rc_now)
                return
            if spec.stop_command and rc_now == 0:
                if exit0_since is None:
                    exit0_since = time.time()
            else:
                exit0_since = None

            now = time.time()
            is_apple_core = spec.internal_driver in ("cosmic_apple_mlx", "apple_mlx_core", "native_metal_core")
            if now - last_mem_poll >= 1.0 and cur_pct < 86:
                last_mem_poll = now
                vram_g = 0.0 if is_apple_core else _sample_proc_vram_gib(proc.pid)
                rss_g = _sample_proc_rss_gib(proc.pid)
                loaded_g = round(min(target_gib, vram_g + max(0.0, rss_g - 0.25)), 2)
                if loaded_g > 0.15:
                    mem_pct = min(84, max(14, 12 + int(72.0 * (loaded_g / max(0.5, target_gib)))))
                    with self._lock:
                        if self._slots.get(slot.slot_id) is slot and slot.status == "loading":
                            slot.vram_allocated_gib = max(slot.vram_allocated_gib, vram_g)
                            slot.loaded_gib = max(slot.loaded_gib, loaded_g)
                            # The FreeToken frontend can allocate buffers before
                            # expert transfer. Only use phase/byte signals there.
                            if spec.internal_driver != "turbo_core" and mem_pct > slot.load_progress_pct:
                                slot.load_progress_pct = mem_pct
                            if slot.load_progress_pct < 84 and "专家缓存" not in slot.load_stage:
                                detail_parts = []
                                if is_apple_core and rss_g > 0.25:
                                    detail_parts.append(f"统一内存 {rss_g:.1f}G")
                                else:
                                    if vram_g > 0.05:
                                        detail_parts.append(f"显存 {vram_g:.1f}G")
                                    if rss_g > 0.3:
                                        detail_parts.append(f"内存 {rss_g:.1f}G")
                                detail_txt = f"（{' + '.join(detail_parts)}）" if detail_parts else ""
                                # RSS and VRAM can include JIT, KV and shared buffers.
                                # They do not measure bytes read from the weight files.
                                if slot.timing.cold_gguf and slot.timing.source in ("jit", "history", "compile"):
                                    slot.load_stage = "首次启动，正在准备 GPU 算子编译…"
                                elif slot.timing.source == "jit" and slot.loaded_gib < target_gib * .15:
                                    slot.load_stage = "首次启动可能需要编译 CUDA 内核，正在准备 V100…"
                                elif slot.timing.sample is None and slot.load_progress_pct not in (12, 18):
                                    slot.load_stage = f"正在初始化模型{detail_txt}…"

            # 2. Real readiness verification: /health must NOT be 503 Loading, AND /v1/models must return target model
            try:
                served_id: str | None = None
                details: dict[str, Any] = {}
                health_state = _probe_http_health(spec.base_url, details)
                if health_state == "unreachable" and details.get("fatal_error"):
                    err_detail = str(details.get("fatal_error") or "").strip()
                    if err_detail:
                        self._append_slot_log(slot, f"引擎健康检查返回初始化失败: {err_detail}")
                    _terminate_slot_process(proc, spec)
                    self._fail_slot(slot, proc.poll())
                    return
                if health_state == "unreachable" and exit0_since is not None and (time.time() - exit0_since) >= 25.0:
                    self._fail_slot(slot, 0)
                    return
                if health_state == "loading":
                    progress = (kernel_progress(spec.env.get("TVM_FFI_CACHE_DIR"), slot.started_at, time.time())
                                if spec.internal_driver == "turbo_core" else None)
                    with self._lock:
                        if self._slots.get(slot.slot_id) is slot and slot.status == "loading":
                            update_loading_health(slot, details, time.time() - slot.started_at)
                            if progress:
                                update_kernel_progress(slot, progress)
                    time.sleep(0.75)
                    continue

                if health_state == "ok":
                    with urllib.request.urlopen(f"{spec.base_url}/v1/models", timeout=2.5) as r:
                        if r.status == 200:
                            d = json.loads(r.read().decode("utf-8", "replace"))
                            data_list = d.get("data") if isinstance(d, dict) else None
                            if isinstance(data_list, list) and data_list:
                                cand_id = str(data_list[0].get("id") or "").strip()
                                if cand_id:
                                    served_id = cand_id

                if served_id:
                    if spec.internal_driver == "turbo_core" and not raw_ready:
                        time.sleep(1.0)
                        continue
                    # 3. Post-probe stability check: confirm process is still alive (not crashed on OOM/sm_70 right after bind)
                    if proc.poll() is not None and (not spec.stop_command or proc.returncode != 0):
                        self._fail_slot(slot, proc.returncode)
                        return
                    vram_final = 0.0 if is_apple_core else _sample_proc_vram_gib(proc.pid)
                    with self._lock:
                        if self._slots.get(slot.slot_id) is slot:
                            clean_id = served_id
                            if slot.model.get("name") and ("\\" in served_id or "/" in served_id or served_id.lower().endswith(".gguf")):
                                clean_id = str(slot.model["name"])
                            slot.served_model_id = clean_id
                            slot.vram_allocated_gib = max(slot.vram_allocated_gib, vram_final)
                            slot.verified_ready = True
                            slot.status = "ready"
                            slot.ready_at = time.time()
                            slot.load_progress_pct = 100
                            slot.load_stage = "模型已真实加载并校验就绪"
                            slot.loaded_gib = target_gib
                        else:
                            return
                    self._history.remember(slot.timing_key, slot.ready_at - slot.started_at)
                    vram_note = f" · 显存 {vram_final:.1f}G" if vram_final > 0.05 else ""
                    self._append_slot_log(slot, f"真实校验就绪！模型 {slot.served_model_id} 已挂载至 {format_engine_display(spec.engine_id, spec.internal_driver)} (端口 {spec.port}{vram_note})")
                    if self._on_state_change:
                        threading.Thread(target=self._safe_notify, args=("ready",), daemon=True).start()
                    return
            except Exception:
                pass
            time.sleep(0.75)

        self._fail_slot(
            slot,
            proc.poll(),
            override_msg=f"等待 {format_engine_display(spec.engine_id, spec.internal_driver)} 真实加载就绪超时（未通过 /health 与 /v1/models 校验）。",
        )
