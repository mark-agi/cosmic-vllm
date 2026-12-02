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
import urllib.request
from typing import Any

from .config import CosmicConfig
from .engines.adapters import EngineLaunchSpec, engine_display_name, resolve_launch_spec

# Strict brand sanitizer so internal third-party engine names never leak to UI console logs
_LOG_REDACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"freetoken", re.IGNORECASE), "cosmic-turbo"),
    (re.compile(r"ktransformers|kt[_-]kernel", re.IGNORECASE), "cosmic-universe"),
    (re.compile(r"strata[-_]q\d+", re.IGNORECASE), "cosmic-compress"),
    (re.compile(r"strata", re.IGNORECASE), "cosmic-compress"),
    (re.compile(r"rapid[-_]?mlx|vllm[-_]?mlx|\bomlx\b|mlx[-_]?lm", re.IGNORECASE), "cosmic-apple-core"),
    (re.compile(r"llama[-_]?factory", re.IGNORECASE), "cosmic-finetune"),
    (re.compile(r"turboquant", re.IGNORECASE), "cosmic-kv"),
    (re.compile(r"ft\.exe", re.IGNORECASE), "cosmic-turbo-core"),
    (re.compile(r"ft-venv-cu\d+", re.IGNORECASE), "cosmic-runtime"),
    (re.compile(r"\x1b\[[0-9;]*m"), ""),
]

_OFFLOAD_RE = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers", re.IGNORECASE)
_SHARD_PCT_RE = re.compile(r"(\d{1,3})%\|")


def _sanitize_log(line: str) -> str:
    out = line.rstrip()
    for pat, rep in _LOG_REDACTIONS:
        out = pat.sub(rep, out)
    return out


def _find_free_port(preferred: int = 18080) -> int:
    for p in range(preferred, preferred + 40):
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


def _sample_proc_vram_gib(pid: int) -> float:
    if pid <= 0:
        return 0.0
    try:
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
            if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == pid:
                try:
                    total_mib += float(parts[1])
                except ValueError:
                    pass
        return round(total_mib / 1024.0, 2)
    except Exception:
        return 0.0


def parse_load_progress_line(line: str) -> tuple[int | None, str | None]:
    """Extract (progress_pct, stage_label) from an engine startup log line."""
    low = line.lower()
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
        return 86, "正在初始化 Cosmic 苹果超频引擎与 Radix 缓存…"
    if "initializing, n_slots" in low or "kv cache" in low or "kv_unified" in low:
        return 88, "正在初始化 KV Cache 与融合注意力加速…"
    if "capturing cuda graphs" in low or "graph capture" in low:
        return 90, "正在编译与预热 GPU 计算图…"
    if "model loaded" in low or "listening on http" in low or "uvicorn running" in low or "application startup complete" in low or "api server is ready to serve" in low:
        return 96, "推理核心已启动，正在完成最终健康检查…"
    return None, None


class RuntimeSupervisor:
    """Owns the active local inference engine subprocess, live loading progress, and logs."""

    def __init__(self, cfg_getter, on_state_change=None):
        self._cfg_getter = cfg_getter
        self._on_state_change = on_state_change
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._spec: EngineLaunchSpec | None = None
        self._model: dict[str, Any] | None = None
        self._mode: str = "balanced"
        self._status: str = "idle"  # idle | loading | ready | error
        self._error: str = ""
        self._started_at: float | None = None
        self._ready_at: float | None = None
        self._served_model_id: str | None = None
        self._logs: collections.deque[str] = collections.deque(maxlen=400)
        self._raw_ready_seen: bool = False
        self._load_gen: int = 0
        # Live loading telemetry
        self._load_progress_pct: int = 0
        self._load_stage: str = ""
        self._loaded_gib: float = 0.0
        self._target_gib: float = 0.0

    def status(self) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._spec and not self._spec.stop_command:
                rc = self._proc.poll()
                if rc is not None and self._status in ("loading", "ready"):
                    self._status = "error"
                    self._error = f"运行核心异常退出 (code {rc})"
                    self._load_stage = "推理核心异常退出"
            eng_id = self._spec.engine_id if self._spec else None
            opts = dict(self._spec.resolved_options) if self._spec else {}
            ctx_len = int(opts.get("context_length") or 0) or None
            now = time.time()
            elapsed = round(now - self._started_at, 1) if (self._started_at and self._status == "loading") else (
                round((self._ready_at - self._started_at), 1) if (self._ready_at and self._started_at) else None
            )
            return {
                "status": self._status,
                "error": self._error,
                "engine_id": eng_id,
                "engine_label": engine_display_name(eng_id) if eng_id else None,
                "mode": self._mode,
                "backend_url": self._spec.base_url if self._spec else None,
                "supports_anthropic_native": self._spec.supports_anthropic_native if self._spec else False,
                "model": self._model,
                "served_model_id": self._served_model_id or (self._model["name"] if self._model else None),
                "context_length": ctx_len,
                "options": opts,
                "plan_summary": str(opts.get("plan_summary") or ""),
                "plan_warning": str(opts.get("plan_warning") or ""),
                "load_progress_pct": 100 if self._status == "ready" else (0 if self._status == "idle" else self._load_progress_pct),
                "load_stage": "模型已就绪，可随时对话与调用" if self._status == "ready" else self._load_stage,
                "loaded_gib": self._loaded_gib,
                "target_gib": self._target_gib,
                "load_elapsed_s": elapsed,
                "started_at": self._started_at,
                "ready_at": self._ready_at,
                "load_seconds": round((self._ready_at - self._started_at), 1) if (self._ready_at and self._started_at) else None,
            }

    def logs(self, tail: int = 120) -> list[str]:
        with self._lock:
            return list(self._logs)[-tail:]

    def _append_log(self, line: str) -> None:
        clean = _sanitize_log(line)
        with self._lock:
            self._logs.append(f"[{time.strftime('%H:%M:%S')}] {clean}")

    def eject(self) -> dict[str, Any]:
        with self._lock:
            self._load_gen += 1
            proc = self._proc
            spec = self._spec
            self._proc = None
            self._spec = None
            self._model = None
            self._served_model_id = None
            self._status = "idle"
            self._error = ""
            self._started_at = None
            self._ready_at = None
            self._raw_ready_seen = False
            self._load_progress_pct = 0
            self._load_stage = ""
            self._loaded_gib = 0.0
            self._target_gib = 0.0

        if spec and spec.stop_command:
            try:
                subprocess.run(
                    spec.stop_command,
                    capture_output=True, timeout=15,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            except Exception:
                pass

        if proc and proc.poll() is None:
            try:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True, timeout=10,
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
        self._append_log("模型已卸载，GPU 显存已完全释放。")
        if self._on_state_change:
            threading.Thread(target=self._safe_notify, args=("idle",), daemon=True).start()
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
    ) -> dict[str, Any]:
        self.eject()
        cfg: CosmicConfig = self._cfg_getter()
        port = _find_free_port(18080)
        spec = resolve_launch_spec(
            model=model,
            cfg=cfg,
            port=port,
            mode=mode,
            engine_override=engine_override,
            context_length=context_length,
            kv_cache=kv_cache,
            speculative=speculative,
            engine_config=engine_config,
        )

        target_gib = max(0.2, float(model.get("size_gib") or 0.0))
        with self._lock:
            self._load_gen += 1
            gen = self._load_gen
            self._spec = spec
            self._model = model
            self._mode = mode
            self._status = "loading"
            self._error = ""
            self._started_at = time.time()
            self._ready_at = None
            self._served_model_id = None
            self._raw_ready_seen = False
            self._load_progress_pct = 6
            self._load_stage = f"正在启动 {engine_display_name(spec.engine_id)} 并校验权重文件…"
            self._loaded_gib = 0.0
            self._target_gib = round(target_gib, 2)
            self._logs.clear()

        self._append_log(f"正在以 [{engine_display_name(spec.engine_id)}] 启动模型 -> {model['name']}")
        if spec.resolved_options.get("plan_summary"):
            self._append_log(f"自动显存/内存规划: {spec.resolved_options['plan_summary']}")
        self._append_log(f"运行参数: {spec.resolved_options}")

        child_env = dict(spec.env)
        child_env.setdefault("PYTHONUNBUFFERED", "1")
        child_env.setdefault("PYTHONUTF8", "1")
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

        proc = subprocess.Popen(spec.command, **popen_kwargs)
        with self._lock:
            self._proc = proc
            self._load_progress_pct = 10
            self._load_stage = "推理进程已拉起，正在读取模型结构与分配显存…"

        threading.Thread(target=self._pump_logs, args=(proc, gen), daemon=True).start()
        threading.Thread(target=self._wait_ready, args=(proc, spec, gen), daemon=True).start()
        return self.status()

    def _pump_logs(self, proc: subprocess.Popen, gen: int) -> None:
        if not proc.stdout:
            return
        try:
            for line in proc.stdout:
                is_ready_marker = "API server is ready to serve" in line
                pct, stage = parse_load_progress_line(line)
                clean = _sanitize_log(line)
                with self._lock:
                    if gen != self._load_gen:
                        break
                    if is_ready_marker:
                        self._raw_ready_seen = True
                    if pct is not None and pct > self._load_progress_pct:
                        self._load_progress_pct = pct
                    if stage:
                        self._load_stage = stage
                    self._logs.append(clean)
        except Exception:
            pass

    def _wait_ready(self, proc: subprocess.Popen, spec: EngineLaunchSpec, gen: int) -> None:
        deadline = time.time() + (720 if spec.internal_driver == "compress_core" else 480)
        served_id: str | None = None
        last_mem_poll = 0.0
        while time.time() < deadline:
            with self._lock:
                if gen != self._load_gen:
                    return
                raw_ready = self._raw_ready_seen
                target_gib = self._target_gib or 1.0
                cur_pct = self._load_progress_pct
            if not spec.stop_command and proc.poll() is not None:
                with self._lock:
                    if gen == self._load_gen:
                        self._status = "error"
                        self._error = f"{engine_display_name(spec.engine_id)} 启动退出 (code {proc.returncode})"
                        self._load_stage = "启动异常退出，请查看下方日志"
                return
            if spec.stop_command and proc.poll() is not None and proc.returncode != 0:
                with self._lock:
                    if gen == self._load_gen:
                        self._status = "error"
                        self._error = f"{engine_display_name(spec.engine_id)} 启动失败 (code {proc.returncode})"
                        self._load_stage = "启动失败，请查看下方日志"
                return

            # Sample real VRAM + RAM loaded by the inference engine so progress bar moves smoothly during DMA load
            now = time.time()
            if now - last_mem_poll >= 1.0 and cur_pct < 86:
                last_mem_poll = now
                is_apple_core = spec.internal_driver in ("cosmic_apple_mlx", "apple_mlx_core", "native_metal_core")
                vram_g = 0.0 if is_apple_core else _sample_proc_vram_gib(proc.pid)
                rss_g = _sample_proc_rss_gib(proc.pid)
                loaded_g = round(min(target_gib, vram_g + max(0.0, rss_g - 0.25)), 2)
                if loaded_g > 0.15:
                    mem_pct = min(84, max(14, 12 + int(72.0 * (loaded_g / max(0.5, target_gib)))))
                    with self._lock:
                        if gen == self._load_gen and self._status == "loading":
                            self._loaded_gib = max(self._loaded_gib, loaded_g)
                            if mem_pct > self._load_progress_pct:
                                self._load_progress_pct = mem_pct
                            if self._load_progress_pct < 84:
                                detail_parts = []
                                if is_apple_core and rss_g > 0.25:
                                    detail_parts.append(f"统一内存 {rss_g:.1f}G")
                                else:
                                    if vram_g > 0.05:
                                        detail_parts.append(f"显存 {vram_g:.1f}G")
                                    if rss_g > 0.3:
                                        detail_parts.append(f"内存 {rss_g:.1f}G")
                                detail_txt = f"（{' + '.join(detail_parts)}）" if detail_parts else ""
                                self._load_stage = f"正在载入权重 {self._loaded_gib:.1f} / {target_gib:.1f} GB {detail_txt}…"

            try:
                if not served_id:
                    with urllib.request.urlopen(f"{spec.base_url}/v1/models", timeout=2.5) as r:
                        if r.status == 200:
                            d = json.loads(r.read().decode("utf-8", "replace"))
                            if d.get("data"):
                                served_id = d["data"][0]["id"]
                if served_id:
                    if spec.internal_driver == "turbo_core" and not raw_ready:
                        time.sleep(1.5)
                        continue
                    with self._lock:
                        if gen == self._load_gen:
                            clean_id = served_id
                            if self._model and self._model.get("name") and ("\\" in served_id or "/" in served_id or served_id.lower().endswith(".gguf")):
                                clean_id = str(self._model["name"])
                            self._served_model_id = clean_id
                            self._status = "ready"
                            self._ready_at = time.time()
                            self._load_progress_pct = 100
                            self._load_stage = "模型就绪"
                            self._loaded_gib = target_gib
                    self._append_log(f"就绪！模型 {self._served_model_id} 已挂载至 {engine_display_name(spec.engine_id)}")
                    if self._on_state_change:
                        threading.Thread(target=self._safe_notify, args=("ready",), daemon=True).start()
                    return
            except Exception:
                pass
            time.sleep(0.75)

        with self._lock:
            if gen == self._load_gen and self._status == "loading":
                self._status = "error"
                self._error = f"等待 {engine_display_name(spec.engine_id)} 就绪超时。"
                self._load_stage = "加载超时"
