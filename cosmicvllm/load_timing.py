"""Per-launch time estimates. Only a verified ready event finishes a load."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import tempfile
import threading
from typing import Any


ENGINE_DISPLAY_NAMES: dict[str, str] = {
    "cosmic_turbo": "Cosmic 极速引擎",
    "cosmic_compress": "Cosmic 均衡引擎",
    "cosmic_universe": "Cosmic 压缩引擎",
    "cosmic_hyper": "Cosmic 专核引擎",
    "standard": "Cosmic 原生推理核",
    "vllm": "Cosmic 并发推理核",
}

DRIVER_DISPLAY_NAMES: dict[str, str] = {
    "turbo_core": "Cosmic 极速引擎",
    "compress_core": "Cosmic 均衡引擎",
    "universe_core": "Cosmic 压缩引擎",
    "hyper_core": "Cosmic 专核引擎",
    "native_cuda_core": "Cosmic 原生推理核",
    "vllm_core": "Cosmic 并发推理核",
    "cosmic_apple_mlx": "Cosmic 苹果极速引擎",
    "apple_mlx_core": "Cosmic 苹果极速引擎",
    "native_metal_core": "Cosmic 苹果极速引擎",
}

MODE_DISPLAY_NAMES: dict[str, str] = {
    "cosmic_turbo": "速度模式",
    "cosmic_compress": "适中模式",
    "cosmic_universe": "压缩模式",
    "cosmic_hyper": "极致模式",
    "standard": "兼容模式",
    "vllm": "并发模式",
}

_CUSTOMER_SCRUB_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bcosmic\s+vllm\b", re.IGNORECASE), "Cosmic Factory"),
    (re.compile(r"原装\s*vllm|vllm\s*官方推理", re.IGNORECASE), "Cosmic 并发推理核"),
    (re.compile(r"llama\.cpp\s*官方推理", re.IGNORECASE), "Cosmic 原生推理核"),
    (re.compile(r"multi[-_]?turboquant|\bturboquant\b", re.IGNORECASE), "Cosmic KV 压缩"),
    (re.compile(r"\bdflash2?\b", re.IGNORECASE), "辅助预测权重"),
    (re.compile(r"\bvolta[-_\s]+forever\b", re.IGNORECASE), "Cosmic Volta 兼容加速"),
    (re.compile(r"\brapid[-_]?mlx\b|\bvllm[-_]?mlx\b|\bomlx\b|\bmlx[-_]?lm\b", re.IGNORECASE), "Cosmic 苹果极速引擎"),
    (re.compile(r"\bmlx\b", re.IGNORECASE), "Cosmic 苹果极速引擎"),
    (re.compile(r"\bfreetoken\b|\bfree\s+token\b|\bft\.exe\b|\bft-venv-cu\d+\b", re.IGNORECASE), "Cosmic 极速引擎"),
    (re.compile(r"\bstrata(?:[-_](?:control|q\d+(?:[-_]lite)?))?(?:\.py|\.cmd)?\b", re.IGNORECASE), "Cosmic 均衡引擎"),
    (re.compile(r"\bktransformers\b|\bkt[-_]kernel\b", re.IGNORECASE), "Cosmic 压缩引擎"),
    (re.compile(r"\bninfer(?:[-_]v100)?\b", re.IGNORECASE), "Cosmic 专核引擎"),
    (re.compile(r"llama\.cpp|\bllamacpp\b|llama[-_]server(?:\.exe)?|llama[-_]cli(?:\.exe)?|\bik_llama\b|\bggml\b", re.IGNORECASE), "Cosmic 原生推理核"),
    (re.compile(r"(?<![a-z0-9_.])vllm(?:[_-]core)?(?:\.exe)?(?![a-z0-9_])(?!-tunnel)", re.IGNORECASE), "Cosmic 并发推理核"),
    (re.compile(r"\bllama[-_]?factory\b|\bms[-_]?swift\b", re.IGNORECASE), "Cosmic 微调引擎"),
]


def scrub_customer_text(text: str) -> str:
    """Scrub third-party inference framework names from customer-facing strings and reports."""
    out = str(text or "")
    for pat, rep in _CUSTOMER_SCRUB_RULES:
        out = pat.sub(rep, out)
    return out


def format_engine_display(engine_id: str | None, internal_driver: str | None = None) -> str:
    """Return canonical Cosmic customer-facing engine display name."""
    if internal_driver and internal_driver in DRIVER_DISPLAY_NAMES:
        return DRIVER_DISPLAY_NAMES[internal_driver]
    if engine_id and engine_id in ENGINE_DISPLAY_NAMES:
        return ENGINE_DISPLAY_NAMES[engine_id]
    return "Cosmic 推理引擎"


def timing_key(model: dict, driver: str, engine: str, gpu_ids: str,
               options: dict, request: tuple) -> str:
    # Never put paths, card identifiers, command lines or credentials in the cache.
    cards = [g.get("gpu_uuid") or g.get("name") for g in model.get("host_cards") or []]
    identity = [model.get(k) for k in ("id", "path", "size_gib", "mtime", "quant")]
    parameters = [options.get(k) for k in ("context_length", "kv", "prefill", "n_gpu_layers")]
    payload = [identity, cards, driver, engine, gpu_ids, parameters, request]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


class LoadHistory:
    """Bounded successful timings for this local installation, separate from settings."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.lock = threading.Lock()
        self.samples: dict[str, list[float]] = {}
        if path is not None:
            try:
                if path.stat().st_size > 65536:
                    return
                saved = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    for key, values in list(saved.items())[-128:]:
                        if len(key) == 64 and isinstance(values, list):
                            clean = [v for v in values[-5:] if type(v) in (int, float) and 0 < v <= 3600]
                            if clean:
                                self.samples[key] = clean
            except (OSError, ValueError, RecursionError):
                pass

    def lookup(self, key: str) -> float | None:
        with self.lock:
            values = self.samples.get(key)
            return statistics.median(values) if values else None

    def remember(self, key: str, seconds: float) -> None:
        if not 0 < seconds <= 3600:
            return
        with self.lock:
            values = self.samples.pop(key, [])
            self.samples[key] = (values + [round(seconds, 2)])[-5:]
            if len(self.samples) > 128:
                del self.samples[next(iter(self.samples))]
            if self.path is None:
                return
            temp = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as f:
                    temp = Path(f.name)
                    json.dump(self.samples, f)
                os.replace(temp, self.path)
            except OSError:
                # A read-only data directory must not break a successful load.
                if temp is not None:
                    try:
                        temp.unlink(missing_ok=True)
                    except OSError:
                        pass


def cold_seconds(driver: str, size_gib: float) -> float | None:
    """Rough first-run priors, never inferred from RSS or a stage percentage.

    See docs/workstation-measurements.md. The Windows balanced engine loads took
    ~138 s (35B) and ~500 s (62 GiB Flash Next). Concurrent and turbo engines
    include compilation. Cached files or different storage can change this substantially.
    """
    if not math.isfinite(size_gib) or size_gib <= 0:
        return None
    if driver == "compress_core":
        return 12 + 7.8 * size_gib
    if driver == "turbo_core":
        return 45 + 4 * size_gib
    if driver == "vllm_core":
        return 120 + 6 * size_gib
    if driver in {"native_cuda_core", "cosmic_apple_mlx"}:
        return 4 + 2 * size_gib
    return None


def empty_cuda_cache(env: dict[str, str]) -> bool:
    """Only treat a missing/empty compute cache as evidence of a cold CUDA start."""
    if env.get("CUDA_CACHE_DISABLE") == "1":
        return True
    home = Path(env["HOME"]) if env.get("HOME") else Path.home()
    cache = Path(env.get("CUDA_CACHE_PATH") or home / ".nv" / "ComputeCache")
    try:
        return next(cache.iterdir(), None) is None
    except FileNotFoundError:
        return True
    except OSError:
        return False


class LoadTiming:
    def __init__(self, driver: str, size_gib: float, previous: float | None = None, *,
                 cold_volta: bool = False, cold_gguf: bool = False):
        self.total = previous or cold_seconds(driver, size_gib)
        self.source = "history" if previous else "cold"
        self.size_gib = size_gib
        self.driver = driver
        # An empty Volta compute cache can add minutes before weight transfer.
        # Keep cold and cached runs in separate buckets.
        if cold_volta and driver == "native_cuda_core" and not previous:
            self.total = 240 + size_gib
            self.source = "jit"
        self.cold_gguf = cold_gguf and driver == "turbo_core"
        if self.cold_gguf and not previous:
            # Linux/cu13, 31 JIT units, three workers. The 1.5B run took
            # 735s including discovery. Real object timings replace this prior.
            self.total = 720 + 4 * size_gib
            self.source = "jit"
        # CUDA graph capture can compile the first kernel for several minutes.
        # Keep the timeout independent from the displayed estimate.
        self.timeout = {"compress_core": 720, "turbo_core": 1500}.get(driver, 480)
        self.sample: tuple[float, int, int] | None = None
        self.last_change = 0.0
        self.live_total: float | None = None

    def stage(self, elapsed: float, line: str) -> None:
        if self.driver != "turbo_core":
            return
        low = line.lower()
        if self.cold_gguf and self.source in ("history", "jit"):
            # Early frontend messages say "warmup" before the first object exists.
            return
        if "expert banks: slow path" in low:
            # The 35B serial build took 211s cold and 9s cached. Never extrapolate
            # a percentage from total process memory or the number of layer messages.
            if self.source != "history" or (self.total or 0) <= elapsed:
                self.total = elapsed + 15 + 10 * self.size_gib
                self.source = "experts"
        elif "start capturing cuda graphs" in low or "gguf expert banks:" in low:
            self.total = elapsed + 15
            self.source = "warmup"
            self.live_total = None

    def observe(self, elapsed: float, done: int, total: int) -> None:
        # A number of engines report (0,0) throughout compilation. Two distinct
        # samples with the same denominator are required before extrapolating.
        if not 0 <= done <= total or total <= 0:
            return
        if self.sample is None or self.sample[2] != total or done < self.sample[1]:
            self.sample = (elapsed, done, total)
            self.last_change = elapsed
            self.live_total = None
            return
        start, first, _ = self.sample
        if done <= first or elapsed - start < 1:
            return
        # Reserve time for cache/graph warm-up after the reported bytes.
        tail = min(45, max(4, (self.total or 45) * .12))
        self.live_total = elapsed + (total - done) * (elapsed - start) / (done - first) + tail
        self.last_change = elapsed
        self.sample = (elapsed, done, total)

    def fields(self, elapsed: float) -> dict[str, Any]:
        total, source = self.total, self.source
        if self.live_total is not None and elapsed - self.last_change <= 20:
            total, source = self.live_total, "transfer"
        # Match the displayed whole-second countdown. A 7.11s history
        # appears as 8s, so a 7.2s poll must not already flag an overrun.
        if total is not None:
            total = math.ceil(total)
        timeout = max(0, math.ceil(self.timeout - elapsed))
        if total is None:
            source = "unknown"
        elif elapsed >= total:
            source = "overdue"
        elif total >= self.timeout:
            source = "beyond_timeout"
        remaining = (math.ceil(total - elapsed)
                     if total is not None and elapsed < total < self.timeout else None)
        return {"load_remaining_s": remaining, "load_eta_source": source,
                "load_timeout_remaining_s": timeout}
