"""Comparative inference benchmark harness for Cosmic multi-tier engines and baselines."""
from __future__ import annotations

import json
import math
import os
import re
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import ConfigStore, CosmicConfig, default_data_dir, discover_lmstudio_llama_server
from .engines.adapters import customer_engine_display_name, engine_display_name, to_public_engine_id
from .hardware import get_hardware_snapshot
from .library import scan_library
from .load_timing import scrub_customer_text
from .parallel import launch_cards, selected_hardware
from .runtimes import _scrub_runtime_log
from .stream_usage import CompletionStats
from .supervisor import RuntimeSupervisor, _sample_proc_rss_gib, _sample_proc_vram_gib

DEFAULT_WARMUP_PROMPT = "请用一句话回答：1+1等于几？"

DEFAULT_BENCHMARK_PROMPTS: tuple[str, ...] = (
    "请分点说明本地大模型推理中 KV Cache 量化的原理、优势与潜在精度影响，给出具体工程建议。",
    "请用 Python 实现一个线程安全的 LRU Cache 类，支持容量上限、O(1) 读写与命中率统计，并附简短注释。",
    "分析多卡并行推理中张量并行（TP）与流水线并行（PP）在通信开销、显存分布与首字延迟上的差异。",
)

_DEBRAND_EXTRA_RE = re.compile(
    r"(?:lm[-_\s]?studio|cosmic\s+vllm|free\s+token|ik_llama|\bggml\b|llama\.cpp|llama-server(?:\.exe)?|llama-cli|freetoken|strata|ktransformers|kt[_-]kernel|\bvllm\b|\bmlx\b|ninfer|volta[-_\s]?forever)",
    re.IGNORECASE,
)

_DEBRAND_LABELS: dict[str, str] = {
    "cosmic_turbo": "速度模式 (Cosmic 极速引擎)",
    "cosmic_compress": "适中模式 (Cosmic 均衡引擎)",
    "cosmic_universe": "压缩模式 (Cosmic 压缩引擎)",
    "cosmic_hyper": "极致模式 (Cosmic 专核引擎)",
    "standard": "兼容模式 (Cosmic 原生推理核)",
    "vllm": "并发模式 (Cosmic 并发推理核)",
    "lmstudio": "外部对照基准",
}


def _debrand_text(text: str) -> str:
    cleaned = scrub_customer_text(_scrub_runtime_log(text or ""))
    return _DEBRAND_EXTRA_RE.sub("对照组件", cleaned)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (max(0.0, min(100.0, pct)) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _find_free_port(preferred: int = 18190) -> int:
    for port in range(preferred, preferred + 60):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _stream_completion(
    base_url: str,
    model_name: str,
    prompt: str,
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Execute one deterministic streaming /v1/chat/completions request and collect TTFT & TPS."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_t: float | None = None
    stats = CompletionStats(0)
    done = False
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                done = True
                break
            if not body:
                continue
            event = json.loads(body)
            if stats.observe(event):
                first_t = time.perf_counter()
            chunks += 1
    end_t = time.perf_counter()
    if stats.error or first_t is None or (not stats.output and stats.tokens <= 0) or not (done or stats.finished):
        raise RuntimeError("推理流未返回完整有效响应")
    total_s = max(1e-6, end_t - t0)
    ttft_s = max(1e-6, first_t - t0)
    decode_s = max(1e-6, end_t - first_t)
    tokens = int(stats.tokens or chunks)
    decode_tps = float(stats.tps) if stats.tps > 0 else (max(1, tokens - 1) / decode_s if tokens > 1 else tokens / total_s)
    e2e_tps = tokens / total_s
    return {
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "completion_tokens": tokens,
        "elapsed_s": round(total_s, 3),
    }


def _aggregate_prompt_metrics(
    engine_id: str,
    load_time_s: float,
    prompt_runs: list[dict[str, Any]],
    peak_vram_mib: float = 0.0,
    resident_ram_mib: float = 0.0,
) -> dict[str, Any]:
    ttfts = [float(r["ttft_ms"]) for r in prompt_runs]
    decodes = [float(r["decode_tps"]) for r in prompt_runs]
    e2es = [float(r["e2e_tps"]) for r in prompt_runs]
    ttft_med = round(_percentile(ttfts, 50.0), 2)
    ttft_p95 = round(_percentile(ttfts, 95.0), 2)
    mean_decode = round(sum(decodes) / max(1, len(decodes)), 2)
    mean_e2e = round(sum(e2es) / max(1, len(e2es)), 2)
    return {
        "engine_id": engine_id,
        "display_name": _DEBRAND_LABELS.get(engine_id, customer_engine_display_name(engine_id)),
        "customer_label": customer_engine_display_name(engine_id) if engine_id != "lmstudio" else _DEBRAND_LABELS["lmstudio"],
        "status": "ok",
        "error": "",
        "load_time_s": round(float(load_time_s), 3),
        "ttft_ms": ttft_med,
        "ttft_median_ms": ttft_med,
        "ttft_p95_ms": ttft_p95,
        "decode_tps": mean_decode,
        "e2e_tps": mean_e2e,
        "peak_vram_mib": round(float(peak_vram_mib), 1),
        "resident_ram_mib": round(float(resident_ram_mib), 1),
        "target_300_tps_met": mean_decode >= 300.0,
        "prompt_runs": prompt_runs,
    }


def format_debranded_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Return a customer-safe de-branded benchmark summary with zero third-party identifiers."""
    rows: list[dict[str, Any]] = []
    for item in report.get("results") or []:
        eid = str(item.get("engine_id") or "")
        rows.append({
            "engine_id": eid,
            "display_name": _DEBRAND_LABELS.get(eid, _debrand_text(str(item.get("display_name") or eid))),
            "customer_label": item.get("customer_label") or (customer_engine_display_name(eid) if eid != "lmstudio" else _DEBRAND_LABELS["lmstudio"]),
            "status": item.get("status"),
            "error": _debrand_text(str(item.get("error") or "")),
            "load_time_s": item.get("load_time_s"),
            "ttft_ms": item.get("ttft_ms"),
            "ttft_p95_ms": item.get("ttft_p95_ms"),
            "decode_tps": item.get("decode_tps"),
            "e2e_tps": item.get("e2e_tps"),
            "peak_vram_mib": item.get("peak_vram_mib"),
            "resident_ram_mib": item.get("resident_ram_mib"),
            "speedup_vs_standard_pct": item.get("speedup_vs_standard_pct"),
            "speedup_vs_lmstudio_pct": item.get("speedup_vs_lmstudio_pct"),
            "speedup_vs_vllm_pct": item.get("speedup_vs_vllm_pct"),
            "target_300_tps_met": bool(item.get("target_300_tps_met")),
        })
    best_eid = report.get("best_cosmic_engine")
    return {
        "timestamp": report.get("timestamp"),
        "model_id": report.get("model_id"),
        "model_name": report.get("model_name"),
        "gpu_ids": report.get("gpu_ids"),
        "context_length": report.get("context_length"),
        "max_tokens": report.get("max_tokens"),
        "warmup_runs": report.get("warmup_runs"),
        "prompt_count": report.get("prompt_count"),
        "best_cosmic_engine": best_eid,
        "best_cosmic_display_name": _DEBRAND_LABELS.get(str(best_eid or ""), "") if best_eid else None,
        "best_decode_tps": report.get("best_decode_tps"),
        "target_300_tps_met": bool(report.get("target_300_tps_met")),
        "avg_speedup_vs_standard_pct": report.get("avg_speedup_vs_standard_pct"),
        "results": rows,
    }


class BenchmarkSuiteRunner:
    """Runs comparative multi-engine benchmarks against standard, vllm, and LM Studio baselines."""

    def __init__(
        self,
        cfg: CosmicConfig | None = None,
        *,
        data_dir: Path | None = None,
        supervisor: RuntimeSupervisor | None = None,
        engine_runner: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
        self.cfg = cfg if cfg is not None else ConfigStore(self.data_dir).config
        self.supervisor = supervisor if supervisor is not None else RuntimeSupervisor(lambda: self.cfg)
        self._engine_runner = engine_runner

    def _resolve_model(self, model_id: str, hw: dict[str, Any]) -> dict[str, Any]:
        models = scan_library(self.cfg.model_dirs, hw)
        key = (model_id or "").strip()
        low = key.lower()
        match = (
            next((m for m in models if m.get("id") == key), None)
            or next((m for m in models if str(m.get("name") or "").strip().lower() == low), None)
            or next((m for m in models if low and (low in str(m.get("name") or "").lower() or low in str(m.get("id") or "").lower())), None)
        )
        if match:
            return dict(match)
        if key and os.path.exists(key):
            p = Path(key)
            return {
                "id": p.stem,
                "name": p.stem,
                "path": str(p),
                "format": "safetensors" if p.is_dir() else "gguf",
                "size_gib": round(p.stat().st_size / (1024**3), 2) if p.is_file() else 0.0,
            }
        raise ValueError(f"未在模型库找到模型: {model_id}")

    def _run_managed_engine(
        self,
        engine_id: str,
        model: dict[str, Any],
        gpu_ids: str | None,
        context_length: int,
        prompts: list[str],
        warmup_runs: int,
        max_tokens: int,
    ) -> dict[str, Any]:
        self.supervisor.eject()
        t_start = time.perf_counter()
        try:
            mode_map = {
                "cosmic_turbo": "max_speed",
                "cosmic_compress": "balanced",
                "cosmic_universe": "memory_tier",
                "cosmic_hyper": "hyper_speed",
            }
            st = self.supervisor.load(
                model=model,
                mode=mode_map.get(engine_id, "balanced"),
                engine_override=engine_id,
                context_length=context_length,
                gpu_ids=gpu_ids,
            )
            slot_id = st.get("slot_id")
            deadline = time.monotonic() + 900.0
            while time.monotonic() < deadline:
                cur = self.supervisor.status()
                if cur.get("status") == "ready" and cur.get("backend_url"):
                    st = cur
                    break
                if cur.get("status") == "error":
                    raise RuntimeError(cur.get("error") or "模型加载失败")
                time.sleep(0.5)
            else:
                raise RuntimeError("等待模型就绪超时")

            load_time_s = time.perf_counter() - t_start
            base_url = str(st["backend_url"])
            served_id = str(st.get("served_model_id") or model.get("name") or "model")
            pids = self.supervisor.managed_slot_pids()
            root_pid = next((pid for pid, sid in pids.items() if sid == slot_id), 0)

            for _ in range(max(0, warmup_runs)):
                _stream_completion(base_url, served_id, DEFAULT_WARMUP_PROMPT, max_tokens=64, temperature=0.0)

            peak_vram_mib = 0.0
            peak_ram_mib = 0.0
            runs: list[dict[str, Any]] = []
            for idx, prompt in enumerate(prompts):
                run_res = _stream_completion(base_url, served_id, prompt, max_tokens=max_tokens, temperature=0.0)
                run_res["prompt_index"] = idx
                runs.append(run_res)
                if root_pid > 0:
                    peak_vram_mib = max(peak_vram_mib, _sample_proc_vram_gib(root_pid) * 1024.0)
                    peak_ram_mib = max(peak_ram_mib, _sample_proc_rss_gib(root_pid) * 1024.0)
            if peak_vram_mib <= 0.0:
                peak_vram_mib = float(st.get("vram_allocated_gib") or 0.0) * 1024.0
            return _aggregate_prompt_metrics(engine_id, load_time_s, runs, peak_vram_mib, peak_ram_mib)
        finally:
            self.supervisor.eject()

    def _run_lmstudio_baseline(
        self,
        model: dict[str, Any],
        gpu_ids: str | None,
        context_length: int,
        prompts: list[str],
        warmup_runs: int,
        max_tokens: int,
        baseline_json: str | Path | None = None,
    ) -> dict[str, Any]:
        if baseline_json:
            p = Path(baseline_json)
            if not p.is_file():
                return {
                    "engine_id": "lmstudio",
                    "display_name": _DEBRAND_LABELS["lmstudio"],
                    "customer_label": _DEBRAND_LABELS["lmstudio"],
                    "status": "error",
                    "error": f"指定的基线文件不存在: {p}",
                    "target_300_tps_met": False,
                }
            raw = json.loads(p.read_text(encoding="utf-8"))
            decode_tps = float(raw.get("decode_tps") or 0.0)
            ttft_ms = float(raw.get("ttft_ms") or raw.get("ttft_median_ms") or 0.0)
            return {
                "engine_id": "lmstudio",
                "display_name": _DEBRAND_LABELS["lmstudio"],
                "customer_label": _DEBRAND_LABELS["lmstudio"],
                "status": "ok",
                "error": "",
                "source": "baseline_json",
                "load_time_s": round(float(raw.get("load_time_s") or 0.0), 3),
                "ttft_ms": round(ttft_ms, 2),
                "ttft_median_ms": round(ttft_ms, 2),
                "ttft_p95_ms": round(float(raw.get("ttft_p95_ms") or ttft_ms), 2),
                "decode_tps": round(decode_tps, 2),
                "e2e_tps": round(float(raw.get("e2e_tps") or decode_tps), 2),
                "peak_vram_mib": round(float(raw.get("peak_vram_mib") or 0.0), 1),
                "resident_ram_mib": round(float(raw.get("resident_ram_mib") or 0.0), 1),
                "target_300_tps_met": decode_tps >= 300.0,
                "prompt_runs": raw.get("prompt_runs") or [],
            }

        bins = discover_lmstudio_llama_server()
        if not bins or str(model.get("format") or "gguf").lower() != "gguf":
            return {
                "engine_id": "lmstudio",
                "display_name": _DEBRAND_LABELS["lmstudio"],
                "customer_label": _DEBRAND_LABELS["lmstudio"],
                "status": "skipped",
                "error": "未检测到本地对照运行时，可通过 --lmstudio-baseline-json 提供基线数据",
                "target_300_tps_met": False,
            }

        exe = bins[0]
        port = _find_free_port(18210)
        cmd = [
            exe,
            "-m", str(model["path"]),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-ngl", "99",
            "-c", str(context_length),
        ]
        env = os.environ.copy()
        if gpu_ids:
            env["CUDA_VISIBLE_DEVICES"] = gpu_ids
        t_start = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        base_url = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + 240.0
            served_id = str(model.get("name") or "model")
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"基线服务退出 (code {proc.returncode})")
                try:
                    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=2.0) as r:
                        if r.status == 200:
                            body = json.loads(r.read().decode("utf-8", "replace"))
                            if isinstance(body.get("data"), list) and body["data"]:
                                served_id = str(body["data"][0].get("id") or served_id)
                                break
                except Exception:
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError("等待基线服务就绪超时")

            load_time_s = time.perf_counter() - t_start
            for _ in range(max(0, warmup_runs)):
                _stream_completion(base_url, served_id, DEFAULT_WARMUP_PROMPT, max_tokens=64, temperature=0.0)
            peak_vram_mib = 0.0
            peak_ram_mib = 0.0
            runs: list[dict[str, Any]] = []
            for idx, prompt in enumerate(prompts):
                run_res = _stream_completion(base_url, served_id, prompt, max_tokens=max_tokens, temperature=0.0)
                run_res["prompt_index"] = idx
                runs.append(run_res)
                peak_vram_mib = max(peak_vram_mib, _sample_proc_vram_gib(proc.pid) * 1024.0)
                peak_ram_mib = max(peak_ram_mib, _sample_proc_rss_gib(proc.pid) * 1024.0)
            return _aggregate_prompt_metrics("lmstudio", load_time_s, runs, peak_vram_mib, peak_ram_mib)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()

    def run_suite(
        self,
        model_id: str,
        *,
        engines: list[str] | None = None,
        gpu_ids: str | None = None,
        context_length: int = 8192,
        max_tokens: int = 256,
        warmup_runs: int = 1,
        prompts: list[str] | None = None,
        lmstudio_baseline_json: str | Path | None = None,
        include_lmstudio: bool = True,
        debranded: bool = False,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        hw_full = get_hardware_snapshot(force=True)
        hw = selected_hardware(hw_full, gpu_ids) if gpu_ids else hw_full
        model = self._resolve_model(model_id, hw)
        cards = launch_cards(hw)
        ram = hw.get("ram") or {}
        model.update({
            "host_cards": cards,
            "explicit_gpu_ids": bool(gpu_ids),
            "host_gpu_available": bool(hw.get("is_apple_silicon") or cards),
            "is_apple_silicon": bool(hw.get("is_apple_silicon")),
            "host_vram_gib": hw.get("total_vram_gib") or 0.0,
            "host_free_vram_gib": round(sum(float(c.get("vram_free_mib") or 0.0) for c in cards) / 1024.0, 2),
            "host_free_ram_gib": float(ram.get("available_gib") or 0.0),
            "host_total_ram_gib": float(ram.get("total_gib") or 0.0),
            "host_gpu_name": str(cards[0].get("name") or "") if cards else "",
            "host_has_volta_gpu": bool(hw.get("has_volta_gpu")),
            "host_cpu_threads": int(hw.get("cpu_threads") or os.cpu_count() or 8),
        })

        prompt_list = list(prompts or DEFAULT_BENCHMARK_PROMPTS)
        if len(prompt_list) < 3:
            raise ValueError("基准测试至少需要 3 条确定性提示词。")
        req_engines = [to_public_engine_id(e) or e for e in (engines or ["cosmic_turbo", "cosmic_compress", "standard", "vllm"])]
        ordered_engines: list[str] = []
        for eid in [*req_engines, "standard", "vllm"]:
            if eid not in ordered_engines and eid != "lmstudio":
                ordered_engines.append(eid)

        results: list[dict[str, Any]] = []
        for eid in ordered_engines:
            try:
                if self._engine_runner is not None:
                    res = self._engine_runner(
                        eid,
                        model=model,
                        gpu_ids=gpu_ids,
                        context_length=context_length,
                        prompts=prompt_list,
                        warmup_runs=warmup_runs,
                        max_tokens=max_tokens,
                    )
                else:
                    res = self._run_managed_engine(
                        eid,
                        model,
                        gpu_ids,
                        context_length,
                        prompt_list,
                        warmup_runs,
                        max_tokens,
                    )
                res.setdefault("engine_id", eid)
                res.setdefault("display_name", _DEBRAND_LABELS.get(eid, customer_engine_display_name(eid)))
                res.setdefault("customer_label", customer_engine_display_name(eid))
                res.setdefault("status", "ok")
                res["target_300_tps_met"] = float(res.get("decode_tps") or 0.0) >= 300.0
                results.append(res)
            except Exception as exc:
                results.append({
                    "engine_id": eid,
                    "display_name": _DEBRAND_LABELS.get(eid, customer_engine_display_name(eid)),
                    "customer_label": customer_engine_display_name(eid),
                    "status": "error",
                    "error": _debrand_text(str(exc)),
                    "load_time_s": 0.0,
                    "ttft_ms": 0.0,
                    "ttft_median_ms": 0.0,
                    "ttft_p95_ms": 0.0,
                    "decode_tps": 0.0,
                    "e2e_tps": 0.0,
                    "peak_vram_mib": 0.0,
                    "resident_ram_mib": 0.0,
                    "target_300_tps_met": False,
                    "prompt_runs": [],
                })

        if include_lmstudio or lmstudio_baseline_json or "lmstudio" in req_engines:
            if self._engine_runner is not None and lmstudio_baseline_json is None:
                try:
                    lms_res = self._engine_runner(
                        "lmstudio",
                        model=model,
                        gpu_ids=gpu_ids,
                        context_length=context_length,
                        prompts=prompt_list,
                        warmup_runs=warmup_runs,
                        max_tokens=max_tokens,
                    )
                except Exception as exc:
                    lms_res = {
                        "engine_id": "lmstudio",
                        "display_name": _DEBRAND_LABELS["lmstudio"],
                        "customer_label": _DEBRAND_LABELS["lmstudio"],
                        "status": "skipped",
                        "error": _debrand_text(str(exc)),
                        "target_300_tps_met": False,
                    }
            else:
                try:
                    lms_res = self._run_lmstudio_baseline(
                        model,
                        gpu_ids,
                        context_length,
                        prompt_list,
                        warmup_runs,
                        max_tokens,
                        baseline_json=lmstudio_baseline_json,
                    )
                except Exception as exc:
                    lms_res = {
                        "engine_id": "lmstudio",
                        "display_name": _DEBRAND_LABELS["lmstudio"],
                        "customer_label": _DEBRAND_LABELS["lmstudio"],
                        "status": "error",
                        "error": _debrand_text(str(exc)),
                        "load_time_s": 0.0,
                        "ttft_ms": 0.0,
                        "ttft_median_ms": 0.0,
                        "ttft_p95_ms": 0.0,
                        "decode_tps": 0.0,
                        "e2e_tps": 0.0,
                        "peak_vram_mib": 0.0,
                        "resident_ram_mib": 0.0,
                        "target_300_tps_met": False,
                        "prompt_runs": [],
                    }
            results.append(lms_res)

        ok_by_id = {
            r["engine_id"]: float(r["decode_tps"])
            for r in results
            if r.get("status") == "ok" and float(r.get("decode_tps") or 0.0) > 0.0
        }
        std_tps = ok_by_id.get("standard")
        lms_tps = ok_by_id.get("lmstudio")
        vllm_tps = ok_by_id.get("vllm")

        for r in results:
            tps = float(r.get("decode_tps") or 0.0) if r.get("status") == "ok" else 0.0
            r["speedup_vs_standard_pct"] = round(((tps - std_tps) / std_tps) * 100.0, 1) if (std_tps and tps > 0) else None
            r["speedup_vs_lmstudio_pct"] = round(((tps - lms_tps) / lms_tps) * 100.0, 1) if (lms_tps and tps > 0) else None
            r["speedup_vs_vllm_pct"] = round(((tps - vllm_tps) / vllm_tps) * 100.0, 1) if (vllm_tps and tps > 0) else None

        cosmic_ok = [
            r for r in results
            if r.get("status") == "ok" and str(r.get("engine_id") or "").startswith("cosmic_")
        ]
        best_cosmic = max(cosmic_ok, key=lambda r: float(r.get("decode_tps") or 0.0), default=None)
        speedups_std = [
            float(r["speedup_vs_standard_pct"])
            for r in cosmic_ok
            if r.get("speedup_vs_standard_pct") is not None
        ]
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        report: dict[str, Any] = {
            "timestamp": ts,
            "model_id": model.get("id") or model_id,
            "model_name": model.get("name") or model_id,
            "gpu_ids": gpu_ids or "",
            "context_length": int(context_length),
            "max_tokens": int(max_tokens),
            "warmup_runs": int(warmup_runs),
            "prompt_count": len(prompt_list),
            "baselines": {
                "standard_decode_tps": std_tps,
                "vllm_decode_tps": vllm_tps,
                "lmstudio_decode_tps": lms_tps,
            },
            "best_cosmic_engine": best_cosmic["engine_id"] if best_cosmic else None,
            "best_decode_tps": float(best_cosmic["decode_tps"]) if best_cosmic else 0.0,
            "target_300_tps_met": any(bool(r.get("target_300_tps_met")) for r in cosmic_ok),
            "avg_speedup_vs_standard_pct": round(sum(speedups_std) / len(speedups_std), 1) if speedups_std else None,
            "results": results,
        }

        bench_dir = self.data_dir / "benchmarks"
        bench_dir.mkdir(parents=True, exist_ok=True)
        target_file = Path(output_path) if output_path else (bench_dir / f"{ts}.json")
        target_file.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=target_file.parent, prefix=".bench-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2, ensure_ascii=False)
            os.replace(tmp_name, target_file)
        finally:
            Path(tmp_name).unlink(missing_ok=True)
        report["output_path"] = str(target_file)
        report["debranded_summary"] = format_debranded_summary(report)
        if debranded:
            return {**report["debranded_summary"], "output_path": str(target_file)}
        return report
