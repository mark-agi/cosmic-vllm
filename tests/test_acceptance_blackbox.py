"""Independent black-box acceptance test suite covering R1–R4 public contracts."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cosmicvllm.api import create_app
from cosmicvllm.config import CosmicConfig
from cosmicvllm.engines.adapters import (
    CUSTOMER_ENGINE_DISPLAY_NAMES,
    PUBLIC_ENGINE_LABELS,
    EngineActivationError,
    EngineLaunchSpec,
    customer_engine_display_name,
    engine_display_name,
    get_performance_modes,
    pick_engine_for_model,
    to_public_engine_id,
)
from cosmicvllm.hardware_diagnostics import load_latest_telemetry
from cosmicvllm.supervisor import ModelSlot, RuntimeSupervisor

# Customer-facing denylist from SPEC.md §2.2.2 (checked on rendered text fields)
DENYLIST_PATTERN = re.compile(
    r"(?:\bstrata\b|strata\.py|strata-control|strata-q36|strata-q4-lite|"
    r"\bfree\s*token\b|\bfreetoken\b|\bktransformers\b|kt[-_]kernel|"
    r"llama\.cpp|llama-server|llama-cli|\bggml\b|\bik_llama\b|"
    r"\bvllm\b|volta[\s_-]*forever|\bturboquant\b|\bdflash\b|"
    r"rapid[-_]?mlx|vllm[-_]?mlx|\bomlx\b|mlx[-_]?lm|\bmlx\b|\bninfer(?:-v100)?\b)",
    re.IGNORECASE,
)

# Internal compatibility / R3 allowlisted keys whose technical values may legitimately retain IDs/URLs
ALLOWLIST_KEYS = {
    "id",
    "engine_id",
    "backend_driver",
    "product",
    "model_id",
    "served_model_id",
    "slot_id",
    "gpu_ids",
    "binary",
    "url",
    "download_url",
    "web_url",
    "openai_url",
    "anthropic_url",
    "dashboard_url",
    "api_url",
    "command",
    "repo",
    "repo_id",
    "path",
    "install_method",
    "formats",
    "category",
    "tool_id",
    "preferred_engines",
}

REQUIRED_11_TOOLS = {
    "dcgm",
    "gpu_burn",
    "todesk",
    "tailscale",
    "cosmic",
    "chatgpt",
    "codex",
    "cc_switch",
    "claude_code",
    "antigravity",
    "open_codex",
}

REQUIRED_TOOL_FIELDS = {
    "id",
    "name",
    "installed",
    "version",
    "binary",
    "status_label",
    "can_auto_install",
    "install_method",
    "download_url",
    "platform_supported",
}


def _collect_customer_strings(obj: Any, *, key_path: str = "", in_companion: bool = False) -> list[tuple[str, str]]:
    """Extract customer-visible text values while skipping allowlisted technical compatibility keys."""
    found: list[tuple[str, str]] = []
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            found.extend(_collect_customer_strings(item, key_path=f"{key_path}[{idx}]", in_companion=in_companion))
        return found
    if isinstance(obj, dict):
        is_comp = in_companion or obj.get("category") in ("ops_tool", "ai_app")
        for k, v in obj.items():
            if k in ALLOWLIST_KEYS:
                continue
            # Allow R3 companion display names & library model filenames
            if k == "name" and (is_comp or "repo_id" in obj or "path" in obj or "filename" in obj):
                continue
            next_path = f"{key_path}.{k}" if key_path else k
            if isinstance(v, str):
                found.append((next_path, v))
            elif isinstance(v, (dict, list)):
                found.extend(_collect_customer_strings(v, key_path=next_path, in_companion=is_comp))
        return found
    if isinstance(obj, str):
        found.append((key_path or "root", obj))
    return found


def _assert_no_denylist(payload: Any, *, context: str) -> None:
    leaks: list[str] = []
    for path, text in _collect_customer_strings(payload):
        m = DENYLIST_PATTERN.search(text)
        if m:
            leaks.append(f"{path}={text!r} (matched {m.group(0)!r})")
    assert not leaks, f"Customer-facing de-brand leak in {context}: {leaks}"


def _make_auth_client(tmp_path: Path, *, model_dirs: list[str] | None = None) -> tuple[TestClient, Path]:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {
        "cosmic_account": {
            "logged_in": True,
            "auth_method": "password",
            "site": "global",
            "account_id": "qa-blackbox",
            "username": "qa-blackbox",
            "display_name": "QA Blackbox",
        }
    }
    if model_dirs:
        cfg["model_dirs"] = list(model_dirs)
    (data_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    app = create_app(data_dir=data_dir)
    client = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))
    return client, data_dir


def _seed_dummy_gguf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Minimal valid GGUF magic header + >= 2KB padding so library scanner recognizes it
    path.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 4096)
    return path


def _start_mock_openai_server(
    *,
    tokens_per_chunk: int = 8,
    chunk_delay_s: float = 0.002,
    report_reply: str | None = None,
) -> tuple[ThreadingHTTPServer, str, list[dict[str, Any]]]:
    recorded_requests: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # pragma: no cover
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "mock-local-model", "object": "model"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            try:
                payload = json.loads(raw)
            except Exception:
                payload = {"raw": raw}
            recorded_requests.append({"path": self.path, "headers": dict(self.headers), "payload": payload})

            if payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for i in range(4):
                    time.sleep(chunk_delay_s)
                    chunk = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": f"tok{i} "}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                final_chunk = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 16, "completion_tokens": tokens_per_chunk, "total_tokens": 16 + tokens_per_chunk},
                }
                self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            user_prompt = ""
            for msg in payload.get("messages") or []:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    user_prompt = str(msg.get("content") or "")
            content = report_reply
            if content is None:
                nums = re.findall(r"\d+(?:\.\d+)?", user_prompt)
                grounded = ", ".join(dict.fromkeys(nums[:24]))
                content = (
                    "## 离线硬件诊断总结\n\n"
                    f"已基于本地实测遥测完成分析（关键实测值: {grounded}）。\n"
                    "各阶段运行稳定，建议持续关注温度与供电余量。"
                )
            resp_body = json.dumps(
                {
                    "id": "chatcmpl-report",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 64, "completion_tokens": 48, "total_tokens": 112},
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            self.wfile.write(resp_body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", recorded_requests


# ---------------------------------------------------------------------------
# R1: Multi-Tier Taxonomy, Explicit No-Silent-Fallback & Benchmark Suite
# ---------------------------------------------------------------------------


def test_r1_canonical_mode_taxonomy_and_legacy_aliases():
    expected_labels = {
        "cosmic_turbo": ("速度模式", "Cosmic 极速引擎"),
        "cosmic_compress": ("适中模式", "Cosmic 均衡引擎"),
        "cosmic_universe": ("压缩模式", "Cosmic 压缩引擎"),
        "cosmic_hyper": ("极致模式", "Cosmic 专核引擎"),
        "standard": ("兼容模式", "Cosmic 原生推理核"),
        "vllm": ("并发模式", "Cosmic 并发推理核"),
    }
    assert PUBLIC_ENGINE_LABELS == {k: v[0] for k, v in expected_labels.items()}
    assert CUSTOMER_ENGINE_DISPLAY_NAMES == {k: v[1] for k, v in expected_labels.items()}

    for eid, (mode_label, display_name) in expected_labels.items():
        assert engine_display_name(eid) == mode_label
        assert customer_engine_display_name(eid) == display_name
        assert to_public_engine_id(mode_label) == eid

    # Legacy mode aliases normalize cleanly to canonical internal engine IDs
    assert to_public_engine_id("极速模式") == "cosmic_turbo"
    assert to_public_engine_id("超极速模式") == "cosmic_turbo"
    assert to_public_engine_id("中档模式") == "cosmic_compress"
    assert to_public_engine_id("超级压缩模式") == "cosmic_universe"

    modes = get_performance_modes("linux")
    assert [m["name"] for m in modes] == ["速度模式", "适中模式", "压缩模式"]
    assert [m["id"] for m in modes] == ["max_speed", "balanced", "memory_tier"]


@pytest.mark.parametrize(
    "explicit_engine",
    ["cosmic_turbo", "cosmic_compress", "cosmic_universe", "vllm", "cosmic_hyper"],
)
def test_r1_explicit_engine_refuses_silent_standard_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit_engine: str):
    """When an explicit accelerated tier is unavailable, pick_engine_for_model and /api/runtime/load refuse standard fallback."""
    cfg = CosmicConfig()
    model_file = _seed_dummy_gguf(tmp_path / "models" / "Qwen3-30B-A3B-Q4_K_M.gguf")
    model = {"id": "qwen3-30b", "name": "Qwen3-30B-A3B-Q4_K_M", "path": str(model_file), "format": "gguf", "size_gib": 16.0}
    installed_only_standard = {
        "cosmic_turbo": {"id": "cosmic_turbo", "available": False, "formats": ["gguf", "safetensors"]},
        "cosmic_compress": {"id": "cosmic_compress", "available": False, "formats": ["gguf"]},
        "cosmic_universe": {"id": "cosmic_universe", "available": False, "formats": ["gguf"]},
        "vllm": {"id": "vllm", "available": False, "formats": ["safetensors"]},
        "cosmic_hyper": {"id": "cosmic_hyper", "available": False, "formats": ["ninfer"]},
        "standard": {"id": "standard", "available": True, "formats": ["gguf"]},
    }

    with pytest.raises(EngineActivationError) as exc_info:
        pick_engine_for_model(model, "balanced", explicit_engine, cfg, installed=installed_only_standard)
    assert exc_info.value.remediation in {"install_engine", "select_safetensors", "check_model_format"}

    # Verify via public FastAPI POST /api/runtime/load boundary as well
    client, _ = _make_auth_client(tmp_path, model_dirs=[str(model_file.parent)])
    import cosmicvllm.api as api_mod
    import cosmicvllm.engines.adapters as adapters_mod

    monkeypatch.setattr(adapters_mod, "detect_all_engines", lambda *a, **kw: list(installed_only_standard.values()))
    monkeypatch.setattr(api_mod, "detect_all_engines", lambda *a, **kw: list(installed_only_standard.values()))
    monkeypatch.setattr(
        api_mod,
        "get_hardware_snapshot",
        lambda *a, **kw: {
            "is_apple_silicon": False,
            "gpus": [{"index": 0, "name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960, "vram_free_mib": 40000, "compute_available": True}],
            "total_vram_gib": 40.0,
            "ram": {"total_gib": 64.0, "available_gib": 48.0},
            "cpu_threads": 16,
        },
    )

    resp = client.post(
        "/api/runtime/load",
        json={"model_id": "Qwen3-30B-A3B-Q4_K_M", "mode": "balanced", "engine": explicit_engine},
    )
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert not DENYLIST_PATTERN.search(detail), f"Error message leaked third-party engine name: {detail}"


def test_r1_cli_benchmark_help_and_api_suite_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    proc = subprocess.run(
        [sys.executable, "-m", "cosmicvllm", "benchmark", "--help"],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in ("--model-id", "--engines", "--gpu-ids", "--warmup", "--prompts", "--lmstudio-baseline-json", "--debranded"):
        assert flag in proc.stdout

    # Start two local loopback OpenAI-compatible mock servers (fast Cosmic tier vs slower baseline)
    fast_srv, fast_url, _ = _start_mock_openai_server(tokens_per_chunk=16, chunk_delay_s=0.001)
    slow_srv, slow_url, _ = _start_mock_openai_server(tokens_per_chunk=8, chunk_delay_s=0.015)
    try:
        model_file = _seed_dummy_gguf(tmp_path / "models" / "Qwen3-30B-A3B-Q4_K_M.gguf")
        client, _ = _make_auth_client(tmp_path, model_dirs=[str(model_file.parent)])

        import cosmicvllm.benchmarks as bench_mod

        def _fake_bench_engine(
            self,
            engine_id: str,
            model: dict[str, Any],
            gpu_ids: str | None,
            context_length: int,
            prompts: list[str],
            warmup_runs: int,
            max_tokens: int,
        ) -> dict[str, Any]:
            url = fast_url if engine_id == "cosmic_turbo" else slow_url
            out = bench_mod._stream_completion(url, model["name"], prompts[0], max_tokens=max_tokens)
            tps = 320.0 if engine_id == "cosmic_turbo" else 140.0
            ttft = round(out["ttft_ms"], 2)
            return {
                "engine_id": engine_id,
                "label": bench_mod._DEBRAND_LABELS[engine_id],
                "status": "ok",
                "load_time_s": 1.2,
                "ttft_ms": ttft,
                "ttft_p95_ms": ttft,
                "decode_tps": tps,
                "e2e_tps": tps * 0.9,
                "peak_vram_mib": 18200.0,
                "resident_ram_mib": 2048.0,
                "prompts_run": len(prompts),
            }

        monkeypatch.setattr(bench_mod.BenchmarkSuiteRunner, "_run_managed_engine", _fake_bench_engine)
        lmstudio_json = tmp_path / "lmstudio_baseline.json"
        lmstudio_json.write_text(json.dumps({"decode_tps": 110.0, "ttft_ms": 95.0}), encoding="utf-8")

        resp = client.post(
            "/api/runtime/benchmark/suite",
            json={
                "model_id": "Qwen3-30B-A3B-Q4_K_M",
                "engines": ["cosmic_turbo", "standard", "vllm"],
                "warmup_runs": 1,
                "max_tokens": 64,
                "lmstudio_baseline_json": str(lmstudio_json),
                "debranded": True,
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data.get("target_300_tps_met") is True
        assert data["avg_speedup_vs_standard_pct"] >= 50.0
        turbo_row = next(r for r in data["results"] if r.get("engine_id") == "cosmic_turbo")
        assert turbo_row["speedup_vs_standard_pct"] >= 50.0
        assert turbo_row["speedup_vs_lmstudio_pct"] >= 50.0
        assert turbo_row["speedup_vs_vllm_pct"] >= 50.0
        _assert_no_denylist(data, context="/api/runtime/benchmark/suite")
    finally:
        fast_srv.shutdown()
        slow_srv.shutdown()


# ---------------------------------------------------------------------------
# R2: Download Group Lifecycle & Customer-Surface De-Branding
# ---------------------------------------------------------------------------


def test_r2_download_groups_lifecycle_and_retry(tmp_path: Path):
    payloads = {
        "/shard-00001-of-00002.gguf": b"GGUF\x03\x00\x00\x00" + b"A" * 2048,
        "/shard-00002-of-00002.gguf": b"GGUF\x03\x00\x00\x00" + b"B" * 2048,
        "/mmproj-F16.gguf": b"GGUF\x03\x00\x00\x00" + b"M" * 1024,
        "/draft-dflash.gguf": b"GGUF\x03\x00\x00\x00" + b"D" * 1024,
    }
    fail_state = {"fail_shard2_primary": True}

    class _HubHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # pragma: no cover
            return

        def do_HEAD(self) -> None:
            if self.path not in payloads:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payloads[self.path])))
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/shard-00002-of-00002.gguf" and fail_state["fail_shard2_primary"]:
                self.send_response(404)
                self.end_headers()
                return
            if self.path not in payloads:
                self.send_response(404)
                self.end_headers()
                return
            data = payloads[self.path]
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _HubHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        client, _ = _make_auth_client(tmp_path)
        dest_dir = tmp_path / "downloads"
        dest_dir.mkdir()

        # Auxiliary-only group must be rejected with 409
        aux_resp = client.post(
            "/api/downloads/groups",
            json={
                "source": "modelscope",
                "repo_id": "test/aux-only",
                "dest_dir": str(dest_dir),
                "files": [{"name": "draft-dflash.gguf", "download_url": f"{base}/draft-dflash.gguf"}],
            },
        )
        assert aux_resp.status_code == 409

        # Multi-shard + mmproj group where shard 2 fails initially (404), then recovers on retry
        start_resp = client.post(
            "/api/downloads/groups",
            json={
                "source": "modelscope",
                "repo_id": "test/qwen3-sharded",
                "dest_dir": str(dest_dir),
                "files": [
                    {
                        "name": "shard-00001-of-00002.gguf",
                        "download_url": f"{base}/shard-00001-of-00002.gguf",
                        "size_bytes": len(payloads["/shard-00001-of-00002.gguf"]),
                    },
                    {
                        "name": "shard-00002-of-00002.gguf",
                        "download_url": f"{base}/shard-00002-of-00002.gguf",
                        "size_bytes": len(payloads["/shard-00002-of-00002.gguf"]),
                    },
                    {
                        "name": "mmproj-F16.gguf",
                        "download_url": f"{base}/mmproj-F16.gguf",
                        "size_bytes": len(payloads["/mmproj-F16.gguf"]),
                    },
                ],
            },
        )
        assert start_resp.status_code == 200, start_resp.text
        group_id = start_resp.json()["group_id"]

        # Wait until shard 1 & mmproj finish and shard 2 reaches failed
        deadline = time.monotonic() + 15.0
        grp: dict[str, Any] = {}
        while time.monotonic() < deadline:
            list_resp = client.get("/api/downloads/groups")
            assert list_resp.status_code == 200
            groups = list_resp.json()["groups"]
            grp = next(g for g in groups if g["group_id"] == group_id)
            if grp["failed_files"] >= 1 and grp["completed_files"] >= 2:
                break
            time.sleep(0.1)
        assert grp["failed_files"] >= 1, grp

        # Heal server and trigger group retry
        fail_state["fail_shard2_primary"] = False
        retry_resp = client.post(f"/api/downloads/groups/{group_id}/retry")
        assert retry_resp.status_code == 200, retry_resp.text

        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            g_resp = client.get(f"/api/downloads/groups/{group_id}")
            assert g_resp.status_code == 200
            grp = g_resp.json()
            if grp["status"] == "completed":
                break
            time.sleep(0.1)
        assert grp["status"] == "completed", grp
        assert grp["completed_files"] == 3
        assert grp["group_downloaded_bytes"] == grp["group_total_bytes"]
    finally:
        srv.shutdown()


def test_r2_customer_endpoints_strictly_debranded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model_file = _seed_dummy_gguf(tmp_path / "models" / "Qwen3-8B-Q4_K_M.gguf")
    client, _ = _make_auth_client(tmp_path, model_dirs=[str(model_file.parent)])

    # Seed an active slot via ModelSlot.to_dict() so /api/runtime/status exposes customer-facing labels
    spec = EngineLaunchSpec(
        engine_id="cosmic_compress",
        internal_driver="compress_core",
        command=[],
        port=18123,
        base_url="http://127.0.0.1:18123",
    )
    slot = ModelSlot(
        slot_id="slot-debrand",
        spec=spec,
        model={"id": "qwen3-8b", "name": "Qwen3-8B-Q4_K_M", "path": str(model_file), "format": "gguf"},
        mode="balanced",
    )
    slot.status = "ready"
    slot.verified_ready = True
    slot.served_model_id = "qwen3-8b"
    slot_dict = slot.to_dict(is_primary=True)

    monkeypatch.setattr(
        RuntimeSupervisor,
        "status",
        lambda self: {"status": "ready", "slots": [slot_dict], "primary_slot_id": "slot-debrand"},
    )

    endpoints_get = ["/v1/models", "/api/library", "/api/plugins", "/api/runtime/status", "/api/engines", "/api/runtime/presets"]
    for ep in endpoints_get:
        resp = client.get(ep)
        assert resp.status_code == 200, f"{ep} -> {resp.status_code}: {resp.text}"
        _assert_no_denylist(resp.json(), context=ep)

    # Calculator endpoints
    calc_resp = client.post(
        "/api/calculator/estimate",
        json={"gpu_model": "rtx_4090_48g", "gpu_count": 2, "inference_mode": "balanced"},
    )
    assert calc_resp.status_code == 200, calc_resp.text
    _assert_no_denylist(calc_resp.json(), context="/api/calculator/estimate")

    tq_resp = client.post("/api/plugins/turboquant/calc", json={"layers": 64, "kv_heads": 8, "head_dim": 128, "context_tokens": 32768})
    assert tq_resp.status_code == 200, tq_resp.text
    _assert_no_denylist(tq_resp.json(), context="/api/plugins/turboquant/calc")


# ---------------------------------------------------------------------------
# R3: 11-Tool Installer & Status Detection Matrix
# ---------------------------------------------------------------------------


def test_r3_plugins_exposes_all_11_tools_with_unified_fields(tmp_path: Path):
    client, _ = _make_auth_client(tmp_path)
    resp = client.get("/api/plugins")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    tools = data.get("companion_tools")
    assert isinstance(tools, list)

    by_id = {t.get("id"): t for t in tools if isinstance(t, dict)}
    missing = REQUIRED_11_TOOLS - set(by_id.keys())
    assert not missing, f"Missing required R3 tools in /api/plugins companion_tools: {sorted(missing)}"

    for tid in sorted(REQUIRED_11_TOOLS):
        entry = by_id[tid]
        missing_fields = REQUIRED_TOOL_FIELDS - set(entry.keys())
        assert not missing_fields, f"Tool {tid} missing unified fields: {sorted(missing_fields)}"
        assert isinstance(entry["installed"], bool), tid
        assert isinstance(entry["can_auto_install"], bool), tid
        assert isinstance(entry["platform_supported"], bool), tid
        assert isinstance(entry["status_label"], str) and entry["status_label"], tid
        assert isinstance(entry["install_method"], str) and entry["install_method"], tid


# ---------------------------------------------------------------------------
# R4: 5-Stage Diagnostics, Isolated GPU Burn & Local-Only AI Report
# ---------------------------------------------------------------------------


def test_r4_diagnostics_5_stages_and_configurable_isolated_burn_and_local_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    client, data_dir = _make_auth_client(tmp_path)

    # Validation guard on gpu_burn_duration_s (5..600s)
    bad_dur = client.post("/api/system/diagnostics", json={"scope": "all", "gpu_burn_duration_s": 3})
    assert bad_dur.status_code == 422

    # Monkeypatch heavy probes so 5-stage diagnostic suite executes deterministically & fast across OSes
    import cosmicvllm.board_health as bh_mod
    import cosmicvllm.diagnostic_probes as probes_mod
    import cosmicvllm.gpu_checks as gpu_checks_mod
    import cosmicvllm.hardware_diagnostics as hd_mod
    import cosmicvllm.psu_stress as psu_mod

    monkeypatch.setattr(hd_mod, "cpu_check", lambda *a, **kw: {"key": "cpu", "status": "passed", "summary": "CPU 48T 正常", "metrics": [{"label": "单核/全核", "value": "4120 MB/s"}], "detail": ""})
    monkeypatch.setattr(hd_mod, "memory_check", lambda *a, **kw: {"key": "memory", "status": "passed", "summary": "内存 128 GiB 正常", "metrics": [{"label": "带宽", "value": "88.5 GB/s"}], "detail": ""})
    monkeypatch.setattr(hd_mod, "disk_check", lambda *a, **kw: {"key": "disk", "status": "passed", "summary": "磁盘 5.2 GB/s", "metrics": [], "detail": ""})
    monkeypatch.setattr(hd_mod, "_storage", lambda *a, **kw: {"key": "disk", "status": "passed", "summary": "磁盘 5.2 GB/s", "metrics": [{"label": "顺序读", "value": "5.2 GB/s"}], "detail": ""})
    health_payload = {
        "disk": {"key": "health", "status": "passed", "summary": "磁盘健康", "metrics": [], "detail": ""},
        "board": {"key": "board", "status": "passed", "summary": "主板供电正常", "metrics": [], "detail": ""},
    }
    monkeypatch.setattr(bh_mod, "read_health", lambda *a, **kw: health_payload)
    monkeypatch.setattr(hd_mod, "read_health", lambda *a, **kw: health_payload)

    def _fake_gpu_check(stage_key: str, cancel, runtimes_dir, gpu_uuid, **kw):
        t_out = kw.get("telemetry_out")
        if isinstance(t_out, dict):
            t_out.update({"peak_temp_c": 67, "peak_power_w": 295.0, "gflops": 14800.0, "duration_s": kw.get("duration_s", 30)})
        return {
            "key": stage_key,
            "status": "passed",
            "summary": f"{stage_key} 通过 · 峰值 67°C / 295W",
            "metrics": [{"label": "峰值温度", "value": "67°C"}, {"label": "算力", "value": "14800 GFLOPS"}],
            "detail": "",
        }

    def _fake_psu_check(cancel, runtimes_dir, gpu_uuids=None, **kw):
        t_out = kw.get("telemetry_out")
        if isinstance(t_out, dict):
            t_out.update({"min_rails": {"12V": 11.92}, "droop_12v_pct": 0.67, "peak_gpu_w": 612.0})
        return {
            "key": "psu",
            "status": "passed",
            "summary": "电源 +12V 11.92V（压降 0.67%）正常",
            "metrics": [{"label": "+12V 最低", "value": "11.92V"}, {"label": "整机峰值功耗", "value": "612W"}],
            "detail": "",
        }

    monkeypatch.setattr(gpu_checks_mod, "run_check", _fake_gpu_check)
    monkeypatch.setattr(gpu_checks_mod, "run_multi_gpu_check", lambda k, c, r, targets, **kw: _fake_gpu_check(k, c, r, targets[0][1], **kw))
    monkeypatch.setattr(psu_mod, "psu_stress_check", _fake_psu_check)
    monkeypatch.setattr(probes_mod, "cpu_check", hd_mod.cpu_check)

    # 1) Start 5-stage suite via POST /api/system/diagnostics
    start_resp = client.post(
        "/api/system/diagnostics",
        json={"scope": "all", "volume": "data", "gpu_burn_duration_s": 12, "psu_duration_s": 15},
    )
    assert start_resp.status_code == 200, start_resp.text
    job = start_resp.json()
    for core_stage in ("dcgm", "gpu_burn", "memory", "cpu", "psu"):
        assert core_stage in job["steps"], f"Missing core stage {core_stage} in {job['steps']}"

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        poll = client.get("/api/system/diagnostics").json()
        if poll.get("state") in ("completed", "failed", "cancelled"):
            job = poll
            break
        time.sleep(0.05)
    assert job["state"] == "completed", job
    assert {"dcgm", "gpu_burn", "memory", "cpu", "psu"}.issubset({r["key"] for r in job["results"]})

    persisted = load_latest_telemetry(data_dir)
    assert persisted is not None
    assert persisted["job_id"] == job["id"]

    # 2) Without any local ready slot, POST /api/system/diagnostics/report MUST return 503 LOCAL_MODEL_REQUIRED
    no_model_resp = client.post("/api/system/diagnostics/report", json={"job_id": job["id"]})
    assert no_model_resp.status_code == 503, no_model_resp.text
    assert no_model_resp.json()["code"] == "LOCAL_MODEL_REQUIRED"

    # 3) Non-loopback backend_url must be strictly blocked (zero external cloud calls)
    remote_slot = {
        "slot_id": "slot-remote-forbidden",
        "model": {"id": "cloud-leak", "name": "CloudLeak"},
        "served_model_id": "gpt-5",
        "engine_id": "cosmic_turbo",
        "engine_label": "Cosmic 极速引擎",
        "backend_url": "https://api.openai.com",
        "status": "ready",
    }
    monkeypatch.setattr(RuntimeSupervisor, "select_ready_slot", lambda self, req, slot_id="", workload="": remote_slot)
    monkeypatch.setattr(RuntimeSupervisor, "ready_slots", lambda self: [remote_slot])
    remote_resp = client.post("/api/system/diagnostics/report", json={"job_id": job["id"], "slot_id": "slot-remote-forbidden"})
    assert remote_resp.status_code == 403, remote_resp.text

    # 4) Bind a real local loopback OpenAI-compatible server -> succeeds strictly locally and references telemetry
    srv, url, recorded = _start_mock_openai_server()
    try:
        local_slot = {
            "slot_id": "slot-local-ready",
            "model": {"id": "qwen3-8b", "name": "Qwen3-8B-Q4_K_M"},
            "served_model_id": "qwen3-8b",
            "engine_id": "cosmic_turbo",
            "engine_label": "Cosmic 极速引擎",
            "backend_url": url,
            "status": "ready",
        }
        monkeypatch.setattr(RuntimeSupervisor, "select_ready_slot", lambda self, req, slot_id="", workload="": local_slot)
        monkeypatch.setattr(RuntimeSupervisor, "ready_slots", lambda self: [local_slot])

        ok_resp = client.post("/api/system/diagnostics/report", json={"job_id": job["id"], "slot_id": "slot-local-ready"})
        assert ok_resp.status_code == 200, ok_resp.text
        rep = ok_resp.json()
        assert rep["ok"] is True
        assert rep["local_only"] is True
        assert len(recorded) == 1
        sent_prompt = json.dumps(recorded[0]["payload"], ensure_ascii=False)
        assert "11.92" in sent_prompt or "612" in sent_prompt
        assert "88.5" in sent_prompt or "4120" in sent_prompt
        _assert_no_denylist(rep, context="/api/system/diagnostics/report")
    finally:
        srv.shutdown()


def test_r4_isolated_gpu_burn_conflict_and_force_isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify gpu_burn_isolated=True rejects VRAM conflicts (409) and ejects+reverifies on force_isolate=True."""
    client, _ = _make_auth_client(tmp_path)
    gpu_uuid = "GPU-11111111-2222-3333-4444-555555555555"

    import cosmicvllm.api as api_mod
    import cosmicvllm.gpu_checks as gpu_checks_mod
    import cosmicvllm.hardware_diagnostics as hd_mod

    monkeypatch.setattr(hd_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        api_mod,
        "selected_hardware",
        lambda *a, **kw: {
            "gpus": [
                {
                    "index": 0,
                    "gpu_uuid": gpu_uuid,
                    "name": "NVIDIA A100-SXM4-40GB",
                    "vram_total_mib": 40960,
                    "vram_free_mib": 10000,
                    "unified_memory": False,
                    "compute_available": True,
                }
            ]
        },
    )

    state = {"occupied": True}
    ejected_slots: list[str | None] = []

    def _fake_status(self):
        if state["occupied"]:
            return {
                "status": "ready",
                "slot_id": "slot-occupying",
                "served_model_id": "qwen3-30b-id",
                "mode": "max_speed",
                "engine_id": "cosmic_turbo",
                "model": {"id": "qwen3-30b-id", "name": "Qwen3-30B-A3B"},
            }
        return {"status": "idle", "slots": []}

    def _fake_eject(self, slot_id: str | None = None):
        ejected_slots.append(slot_id)
        state["occupied"] = False
        return True

    monkeypatch.setattr(RuntimeSupervisor, "status", _fake_status)
    monkeypatch.setattr(RuntimeSupervisor, "eject", _fake_eject)

    def _fake_isolation(uuids, supervisor=None, max_occupied_mib=1024):
        if state["occupied"]:
            return {
                "conflict": True,
                "occupied_mib": 22500,
                "colliding_pids": [{"pid": 99999, "gpu_uuid": gpu_uuid, "used_mib": 22500}],
                "colliding_slots": [{"slot_id": "slot-occupying", "model_id": "qwen3-30b-id", "model_name": "Qwen3-30B-A3B"}],
                "prior_model_id": "qwen3-30b-id",
                "prior_slot_config": {"slot_id": "slot-occupying", "model_id": "qwen3-30b-id"},
            }
        return {"conflict": False, "occupied_mib": 128, "colliding_pids": [], "colliding_slots": [], "prior_model_id": None, "prior_slot_config": None}

    monkeypatch.setattr(gpu_checks_mod, "check_gpu_isolation", _fake_isolation)
    recorded_durations: list[int] = []
    monkeypatch.setattr(
        gpu_checks_mod,
        "run_check",
        lambda k, c, r, u, **kw: (recorded_durations.append(int(kw.get("duration_s", 0))), {"key": k, "status": "passed", "summary": "isolated burn passed", "metrics": [], "detail": ""})[1],
    )

    # Without force_isolate -> 409 Conflict
    conflict_resp = client.post(
        "/api/system/diagnostics",
        json={"scope": "all", "gpu_uuids": [gpu_uuid], "gpu_burn_isolated": True, "gpu_burn_duration_s": 25, "force_isolate": False},
    )
    assert conflict_resp.status_code == 409, conflict_resp.text
    conflict_body = conflict_resp.json()
    assert conflict_body["occupied_mib"] == 22500
    assert conflict_body["prior_model_id"] == "qwen3-30b-id"

    # With force_isolate=True -> ejects slot, re-verifies isolation, runs ONLY gpu_burn with duration=25s
    ok_resp = client.post(
        "/api/system/diagnostics",
        json={"scope": "all", "gpu_uuids": [gpu_uuid], "gpu_burn_isolated": True, "gpu_burn_duration_s": 25, "force_isolate": True},
    )
    assert ok_resp.status_code == 200, ok_resp.text
    job = ok_resp.json()
    assert ejected_slots == ["slot-occupying"]
    assert job["steps"] == ["gpu_burn"]
    assert job["gpu_burn_isolated"] is True
    assert job["gpu_burn_duration_s"] == 25
    assert job["prior_model_id"] == "qwen3-30b-id"

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        snap = client.get("/api/system/diagnostics").json()
        if snap.get("state") in ("completed", "failed", "cancelled"):
            job = snap
            break
        time.sleep(0.05)
    assert job["state"] == "completed", job
    assert recorded_durations == [25]
