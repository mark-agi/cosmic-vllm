"""Comprehensive tests for CosmicVLLM v4.6 upgrades (Requirements 1-7).

Covers:
1. Explicit multi-GPU & mixed heterogeneous GPU split (V100+3080, 2xV100, 2xB100) + /api/hardware/test-multi-gpu.
2. Simplified 3-tier + 2-baseline engine catalog + bottom hardware_plugin + fast cached cosmic_hyper probe.
3. Strict GPU-only enforcement (never silently fall back to CPU n_gpu_layers=0).
4. Durable var/library_index.json persistence across restarts + fast whole-machine scan + Ollama blob/manifest discovery.
5. Real load verification in supervisor.py (never fake completed on 503/crash/OOM/sm_70/B100 CUDA mismatch).
6. Decoupled NVIDIA Driver vs CUDA Toolkit detection & independent env actions + V100 Volta Windows/Linux optimizer.
7. Real-time CPU telemetry + /api/system/processes + safe /api/system/clear-vram + /api/system/uninstall-runtime.
"""
from __future__ import annotations

import http.server
import json
import os
import socketserver
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient


def _make_mock_app(tmp_path: Path):
    from cosmicvllm.api import create_app

    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg_file = tmp_path / "config.json"
    if not cfg_file.exists():
        cfg_file.write_text(
            json.dumps(
                {
                    "cosmic_account": {
                        "logged_in": True,
                        "auth_method": "password",
                        "site": "cn",
                        "account_id": "test-v46",
                        "username": "tester",
                        "display_name": "Tester",
                    }
                }
            ),
            encoding="utf-8",
        )
    app = create_app(data_dir=tmp_path)
    return app, TestClient(app, client=("127.0.0.1", 50000))


# ─────────────────────────────────────────────────────────────────────────────
# Requirement 1: Explicit Multi-GPU Selection & Mixed Heterogeneous GPU Testing
# ─────────────────────────────────────────────────────────────────────────────
def test_req1_mixed_heterogeneous_v100_plus_3080_and_dual_b100_split(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    from cosmicvllm import parallel
    from types import SimpleNamespace
    def smi(argv, **kw):
        assert argv[:3] == ["test-smi", "-i", "0,1"]
        return SimpleNamespace(returncode=0, stdout="1, GPU-22222222-aaaa-bbbb-cccc-111111111111, 9728\n"
                              "0, GPU-11111111-aaaa-bbbb-cccc-000000000000, 31744\n")
    monkeypatch.setattr("cosmicvllm.hardware._resolve_nvidia_smi", lambda: "test-smi")
    monkeypatch.setattr(parallel, "subprocess", SimpleNamespace(run=smi, CREATE_NO_WINDOW=0))

    from cosmicvllm.parallel import compute_heterogeneous_split, is_heterogeneous_gpus, test_multi_gpu_configuration

    v100 = {
        "index": 0,
        "name": "Tesla V100-SXM2-32GB",
        "vram_total_mib": 32768,
        "vram_free_mib": 31744,
        "gpu_uuid": "GPU-11111111-aaaa-bbbb-cccc-000000000000",
        "volta_revive_supported": True,
    }
    rtx3080 = {
        "index": 1,
        "name": "NVIDIA GeForce RTX 3080",
        "vram_total_mib": 10240,
        "vram_free_mib": 9728,
        "gpu_uuid": "GPU-22222222-aaaa-bbbb-cccc-111111111111",
        "volta_revive_supported": False,
    }

    assert is_heterogeneous_gpus([v100, rtx3080]) is True
    split = compute_heterogeneous_split([v100, rtx3080])
    assert split["heterogeneous"] is True
    assert split["has_volta"] is True
    assert split["gpu_count"] == 2
    assert split["cuda_visible_devices"] == f"{v100['gpu_uuid']},{rtx3080['gpu_uuid']}"
    # Tensor split must allocate ~3x more VRAM weight to 32G V100 than 10G 3080
    parts = [int(x) for x in split["tensor_split_arg"].split(",")]
    assert len(parts) == 2 and parts[0] > parts[1] * 2.5
    assert "0" in split["max_memory"] and "1" in split["max_memory"]
    assert any("异构" in w for w in split["warnings"])

    # Dual homogeneous B100
    b100_0 = {
        "index": 0,
        "name": "NVIDIA B100 180GB",
        "vram_total_mib": 184320,
        "vram_free_mib": 180000,
        "gpu_uuid": "GPU-b100-0000",
    }
    b100_1 = {
        "index": 1,
        "name": "NVIDIA B100 180GB",
        "vram_total_mib": 184320,
        "vram_free_mib": 180000,
        "gpu_uuid": "GPU-b100-1111",
    }
    assert is_heterogeneous_gpus([b100_0, b100_1]) is False
    hw_mixed = {
        "os": "linux",
        "gpus": [v100, rtx3080],
        "compute_gpu_count": 2,
        "total_vram_gib": 42.0,
        "free_vram_gib": 40.5,
        "ram": {"total_gib": 128.0, "free_gib": 100.0},
    }
    res = test_multi_gpu_configuration(hw_mixed, gpu_ids="0,1", engine="standard")
    assert res["ok"] is True
    assert res["heterogeneous"] is True
    assert res["gpu_count"] == 2
    assert res["tensor_split"] == split["tensor_split_arg"]
    assert res["max_memory"] == split["max_memory"]

    # Also test API endpoint /api/hardware/test-multi-gpu
    with tempfile.TemporaryDirectory() as td:
        _, client = _make_mock_app(Path(td))
        with mock.patch("cosmicvllm.api.get_hardware_snapshot", return_value=hw_mixed):
            r = client.post("/api/hardware/test-multi-gpu", json={"gpu_ids": "0,1", "engine": "standard"})
            assert r.status_code == 200
            body = r.json()
            assert body["ok"] is True
            assert body["heterogeneous"] is True
            assert body["cuda_visible_devices"] == f"{v100['gpu_uuid']},{rtx3080['gpu_uuid']}"


# ─────────────────────────────────────────────────────────────────────────────
# Requirement 2: 3 Clean Tiers + 2 Baselines + Fast Cached cosmic_hyper Probe
# ─────────────────────────────────────────────────────────────────────────────
def test_req2_three_tiers_two_baselines_and_fast_hyper_probe(tmp_path: Path):
    from cosmicvllm.runtimes import clear_runtime_caches, probe_cosmic_hyper_status

    _, client = _make_mock_app(tmp_path)
    for ed in ("windows", "linux"):
        data = client.get(f"/api/engines?edition={ed}").json()
        tiers = [e for e in data["engines"] if e.get("group") == "tier"]
        baselines = [e for e in data["engines"] if e.get("group") == "baseline"]
        plugins_g = [e for e in data["engines"] if e.get("group") == "hardware_plugin"]

        assert [e["id"] for e in tiers] == ["cosmic_turbo", "cosmic_compress", "cosmic_universe"]
        assert tiers[0]["name"] == "速度模式"
        assert tiers[1]["name"] == "适中模式"
        assert tiers[2]["name"] == "压缩模式"
        assert [e["id"] for e in baselines] == ["standard", "vllm"]
        assert baselines[0]["name"] == "兼容模式"
        assert baselines[1]["name"] == "并发模式"
        assert [e["id"] for e in plugins_g] == ["cosmic_hyper"]

        # Confusing old labels must never appear
        blob = json.dumps(data, ensure_ascii=False)
        assert "高并发引擎" not in blob
        assert "通用引擎" not in blob

    # Fast cached cosmic_hyper probe returns quickly (<3.5s) without hanging even when unbuilt
    from cosmicvllm.config import CosmicConfig

    clear_runtime_caches()
    t0 = time.monotonic()
    probe = probe_cosmic_hyper_status(CosmicConfig(), {"os": "linux", "gpus": []}, force=True)
    elapsed = time.monotonic() - t0
    assert elapsed < 3.5
    assert "verified" in probe and "message" in probe and "error" in probe

    r_verify = client.post("/api/plugins/hyper-core/verify")
    assert r_verify.status_code == 200
    assert "verified" in r_verify.json()


# ─────────────────────────────────────────────────────────────────────────────
# Requirement 3: Strict GPU-Only Enforcement (Never Silently Fall Back to CPU)
# ─────────────────────────────────────────────────────────────────────────────
def test_req3_strict_gpu_only_no_silent_cpu_fallback(tmp_path: Path):
    from cosmicvllm.config import CosmicConfig
    from cosmicvllm.engines.adapters import GPU_REQUIRED_ERROR, resolve_launch_spec

    import struct
    gguf_hdr = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
    gguf = tmp_path / "Qwen3-8B-Q4_K_M.gguf"
    gguf.write_bytes(gguf_hdr + b"\x00" * 1024)
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_bin.chmod(0o755)

    cfg = CosmicConfig(llamacpp_bin=str(fake_bin))
    model = {
        "id": "qwen3-8b",
        "name": "Qwen3-8B-Q4_K_M",
        "path": str(gguf),
        "format": "gguf",
        "size_gib": 4.8,
        "quant": "Q4_K_M",
        "compatible_engines": ["standard", "cosmic_turbo"],
        "host_cards": [],
        "host_vram_gib": 0.0,
        "host_gpu_available": False,
        "host_ram_gib": 64.0,
        "host_ram_free_gib": 48.0,
    }
    no_gpu_hw = {
        "os": "linux",
        "is_apple_silicon": False,
        "gpus": [],
        "compute_gpu_count": 0,
        "total_vram_gib": 0.0,
        "free_vram_gib": 0.0,
        "ram": {"total_gib": 64.0, "free_gib": 48.0, "used_gib": 16.0, "used_pct": 25.0},
    }

    # 1. resolve_launch_spec MUST raise instead of emitting -ngl 0 CPU fallback
    with mock.patch.dict(os.environ, {"COSMICVLLM_EDITION": "linux"}):
        with pytest.raises(RuntimeError) as exc_info:
            resolve_launch_spec(model=model, cfg=cfg, port=18088, engine_override="standard")
        assert GPU_REQUIRED_ERROR in str(exc_info.value)

        # Explicitly allowing CPU fallback works when requested
        spec_cpu = resolve_launch_spec(
            model=model,
            cfg=cfg,
            port=18088,
            engine_override="standard",
            allow_cpu_fallback=True,
        )
        assert "-ngl" in spec_cpu.command
        assert spec_cpu.command[spec_cpu.command.index("-ngl") + 1] == "0"

    # 2. HTTP endpoint /api/runtime/load also fails fast with 400 + exact actionable message
    _, client = _make_mock_app(tmp_path)
    r_add = client.post("/api/library/add-path", json={"path": str(gguf)})
    assert r_add.status_code == 200
    real_mid = r_add.json()["models"][0]["id"]
    with mock.patch.dict(os.environ, {"COSMICVLLM_EDITION": "linux"}), \
         mock.patch("cosmicvllm.api.get_hardware_snapshot", return_value=no_gpu_hw):
        r = client.post("/api/runtime/load", json={"model_id": real_mid, "mode": "balanced", "engine": "standard"})
        assert r.status_code == 400
        assert GPU_REQUIRED_ERROR in r.json()["detail"]


# ─────────────────────────────────────────────────────────────────────────────
# Requirement 4: Whole-Machine Model Scan + Durable Index Persistence
# ─────────────────────────────────────────────────────────────────────────────
def test_req4_library_index_persistence_whole_machine_scan_and_ollama(tmp_path: Path):
    from cosmicvllm.library import add_library_path, load_library_index, scan_library_with_index, scan_machine_models

    import struct
    gguf_hdr = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
    # Create a model outside default dirs (simulating D:\AI_Models + Ollama blob cache)
    ext_dir = tmp_path / "external_drive_models"
    ext_dir.mkdir()
    gguf_file = ext_dir / "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf"
    gguf_file.write_bytes(gguf_hdr + b"\x00" * 4096)

    # Create a mock safetensors directory
    st_dir = ext_dir / "Qwen3-32B-FP8"
    st_dir.mkdir()
    (st_dir / "config.json").write_text(json.dumps({"model_type": "qwen3", "num_hidden_layers": 64}), encoding="utf-8")
    (st_dir / "model.safetensors").write_bytes(b"\x00" * 2048)

    # Create a mock Ollama structure (manifests + GGUF-header blob)
    ollama_root = tmp_path / "ollama_models"
    manifest_dir = ollama_root / "manifests" / "registry.ollama.ai" / "library" / "qwen3"
    manifest_dir.mkdir(parents=True)
    blob_dir = ollama_root / "blobs"
    blob_dir.mkdir(parents=True)
    digest = "sha256:abcdef1234567890"
    (blob_dir / "sha256-abcdef1234567890").write_bytes(gguf_hdr + b"\x00" * 8192)
    (manifest_dir / "8b").write_text(
        json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": digest}]}),
        encoding="utf-8",
    )

    data_dir = tmp_path / "app_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    index_path = data_dir / "library_index.json"
    hw_dummy = {
        "os": "linux",
        "is_apple_silicon": False,
        "gpus": [{"index": 0, "name": "Tesla V100-SXM2-32GB", "vram_total_mib": 32768, "vram_free_mib": 31000}],
        "total_vram_gib": 32.0,
        "free_vram_gib": 30.2,
        "ram": {"total_gib": 128.0, "free_gib": 100.0},
    }

    # Whole-machine scan discovers GGUF, safetensors dir, and Ollama GGUF blob and writes library_index.json
    with mock.patch("cosmicvllm.library._whole_machine_candidate_roots", return_value=[str(ext_dir), str(ollama_root)]):
        scan_res = scan_machine_models(
            [],
            hw_dummy,
            index_path=index_path,
            extra_roots=[str(ext_dir), str(ollama_root)],
            max_seconds=5.0,
        )
    assert scan_res["ok"] is True
    assert index_path.is_file()
    found_names = {m["name"] for m in scan_res["models"]}
    assert any("DeepSeek-R1-Distill-Qwen-14B" in n for n in found_names)
    assert any("Qwen3-32B-FP8" in n for n in found_names)
    assert any("qwen3:8b (Ollama)" in n for n in found_names)

    # Restart simulation: create a brand-new FastAPI app against the SAME data_dir
    # Previously discovered models MUST immediately appear from var/library_index.json!
    _, client2 = _make_mock_app(data_dir)
    lib_after_restart = client2.get("/api/library").json()
    restarted_names = {m["name"] for m in lib_after_restart["models"]}
    assert any("DeepSeek-R1-Distill-Qwen-14B" in n for n in restarted_names)
    assert any("Qwen3-32B-FP8" in n for n in restarted_names)

    # Test /api/library/add-path persists a new custom folder across restarts
    custom_dir = tmp_path / "user_custom_models"
    custom_dir.mkdir()
    (custom_dir / "GLM-4-9B-Q5_K_M.gguf").write_bytes(gguf_hdr + b"\x00" * 2048)
    r_add = client2.post("/api/library/add-path", json={"path": str(custom_dir)})
    assert r_add.status_code == 200
    assert any("GLM-4-9B" in m["name"] for m in r_add.json()["models"])
    idx_saved = load_library_index(index_path)
    assert any(os.path.samefile(p, custom_dir) for p in idx_saved["extra_dirs"] if os.path.exists(p))

    # Third restart still sees GLM-4-9B
    _, client3 = _make_mock_app(data_dir)
    assert any("GLM-4-9B" in m["name"] for m in client3.get("/api/library").json()["models"])


# ─────────────────────────────────────────────────────────────────────────────
# Requirement 5: Real Load Verification (Fix Dual-V100 / Dual-B100 Fake Ready)
# ─────────────────────────────────────────────────────────────────────────────
def test_req5_real_load_verification_and_failure_diagnosis(tmp_path: Path):
    from cosmicvllm.engines.adapters import EngineLaunchSpec
    from cosmicvllm.supervisor import RuntimeSupervisor, diagnose_load_failure

    # 1. Human-readable diagnosis covers Dual-V100 sm_70/BF16, Dual-B100 CUDA mismatch, OOM, NCCL
    msg_oom, tail_oom = diagnose_load_failure(
        ["loading weights...", "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"],
        returncode=1,
        engine_label="原装 vLLM",
    )
    assert "显存不足" in msg_oom and len(tail_oom) >= 1

    msg_v100, _ = diagnose_load_failure(
        ["ValueError: Bfloat16 is only supported on GPUs with compute capability of at least 8.0. Your Tesla V100 has compute capability 7.0"],
        returncode=1,
        engine_label="原装 vLLM",
    )
    assert "V100" in msg_v100 and "float16" in msg_v100

    msg_b100, _ = diagnose_load_failure(
        ["RuntimeError: CUDA error: no kernel image is available for execution on the device (sm_100)"],
        returncode=1,
        engine_label="原装 vLLM",
    )
    assert "CUDA" in msg_b100 and ("B100" in msg_b100 or "算力" in msg_b100)

    msg_nccl, _ = diagnose_load_failure(
        ["torch.distributed.DistBackendError: NCCL error in unhandled system error"],
        returncode=1,
        engine_label="原装 vLLM",
    )
    assert "NCCL" in msg_nccl or "多卡" in msg_nccl

    # 2. Subprocess crashing during startup MUST transition to status="error" with error_tail (NEVER fake ready)
    crash_script = tmp_path / "crash_vllm.py"
    crash_script.write_text(
        "import sys, time\n"
        "print('Initializing vLLM on 2x B100...', flush=True)\n"
        "time.sleep(0.15)\n"
        "print('RuntimeError: CUDA error: no kernel image is available for execution on the device', file=sys.stderr, flush=True)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    from cosmicvllm.config import CosmicConfig

    sup = RuntimeSupervisor(lambda: CosmicConfig())
    spec_crash = EngineLaunchSpec(
        engine_id="vllm",
        internal_driver="vllm",
        command=[sys.executable, str(crash_script)],
        env=dict(os.environ),
        port=18991,
        base_url="http://127.0.0.1:18991",
        supports_anthropic_native=False,
        resolved_options={"port": 18991},
    )
    with mock.patch("cosmicvllm.supervisor.resolve_launch_spec", return_value=spec_crash):
        sup.load(model={"id": "m-b100", "name": "Test-B100", "size_gib": 4.0}, mode="balanced", engine_override="vllm")
    deadline = time.time() + 5.0
    while time.time() < deadline:
        st = sup.status()
        if st["status"] != "loading":
            break
        time.sleep(0.1)
    st = sup.status()
    assert st["status"] == "error"
    assert st["verified_ready"] is False
    assert "CUDA" in st["error"]
    assert len(st["error_tail"]) >= 1
    sup.eject()

    # 3. Server returning 503 on /health MUST stay loading until /health returns 200 AND /v1/models lists model
    health_state = {"ready": False}

    class _MockInferenceHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                if not health_state["ready"]:
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b'{"error":"loading model"}')
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
                return
            if self.path == "/v1/models":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"data": [{"id": "real-loaded-model"}]}).encode())
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), _MockInferenceHandler)
    srv_port = srv.server_address[1]
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()

    sleeper = tmp_path / "keepalive.py"
    sleeper.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    try:
        spec_ok = EngineLaunchSpec(
            engine_id="standard",
            internal_driver="llamacpp",
            command=[sys.executable, str(sleeper)],
            env=dict(os.environ),
            port=srv_port,
            base_url=f"http://127.0.0.1:{srv_port}",
            supports_anthropic_native=False,
            resolved_options={"port": srv_port},
        )
        with mock.patch("cosmicvllm.supervisor.resolve_launch_spec", return_value=spec_ok):
            sup.load(model={"id": "real-loaded-model", "name": "Real-Loaded", "size_gib": 1.0}, mode="fast", engine_override="standard")
        time.sleep(1.3)
        # While /health returns 503, supervisor MUST NOT report ready!
        assert sup.status()["status"] == "loading"
        assert sup.status()["verified_ready"] is False

        # Flip /health to 200 -> supervisor verifies /health + /v1/models + liveness -> ready!
        health_state["ready"] = True
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if sup.status()["status"] == "ready":
                break
            time.sleep(0.15)
        st_ok = sup.status()
        assert st_ok["status"] == "ready"
        assert st_ok["verified_ready"] is True
        assert st_ok["served_model_id"] == "real-loaded-model"
    finally:
        sup.eject()
        srv.shutdown()
        srv.server_close()


# ─────────────────────────────────────────────────────────────────────────────
# Requirement 6: Decoupled NVIDIA Driver vs CUDA Toolkit + V100 Volta Guard
# ─────────────────────────────────────────────────────────────────────────────
def test_req6_decoupled_driver_vs_cuda_and_v100_volta_guard(tmp_path: Path):
    from cosmicvllm.config import CosmicConfig
    from cosmicvllm.drivers import driver_ready
    from cosmicvllm.engines.adapters import resolve_launch_spec
    from cosmicvllm.hardware import check_v100_driver_compatibility

    # 1. Windows driver 566.14 (previously rejected by old >=570 check) is NOW recognized as ready!
    win_hw_v100 = {
        "os": "windows",
        "is_apple_silicon": False,
        "driver_version": "566.14",
        "driver_mode": "WDDM",
        "cuda_version": "12.6",
        "gpus": [
            {
                "index": 0,
                "name": "Tesla V100-PCIE-32GB",
                "vram_total_mib": 32768,
                "vram_free_mib": 30000,
                "gpu_uuid": "GPU-v100-win",
                "volta_revive_supported": True,
            }
        ],
        "unavailable_gpus": [],
        "compute_gpu_count": 1,
        "has_volta_gpu": True,
        "total_vram_gib": 32.0,
        "free_vram_gib": 29.3,
        "ram": {"total_gib": 64.0, "free_gib": 48.0, "used_gib": 16.0, "used_pct": 25.0},
    }
    assert driver_ready(win_hw_v100, "windows") is True
    compat_ok = check_v100_driver_compatibility(win_hw_v100, edition="windows")
    assert compat_ok["has_volta"] is True
    assert compat_ok["compatible"] is True

    # Windows V100 with incompatible 590.x driver triggers actionable compatibility warning
    win_hw_v100_590 = {**win_hw_v100, "driver_version": "590.10"}
    compat_bad = check_v100_driver_compatibility(win_hw_v100_590, edition="windows")
    assert compat_bad["has_volta"] is True
    assert compat_bad["compatible"] is False
    assert "535" in compat_bad["warning"] or "580" in compat_bad["warning"]

    # 2. /api/plugins returns decoupled nvidia_driver + cuda_toolkit and NEVER flags driver as missing when installed
    _, client = _make_mock_app(tmp_path)
    fake_cuda_env = {
        "ready": True,
        "runtime_ready": True,
        "toolkit_installed": False,
        "nvcc_path": None,
        "nvcc_version": None,
        "cuda_path": None,
        "driver_max_cuda": "12.6",
        "bundled_cudart": [{"source": "bundled_runtime", "path": "/opt/cudart", "name": "cudart64_12.dll", "version": "12"}],
        "available_installations": [],
        "active_version": "12.6",
        "status": "ok",
        "status_label": "内置 CUDA 12.6 就绪",
        "message": "内置 CUDA 运行库已就绪",
        "warnings": [],
    }
    with mock.patch("cosmicvllm.api.get_hardware_snapshot", return_value=win_hw_v100), \
         mock.patch("cosmicvllm.plugins.get_hardware_snapshot", return_value=win_hw_v100), \
         mock.patch("cosmicvllm.plugins.detect_cuda_environment", return_value=fake_cuda_env):
        plg = client.get("/api/plugins?edition=windows").json()
        assert plg["nvidia_driver"]["installed"] is True
        assert plg["nvidia_driver"]["ready"] is True
        assert plg["cuda_toolkit"]["ready"] is True
        check_ids = [c["id"] for c in plg["doctor"]["checks"]]
        assert "nvidia_driver" in check_ids and "cuda_toolkit" in check_ids
        # Installed NVIDIA driver MUST NOT appear in pending_required_items
        pending_ids = [it["id"] for it in plg["pending_required_items"]]
        assert "nvidia_driver" not in pending_ids

    # 3. Independent env-action endpoint supports CUDA switch & repair
    cuda_fake_dir = tmp_path / "cuda_12_4"
    (cuda_fake_dir / "bin").mkdir(parents=True)
    r_sw = client.post(
        "/api/system/env-action",
        json={"target": "cuda_toolkit", "action": "switch", "cuda_path": str(cuda_fake_dir), "version": "12.4"},
    )
    assert r_sw.status_code == 200
    assert r_sw.json()["ok"] is True

    # 4. V100 Volta stability guard forces --dtype float16, disables BF16/FA2/Marlin, sets XFORMERS & --enforce-eager
    fake_vllm_py = tmp_path / "vllm_py"
    fake_vllm_py.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_vllm_py.chmod(0o755)
    st_dir = tmp_path / "Qwen3-14B-BF16"
    st_dir.mkdir()
    (st_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    (st_dir / "model.safetensors").write_bytes(b"\x00" * 512)

    cfg_v100 = CosmicConfig(vllm_python=str(fake_vllm_py), v100_enforce_eager=True)
    model_st = {
        "id": "qwen3-14b",
        "name": "Qwen3-14B-BF16",
        "path": str(st_dir),
        "format": "safetensors",
        "size_gib": 16.0,
        "quant": "BF16",
        "compatible_engines": ["vllm"],
        "host_gpu_name": "Tesla V100-PCIE-32GB",
        "host_has_volta_gpu": True,
        "host_vram_gib": 32.0,
        "host_cards": win_hw_v100["gpus"],
        "host_gpu_available": True,
    }
    with mock.patch.dict(os.environ, {"COSMICVLLM_EDITION": "windows"}):
        spec = resolve_launch_spec(model=model_st, cfg=cfg_v100, port=18099, engine_override="vllm")
        assert "--dtype" in spec.command
        assert spec.command[spec.command.index("--dtype") + 1] == "float16"
        assert "bfloat16" not in spec.command
        assert "--enforce-eager" in spec.command
        assert spec.env.get("VLLM_ATTENTION_BACKEND") == "XFORMERS"
        assert spec.env.get("VLLM_USE_TRITON_FLASH_ATTN") == "0"


# ─────────────────────────────────────────────────────────────────────────────
# Requirement 7: Telemetry + Process Scanner + Safe VRAM Cleaner + Uninstaller
# ─────────────────────────────────────────────────────────────────────────────
def test_req7_telemetry_processes_clear_vram_and_uninstall_runtime(tmp_path: Path):
    from cosmicvllm import system_ops

    _, client = _make_mock_app(tmp_path)

    # 1. Hardware endpoint includes live cpu_usage_pct
    hw = client.get("/api/hardware").json()
    assert "cpu_usage_pct" in hw
    assert isinstance(hw["cpu_usage_pct"], (int, float))

    # 2. /api/system/processes lists GPU compute apps & protects display/self PIDs
    my_pid = os.getpid()
    fake_gpu_apps = {
        my_pid: {"pid": my_pid, "name": "python", "vram_mib": 128.0, "gpu_uuids": ["GPU-0"]},
        42420: {"pid": 42420, "name": "vllm", "vram_mib": 14336.0, "gpu_uuids": ["GPU-0"]},
        42421: {"pid": 42421, "name": "Xorg", "vram_mib": 256.0, "gpu_uuids": ["GPU-0"]},
    }
    fake_os_procs = [
        {"pid": my_pid, "name": "python", "ram_mib": 200.0, "cpu_pct": 1.0, "cmdline": "python -m cosmicvllm.api"},
        {"pid": 42420, "name": "python3", "ram_mib": 2048.0, "cpu_pct": 35.0, "cmdline": "python3 -m vllm.entrypoints.openai.api_server --model foo"},
        {"pid": 42421, "name": "Xorg", "ram_mib": 120.0, "cpu_pct": 0.5, "cmdline": "/usr/lib/xorg/Xorg :0"},
    ]

    with mock.patch.object(system_ops, "_query_nvidia_compute_apps", return_value=fake_gpu_apps), \
         mock.patch.object(system_ops, "_scan_os_processes", return_value=fake_os_procs):
        r_procs = client.get("/api/system/processes")
        assert r_procs.status_code == 200
        pdata = r_procs.json()
        by_pid = {p["pid"]: p for p in pdata["processes"]}
        assert by_pid[42420]["killable"] is False
        assert by_pid[42420]["cmdline"] == ""
        assert by_pid[42420]["category"] == "本地并发推理核"
        assert by_pid[42421]["protected"] is True
        assert by_pid[42421]["killable"] is False
        assert by_pid[my_pid]["protected"] is True

        # Even a real vLLM command line does not prove that we started it.
        r_clr = client.post("/api/system/clear-vram", json={})
        assert r_clr.status_code == 200
        cdata = r_clr.json()
        assert cdata["ok"] is True
        assert cdata["killed_pids"] == []
        assert {my_pid, 42420, 42421} <= set(cdata["skipped_pids"])
        assert cdata["freed_vram_mib"] == 0
        for data in ({"pids": []}, {"pids": [42420]}, {"pids": [42420], "slot_id": "not-ours"}):
            assert client.post("/api/system/clear-vram", json=data).status_code == 400
        assert client.post("/api/system/uninstall-runtime", json={}).status_code == 422

    # 3. Remove only a managed vLLM directory
    fake_rt_root = tmp_path / "runtimes"
    vllm_venv = fake_rt_root / "vllm-venv"
    (vllm_venv / "bin").mkdir(parents=True)
    (vllm_venv / "bin" / "python").write_bytes(b"0" * 4096)

    with mock.patch.object(system_ops, "default_runtimes_dir", return_value=fake_rt_root), \
         mock.patch.object(system_ops, "list_gpu_and_ai_processes", return_value={"processes": []}):
        r_un = client.post("/api/system/uninstall-runtime", json={"target": "vllm", "kill_processes": True})
        assert r_un.status_code == 200
        udata = r_un.json()
        assert udata["ok"] is True
        assert not vllm_venv.exists()
        assert str(vllm_venv) in udata["removed_paths"]


# ─────────────────────────────────────────────────────────────────────────────
# Requirement 8 (v4.1.0): Realistic Dual-V100 Layer-Split Physics, Companion Toolbox, Video V100 FP16 Guard
# ─────────────────────────────────────────────────────────────────────────────
def test_req8_v41_dual_v100_physics_toolbox_and_video_safety(tmp_path: Path):
    from cosmicvllm.calculator import estimate_hardware_performance

    # 1. Dual V100 32G layer-split MUST NOT inflate 35B MoE to 230-300+ tok/s!
    r_turbo = estimate_hardware_performance(
        gpu_model="v100_sxm2_32g", gpu_count=2, ram_gb=128, pcie_gen=3,
        ram_type="ddr4", ram_channels=4, quant_level="q4",
        context_k=32, inference_mode="cosmic_turbo", edition="linux",
    )
    m35 = next(m for m in r_turbo["models"] if m["id"] == "m-35b-moe")
    m32 = next(m for m in r_turbo["models"] if m["id"] == "m-32b")
    assert 85.0 <= m35["decode_tps"] <= 145.0, f"Dual V100 35B MoE should be realistic ~110-125, got {m35['decode_tps']}"
    assert 24.0 <= m32["decode_tps"] <= 42.0, f"Dual V100 32B Dense should be realistic ~30-35, got {m32['decode_tps']}"

    r_comp = estimate_hardware_performance(
        gpu_model="v100_sxm2_32g", gpu_count=2, ram_gb=128, pcie_gen=3,
        ram_type="ddr4", ram_channels=4, quant_level="q4",
        context_k=32, inference_mode="cosmic_compress", edition="linux",
    )
    m35_comp = next(m for m in r_comp["models"] if m["id"] == "m-35b-moe")
    assert 60.0 <= m35_comp["decode_tps"] <= 115.0

    # 2. /api/plugins includes companion_tools (Cosmic Bots, CC Switch, ChatGPT/Codex, ToDesk, Tailscale)
    _, client = _make_mock_app(tmp_path)
    plg = client.get("/api/plugins?edition=linux").json()
    tool_ids = [t["id"] for t in (plg.get("companion_tools") or [])]
    assert "cosmic_bots" in tool_ids
    assert "cc_switch" in tool_ids
    assert "chatgpt_codex" in tool_ids
    assert "todesk" in tool_ids
    assert "tailscale" in tool_ids

    r_cb = client.post("/api/plugins/companion-install", json={"addon_id": "cosmic_bots", "edition": "linux"})
    assert r_cb.status_code == 200
    assert r_cb.json()["ok"] is True
    assert "cosmicagi.cn" in r_cb.json()["open_url"]

    # 3. Video engine status endpoint works cleanly & reports real video models
    ms = client.get("/api/media/status?edition=linux").json()
    eng_ids = [e["id"] for e in ms["engines"]]
    assert "video" in eng_ids and "image" in eng_ids and "speech" in eng_ids
    vid_models = [m["id"] for m in ms["models"] if m["engine_id"] == "video"]
    assert "cosmic-video-wan21-1.3b" in vid_models

